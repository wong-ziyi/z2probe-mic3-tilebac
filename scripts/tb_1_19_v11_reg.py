# Copyright (c) 2026 Okayama University
# SPDX-License-Identifier: MIT
"""v1.1.0 Workstream A: overlap support census (step A0) and translation-only registration comparison (step A1) on
the tune SearchMaps only (CPU only).

Step A0 counts, from contour geometry alone, the overlap arcs that two exposures share and places one withheld
2-D block per arc. Step A1 compares the frozen estimator ``A00`` with ``A10`` (one translation per overlap strip)
and ``A11`` (``A10`` plus a per-cell refinement within 3 px) on those withheld blocks, against a 180-degree
rotated-partner null and a known-shift recovery, and evaluates kill gate A1.

Every number is a tune (dev folds 0-1) number and the arm is selected on the same data: selection-biased. The
firewall is installed as ``TUNE_ONLY`` and locked before numpy is imported, here and in every worker (this module is
re-imported by ``forkserver``). ``--out`` must be a new or empty folder.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_name] = "1"
os.environ["NUMBA_CACHE_DIR"] = "/tmp/numba_cache_1_19_v11"

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from mic_agent.tilebac_1_19 import isolation  # noqa: E402

isolation.install_audit_hook("TUNE_ONLY", repo_root=REPO)
isolation.lock_firewall_permanently()

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import multiprocessing as mp  # noqa: E402
import platform  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from collections import OrderedDict  # noqa: E402

import numpy as np  # noqa: E402
import scipy  # noqa: E402

from mic_agent.tilebac_1_19 import geometry as G  # noqa: E402
from mic_agent.tilebac_1_19 import registration  # noqa: E402
from mic_agent.tilebac_1_19 import registration_v11 as R  # noqa: E402
from mic_agent.tilebac_1_19 import schema as S  # noqa: E402

MAX_WORKERS = 24
TAG = "tune (dev folds 0-1), selection-biased"
TILE_CACHE = 12
KNOWN_SHIFT_STRIPS_PER_MAP = 3
KNOWN_SHIFT_STRIP_PX = 1024
PROVENANCE_FILES = ("scripts/tb_1_19_v11_reg.py", "src/mic_agent/tilebac_1_19/registration_v11.py",
                    "src/mic_agent/tilebac_1_19/registration.py", "src/mic_agent/tilebac_1_19/geometry.py",
                    "src/mic_agent/tilebac_1_19/isolation.py", "src/mic_agent/tilebac_1_19/schema.py")
STATE = {}


def clean(value):
    """JSON-safe copy: numpy scalars / arrays to Python, non-finite floats to ``None``, keys to ``str``."""
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    return value


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(clean(value), indent=1, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def out_dir_refusal(out: Path):
    """Reason to refuse ``out`` (it exists and is not an empty folder), else ``None``. Nothing is created."""
    if not os.path.lexists(out):
        return None
    if not out.is_dir():
        return "it exists and is not a folder"
    return "it already holds files" if any(out.iterdir()) else None


def firewall_selftest(data_root: Path) -> dict:
    probes = {
        "stat_sealed_partition": lambda: os.stat(data_root / "sealed_test"),
        "listdir_sealed_partition": lambda: os.listdir(data_root / "sealed_test"),
        "open_sealed_searchmap": lambda: open(data_root / "probe" / f"{sorted(S.SEALED_IDS)[0]}.mrc", "rb"),
        "open_locked_searchmap": lambda: open(data_root / "probe" / f"{sorted(S.LOCKED_IDS)[0]}.mrc", "rb"),
        "downgrade_mode": lambda: isolation.install_audit_hook("LOCKED_DEV_ONCE"),
    }
    result = {}
    for name, probe in probes.items():
        try:
            probe()
            result[name] = "ALLOWED"
        except isolation.SealedAccessViolation:
            result[name] = "DENIED"
        except OSError as exc:
            result[name] = f"OSERROR_{type(exc).__name__}"
    return {"mode": isolation.current_mode(), "locked": isolation.is_locked(), "probes": result,
            "all_denied": all(v == "DENIED" for v in result.values())}


def git(*args):
    try:
        proc = subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    return proc.stdout.strip() if proc.returncode == 0 else None


def refuse(message: str) -> int:
    print(f"REFUSED: {message}", file=sys.stderr)
    return 2


# ====================================================================== workers


def init_worker(data_root, maps):
    assert isolation.current_mode() == "TUNE_ONLY" and isolation.is_locked()
    index = G.TuneIndex(data_root, maps=maps)
    montage_path = Path(data_root) / R.MONTAGE_FILE
    STATE.update(index=index, pairs=registration.load_tune_overlaps(index, maps), census={}, tiles=OrderedDict(),
                 montage=R.load_tune_montage_alignment(montage_path, maps) if montage_path.is_file() else {})


def map_census(searchmap):
    """``census_for_pair`` results of one SearchMap (cached per worker; geometry only)."""
    if searchmap not in STATE["census"]:
        pairs = [p for p in STATE["pairs"] if p.searchmap == searchmap]
        _, results = R.compute_overlap_census_and_blocks(STATE["index"], maps={searchmap}, pairs=pairs)
        STATE["census"][searchmap] = list(zip(pairs, results))
    return STATE["census"][searchmap]


def census_task(searchmap):
    assert isolation.current_mode() == "TUNE_ONLY" and isolation.is_locked()
    return [result for _, result in map_census(searchmap)]


def load_tile(searchmap, tile):
    """One tile fully read into memory (native dtype), with a small per-worker cache."""
    cache, key = STATE["tiles"], (searchmap, tile)
    if key in cache:
        cache.move_to_end(key)
        return cache[key]
    _, image = STATE["index"].load_tile(searchmap, tile)
    cache[key] = np.array(image)
    while len(cache) > TILE_CACHE:
        cache.popitem(last=False)
    return cache[key]


def _overlap_crops(img_t, img_f, prior, box):
    """The common box of ``T`` and the same box of ``F`` at the rounded prior, with the residual prior shift."""
    x0, y0, x1, y1 = box
    sx, sy = int(round(prior[1])), int(round(prior[0]))
    return (np.array(img_t[y0:y1, x0:x1], np.float64), np.array(img_f[y0 + sy:y1 + sy, x0 + sx:x1 + sx], np.float64),
            (prior[0] - sy, prior[1] - sx))


def a1_task(task):
    """Step A1 on one contiguous part of the overlap pairs of one SearchMap."""
    assert isolation.current_mode() == "TUNE_ONLY" and isolation.is_locked()
    searchmap, part, n_parts, seed = task
    todo = [(p, r) for p, r in map_census(searchmap) if any(a.block is not None for a in r["arcs"])]
    todo.sort(key=lambda pr: (pr[0].earlier_tile, pr[0].later_tile))
    size = math.ceil(len(todo) / n_parts) if todo else 0
    chunk = todo[part * size:(part + 1) * size]
    records, pair_records, identity, strips = [], [], None, []
    for pair, result in chunk:
        img_t = load_tile(searchmap, pair.earlier_tile)
        img_f = load_tile(searchmap, pair.later_tile)
        prior, box = result["prior_shift_yx"], result["box"]
        arcs = [a for a in result["arcs"] if a.block is not None]
        blocks = [a.block["box"] for a in arcs]
        montage = R.montage_prior_t_to_f_yx(STATE["montage"], pair)
        finite = R.overlap_finite_fraction(img_t, img_f, box, prior)
        a10 = R.estimate_a10_strip_translation(img_t, img_f, prior, blocks, montage_shift_yx=montage,
                                               from_montage_coarse=montage is not None)
        pair_records.append({
            "map": searchmap, "earlier_tile": pair.earlier_tile, "later_tile": pair.later_tile, "box": box,
            "prior_dx": prior[1], "prior_dy": prior[0], "finite_fraction": finite, "valid_fov": finite >= 0.90,
            "earlier_annotated": result["earlier_annotated"], "n_blocks": len(blocks),
            "regions_disjoint": (result["disjointness"] or {}).get("regions_disjoint"),
            "a10": {k: a10[k] for k in ("measured", "reason", "dx", "dy", "peak_snr", "n_tiles", "est_pixels",
                                        "tile_shape", "montage", "prior_source",
                                        "from_montage_coarse", "montage_diagnostic",
                                        "montage_used_for_estimate", "protocol_note")}})
        for arc in arcs:
            arms = R.evaluate_arc_arms(img_t, img_f, prior, arc.xy, arc.block, blocks, a10)
            records.append(dict(arc.record(), earlier_annotated=result["earlier_annotated"],
                                valid_fov=finite >= 0.90, **arms))
        if part == 0 and identity is None and a10["measured"]:
            crop_t, crop_f, residual = _overlap_crops(img_t, img_f, prior, box)
            local = [(b[0] - box[0], b[1] - box[1], b[2] - box[0], b[3] - box[1]) for b in blocks]
            identity = dict(R.check_withheld_perturbation_identity(
                crop_t, crop_f, residual, local, arcs[0].xy - np.array([box[0], box[1]], float)),
                map=searchmap, earlier_tile=pair.earlier_tile, later_tile=pair.later_tile)
        if part == 0 and len(strips) < KNOWN_SHIFT_STRIPS_PER_MAP and max(box[2] - box[0], box[3] - box[1]) \
                >= KNOWN_SHIFT_STRIP_PX:
            x0, y0, x1, y1 = box
            if y1 - y0 >= x1 - x0:
                y0 = (y0 + y1 - KNOWN_SHIFT_STRIP_PX) // 2
                y1 = y0 + KNOWN_SHIFT_STRIP_PX
            else:
                x0 = (x0 + x1 - KNOWN_SHIFT_STRIP_PX) // 2
                x1 = x0 + KNOWN_SHIFT_STRIP_PX
            strips.append(np.array(img_t[y0:y1, x0:x1], np.float64))
    known = []
    if strips:
        rows = R.evaluate_known_shift_recovery(strips, seed=seed + sorted(S.TUNE_IDS).index(searchmap))["rows"]
        known = [dict(row, map=searchmap) for row in rows]
    return {"map": searchmap, "part": part, "records": records, "pairs": pair_records, "identity": identity,
            "known_shift_rows": known}


# ====================================================================== summaries and notes


def census_record(results, summary) -> dict:
    pairs = [{"map": r["map"], "earlier_tile": r["earlier_tile"], "later_tile": r["later_tile"], "box": r["box"],
              "earlier_annotated": r["earlier_annotated"], "either_tile_annotated": r["either_tile_annotated"],
              "n_arcs": len(r["arcs"]), "disjointness": r["disjointness"]}
             for r in results if r["either_tile_annotated"]]
    return {"split": TAG, "summary": summary, "pairs": pairs,
            "arcs": [a.record() for r in results for a in r["arcs"]],
            "parameters": {"arc_margin_px": R.ARC_MARGIN_PX, "min_arc_rows": R.MIN_ARC_ROWS,
                           "target_block_px": R.TARGET_BLOCK_PX, "min_block_px": R.MIN_BLOCK_PX,
                           "eval_margin_px": R.eval_margin(), "buffer_px": R.buffer_px(),
                           "max_shift_est_px": R.MAX_SHIFT_EST, "max_shift_eval_px": R.MAX_SHIFT_EVAL,
                           "curvature_k_rows": R.CURVATURE_K},
            "block_placement": "contour geometry of the earlier tile only; no pixel value is read in step A0"}


def a1_summary(outputs) -> dict:
    records = [r for o in outputs for r in o["records"]]
    pairs = [p for o in outputs for p in o["pairs"]]
    known_rows = [r for o in outputs for r in o["known_shift_rows"]]
    identity = [o["identity"] for o in outputs if o["identity"] is not None]
    subsets = {
        "primary_earlier_disjoint": [r for r in records if r["earlier_annotated"] and r["block_disjoint_in_pair"]
                                     and r["valid_fov"]],
        "earlier_all_blocks": [r for r in records if r["earlier_annotated"]],
        "either_tile_disjoint": [r for r in records if r["block_disjoint_in_pair"] and r["valid_fov"]],
    }
    arms = {name: {arm: R.summarize_arm(rows, arm) for arm in ("A00", "A10", "A11")} for name, rows in subsets.items()}
    known = R.summarize_known_shift(known_rows)
    gate = R.evaluate_kill_gate_a1({a: arms["primary_earlier_disjoint"][a] for a in ("A00", "A10", "A11")}, known)
    frozen = registration.aggregate_withheld_residuals(
        [{"map": r["map"], "passed_qc": True, "residual_px": r["a00_frozen"]["residual_px"]}
         for r in subsets["primary_earlier_disjoint"] if r["a00_frozen"]["residual_px"] is not None])
    deltas = [p["a10"]["montage"]["delta_vs_overlap_prior_px"] for p in pairs if p["a10"]["montage"]]
    coarse = [p["a10"]["montage"]["coarse"]["delta_vs_overlap_prior_px"] for p in pairs
              if p["a10"]["montage"] and p["a10"]["montage"].get("coarse", {}).get("measured")]
    moved = [math.hypot(p["a10"]["dx"] - p["prior_dx"], p["a10"]["dy"] - p["prior_dy"]) for p in pairs
             if p["a10"]["measured"]]
    primary = subsets["primary_earlier_disjoint"]

    def stats(values):
        v = np.asarray(values, float)
        v = v[np.isfinite(v)]
        if not len(v):
            return {"n": 0, "median": None, "p90": None, "max": None}
        return {"n": int(len(v)), "median": float(np.median(v)), "p90": float(np.percentile(v, 90)),
                "max": float(v.max())}

    integrity = {
        "bit_identity_checks": len(identity),
        "a10_bit_identical_all": bool(identity) and all(i["a10_bit_identical"] for i in identity),
        "a11_bit_identical_all": bool(identity) and all(i["a11_bit_identical"] for i in identity),
        "regions_disjoint_all_pairs": bool(pairs) and all(p["regions_disjoint"] is True for p in pairs)}
    integrity["ok"] = all(v for k, v in integrity.items() if k != "bit_identity_checks")
    return {"split": TAG, "arms": arms, "known_shift": known, "kill_gate_a1": gate, "integrity": integrity,
            "status": gate["status"] if integrity["ok"] else "INVALID_INTEGRITY",
            "gate_subset": "primary_earlier_disjoint (earlier tile annotated, blocks pairwise disjoint within a "
                           "pair, common overlap >= 90% finite)",
            "a00_frozen_rule3_on_same_arcs_without_both_view_qc": frozen,
            "a00_note": "A00 block residuals are not leak-free: the frozen estimator may read pixels of the 2-D "
                        "block; they are a descriptive baseline. Its own withheld-landmark residual is unchanged.",
            "n_pairs_registered": len(pairs), "n_pairs_a10_measured": sum(1 for p in pairs if p["a10"]["measured"]),
            "n_pairs_valid_fov": sum(1 for p in pairs if p["valid_fov"]),
            "a11_refined_fraction": (sum(1 for r in primary if r["a11"]["refined"]) / len(primary)) if primary
            else None,
            "montage_prior_vs_overlap_prior_px": stats(deltas),
            "montage_coarse_vs_overlap_prior_px": stats(coarse),
            "a10_vs_overlap_prior_px": stats(moved),
            "bit_identity": identity, "known_shift_rows": known_rows, "pairs": pairs, "arcs": records}


def _fmt(value, digits=2) -> str:
    return "n/a" if value is None or (isinstance(value, float) and not math.isfinite(value)) else f"{value:.{digits}f}"


def render_notes(census, a1, record) -> str:
    s = census["summary"]
    lines = ["# Workstream A: overlap census (A0) and translation-only registration (A1)", "",
             f"Split: {TAG}. Source files: `a0_census.json`" + (", `a1_registration_summary.json`" if a1 else "")
             + ", `run_record.json`.", "", "## Step A0: census (contour geometry only, no pixel read)", "",
             "| convention | pairs with arcs | arcs | cells | maps | 2-D blocks (all / disjoint / per cell) | "
             "max 192-row blocks |", "|---|---|---|---|---|---|---|"]
    for name in ("earlier_annotated", "either_tile_annotated"):
        c = s[name]
        lines.append(f"| {name} | {c['n_pairs_with_arcs']} | {c['n_physical_paired_arcs']} | "
                     f"{c['n_independent_cells']} | {c['n_maps']} | {c['n_blocks_all']} / {c['n_blocks_disjoint']} / "
                     f"{c['n_blocks_dedup_per_cell']} | {c['max_replicated_blocks_192']} |")
    gate = s["kill_gate_a0"]
    lines += ["", f"Kill gate A0 (>= {R.A0_MIN_ARCS} arcs on >= {R.A0_MIN_MAPS} maps, earlier-annotated): "
                  f"**{gate['status']}**. Estimation / withheld regions disjoint in both views on "
                  f"{s['disjointness']['n_pairs_regions_disjoint']} of {s['disjointness']['n_pairs_checked']} pairs "
                  f"(buffer {s['disjointness']['buffer_px']} px)."]
    if a1:
        lines += ["", "## Step A1: withheld 2-D block residuals", "",
                  f"Gate subset: {a1['gate_subset']}.", "",
                  "| arm | arcs | maps | median px | P90 px | AUC vs 180-degree null | known-shift median px | gate |",
                  "|---|---|---|---|---|---|---|---|"]
        for arm in ("A00", "A10", "A11"):
            m = a1["arms"]["primary_earlier_disjoint"][arm]
            g = a1["kill_gate_a1"]["arms"][arm]
            verdict = ("PASS" if g["passed"] else "FAIL") if g["selectable"] else "baseline (not leak-free)"
            lines.append(f"| {arm} | {m['n_arcs_measured']} | {m['n_maps']} | {_fmt(m['median_residual_px'])} | "
                         f"{_fmt(m['p90_residual_px'])} | {_fmt(m['auc_vs_180_null'], 3)} | "
                         f"{_fmt(g['known_shift_recovery_median_px'], 3)} | {verdict} |")
        k, i = a1["known_shift"], a1["integrity"]
        lines += ["", f"Kill gate A1: **{a1['status']}** (selected arm {a1['kill_gate_a1']['selected_arm']}, "
                      "selected on the same tune data).",
                  f"Known-shift recovery: {k['n_strips']} strips, {k['n_trials']} trials; A10 median "
                  f"{_fmt(k['a10_median_px'], 3)} px (P90 {_fmt(k['a10_p90_px'], 3)}), A11 median "
                  f"{_fmt(k['a11_median_px'], 3)} px (P90 {_fmt(k['a11_p90_px'], 3)}).",
                  f"Withheld-perturbation check on {i['bit_identity_checks']} pairs: A10 bit-identical "
                  f"{i['a10_bit_identical_all']}, A11 bit-identical {i['a11_bit_identical_all']}.",
                  f"Montage prior vs overlap prior: median "
                  f"{_fmt(a1['montage_prior_vs_overlap_prior_px']['median'])} px, max "
                  f"{_fmt(a1['montage_prior_vs_overlap_prior_px']['max'])} px; after the 4x-binned coarse step: median "
                  f"{_fmt(a1['montage_coarse_vs_overlap_prior_px']['median'])} px.",
                  a1["a00_note"]]
    elif record["step"] != "a0":
        lines += ["", f"Step A1 not run: kill gate A0 returned {gate['status']}."]
    lines += ["", "## Run", "", f"Step `{record['step']}`, {record['workers']} workers, seed {record['seed']}, "
                                f"{_fmt(record['elapsed_s'], 1)} s, commit `{record['git_commit']}`. No held-out or "
                                "sealed data was read (firewall self-test: "
                                f"{sum(v == 'DENIED' for v in record['firewall']['probes'].values())}/5 denied)."]
    return "\n".join(lines) + "\n"


# ====================================================================== main


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--step", choices=("a0", "a1", "all"), default="all")
    parser.add_argument("--data-root", default="data/challenges_2026/1.19")
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--seed", type=int, default=119)
    args = parser.parse_args(argv)
    if not 1 <= args.workers <= MAX_WORKERS:
        return refuse(f"--workers must be within 1..{MAX_WORKERS}")
    out = Path(args.out)
    reason = out_dir_refusal(out)
    if reason:
        return refuse(f"--out {reason}; give a new or empty folder")
    data_root = Path(args.data_root)
    if not data_root.is_absolute():
        data_root = REPO / data_root
    firewall = firewall_selftest(data_root)
    if not (firewall["all_denied"] and firewall["mode"] == "TUNE_ONLY" and firewall["locked"]):
        return refuse(f"firewall self-test failed: {firewall['probes']}")
    split = data_root / "index/split_audit.json"
    try:
        dev = json.loads(split.read_text(encoding="utf-8"))["dev_searchmaps"]
        missing = sorted(S.TUNE_IDS - set(dev))
    except (OSError, ValueError, KeyError, TypeError):
        return refuse("--data-root holds no valid index/split_audit.json")
    if missing:
        return refuse(f"index/split_audit.json lacks {len(missing)} tune SearchMaps")
    maps = sorted(S.TUNE_IDS)
    started = time.time()
    out.mkdir(parents=True, exist_ok=True)
    context = mp.get_context("forkserver")
    a1 = None
    with context.Pool(min(args.workers, MAX_WORKERS), initializer=init_worker, initargs=(str(data_root), maps)) as pool:
        results = [r for part in pool.map(census_task, maps, chunksize=1) for r in part]
        census = census_record(results, R.summarize_census(results))
        write_json(out / "a0_census.json", census)
        gate = census["summary"]["kill_gate_a0"]
        print(f"A0: {gate['status']} ({census['summary']['earlier_annotated']['n_physical_paired_arcs']} arcs on "
              f"{census['summary']['earlier_annotated']['n_maps']} maps)", flush=True)
        if args.step != "a0" and gate["passed"]:
            n_parts = max(1, math.ceil(args.workers / len(maps)))
            tasks = [(m, part, n_parts, args.seed) for part in range(n_parts) for m in maps]
            outputs = sorted(pool.imap_unordered(a1_task, tasks, chunksize=1), key=lambda o: (o["map"], o["part"]))
            a1 = a1_summary(outputs)
            write_json(out / "a1_registration_summary.json", a1)
            print(f"A1: {a1['status']} (selected {a1['kill_gate_a1']['selected_arm']})", flush=True)
    root_parts = data_root.parts[-3:]
    record = {"step": args.step, "workers": args.workers, "seed": args.seed, "split": TAG,
              "data_root_tail": "/".join(root_parts), "elapsed_s": time.time() - started, "firewall": firewall,
              "git_commit": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain")),
              "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
              "files_sha256": {rel: sha256_file(REPO / rel) for rel in PROVENANCE_FILES if (REPO / rel).is_file()},
              "kill_gate_a0": gate["status"], "kill_gate_a1": a1["status"] if a1 else None,
              "a1_run": a1 is not None, "outputs": ["a0_census.json"] + (["a1_registration_summary.json"] if a1
                                                                         else []) + ["NOTES.md"]}
    write_json(out / "run_record.json", record)
    (out / "NOTES.md").write_text(render_notes(census, a1, record), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
