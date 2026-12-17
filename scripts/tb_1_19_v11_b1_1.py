# Copyright (c) 2026 Okayama University
# SPDX-License-Identifier: MIT
"""B1.1 zero-retraining refinement of the v1.1.0 autonomous geometry on the tune SearchMaps (5-fold, out-of-fold).

No weight is trained. The five Stage-1 checkpoints of the committed 5-fold run are located under ``--ckpt-dirs``,
their SHA-256 digests are compared with the pinned ``geometry_b1_1.FROZEN_B1_CKPT_SHA256`` (any missing fold or
mismatch refuses the run before anything else is read) and their fold roles are verified by
``tb_1_19_v11_geometry.load_reused_checkpoint``. The run stays under the ``TUNE_ONLY`` firewall, which is installed
and locked before numpy, scipy or torch load.

Per fold: Stage 1 runs once per tile of the ``early_stop`` SearchMap; each arm (``B1.1-A``, ``B1.1-B``, ``B1.1-C``)
selects its own ``(t_int, t_bnd)`` there, on its own grid, with the false-positive-penalised BF1@5px of its final
contours. Only then are the two ``eval`` SearchMaps opened: Stage 1 runs once per tile and every arm is evaluated
once with its selected thresholds. The cache digests are verified per role: the payload of an ``eval`` SearchMap
is hashed only after the selection of its fold. The seven-part 5-fold promotion gate is unchanged and is evaluated
on every arm; ``B1.1-C`` is the primary arm declared before the run.

Outputs (only under ``--out``): ``b1_1_summary.json``, ``autonomous_contours.npz`` with its index and
``autonomous_morphometry.json`` (primary arm, annotation-free), ``NOTES.md`` and ``run_record.json``. Every number
is tagged ``selection_biased_tune_oof`` and uses ``morphometry.compute_s0_boundary_metrics``.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_name] = "1"
os.environ["NUMBA_CACHE_DIR"] = "/tmp/numba_cache_1_19_rd"

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]

from mic_agent.tilebac_1_19 import isolation  # noqa: E402

isolation.install_audit_hook("TUNE_ONLY", repo_root=REPO)
isolation.lock_firewall_permanently()

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import multiprocessing as mp  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

import tb_1_19_v11_geometry as GEO  # noqa: E402  (same firewall mode; cache, checkpoint, scoring and gate helpers)
from mic_agent.tilebac_1_19 import geometry_b1_1 as B  # noqa: E402
from mic_agent.tilebac_1_19 import geometry_v11 as V  # noqa: E402

TS, base, TAG = GEO.TS, GEO.base, GEO.TAG
SUMMARY_JSON = "b1_1_summary.json"
FILE_LIMIT_BYTES = 10 * 2 ** 20                    # 10 MiB = 10,485,760 bytes: every written file stays below it
ALL_FOLDS = (0, 1, 2, 3, 4)
COMMITTED_B1_ARMS = ("B1_stage1_only", "B1_two_stage_dp")
CONTOUR_KEY, PAIRED_KEY = f"{B.PRIMARY_ARM}_contours", f"{B.PRIMARY_ARM}_paired_runs"
PROVENANCE_FILES = ("scripts/tb_1_19_v11_b1_1.py", "src/mic_agent/tilebac_1_19/geometry_b1_1.py") + tuple(
    GEO.PROVENANCE_FILES)
_NATIVE = {}


# ====================================================================== checkpoints (pinned, never trained)


def verify_frozen_checkpoints(ckpt_dirs) -> tuple:
    """``({fold: path}, {fold: sha256})`` of the five pinned Stage-1 checkpoints, or ``Refusal``.

    Every ``b1_fold_<k>.pt`` found in a folder of ``ckpt_dirs`` must be a regular file (no link) whose SHA-256 is
    the pinned digest of fold ``k``; all five folds must be present. Nothing is loaded here and nothing is ever
    written to these folders."""
    found = {}
    for text in ckpt_dirs or ():
        folder = TS.repo_path(text)
        if folder.is_symlink() or not folder.is_dir():
            raise TS.Refusal(f"--ckpt-dirs: {GEO.public_path(folder)} is not a folder")
        for k in sorted(B.FROZEN_B1_CKPT_SHA256):
            path = folder / f"b1_fold_{k}.pt"
            if not os.path.lexists(path):
                continue
            if path.is_symlink() or not path.is_file():
                raise TS.Refusal(f"fold {k}: {GEO.public_path(path)} is not a regular file")
            found.setdefault(k, []).append(path)
    missing = sorted(set(B.FROZEN_B1_CKPT_SHA256) - set(found))
    if missing:
        raise TS.Refusal(f"--ckpt-dirs hold no b1_fold_<k>.pt for folds {missing}; all five pinned Stage-1 "
                         "checkpoints are required and none is retrained")
    paths, digests = {}, {}
    for k, candidates in sorted(found.items()):
        for path in candidates:
            isolation.assert_allowed_path(path, "TUNE_ONLY")
            digest = base.sha256_file(path)
            problem = B.checkpoint_digest_problem(k, digest)
            if problem:
                raise TS.Refusal(f"{problem} ({GEO.public_path(path)}); the run is refused")
            paths.setdefault(k, path)
            digests[k] = digest
    return paths, digests


def committed_b1(path: Path) -> dict:
    """The committed 5-fold ``B1`` record shown beside ``B1.1``: its two arms, its promotion gate and the selected
    thresholds. The file must record exactly the pinned checkpoints, else the comparison is refused."""
    if path.is_symlink() or not path.is_file():
        raise TS.Refusal(f"--b1-summary {GEO.public_path(path)} is missing")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        recorded = {int(f["fold"]): f["checkpoint_sha256"] for f in data["per_fold"]}
        arms, gate = data["arms"], data["promotion_gate_5fold"]
    except (ValueError, KeyError, TypeError) as exc:
        raise TS.Refusal("--b1-summary is not a 5-fold B1 summary") from exc
    if recorded != B.FROZEN_B1_CKPT_SHA256:
        raise TS.Refusal("--b1-summary records other checkpoints than the pinned ones")
    gates = {gate.get("primary_arm"): gate, **(gate.get("ablation") or {})}
    keep = ("pooled", "OM", "IM", "per_map", "by_media", "n_tiles")
    return {"source": GEO.public_path(path), "sha256": base.sha256_file(path), "eval_maps": data.get("eval_maps"),
            "tta": data.get("tta"), "threshold_grid": data.get("threshold_grid"),
            "selected": {str(f["fold"]): f.get("selected") for f in data["per_fold"]},
            "arms": {name: {k: (arms.get(name) or {}).get(k) for k in keep} for name in COMMITTED_B1_ARMS},
            "promotion_gate_5fold": {name: {k: (gates.get(name) or {}).get(k)
                                            for k in ("status", "passed", "complete_5fold", "checks", "values")}
                                     for name in COMMITTED_B1_ARMS},
            "note": "read from the committed results folder, which this run does not modify"}


# ====================================================================== Stage 2 per tile (optionally in workers)


def init_worker() -> None:
    assert isolation.current_mode() == "TUNE_ONLY" and isolation.is_locked()


def compute_tile(tile_1x, probs: dict, combos, with_snaps=()) -> dict:
    """``{(arm, t_int, t_bnd): {"contours", "snaps", "counts"}}`` of one tile. The inputs are the native tile and
    its Stage-1 probability maps only; the traced Stage-1 polylines of a threshold pair are shared by the arms."""
    prob = {key: np.asarray(value, np.float32) for key, value in probs.items()}
    traced, out = {}, {}
    for arm, t_int, t_bnd in combos:
        if (t_int, t_bnd) not in traced:
            traced[(t_int, t_bnd)] = B.stage1_contours(prob, t_int, t_bnd)
        result = B.SNAP_FUNCTIONS[arm](tile_1x, prob, t_int, t_bnd, stage1=traced[(t_int, t_bnd)])
        out[(arm, t_int, t_bnd)] = {"contours": result["contours"], "counts": result["counts"],
                                    "snaps": result["snaps"] if arm in with_snaps else None}
    return out


def tile_task(job) -> tuple:
    """Worker entry: ``(tile name, compute_tile(...))``. The native tile is read from the local stack, which this
    process authenticates against ``native_manifest.json`` before it maps the file."""
    local, cache, expected_tiles, m, index, name, probs, combos, with_snaps = job
    assert isolation.current_mode() == "TUNE_ONLY" and isolation.is_locked()
    if (local, m) not in _NATIVE:
        _NATIVE.clear()
        path = GEO.verify_native_stack(Path(local), Path(cache), m, expected_tiles=expected_tiles)
        _NATIVE[(local, m)] = np.load(path, mmap_mode="r")
    tile = np.asarray(_NATIVE[(local, m)][index], np.float32)
    return name, compute_tile(tile, probs, combos, with_snaps)


def run_tiles(data, local: Path, probs: dict, combos, with_snaps=(), pool=None):
    """Yield ``(tile, compute_tile(...))`` for every tile of ``probs``, in order; in ``pool`` when one is given.
    The native stack of ``data`` was authenticated when ``GEO.MapData`` opened it, else it is authenticated here
    (an unverified stack whose cache folder is unknown is refused); a worker process checks it again before it
    maps the file."""
    if getattr(data, "native", None) is None:
        raise TS.Refusal(f"the native tile stack of {data.map} is not loaded; Stage 2 cannot run")
    if not getattr(data, "native_verified", False):
        if not (hasattr(data, "cache") and hasattr(data, "refs")):
            raise TS.Refusal(f"the native tile stack of {data.map} was not authenticated and its cache folder is "
                             "unknown; Stage 2 cannot run")
        GEO.verify_native_stack(Path(local), Path(data.cache), data.map, expected_tiles=data.refs["tiles"])
        data.native_verified = True
    if pool is None:
        for tile, p in probs.items():
            yield tile, compute_tile(np.asarray(data.native[data.index(tile)], np.float32), p, combos, with_snaps)
            GEO.tick(f"stage 2 on {data.map} ({tile})")
        return
    cache = getattr(data, "cache", None)
    if cache is None:
        raise TS.Refusal(f"{data.map}: the cache folder is unknown, so a worker cannot authenticate the native stack")
    expected = tuple(data.refs["tiles"])
    jobs = ((str(local), str(cache), expected, data.map, data.index(tile), tile, p, tuple(combos), tuple(with_snaps))
            for tile, p in probs.items())
    for i, (tile, out) in enumerate(pool.imap(tile_task, jobs, chunksize=1)):
        GEO.tick(f"stage 2 on {data.map} ({i + 1}/{len(probs)} tiles)")
        yield tile, out


def select_thresholds(early, probs, limit, local: Path, pool=None) -> tuple:
    """``(grids, selected)`` per arm, from the ``early_stop`` SearchMap(s) only. Every ``(t_int, t_bnd)`` of an
    arm's own grid is scored with the official false-positive-penalised BF1@5px of the arm's final contours; ties
    go to the ``t_int`` nearest 0.5 and then to the lower ``t_bnd`` (the rule of the committed 5-fold run)."""
    combos = [(arm, ti, tb) for arm in B.ARMS for ti, tb in B.threshold_grid(arm)]
    bags = {combo: GEO.new_bag() for combo in combos}
    for data, p in zip(early, probs):
        traced = {combo: {} for combo in combos}
        for tile, out in run_tiles(data, local, p, combos, (), pool):
            for combo in combos:
                traced[combo][tile] = out[combo]["contours"]
        for combo in combos:
            GEO.add_to_bag(bags[combo], data, traced[combo], limit, False)
    grids, selected = {}, {}
    for arm in B.ARMS:
        grids[arm] = [{"t_int": ti, "t_bnd": tb, "early_stop_bf1_5px": GEO.official_bf1(bags[(arm, ti, tb)])}
                      for ti, tb in B.threshold_grid(arm)]
        best = max(grids[arm], key=lambda g: (g["early_stop_bf1_5px"], -abs(g["t_int"] - 0.5), -g["t_bnd"]))
        selected[arm] = {"t_int": best["t_int"], "t_bnd": best["t_bnd"],
                         "early_stop_bf1_5px": best["early_stop_bf1_5px"], "selected_on": "early_stop only",
                         "t_bnd_grid": list(B.T_BND_GRIDS[arm])}
    return grids, selected


def evaluate_map(data, probs, selected, limit, local: Path, pool=None) -> tuple:
    """``(contours, snaps, counts)`` of one eval SearchMap: per arm ``{tile: {"OM", "IM"}}``, the paired runs of
    the primary arm per tile and the summed Stage-2 counters per arm. Each arm runs once, with its selection."""
    combos = [(arm, selected[arm]["t_int"], selected[arm]["t_bnd"]) for arm in B.ARMS]
    contours, snaps, counts = {arm: {} for arm in B.ARMS}, {}, {arm: {} for arm in B.ARMS}
    for tile, out in run_tiles(data, local, probs, combos, (B.PRIMARY_ARM,), pool):
        for combo in combos:
            arm = combo[0]
            contours[arm][tile] = out[combo]["contours"]
            for key, value in out[combo]["counts"].items():
                counts[arm][key] = counts[arm].get(key, 0) + int(value)
        snaps[tile] = out[combos[B.ARMS.index(B.PRIMARY_ARM)]]["snaps"]
    return contours, snaps, counts


# ====================================================================== the run


def relabel_contour_index(out: Path) -> None:
    """Name the two polyline sets of the archive after the primary arm in ``autonomous_contours_index.json``."""
    path = out / GEO.CONTOUR_INDEX
    index = json.loads(path.read_text(encoding="utf-8"))
    rename = {GEO.ABLATION_ARM: CONTOUR_KEY, GEO.PRIMARY_ARM: PAIRED_KEY}
    index["tiles"] = {name: {rename.get(k, k): v for k, v in entry.items()} for name, entry in index["tiles"].items()}
    index.update(schema="tb_1_19_v11_b1_1_autonomous_contours_v1", arm=B.PRIMARY_ARM, layout={
        "coordinates": "native pixels (x, y), float32, rounded to coordinate_quantum_px",
        "separation_px": "float16, one value per paired row (IM-to-OM distance from the coupled DP)",
        CONTOUR_KEY: "the scored polylines of the arm (arrays <tile key>_s1_om and <tile key>_s1_im): per membrane "
                     "one stacked [N, 2] array; split it by 'lengths' into polylines",
        PAIRED_KEY: "the evidence-supported paired runs (arrays <tile key>_s2_om, _s2_im, _s2_sep): row-aligned OM, "
                    "IM and separation_px; split them by runs[*].rows; the morphometry is measured on these",
        "note": f"metrics in {SUMMARY_JSON} are computed on the unrounded contours"})
    base.write_json(path, index)


def comparison_rows(summary: dict) -> list:
    """One row per arm for the side-by-side table: ``S0``, the two committed ``B1`` arms and the three ``B1.1``
    arms, with the official and the strict point-wise values, the per-medium and per-SearchMap BF1 and the gate."""
    def row(name, kind, arm, gate):
        pooled, per_map = (arm or {}).get("pooled") or {}, (arm or {}).get("per_map") or {}
        media = (arm or {}).get("by_media") or {}
        values = [v.get("BF1_5px") for v in per_map.values() if isinstance(v, dict)]
        values = [v for v in values if isinstance(v, (int, float)) and math.isfinite(v)]
        checks = (gate or {}).get("checks") or {}
        out = {"arm": name, "kind": kind, "gate_status": (gate or {}).get("status"),
               "gate_checks_met": sum(bool(v) for v in checks.values()) if checks else None,
               "gate_checks": len(checks) if checks else None, "gate_passed": (gate or {}).get("passed"),
               "per_map_bf1_min": min(values) if values else None, "per_map_bf1_max": max(values) if values else None,
               "bf1_MOPSglu": (media.get(V.MOPS_MEDIA) or {}).get("BF1_5px"),
               "bf1_r2a": (media.get("r2a") or {}).get("BF1_5px")}
        for key in ("BF1_5px", "precision_5px", "recall_5px", "coverage", "median_disp_px", "ordering_error",
                    "border_closures", "strict_pointwise_precision_5px", "strict_pointwise_recall_5px",
                    "strict_pointwise_bf1_5px"):
            out[key] = pooled.get(key)
        return out

    s0, prior = summary["baseline_S0"], summary["committed_B1"]
    rows = [row("S0", "annotation-conditioned classical baseline",
                {"pooled": (s0.get("strata") or {}).get("pooled"), "per_map": s0.get("per_map")}, None)]
    rows += [row(name, "committed 5-fold run, not re-run", prior["arms"][name], prior["promotion_gate_5fold"][name])
             for name in COMMITTED_B1_ARMS]
    labels = {B.ARM_A: "ablation 1", B.ARM_B: "ablation 2", B.ARM_C: "primary arm, declared before the run"}
    rows += [row(arm, labels[arm], summary["arms"][arm], summary["promotion_gate_5fold"]["arms"][arm])
             for arm in B.ARMS]
    return rows


def run_b1_1(args, root: Path, out: Path, device: str, paths: dict, digests: dict, pool=None) -> dict:
    cache, local = root / GEO.CACHE_SUBDIR, root / GEO.LOCAL_SUBDIR
    # Structure, allowlist, split and the manifest digest now; payload bytes are hashed per role inside the folds.
    manifest = GEO.load_manifest(cache, verify_hashes=True, verify_maps=[])
    receipts = GEO.cache_receipts(cache, manifest["maps"])
    split_tune = GEO.load_frozen_split_tune_ids(GEO.SPLIT_PATH)[0]
    prior = committed_b1(TS.repo_path(args.b1_summary))
    media, limit, t0 = manifest.get("media") or {}, args.max_tiles_per_map, time.time()
    folds = GEO.parse_folds(args.folds, ALL_FOLDS)
    smoke_reasons = [text for flag, text in (
        (limit is not None, "--max-tiles-per-map limits the evaluated tiles"),
        (manifest.get("max_tiles_per_map") is not None, "the cache was built with a tile limit")) if flag]
    smoke = bool(smoke_reasons)
    bags = {arm: GEO.new_bag() for arm in B.ARMS}
    totals = {arm: {} for arm in B.ARMS}
    store, per_fold = {"tiles": []}, []
    for k in folds:
        roles = V.fold_roles_v11(k)
        if not set(roles["train"] + roles["early_stop"] + roles["eval"]) <= set(manifest["maps"]):
            raise TS.Refusal(f"fold {k} names a SearchMap that is not cached")
        # A path check only: no eval SearchMap is opened before the selection on early_stop is finished.
        if not GEO.native_available(local, roles["early_stop"] + roles["eval"]):
            raise TS.Refusal("the native tile stack (tiles_1x_local) is not present; Stage 2 cannot run")
        model, payload = GEO.load_reused_checkpoint(paths[k], k, roles, split_tune=split_tune)   # zero epochs
        GEO.tick(f"fold {k}: reusing {GEO.public_path(paths[k])} (epoch {payload['epoch']}), no training", force=True)
        for m in roles["early_stop"]:
            GEO.verify_map_payload_hashes(cache, m, kinds=("feats_4x", "refs_1x"))
        early = [GEO.MapData(cache, local, m) for m in roles["early_stop"]]
        probs = [GEO.predict_map(model, data, device, args.tta, limit, False) for data in early]   # once per tile
        grids, selected = select_thresholds(early, probs, limit, local, pool)
        del probs, early
        GEO.tick(f"fold {k}: selected " + ", ".join(
            f"{arm} ({selected[arm]['t_int']}, {selected[arm]['t_bnd']})" for arm in B.ARMS), force=True)
        fold_bags = {arm: GEO.new_bag() for arm in B.ARMS}
        fold_counts = {arm: {} for arm in B.ARMS}
        for m in roles["eval"]:                                  # hashed and opened only after the selection above
            GEO.verify_map_payload_hashes(cache, m, kinds=("feats_4x", "refs_1x"))
            data = GEO.MapData(cache, local, m)
            p = GEO.predict_map(model, data, device, args.tta, limit, True)                         # once per tile
            contours, snaps, counts = evaluate_map(data, p, selected, limit, local, pool)
            for arm in B.ARMS:
                GEO.add_to_bag(fold_bags[arm], data, contours[arm], limit, True)
                for key, value in counts[arm].items():
                    fold_counts[arm][key] = fold_counts[arm].get(key, 0) + value
            GEO.collect_tile_outputs(store, k, data, contours[B.PRIMARY_ARM], snaps,
                                     media.get(m) or getattr(data, "media", None))
            del p, contours, snaps
        del model
        for arm in B.ARMS:
            for key in bags[arm]:
                bags[arm][key] += fold_bags[arm][key]
            for key, value in fold_counts[arm].items():
                totals[arm][key] = totals[arm].get(key, 0) + value
        if base.sha256_file(paths[k]) != digests[k]:
            raise RuntimeError(f"fold {k}: the reused checkpoint changed while it was in use")
        per_fold.append({
            "fold": k, "roles": roles, "checkpoint": GEO.public_path(paths[k]), "checkpoint_sha256": digests[k],
            "checkpoint_sha256_pinned": True, "checkpoint_bytes": paths[k].stat().st_size,
            "reused_checkpoint": True, "retrained": False, "epochs_run": 0, "best_epoch": int(payload["epoch"]),
            "best_early_stop_score": payload.get("early_stop_score"), "threshold_grids": grids,
            "selected": selected, "stage2_counts": fold_counts,
            "arms": {arm: GEO.score_autonomous_arm(fold_bags[arm], media) for arm in B.ARMS}})
        GEO.tick(f"fold {k} done: " + ", ".join(
            f"{arm} BF1@5px {GEO.fmt(per_fold[-1]['arms'][arm]['pooled']['BF1_5px'])}" for arm in B.ARMS), force=True)
    eval_maps = sorted({m for f in per_fold for m in f["roles"]["eval"]})
    baseline = GEO.s0_baseline(args, eval_maps)
    arms = {arm: GEO.score_autonomous_arm(bags[arm], media) for arm in B.ARMS}
    gates = {arm: GEO.promotion_gate_5fold(arms[arm], baseline, folds, eval_maps, smoke=smoke) for arm in B.ARMS}
    contours = GEO.write_contours(out, store, per_fold)
    relabel_contour_index(out)
    morph = dict(GEO.summarise_autonomous_morphometry(store, media, TS.repo_path(args.s0_summary), folds, True),
                 schema="tb_1_19_v11_b1_1_autonomous_morphometry_v1", arm=B.PRIMARY_ARM,
                 support="the evidence-supported paired OM / IM runs of the primary arm: an IM row is measured only "
                         "where Stage 1 supports it; OM-only rows carry no separation and are not measured")
    base.write_json(out / GEO.MORPH_JSON, morph)
    summary = {
        "schema": "tb_1_19_v11_b1_1_summary_v1", "label": TAG, "split": "tune eval SearchMaps, out-of-fold",
        "amendment": "Protocol Amendment 3b (zero-retraining B1.1 refinement, criteria frozen before the run)",
        "folds": folds, "eval_maps": eval_maps, "train_roles_used": V.TRAIN_ROLES_USED, **receipts,
        "training_epochs": 0, "folds_reused": list(folds), "folds_retrained": [],
        "checkpoint_sha256s": {str(k): digests[k] for k in sorted(digests)},
        "checkpoint_note": "the five Stage-1 checkpoints of the committed 5-fold run, matched against pinned "
                           "SHA-256 digests before any inference, verified against their fold roles, loaded "
                           "read-only and never trained",
        "arms_definition": {
            B.ARM_A: "Stage-2 search of the committed run (+/- 8 px) with evidence-gated IM emission (no default "
                     "IM offset; OM-only where Stage 1 shows no IM) and the union with uncovered Stage-1 lines",
            B.ARM_B: "B1.1-A with a per-row orientation split and a +/- 4 px probability-anchored coupled DP "
                     "(IM clamp equal to the IM search range)",
            B.ARM_C: "B1.1-B on sub-pixel refined Stage-1 contours with the OM support filter and the extended "
                     "t_bnd grid"},
        "primary_arm": B.PRIMARY_ARM, "ablation_arms": [B.ARM_A, B.ARM_B],
        "selection_protocol": "each arm selects (t_int, t_bnd) on the early_stop SearchMap of each fold with the "
                              "false-positive-penalised BF1@5px of its own final contours; Stage 1 runs once per "
                              "tile; eval SearchMaps are opened once, after the selection of all arms "
                              "(native-tile availability is a path check that opens no eval file)",
        "threshold_grid": {"t_int": list(B.T_INT_GRID),
                           "t_bnd": {arm: list(B.T_BND_GRIDS[arm]) for arm in B.ARMS},
                           "note": "B1.1-A and B1.1-B keep the grid of the committed run; the grid of B1.1-C was "
                                   "extended to 0.55 before the run"},
        "fixed_parameters": {
            "min_rows": B.MIN_ROWS, "min_out_rows": B.MIN_OUT_ROWS, "edge_trim_px": B.EDGE_TRIM,
            "im_search_px": list(B.IM_SEARCH), "im_support_rows": B.IM_SUPPORT_ROWS, "union_px": B.UNION_PX,
            "search_half_px": {B.ARM_A: B.SEARCH_HALF_A, B.ARM_B: B.SEARCH_HALF_B, B.ARM_C: B.SEARCH_HALF_B},
            "im_clamp_px": {B.ARM_A: list(B.IM_CLAMP_A), B.ARM_B: list(B.IM_CLAMP_B), B.ARM_C: list(B.IM_CLAMP_B)},
            "coupling": B.COUPLING_B, "anchor_weight": B.ANCHOR_WEIGHT, "min_separation_px": B.MIN_SEPARATION,
            "orientation_sigma_rows": B.ORI_SIGMA, "orientation_min_row": B.ORI_MIN_ROW,
            "om_support_min_margin": B.ORI_MIN_SUPPORT, "probe_px": B.PROBE_PX,
            "subpixel_max_shift_4x": B.SUBPIXEL_MAX_SHIFT_4X, "subpixel_step_4x": B.SUBPIXEL_STEP_4X,
            "subpixel_smooth_sigma_px": B.SUBPIXEL_SMOOTH_SIGMA,
            "note": "fixed in the code before the run; only (t_int, t_bnd) is selected, on early_stop"},
        "metric": "morphometry.compute_s0_boundary_metrics on tb_1_19_track_s.tile_curves curves",
        "strict_pointwise_metric": "supplementary: every traced point in a verified quadrant is a hit only within "
                                   "5 px of the same-membrane eligible reference rows (precision); reference rows "
                                   "within 5 px of any traced point (recall); it enters no gate",
        "reference_kind": GEO.REFERENCE_KIND, "arms": arms, "stage2_counts": totals,
        "kill_gate_B_R1": {arm: GEO.kill_gate_b_r1(arms[arm]["pooled"]) for arm in B.ARMS},
        "promotion_gate_5fold": dict(gates[B.PRIMARY_ARM], primary_arm=B.PRIMARY_ARM, arms=gates,
                                     thresholds_unchanged=True),
        "baseline_S0": baseline, "committed_B1": prior, "per_fold": per_fold,
        "autonomous_contours": dict(contours, index=GEO.CONTOUR_INDEX, arm=B.PRIMARY_ARM),
        "autonomous_morphometry": {"file": GEO.MORPH_JSON, "status": morph["status"], "arm": B.PRIMARY_ARM,
                                   "pooled": morph.get("pooled"),
                                   "comparison_S0_M23": morph.get("comparison_S0_M23")},
        "smoke": smoke, "smoke_reasons": smoke_reasons, "max_tiles_per_map": limit,
        "cache_max_tiles_per_map": manifest.get("max_tiles_per_map"), "tta": args.tta,
        "tta_matches_committed_B1": args.tta == prior.get("tta"), "wall_s": round(time.time() - t0, 1)}
    summary["comparison"] = comparison_rows(summary)
    return summary


# ====================================================================== notes


def render_notes(summary: dict, record: dict) -> str:
    fmt = GEO.fmt
    gate = summary["promotion_gate_5fold"]
    lines = ["# 1.19 v1.1.0 geometry: `B1.1` zero-retraining refinement", "",
             f"- Label: `{TAG}`. Split: {summary['split']}. {summary['amendment']}.",
             f"- Command: `{record['command']}`",
             f"- Smoke run: {summary['smoke']}. Wall time: {fmt(summary.get('wall_s'), 1)} s. Training epochs: "
             f"{summary['training_epochs']}.",
             f"- Checkpoints: {summary['checkpoint_note']}.",
             f"- Selection: {summary['selection_protocol']}.",
             f"- Grids: `t_int` {summary['threshold_grid']['t_int']}; `t_bnd` "
             + "; ".join(f"`{arm}` {grid}" for arm, grid in summary["threshold_grid"]["t_bnd"].items()) + ".",
             f"- Metric: {summary['metric']}; reference kind `{summary['reference_kind']}`.",
             f"- Strict point-wise metric: {summary['strict_pointwise_metric']}.",
             f"- Receipts: frozen split SHA-256 `{summary.get('split_1_19_v2_sha256')}`; cache allowlist manifest "
             f"SHA-256 `{summary.get('allowlist_manifest_sha256')}`; committed `B1` summary "
             f"`{summary['committed_B1']['source']}` SHA-256 `{summary['committed_B1']['sha256']}`.", "",
             "## Arms", ""]
    lines += [f"- `{arm}`: {text}." for arm, text in summary["arms_definition"].items()]
    lines += ["", "## Folds", "", "| fold | eval SearchMaps | epochs trained | checkpoint SHA-256 | "
              + " | ".join(f"`{arm}` (t_int, t_bnd)" for arm in B.ARMS) + " |", "|---|---|---|---|---|---|---|"]
    for f in summary["per_fold"]:
        picks = " | ".join(f"{fmt(f['selected'][arm]['t_int'], 2)}, {fmt(f['selected'][arm]['t_bnd'], 2)}"
                           for arm in B.ARMS)
        lines.append(f"| {f['fold']} | {', '.join(f['roles']['eval'])} | {f['epochs_run']} | "
                     f"`{str(f['checkpoint_sha256'])[:16]}` | {picks} |")
    rows = summary["comparison"]
    lines += ["", "## Side by side: official scorer (pooled out-of-fold)", "",
              "| arm | BF1@5px | precision@5px | recall@5px | coverage | median disp (px) | ordering error | "
              "border closures |", "|---|---|---|---|---|---|---|---|"]
    lines += [f"| `{r['arm']}` ({r['kind']}) | {fmt(r['BF1_5px'], 4)} | {fmt(r['precision_5px'], 4)} | "
              f"{fmt(r['recall_5px'], 4)} | {fmt(r['coverage'], 4)} | {fmt(r['median_disp_px'], 2)} | "
              f"{fmt(r['ordering_error'], 4)} | {fmt(r['border_closures'])} |" for r in rows]
    lines += ["", "## Side by side: strict point-wise, media, SearchMap range and promotion gate", "",
              "| arm | strict precision@5px | strict recall@5px | strict BF1@5px | BF1 MOPSglu | BF1 r2a | "
              "per-map BF1 min | per-map BF1 max | gate checks met | gate status |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        met = "n/a" if r["gate_checks"] is None else f"{r['gate_checks_met']}/{r['gate_checks']}"
        lines.append(f"| `{r['arm']}` | {fmt(r['strict_pointwise_precision_5px'], 4)} | "
                     f"{fmt(r['strict_pointwise_recall_5px'], 4)} | {fmt(r['strict_pointwise_bf1_5px'], 4)} | "
                     f"{fmt(r['bf1_MOPSglu'], 4)} | {fmt(r['bf1_r2a'], 4)} | {fmt(r['per_map_bf1_min'], 4)} | "
                     f"{fmt(r['per_map_bf1_max'], 4)} | {met} | {r['gate_status'] or 'n/a'} |")
    lines += ["", "`S0` snaps the annotated prior contour and is shown as the simple baseline, not as a like-for-like "
              "competitor of an annotation-free arm. The `B1` rows are read from the committed 5-fold summary. The "
              "strict point-wise values are supplementary and enter no gate.", "",
              "## Strict point-wise per membrane", "",
              "| arm | membrane | strict precision@5px | strict recall@5px | strict BF1@5px | official BF1@5px |",
              "|---|---|---|---|---|---|"]
    shown = [(name, summary["committed_B1"]["arms"][name]) for name in COMMITTED_B1_ARMS]
    shown += [(arm, summary["arms"][arm]) for arm in B.ARMS]
    for name, arm in shown:
        for stratum in ("OM", "IM"):
            q = (arm or {}).get(stratum) or {}
            lines.append(f"| `{name}` | {stratum} | {fmt(q.get('strict_pointwise_precision_5px'), 4)} | "
                         f"{fmt(q.get('strict_pointwise_recall_5px'), 4)} | "
                         f"{fmt(q.get('strict_pointwise_bf1_5px'), 4)} | {fmt(q.get('BF1_5px'), 4)} |")
    lines += ["", f"## 5-fold promotion gate (`{gate['primary_arm']}`, official scorer, thresholds unchanged)", "",
              f"- Status: `{gate['status']}`; passed: {gate['passed']}; complete 5-fold design: "
              f"{gate['complete_5fold']}.", ""]
    if gate.get("checks"):
        values = gate["values"]
        value_of = {"official_bf1_5px>=0.75": "BF1_5px", "coverage>=0.70": "coverage",
                    "median_disp_px<=5.0": "median_disp_px", "ordering_error<=0.02": "ordering_error",
                    "border_closures==0": "border_closures", "bf1_minus_matched_S0>=0.03": "bf1_minus_matched_S0",
                    "min_per_map_bf1_5px>=0.60": "min_per_map_BF1_5px"}
        lines += ["| check | " + " | ".join(f"`{arm}` value | `{arm}`" for arm in B.ARMS) + " |",
                  "|---|" + "---|---|" * len(B.ARMS)]
        for key in gate["checks"]:
            cells = []
            for arm in B.ARMS:
                g = gate["arms"][arm]
                cells.append(f"{fmt((g.get('values') or {}).get(value_of[key]), 4)} | "
                             f"{'met' if (g.get('checks') or {}).get(key) else 'not met'}")
            lines.append(f"| `{key}` | " + " | ".join(cells) + " |")
        lines += ["", f"Matched `S0` BF1@5px: {fmt(values['matched_S0_BF1_5px'], 4)} "
                  f"({values['matched_S0_source'] or 'no pooled S0 value for exactly these SearchMaps'}). On fewer "
                  "than five folds, or on a tile-limited run, the checks are provisional and nothing is promoted."]
    lines += ["", "## Per SearchMap (official BF1@5px)", "",
              "| SearchMap | `S0` | " + " | ".join(f"`{name}`" for name, _ in shown) + " |",
              "|---|---|" + "---|" * len(shown)]
    s0_maps = summary["baseline_S0"].get("per_map") or {}
    for m in summary["eval_maps"]:
        cells = [fmt(((arm or {}).get("per_map") or {}).get(m, {}).get("BF1_5px"), 4) for _, arm in shown]
        lines.append(f"| {m} | {fmt((s0_maps.get(m) or {}).get('BF1_5px'), 4)} | " + " | ".join(cells) + " |")
    morph, files = summary["autonomous_morphometry"], summary["autonomous_contours"]
    lines += ["", f"## Per-tile contours and autonomous morphometry (`{morph['arm']}`)", "",
              f"- `{files['file']}`: written {files['written']}, {fmt(files['bytes'])} bytes (limit "
              f"{files['limit_bytes']}), {files['n_tiles']} tiles, coordinates rounded to "
              f"{fmt(files['coordinate_quantum_px'])} px; index `{files['index']}`.",
              f"- `{morph['file']}`: status `{morph['status']}`. The measurement reads the native tile and the "
              "evidence-supported paired runs only (frozen `M23` fringe-centre method); no annotation enters it."]
    pooled = morph.get("pooled")
    if pooled:
        den = pooled["denominators"]
        lines += [f"- Denominators: {den['n_tiles']} tiles, {den['n_runs']} paired runs "
                  f"({den['n_runs_measured']} measured), {den['n_valid_rows']} valid of {den['n_rows']} rows, "
                  f"{den['n_segments_valid']} valid of {den['n_segments_possible']} segments. Abstention: tiles "
                  f"{fmt(den['tile_abstention_rate'])}, runs {fmt(den['run_abstention_rate'])}, rows "
                  f"{fmt(den['row_abstention_rate'])}, segments {fmt(den['segment_abstention_rate'])}.", "",
                  "| quantity (per 96-row segment) | median | IQR | P10 | P90 | segments | SearchMaps |",
                  "|---|---|---|---|---|---|---|"]
        for key, d in pooled["segments"].items():
            digits = 2 if key.startswith("d_peri") else 3 if key == "H_d" else 5
            lines.append(f"| `{key}` | {fmt(d['median'], digits)} | {fmt(d['IQR'], digits)} | "
                         f"{fmt(d['P10'], digits)} | {fmt(d['P90'], digits)} | {d['n_segments']} | {d['n_maps']} |")
        found = (morph.get("comparison_S0_M23") or {}).get("rows")
        if found:
            lines += ["", "| quantity (median over runs / cells) | autonomous | `S0` `M23` | difference |",
                      "|---|---|---|---|"]
            lines += [f"| `{key}` | {fmt(r['autonomous'], 5)} | {fmt(r['S0_M23'], 5)} | {fmt(r['difference'], 5)} |"
                      for key, r in found.items()]
            lines += ["", f"{morph['comparison_S0_M23']['note']}."]
    lines += ["", "## Limits", "",
              "- Tune SearchMaps only; no locked or sealed SearchMap is read. Values are selection-biased.",
              "- The reference is the annotated prior contour on eligible rows, so the scores measure agreement with "
              "the annotation.",
              "- The Stage-1 weights were trained and early-stopped in the committed 5-fold run; the same "
              "early_stop SearchMaps select the thresholds here.", ""]
    return "\n".join(lines)


def output_problems(out: Path) -> list:
    """Reasons the results folder breaks its limits: a file of 10 MiB or more, or any weight file."""
    problems = []
    for path in sorted(p for p in out.rglob("*") if p.is_file()):
        name = str(path.relative_to(out))
        if path.suffix == ".pt":
            problems.append(f"{name}: a weight file may not be written to the results folder")
        if path.stat().st_size >= FILE_LIMIT_BYTES:
            problems.append(f"{name}: {path.stat().st_size} bytes is not under {FILE_LIMIT_BYTES}")
    return problems


# ====================================================================== CLI


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ckpt-dirs", nargs="+", required=True, metavar="DIR",
                    help="folders that together hold b1_fold_0.pt .. b1_fold_4.pt of the committed 5-fold run; "
                         "each file must match its pinned SHA-256, none is trained or written")
    ap.add_argument("--cache-dir", default="/tmp/tb_1_19_v11_cache", help="holds cache_4x_v11/ and tiles_1x_local/")
    ap.add_argument("--out", required=True, help="a new (or empty) results folder; nothing is written elsewhere")
    ap.add_argument("--data-root", default="data/challenges_2026/1.19", help="used by the firewall self-test only")
    ap.add_argument("--b1-summary", default="bench/results/2026-12-17-1-19-v11-b1-5fold/b1_summary.json")
    ap.add_argument("--s0-summary", default="bench/results/2026-12-16-1-19-rd-m3-morph-v2/m3_morph_summary.json")
    ap.add_argument("--folds", help="comma-separated folds (default 0,1,2,3,4; fewer folds cannot pass the gate)")
    ap.add_argument("--tta", type=int, choices=(1, 4, 8), default=4)
    ap.add_argument("--workers", type=int, default=16, help="CPU processes for Stage 2 (1 runs it in this process)")
    ap.add_argument("--max-tiles-per-map", type=int, help="smoke runs: first N annotated tiles of each SearchMap")
    ap.add_argument("--allow-cpu", action="store_true", help="smoke runs without CUDA")
    args = ap.parse_args(argv)
    if not 1 <= args.workers <= TS.MAX_WORKERS:
        print(f"REFUSED: --workers must be within 1..{TS.MAX_WORKERS} (CPU cap)", file=sys.stderr)
        return 2
    target, root = TS.repo_path(args.out), TS.repo_path(args.cache_dir)
    reason = base.out_dir_refusal(target)
    if reason is None and (args.max_tiles_per_map or 1) < 1:
        reason = "--max-tiles-per-map must be positive"
    if reason:
        print(f"REFUSED: {target} cannot be used, {reason}; pass a new folder", file=sys.stderr)
        return 2
    t0 = time.time()
    selftest = base.firewall_selftest(TS.repo_path(args.data_root).resolve())
    if not selftest["all_denied"]:
        print(f"REFUSED: firewall self-test failed: {selftest['probes']}", file=sys.stderr)
        return 2
    argv_used = GEO.public_argv(list(sys.argv[1:] if argv is None else argv))
    record = {"argv": argv_used, "command": "python scripts/tb_1_19_v11_b1_1.py " + " ".join(argv_used),
              "git_head": base.git("rev-parse", "HEAD"), "workers": args.workers, "threads_per_worker": 1,
              "firewall_selftest": selftest, "stage": "v11_geometry:b1-1", "label": TAG, "training_epochs": 0,
              "code_sha256": {n: base.sha256_file(REPO / n) for n in PROVENANCE_FILES}}
    pool = None
    try:
        paths, digests = verify_frozen_checkpoints(args.ckpt_dirs)       # fail closed, before anything else
        GEO.parse_folds(args.folds, ALL_FOLDS)
        device, status = TS.resolve_device(args.allow_cpu)
        if device is None:
            raise TS.Refusal(f"STATUS: {status}")
        early = GEO.load_manifest(root / GEO.CACHE_SUBDIR, verify_hashes=False)      # cheap early refusal
        record.update(GEO.cache_receipts(root / GEO.CACHE_SUBDIR, early["maps"]))
        committed_b1(TS.repo_path(args.b1_summary))
        target.mkdir(parents=True, exist_ok=True)
        if args.workers > 1:
            pool = mp.get_context("forkserver").Pool(args.workers, init_worker)
        summary = run_b1_1(args, root, target, device, paths, digests, pool)
    except TS.Refusal as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    finally:
        if pool is not None:
            pool.terminate()
            pool.join()
    on_gpu = device == "cuda"
    summary["gpu_h"] = (time.time() - t0) / 3600.0 if on_gpu else 0
    summary["device"] = device
    base.write_json(target / SUMMARY_JSON, summary)
    record.update({k: summary[k] for k in GEO.RECEIPT_KEYS if k in summary})
    record.update(
        device=device, device_status=status, wall_s=round(time.time() - t0, 1), gpu_h=summary["gpu_h"],
        gpu_ledger="not written by this script; book gpu_h separately",
        checkpoint_sha256s={f"fold_{f['fold']}": {"sha256": f["checkpoint_sha256"], "path": f["checkpoint"],
                                                  "pinned": True, "reused_checkpoint": True, "epochs_run": 0}
                            for f in summary["per_fold"]},
        committed_b1_summary={"path": summary["committed_B1"]["source"], "sha256": summary["committed_B1"]["sha256"]},
        code_git_status=(base.git("status", "--porcelain", "--", *PROVENANCE_FILES) or "").splitlines())
    (target / "NOTES.md").write_text(render_notes(base.clean(summary), record), encoding="utf-8")
    produced = sorted(p for p in target.rglob("*") if p.is_file())
    text_files = [p for p in produced if p.suffix in (".json", ".md")]
    record["banned_term_hits"] = base.banned_hits(text_files)
    record["outputs_sha256"] = {str(p.relative_to(target)): base.sha256_file(p) for p in produced}
    base.write_json(target / "run_record.json", record)
    record["internal_token_hits"] = GEO.internal_token_hits(text_files + [target / "run_record.json"])
    record["output_problems"] = output_problems(target)
    base.write_json(target / "run_record.json", record)
    gate = summary["promotion_gate_5fold"]
    head = {"arms": {arm: {x: summary["arms"][arm]["pooled"][x] for x in (
        "BF1_5px", "precision_5px", "recall_5px", "coverage", "ordering_error", "border_closures",
        "strict_pointwise_precision_5px", "strict_pointwise_bf1_5px")} for arm in B.ARMS},
            "selected": {f["fold"]: {arm: [f["selected"][arm]["t_int"], f["selected"][arm]["t_bnd"]]
                                     for arm in B.ARMS} for f in summary["per_fold"]},
            "promotion_gate_5fold": {arm: {k: gate["arms"][arm].get(k) for k in ("status", "passed")}
                                     for arm in B.ARMS},
            "primary_arm": B.PRIMARY_ARM, "smoke": summary["smoke"], "training_epochs": 0,
            "autonomous_contours_under_limit": summary["autonomous_contours"]["under_limit"],
            "banned_term_hits": record["banned_term_hits"], "internal_token_hits": record["internal_token_hits"],
            "output_problems": record["output_problems"]}
    print(json.dumps(base.clean(head)))
    failed = record["banned_term_hits"] or record["internal_token_hits"]
    if failed:
        print("FAILED: banned wording or internal identifiers in the outputs", file=sys.stderr)
    oversize = (not summary["autonomous_contours"]["under_limit"]) or bool(record["output_problems"])
    if oversize:
        print(f"FAILED: an output breaks the 10 MiB / no-weights limits: {record['output_problems']}",
              file=sys.stderr)
    return 1 if failed or oversize else 0


if __name__ == "__main__":
    sys.exit(main())
