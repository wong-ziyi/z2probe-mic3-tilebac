#!/usr/bin/env python3
# Copyright (c) 2026 Okayama University
# SPDX-License-Identifier: MIT
"""M3 step 3 of the 1.19 redesign: 0-GPU ``Q_acquire`` scan, immutable ``G3`` frozen bundle, benchmark artifact.

One ``TUNE_ONLY`` run (firewall locked before numpy is imported; ``forkserver`` workers, one thread each) scores the
packed 192-row blocks of the tune SearchMaps (2 px jitter instability, paired-exposure ``d_peri`` disagreement,
diversity), builds and re-verifies ``frozen_bundle.json`` from the tracked M0 / M1 / M3 summaries, writes
``benchmark_artifact/`` and ``figures_data/``, renders ``NOTES.md``, lints it and records every output digest.
Every number is ``selection_biased_tune_oof``. No locked or sealed SearchMap file is opened.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_name] = "1"
os.environ["NUMBA_CACHE_DIR"] = "/tmp/numba_cache_1_19_rd"

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from mic_agent.tilebac_1_19 import isolation  # noqa: E402

isolation.install_audit_hook("TUNE_ONLY", repo_root=REPO)
isolation.lock_firewall_permanently()

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import multiprocessing as mp  # noqa: E402
import re  # noqa: E402
import shlex  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from collections import Counter  # noqa: E402

import numpy as np  # noqa: E402
from scipy.stats import beta  # noqa: E402

from mic_agent.tilebac_1_19 import acquisition, freeze, registration, taxonomy  # noqa: E402
from mic_agent.tilebac_1_19 import geometry as G  # noqa: E402
from mic_agent.tilebac_1_19 import morphometry as M  # noqa: E402
from mic_agent.tilebac_1_19 import schema as S  # noqa: E402

MAX_WORKERS = 24                                  # CPU cap
SMOKE_MAP = "20250630_200447"
TAG = M.LABEL_TUNE                                # "selection_biased_tune_oof"
SPLIT_TAG = taxonomy.SPLIT_TAGS[0]                # "tune_oof (selection-biased)"
CFG = "M20"                                       # E2 morphometry config frozen by the M3 morphometry run
EXTRA = 8                                         # extra ribbon margin (px), as in M1 / M3
CROP = S.BLOCK_PX                                 # 192 x 192 px atlas crops
BANNED = ("thick" "ness", "rup" "ture", "les" "ion", "ly" "sis", "tur" "gor", "hoop" " stress")
INPUTS = {k: REPO / ("bench/results/2026-12-16-1-19-rd-" + v) for k, v in (
    ("split", "m0/split_1_19_v2.json"), ("census", "m0/tune_cell_census.json"), ("m1", "m1-v3/m1_summary.json"),
    ("m3", "m3-morph-v2/m3_morph_summary.json"), ("s10", "m3-tracks-r1-s10/track_s_summary.json"),
    ("s11", "m3-tracks-r1-s11/track_s_summary.json"), ("profile", "m3-tracks-prof/run_record.json"),
    ("fig1b", "m1-v3/figures_data/fig1b_naive_calls.json"))}
EXPLORATION = REPO / "bench/results/2026-12-16-1-19-rd-m0/exploration_space.yaml"
FIGURE_SPECS = REPO / "submission/challenge_1_19/figure_specs.json"
LEDGER = "runs/1_19_rd/gpu_budget_ledger.json"
M4_ENTRYPOINT = freeze.M4_ENTRYPOINT              # the locked-read entrypoint (written at M4; hashed if present)
M4_REQUIRED_OUTPUTS = freeze.M4_REQUIRED_OUTPUTS  # canonical M4 contract lives in freeze.py (MF-R2-01)
ARM_CODES = {"S10": "S10_region_only_unet", "S11": "S11_dual_head",
             "S12": "S12_skeleton_recall_or_cldice_if_fragmenting"}
ARM_LABELS = {"optional_one_tier1_family": "optional tier-1 family (Detectron2)",
              "optional_fold_safe_structn2v": "optional fold-safe StructN2V"}
MF02_STATEMENT = "potentially optimistic synthetic performance; biological sensitivity unknown"
P00 = "P00_legacy_5px_snr"
FIGURES = ("fig1e_atlas_exemplars", "fig2a_sl_curves", "fig2b_baselines", "fig2c_repeatability",
           "fig3a_cell_overlay", "fig3d_outcome_panel", "fig4a_al_queue")
B8 = ("The organiser data carry no break labels. S(L) measures the detectability of synthetic gap splices, not "
      "accuracy against break truth. The `MF-02` step-retention check is `UNRESOLVED`, so the splice model is not "
      "validated as a physical gap.")
INDEX = None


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


def write_json(path: Path, value, compact: bool = False) -> None:
    kw = {"separators": (",", ":")} if compact else {"indent": 1}
    path.write_text(json.dumps(clean(value), sort_keys=True, allow_nan=False, **kw) + "\n", encoding="utf-8")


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
    denied = all(v == "DENIED" for v in result.values())
    return {"mode": isolation.current_mode(), "locked": isolation.is_locked(), "probes": result,
            "all_denied": denied, "verdict": "ALL_DENIED" if denied else "NOT_ALL_DENIED"}


def init_worker(data_root):
    global INDEX
    assert isolation.current_mode() == "TUNE_ONLY" and isolation.is_locked()
    INDEX = G.TuneIndex(data_root, maps=sorted(S.TUNE_IDS))


def _image(m, tile):
    return np.asarray(INDEX.load_tile(m, tile)[1], dtype=np.float32)


def tile_task(key):
    """Candidate blocks of one tune tile (one envelope measurement and one 2 px jitter test per cell with blocks)
    and the contour overlay of its best cell for ``fig3a`` (complete first, then most valid rows, then cell id)."""
    m, tile = key
    points, owner = G.annotated_points(INDEX, m, tile)
    seams = INDEX.seams.get(m, {}).get(tile, [])
    image, cands, best = None, [], None
    for cell in G.build_cells(INDEX, m, tile):
        part = G.row_partition(INDEX, cell, points, owner)
        eligible = part["REST"] & ~G.duplicate_rows(INDEX, cell)
        blocks = G.block_layout(eligible, cell.closed)
        if not blocks:
            continue
        image = _image(m, tile) if image is None else image
        complete = bool(cell.closed and not (part["MS0"] | part["MS1"]).any())
        stack = G.lwo_crop_stack(image, cell.xy, cell.normal, cell.im_offset, extra_margin=EXTRA)
        args = (stack.om, stack.im, cell.xy, cell.normal, cell.im_offset)
        kw = dict(closed=cell.closed, complete=complete, row_support=eligible)
        meas, jit = M.measure_envelope(*args, CFG, **kw), M.jitter_2px_stability(*args, config=CFG, **kw)
        d_seam = (np.min([G.seam_distance(cell.xy, s) for s in seams], axis=0) if seams
                  else np.full(len(cell), np.nan))
        rank = (complete, int(meas["valid"].sum()), cell.cell_id)
        if best is None or rank > best["selection_rank"]:
            best = {"selection_rank": rank, "map": m, "tile": tile, "cell": cell.cell_id, "closed": bool(cell.closed),
                    "complete": complete, "n_rows": len(cell), "om_prior_xy_px": np.round(cell.xy, 1),
                    "im_prior_xy_px": np.round(cell.im_xy, 1), "om_snapped_xy_px": np.round(meas["snapped_om_xy"], 1),
                    "d_peri_nm": np.round(meas["d_peri_nm"], 2), "region": list(meas["region"]),
                    "eligible_rows": eligible, "d_peri_median_nm": meas["d_peri_median_nm"], "H_d": meas["H_d"]}
        for b in blocks:
            rows = b.rows(0)
            unit, t = M.summarise_rows(meas, rows), np.asarray(meas["t"], float)[rows]
            d_seam_px = float(np.nanmin(d_seam[rows])) if np.isfinite(d_seam[rows]).any() else math.nan
            cands.append({
                "id": f"{m}:{cell.cell_id}:{b.start}", "map": m, "cell": cell.cell_id, "start_row": int(b.start),
                "medium": INDEX.media[m], "stratum": INDEX.defocus_stratum(m), "region": unit["region"] or "undefined",
                "d_seam_px": d_seam_px,
                "seam": bool(math.isfinite(d_seam_px) and d_seam_px <= acquisition.SEAM_BAND_PX),
                "d_peri_nm": unit["d_peri_nm"], "H_d": unit["H_d"], "kappa_102": unit["kappa_102"],
                "t": float(np.nanmean(t)) if np.isfinite(t).any() else math.nan,
                "jitter_instability": jit["d_peri_abs_delta_p90_nm"], "morph_overlap_disagreement": math.nan})
    return {"cands": cands, "best": best}


def _arc_measure(image, cell, rows, shift):
    xy = cell.xy[rows] + shift
    stack = G.lwo_crop_stack(image, xy, cell.normal[rows], cell.im_offset[rows], extra_margin=EXTRA)
    return M.measure_envelope(stack.om, stack.im, xy, cell.normal[rows], cell.im_offset[rows], CFG, complete=False)


def pair_task(i):
    """``[(map, cell, |d_peri_T - d_peri_F| in nm)]`` of the QC-passing overlap arcs of one tile pair (``M20``)."""
    pair = registration.load_tune_overlaps(INDEX)[i]
    m, earlier, later = pair.searchmap, pair.earlier_tile, pair.later_tile
    seam = next((s for s in INDEX.seams.get(m, {}).get(earlier, []) if s["neighbor_tile"] == later), None)
    if seam is None or (m, earlier) not in INDEX.annotations:
        return []
    arcs = [(c, a, b) for c in G.build_cells(INDEX, m, earlier)
            for a, b in G.runs(G.in_overlap(c.xy, seam) & ~G.ms0_edge_mask(c.xy), 96)]
    if not arcs:
        return []
    img_t, img_f, out = _image(m, earlier), _image(m, later), []
    for cell, a, b in arcs:
        rows = slice(a, b)
        if not registration.register_block_views(img_t, img_f, pair, cell.xy, cell.normal, rows=rows).accepted:
            continue
        w = registration.measure_withheld_landmark_residual(img_t, img_f, pair.shift_t_to_f_yx, cell.xy, rows=rows)
        if not (math.isfinite(w["dx_est"]) and math.isfinite(w["dy_est"])):
            continue
        shift = np.array([w["dx_est"], w["dy_est"]])
        units = M.paired_units(_arc_measure(img_t, cell, rows, 0.0), _arc_measure(img_f, cell, rows, shift),
                               float(shift[0]), float(shift[1]), searchmap=m)
        out += [(m, cell.cell_id, abs(u["d_peri_T"] - u["d_peri_F"])) for u in units]
    return out


def crop_task(ex):
    """Normalized 192 x 192 px tile crop centred on the 192-row exemplar chunk (1st-99th percentile to 0..1)."""
    cell = next((c for c in G.build_cells(INDEX, ex["map"], ex["tile"]) if c.cell_id == ex["cell"]), None)
    if cell is None:
        return None
    rows = np.arange(ex["start_row"], ex["start_row"] + ex.get("length_rows", CROP))
    rows = rows % len(cell) if cell.closed else rows[rows < len(cell)]
    xy = cell.prior_xy(ex["membrane"])[rows]
    x0, y0 = (int(np.clip(round(c) - CROP // 2, 0, G.TILE_PX - CROP)) for c in xy.mean(axis=0))
    crop = _image(ex["map"], ex["tile"])[y0:y0 + CROP, x0:x0 + CROP]
    lo, hi = np.percentile(crop, [1, 99])
    return {"x0_px": x0, "y0_px": y0, "shape": list(crop.shape), "normalization": "1st-99th percentile to 0..1",
            "crop": np.round(np.clip((crop - lo) / max(hi - lo, 1e-9), 0, 1), 2),
            "contour_xy_in_crop_px": np.round(xy - [x0, y0], 1)}


def scan(data_root: Path, maps, workers: int, exemplars) -> dict:
    index = G.TuneIndex(data_root, maps=sorted(S.TUNE_IDS))
    index.assert_tune_only()
    tiles = [k for k in sorted(index.annotations) if k[0] in maps]
    pairs = registration.load_tune_overlaps(index)
    registration.assert_tune_pairs(pairs, sorted(S.TUNE_IDS))
    pair_ids = [i for i, p in enumerate(pairs) if p.searchmap in maps]
    with mp.get_context("forkserver").Pool(workers, initializer=init_worker, initargs=(str(data_root),)) as pool:
        pair_async = pool.map_async(pair_task, pair_ids, chunksize=1)
        crop_async = pool.map_async(crop_task, exemplars, chunksize=1)
        parts = list(pool.imap_unordered(tile_task, tiles, chunksize=1))
        paired, crops = [x for part in pair_async.get() for x in part], crop_async.get()
    disagreement = {}
    for m, cell, value in paired:
        if math.isfinite(value):
            disagreement[(m, cell)] = max(value, disagreement.get((m, cell), 0.0))
    cands = sorted((c for p in parts for c in p["cands"]), key=lambda c: c["id"])
    for c in cands:
        c["morph_overlap_disagreement"] = disagreement.get((c["map"], c["cell"]), math.nan)
    best = max((p["best"] for p in parts if p["best"]), key=lambda b: tuple(b["selection_rank"]), default=None)
    return {"candidates": clean(cands), "overlay": best, "crops": crops, "n_tiles": len(tiles),
            "n_cells_with_blocks": len({(c["map"], c["cell"]) for c in cands}), "n_overlap_pairs": len(pair_ids),
            "n_paired_arc_units": len(paired), "n_cells_with_paired_disagreement": len(disagreement)}


def cp_interval(k: int, n: int, confidence: float = 0.95) -> list:
    """Exact two-sided Clopper-Pearson interval of ``k / n``."""
    a = (1.0 - confidence) / 2.0
    return [0.0 if k <= 0 else float(beta.ppf(a, k, n - k + 1)),
            1.0 if k >= n else float(beta.ppf(1 - a, k + 1, n - k))]


def curve(entry: dict) -> dict:
    """S(L) rows of one ``oof_curve`` / ``E0`` method entry, with exact 95% Clopper-Pearson intervals."""
    rows = sorted(entry["S"], key=int)
    n = entry["n_trials"]
    n = {r: int(n[r] if isinstance(n, dict) else n) for r in rows}
    return {"rows": [int(r) for r in rows], "length_nm": [S.ROWS_TO_NM[int(r)] for r in rows],
            "S": [entry["S"][r] for r in rows], "hits": [entry["h"][r] for r in rows], "n_trials": [n[r] for r in rows],
            "S_cp95": [cp_interval(int(entry["h"][r]), n[r]) for r in rows],
            "auc_vs_intact": [entry["auc_vs_intact"][r] for r in rows], "d_prime": [entry["d_prime"][r] for r in rows],
            "f_intact": entry["f_intact"], "n_intact": entry["n_intact"], "fpr_intact": entry["fpr_intact"],
            "fpr_intact_cp95_upper_one_sided": S.clopper_pearson_upper(int(entry["f_intact"]), int(entry["n_intact"])),
            "f_sham": entry.get("f_sham"), "fpr_sham": entry.get("fpr_sham")}


def s_of_l(m1: dict) -> dict:
    """``s_of_l_curve.json``: GLRT S(L), analytic ``D_m(L)``, ``MF-02`` and the matched ``E0`` methods per membrane."""
    out = {"schema": "tb_1_19_s_of_l_curve_v1", "label": TAG, "split_tag": SPLIT_TAG, "pixel_nm": S.PIXEL_NM,
           "interval": "exact Clopper-Pearson: 95% two-sided for S(L), one-sided 95% upper bound for the intact rate",
           "thresholds": {"S_min": S.S_MIN, "intact_max": S.INTACT_MAX, "sham_max": S.SHAM_MAX, "auc_min": S.AUC_MIN,
                          "d_prime_single": S.D_PRIME_SINGLE},
           "detector_track": freeze.DETECTOR_TRACK, "g1_g1a": m1.get("g1_g1a"), "membranes": {},
           "simulation_model_disclosure_B8": {"statement": B8, "injection_and_scoring": m1.get("detector"),
                                              "sham_definition": m1.get("sham_definition"),
                                              "e0_note": m1.get("e0_note")}}
    for mem in ("OM", "IM"):
        g, e0 = m1["glrt"][mem], m1["e0_matched"][mem]
        methods = {name: curve(entry) for name, entry in e0["methods"].items()}
        out["membranes"][mem] = {
            "glrt_oof": dict(curve(g["oof_curve"]), calibration_status=g["oof_curve"].get("calibration_status")),
            "analytic_D_m": g["analytic_D_m"],
            "mf02_density_step": m1["physics_diagnostics"]["by_membrane"][mem]["mf02_density_step"],
            "e0_matched": {"trial_parity": e0.get("trial_parity"), "shared": e0.get("shared"), "methods": methods,
                           "S_408nm": {k: v["S"][-1] for k, v in methods.items()},
                           "auc_408nm": {k: v["auc_vs_intact"][-1] for k, v in methods.items()},
                           "fpr_intact": {k: v["fpr_intact"] for k, v in methods.items()}}}
    return out


def atlas(m3: dict, crops) -> dict:
    tax = m3["taxonomy"]
    classes = {c: {"records": tax["counts"][c], "rows": tax["rows_by_class"][c],
                   "row_fraction": tax["row_fractions"][c], "style": taxonomy.ARTEFACT_STYLE[c],
                   "note": ("explicit 0: no detector was executed (" + freeze.DETECTOR_TRACK + ")")
                   if c in ("A3_unconfirmed_single_view", "A4_replicated_candidate") else None}
               for c in taxonomy.ARTEFACT_CLASSES}
    return {"schema": "tb_1_19_artefact_atlas_v1", "label": TAG, "split_tag": SPLIT_TAG, "pixel_nm": S.PIXEL_NM,
            "geometry_only": tax["geometry_only"], "reason_geometry_only": tax["reason_geometry_only"],
            "rows_total": tax["rows_total"], "n_records": tax["n_records"], "reasons": tax["reasons"],
            "classes": classes, "unpopulated": tax["atlas"]["unpopulated"],
            "exemplars": [dict(ex, crop_192px=crop) for ex, crop in zip(tax["atlas"]["exemplars"], crops)],
            "encoding_rule": "colour is always paired with a marker shape (Okabe-Ito palette)"}


def split_summary(split: dict, digest: str, census: dict, data_root: Path) -> dict:
    parts = {"tune": sorted(S.TUNE_IDS), "locked_dev": sorted(S.LOCKED_IDS), "sealed_test": sorted(S.SEALED_IDS)}
    listed = dict(split, tune=sorted(set(re.findall(r"\d{8}_\d{6}", json.dumps(split["groups"])))))
    audit = json.loads((data_root / "index/split_audit.json").read_text())
    return {"schema": "tb_1_19_leak_free_split_summary_v1", "split_schema": split.get("schema"),
            "split_sha256": digest, "partition": parts, "counts": split["counts"],
            "ids_match_split_file": all(sorted(listed[k]) == v for k, v in parts.items()),
            "disjoint": len(set().union(*parts.values())) == sum(map(len, parts.values())) == 19,
            "tune_groups": [list(g) for g in S.TUNE_GROUPS], "labels": split.get("labels"),
            "media_tune": {m: split.get("media", {}).get(m) for m in parts["tune"]},
            "access": {"tune": "all fitting, calibration and selection (this artifact)",
                       "locked_dev": "ids from the static split only; no file opened (prior-exposed review data)",
                       "sealed_test": "ids from the static split only; never opened"},
            "roboflow_leakage_audit": {
                "source": "index/split_audit.json", "train_vs_valid": audit.get("leakage_train_vs_valid"),
                "supplied_valid_quarantined": audit.get("supplied_valid_quarantined"),
                "verdict": "the supplied Roboflow 'valid' export shares parent SearchMaps with 'train'; it is "
                           "quarantined and never used. The split is by whole SearchMap."},
            "m0_census_inputs_sha256": census.get("inputs_sha256"), "conformal_audit": census.get("conformal_audit"),
            "by_medium": census.get("by_medium"), "by_defocus_stratum": census.get("by_defocus_stratum")}


class Refusal(Exception):
    """An input that the freeze refuses (exit code 2); nothing is repaired silently."""


def repo_path(text) -> Path:
    return Path(text) if Path(text).is_absolute() else REPO / text


def _gpu_h(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0


def profile_gpu_h(prof_record: dict) -> float:
    """GPU-h of the CUDA profiling run: its recorded ``gpu_h`` (the unrounded elapsed time), else ``wall_s`` /
    3600 (``wall_s`` is rounded to 0.1 s). A CPU profile is 0 GPU-h."""
    if prof_record.get("device") != "cuda":
        return 0.0
    value = prof_record.get("gpu_h")
    return float(value) if _gpu_h(value) else float(prof_record.get("wall_s", 0.0)) / 3600.0


def gpu_accounting(tracks, prof_record: dict, prof_arm: str, ledger: dict, ledger_sha256: str) -> dict:
    """Pre-replay GPU accounting: one ``train`` run per Track S record and the ``profile`` run, reconciled with
    the scheduler ledger. ``gpu_accounting_complete`` is True only if every train run is in the ledger with the
    same GPU-h, the ledger holds no replay spend and no reserve breach, and its pre-replay spend equals the total
    (less the profiling run when that run predates the ledger booking of profiles)."""
    profiling = profile_gpu_h(prof_record)
    runs = [{"config_id": str(t["arm"]), "gpu_h": float(t["gpu_h"]), "kind": "train", "rung": t.get("rung"),
             "status": t.get("run_status"), "seed": t.get("seed"), "folds": t.get("folds")} for t in tracks]
    runs.append({"config_id": prof_arm, "gpu_h": profiling, "kind": "profile", "status": "PASSED",
                 "note": "cuda profile" if profiling else "profile without CUDA (0 GPU-h)"})
    total = math.fsum(r["gpu_h"] for r in runs)
    booked = [r for r in ledger.get("runs", []) if isinstance(r, dict) and r.get("replay") is not True]

    def in_ledger(run) -> bool:
        return any(r.get("config_id") == run["config_id"] and r.get("kind", "train") == run["kind"]
                   and _gpu_h(r.get("gpu_h")) and abs(r["gpu_h"] - run["gpu_h"]) <= freeze.ACCOUNTING_TOL
                   for r in booked)

    profile_booked = in_ledger(runs[-1])
    spent = ledger.get("pre_replay_spent_gpu_h")
    expected = total if profile_booked else math.fsum(r["gpu_h"] for r in runs[:-1])
    checks = {"train_runs_in_ledger": all(in_ledger(r) for r in runs[:-1]),
              "ledger_spend_matches": _gpu_h(spent) and abs(spent - expected) <= freeze.ACCOUNTING_TOL,
              "no_unlisted_ledger_run": len(booked) == len(runs) - (0 if profile_booked else 1),
              "no_replay_spend": ledger.get("replay_spent_gpu_h") in (0, 0.0),
              "reserve_not_breached": ledger.get("reserve_breached") is not True}
    return {"gpu_accounting_complete": all(checks.values()), "profiling_gpu_h": profiling, "runs": runs,
            "total_pre_replay_gpu_h": total,
            "ledger": {"path": LEDGER, "sha256": ledger_sha256, "pre_replay_spent_gpu_h": spent,
                       "profile_run_in_ledger": profile_booked, "checks": checks,
                       "note": None if profile_booked else "the profiling run predates the ledger booking of "
                       "profile runs; its GPU-h are counted here and in gpu_h_spent_pre_replay"}}


def track_s_reconciliation(tracks, track_digests: dict) -> dict:
    """Every Track S arm of ``exploration_space.yaml`` against what was run. An executed arm carries its run
    status, rung, GPU-h and admission; an arm without a run is ``not_run`` (a pruning label is used only for an
    arm that ran)."""
    text = EXPLORATION.read_text(encoding="utf-8")
    absent = [arm for arm in freeze.TRACK_S_ARMS if arm not in text]
    if absent:
        raise Refusal(f"{EXPLORATION.relative_to(REPO)} does not list the Track S arms {absent}")
    by_arm = {ARM_CODES.get(str(t.get("arm"))): (key, t) for key, t in tracks.items()}
    if None in by_arm or len(by_arm) != len(tracks):
        raise Refusal("a Track S record names an unknown arm, or two records name the same arm")
    arms = {}
    for arm in freeze.TRACK_S_ARMS:
        if arm in by_arm:
            key, t = by_arm[arm]
            arms[arm] = {"executed": True, "status": str(t.get("run_status")), "rung": t.get("rung"),
                         "gpu_h": t.get("gpu_h"), "folds": t.get("folds"), "seeds": [t.get("seed")],
                         "n_eval_maps": len(t.get("maps_eval") or []), "smoke": t.get("smoke"),
                         "g3_admitted": freeze._map(t.get("g3_admission")).get("admitted") is True,
                         "g3_reasons": list(freeze._map(t.get("g3_admission")).get("reasons") or []),
                         "summary_sha256": track_digests[key]}
        else:
            arms[arm] = {"executed": False, "status": freeze.ARM_NOT_RUN, "gpu_h": 0.0,
                         "label": ARM_LABELS.get(arm, arm),
                         "reason": "not launched before the freeze; no GPU-h spent, no result exists"}
    return {"source": str(EXPLORATION.relative_to(REPO)), "source_sha256": S.sha256_file(EXPLORATION),
            "arms": arms, "n_executed": sum(a["executed"] for a in arms.values()),
            "n_not_run": sum(not a["executed"] for a in arms.values())}


def p00_calls(m1: dict, fig1b: dict) -> dict:
    """Calls of the legacy 5 px comparator ``P00`` on the un-injected presumed-intact OM blocks: at its nominal
    threshold (M1 figure record) and at the calibrated out-of-fold threshold (matched comparison)."""
    method = m1["e0_matched"]["OM"]["methods"][P00]
    return {"membrane": "OM", "method": P00, "nominal_rule": fig1b.get("rule"),
            "nominal": {"called": int(fig1b["n_called"]), "n": int(fig1b["n_blocks"])},
            "calibrated": {"called": int(method["f_intact"]), "n": int(method["n_intact"])},
            "same_blocks": int(fig1b["n_blocks"]) == int(method["n_intact"]),
            "reading": "observed presumed-intact call counts (cell-clustered); the nominal threshold is not "
                       "usable on these images, the calibrated one is selection-biased"}


def s0_s1_asymmetry(tracks, accounting: dict) -> dict:
    """What the Track S comparison does and does not support (one record for the notes, README and figures)."""
    maps = sorted({m for t in tracks for m in t.get("maps_eval") or []})
    seeds = sorted({t.get("seed") for t in tracks})
    admitted = any(freeze._s1_admitted(t) for t in tracks)
    statement = ("a learned arm passed admission; see the E4 record of the bundle" if admitted else
                 f"no learned arm was admitted (rungs {sorted({str(t.get('rung')) for t in tracks})}); with "
                 f"{len(seeds)} seed(s) and {len(maps)} evaluation maps, and with S0 confined to the prior corridor "
                 "while S1 traces whole tiles, the result does not rank learned against classical geometry")
    return {"s0_scope": f"classical contour searched inside a +/- {EXTRA} px corridor around the annotated prior "
                        "contour",
            "s1_scope": "learned arms predict over the whole tile without the prior contour",
            "like_for_like": False, "admitted": admitted,
            "rungs": sorted({str(t.get("rung")) for t in tracks}), "seeds": seeds,
            "n_eval_maps": len(maps), "eval_maps": maps,
            "gpu_h_including_profiling": accounting["total_pre_replay_gpu_h"],
            "s0_matched_eval_maps": {str(t.get("arm")): t.get("s0_matched_eval_maps") for t in tracks},
            "statement": statement}


def frozen_sections(args, m1: dict, m3: dict, diagnostics_sha256) -> dict:
    """``replay_spec``, ``baseline_spec``, ``calibration_record``, ``q_eval_spec`` and the M4 outputs manifest."""
    entry = REPO / M4_ENTRYPOINT
    replay = {"entrypoint": M4_ENTRYPOINT, "mode": freeze.M4_REPLAY_MODE, "sealed_access_on_dev": 0,
              "entrypoint_present_at_freeze": entry.is_file(),
              "allowed_paths": ["frozen_bundle.json (this bundle, verified before any read)",
                                f"{args.data_root}: tune and locked-review SearchMaps of the static split only"],
              "excluded_paths": [f"{args.data_root}/sealed_test", "every sealed SearchMap id of the static split"],
              "passes": 1, "post_read_tuning": "none"}
    if entry.is_file():
        replay["entrypoint_sha256"] = S.sha256_file(entry)
    baseline = {"s0_geometry": freeze.S0_GEOMETRY,
                "s0_definition": {"definition": m3["s0"]["definition"], "search_half_px": EXTRA,
                                  "morphometry_config": CFG, "reference_caveat": m3["s0"].get("reference_caveat"),
                                  "pooled_metrics": m3["s0"]["pooled"]["metrics"]},
                "e0_comparators": sorted(m1["e0_matched"]["OM"]["methods"])}
    if diagnostics_sha256:
        baseline["m3_diagnostics_summary_sha256"] = diagnostics_sha256
    calibration = {"status": freeze.CALIBRATION_RETIRED,
                   "m1_pooled_n_c": {mem: m1["glrt"][mem]["pooled_10map_crosscheck"]["n_c"] for mem in ("OM", "IM")},
                   "screen_audit_n_c": m1["g1_g1a"]["thresholds"]["conformal_min_n_c_reported_only"],
                   "source": "m1_summary.json (glrt.*.pooled_10map_crosscheck.n_c; g1_g1a.thresholds)"}
    manifest = {"required_outputs": list(M4_REQUIRED_OUTPUTS),
                "display_crop_rule": dict(freeze.M4_DISPLAY_CROP_RULE),
                "outcome_panel": "figures_data/fig3d_outcome_panel.json (variant_L0 and variant_L1)",
                "read_allowed_only_if": "verify_frozen_bundle(...)['m4_locked_read_allowed'] is True"}
    return {"replay_spec": replay, "baseline_spec": baseline, "calibration_record": calibration,
            "q_eval_spec": dict(freeze.Q_EVAL_FROZEN), "m4_locked_outputs_manifest": manifest}


def outcome_variants() -> dict:
    """``variant_L0`` / ``variant_L1`` texts of the outcome panel (fig3, panel D) from ``figure_specs.json``."""
    specs = json.loads(FIGURE_SPECS.read_text(encoding="utf-8"))
    panels = [p for fig in specs.get("figures", []) if fig.get("id") == "fig3" for p in fig.get("panels", [])
              if p.get("id") == "D"]
    if len(panels) != 1 or not all(isinstance(panels[0].get(k), str) for k in ("variant_L0", "variant_L1")):
        raise Refusal(f"{FIGURE_SPECS.relative_to(REPO)} has no fig3 panel D with variant_L0 and variant_L1")
    return {"variant_L0": panels[0]["variant_L0"], "variant_L1": panels[0]["variant_L1"],
            "source": str(FIGURE_SPECS.relative_to(REPO)), "source_sha256": S.sha256_file(FIGURE_SPECS)}


README = """# TileBac 1.19 benchmark artifact (tune maps only)

Copyright (c) 2026 Okayama University. Released under the MIT License (SPDX-License-Identifier: MIT).

Standalone, plot-ready numbers from the configuration bundle `{sha}` (status: {status_text}). Split tag of
every number: `{split_tag}`.

- `s_of_l_curve.json`: synthetic-gap detection rate S(L) at 51-408 nm for OM and IM with exact Clopper-Pearson
  intervals, the analytic `D_m(L)`, the density-step retention diagnostic and the eight-method matched comparison.
- `artefact_atlas_a1_a5.json`: row counts, fractions and plot styles of the artefact classes A1-A5 and one
  normalized 192 x 192 px crop per populated class. A3 and A4 need an executed detector and are an explicit 0.
- `leak_free_split_summary.json`: the 19-SearchMap partition (10 tune, 6 locked review, 3 sealed) by static id and
  the Roboflow export leakage audit. No locked or sealed SearchMap file was opened to build this folder.

S(408 nm) is {s_om} for OM and {s_im} for IM at an observed presumed-intact call rate of {f_om} / {f_im}. Neither
membrane passed the analytic triage of synthetic-gap detectability, so the detector track is retired (recorded
status `{detector}`) and no detector output is reported.

## How to read the numbers

- **Synthetic detection.** Every S(L) value is {mf02}. A synthetic splice is easier to
  find than an unknown real gap may be, and no labelled real gap exists to measure against.
- **Legacy comparator `P00`.** On the same {p00_n} presumed-intact OM blocks the legacy 5 px contrast score calls
  {p00_nominal}/{p00_n} at its nominal threshold and {p00_calibrated}/{p00_n} at the threshold calibrated
  out-of-fold. The nominal threshold is not usable on these images. The calibrated count is an observed,
  selection-biased screen value.
- **Classical against learned contours.** {arms_text} The comparison is not like-for-like: the classical
  contour `S0` is searched inside a +/- {corridor} px corridor around the annotated prior contour, while the
  learned arms `S1` trace the whole tile without that prior. It does not rank the two approaches.
- **Level of the frozen configuration.** Strict level `{strict_level}`; level after human ratification
  `{ratified_level}`. Both are reported; neither includes a detection or break-count result.

## Limits

- **Prior exposure.** Earlier development baselines pooled all 16 development SearchMaps, so the locked review
  maps informed the decision thresholds. They are review data and are not independent test data.
- **Simulation model.** The organiser data carry no break labels. S(L) measures the detectability of synthetic
  gap splices, not accuracy against break truth. The density-step retention diagnostic is `UNRESOLVED`, so the
  splice model is not validated as a physical gap.
- **Evidence level.** Calibration and evaluation share the ten tune maps (out-of-fold), so every number is
  selection-biased. The conformal threshold cannot resolve 1% within a fold, so every rate is an observed screen
  value, not a certified rate.
"""


def readme_text(bundle: dict, curves: dict, extras: dict) -> str:
    """``benchmark_artifact/README.md`` (plain wording: it must give 0 findings of every claim-lint rule)."""
    s408 = {mem: curves["membranes"][mem]["glrt_oof"] for mem in ("OM", "IM")}
    p00, asym, levels = extras["p00"], extras["asymmetry"], bundle["g4_level_derivation"]
    ran = [a for a in bundle["track_s_reconciliation"]["arms"].values() if a["executed"]]
    arms_text = (f"{len(ran)} learned contour arm(s) were trained ({len(asym['seeds'])} seed(s), "
                 f"{asym['n_eval_maps']} evaluation maps, {asym['gpu_h_including_profiling']:.3f} GPU-h including "
                 "profiling); " + ("at least one was admitted." if asym["admitted"] else
                                   f"none was admitted at {' / '.join(asym['rungs'])}."))
    return README.format(
        sha=bundle["bundle_sha256"][:16], split_tag=SPLIT_TAG, detector=freeze.DETECTOR_TRACK,
        status_text="ratified by a human reviewer" if bundle["g3_frozen"] else
        "pending human ratification; the locked review read is not allowed yet",
        s_om=fmt(s408["OM"]["S"][-1]), s_im=fmt(s408["IM"]["S"][-1]),
        f_om=fmt(s408["OM"]["fpr_intact"]), f_im=fmt(s408["IM"]["fpr_intact"]), mf02=MF02_STATEMENT,
        p00_n=p00["nominal"]["n"], p00_nominal=p00["nominal"]["called"], p00_calibrated=p00["calibrated"]["called"],
        arms_text=arms_text, corridor=EXTRA, strict_level=levels["strict_level"],
        ratified_level=levels["ratified_level"] or "not ratified")


def figures(folder: Path, m1, m3, tracks, q, cands, overlay, curves, atlas_data, bundle, extras) -> dict:
    folder.mkdir()
    by_id = {c["id"]: c for c in cands}
    morph, census = m3["morphometry"], m3["paired_census"]
    both = lambda key: {mem: curves["membranes"][mem][key] for mem in ("OM", "IM")}  # noqa: E731
    levels = bundle["g4_level_derivation"]
    data = {
        "fig1e_atlas_exemplars": {
            "title": "Artefact classes A1-A5 (geometry-only)", "classes": atlas_data["classes"],
            "exemplars": [{k: v for k, v in ex.items() if k != "crop_192px"} for ex in atlas_data["exemplars"]],
            "crops": "benchmark_artifact/artefact_atlas_a1_a5.json (exemplars[*].crop_192px)",
            "unpopulated": atlas_data["unpopulated"], "encoding_rule": atlas_data["encoding_rule"]},
        "fig2a_sl_curves": {
            "title": "Synthetic-gap detection rate S(L), out-of-fold", "series": both("glrt_oof"),
            "axis_labels": {"x": "gap length L (nm)", "y": "S(L), exact 95% Clopper-Pearson"},
            "analytic_D_m": both("analytic_D_m"), "thresholds": curves["thresholds"],
            "intact_rate_label": "presumed-intact call rate (observed, cell-clustered)"},
        "fig2b_baselines": {"title": "Eight-method matched comparison (same trials)", "e0_note": m1.get("e0_note"),
                            "series": both("e0_matched")},
        "fig2c_repeatability": {
            "title": "Paired-exposure repeatability", "config": census["selected_config"],
            "governing_tier": census.get("governing_tier"), "criteria": census.get("criteria"),
            "selected_by_tier": census["selected_by_tier"], "arcs_by_tier": census.get("arcs_by_tier"),
            "morphometry_g3_status": freeze.morphometry_g3_status(m3),
            "track_s": [{k: t.get(k) for k in ("arm", "rung", "run_status", "repeatability", "g3_admission")}
                        for t in tracks]},
        "fig3a_cell_overlay": dict(overlay or {}, title="Coupled OM / IM contours of one tune cell", config=CFG,
                                   separation_label=M.LABEL_SEPARATION, units="px in tile coordinates; d_peri in nm"),
        "fig3d_outcome_panel": {
            "title": "Morphometry outcome panel", "config": morph.get("config"), "labels": morph.get("labels"),
            "cohort": morph["cohort"], "polar_vs_lateral": morph["polar_vs_lateral"],
            "continuity": morph["continuity"], "colocalization": morph["colocalization"],
            "confound_checks": m3["falsifiers"].get("confound_checks"), "s0_trigger": m3["s0"].get("pooled"),
            "ms4_autopsy": m3["ms4_autopsy"],
            "variant_L0": extras["variants"]["variant_L0"], "variant_L1": extras["variants"]["variant_L1"],
            "variant_source": {k: extras["variants"][k] for k in ("source", "source_sha256")},
            "variant_selected": levels["ratified_level"] or levels["strict_level"],
            "variant_rule": "the panel is drawn for the ratified level when the bundle is ratified, otherwise "
                            "for the strict level; both texts are kept so that either can be rendered",
            "status": bundle["status"], "g3_frozen": bundle["g3_frozen"], "g4_level_derivation": levels,
            "l_min_status": "UNRESOLVED", "break_count": None,
            "mf02": {"status": "UNRESOLVED", "statement": MF02_STATEMENT}, "p00_calls": extras["p00"],
            "s0_s1_asymmetry": extras["asymmetry"],
            "d_peri_repeatability_label": census.get("d_peri_repeatability_label"),
            "diagnostics_summary": diag_brief(extras.get("diagnostics"))},
        "fig4a_al_queue": dict(
            {k: q[k] for k in ("mode", "k", "k_filled", "n_candidates", "weights", "quotas", "quota_counts",
                               "shortfalls", "prefix_benchmarks", "claim_limit")},
            uniform_baseline_mc=q.get("uniform_baseline_mc"), signal_provenance=q.get("signal_provenance"),
            title="Q_acquire queue (classical 0-GPU scoring)",
            queue=[dict(row, features={k: v for k, v in by_id[row["id"]].items() if k not in ("id", "map", "cell")})
                   for row in q["queue"]])}
    for name in FIGURES:
        write_json(folder / f"{name}.json", dict(data[name], figure=name, split_tag=SPLIT_TAG, label=TAG,
                                                 pixel_nm=S.PIXEL_NM), compact=name == "fig3a_cell_overlay")
    return {name: f"figures_data/{name}.json" for name in FIGURES}


def fmt(value, digits: int = 3) -> str:
    if value is None or isinstance(value, (bool, str)):
        return str(value)
    return f"{value:.{digits}f}" if isinstance(value, float) else str(value)


REGISTRATION_NULL_TEXT = "registration residual not measurable above search-window null"
CONVENTION_2SE = ("the 2-SE `not_evaluable_null_primary` rule (`|effect| <= 2 * se_map`) is a dated conservative "
                  "reporting convention (2026-12-16; not an originally frozen roadmap section 259-265 criterion); "
                  "`se_map` is the SearchMap-clustered standard error; a null `kappa@102nm` polar-vs-lateral "
                  "contrast is reported as a measurement/support sanity limit, because rod poles physically have "
                  "higher curvature than lateral walls")
MC_METRICS = ("strata_covered_fraction", "quotas_met_fraction", "mean_pairwise_feature_distance",
              "unique_cells_per_k", "unique_maps_per_k")


def diag_brief(value, depth: int = 0):
    """Bounded copy of a diagnostics summary: scalars, short texts and small containers down to four levels; a
    long list is replaced by its length."""
    if isinstance(value, dict):
        return {str(k): diag_brief(v, depth + 1) for k, v in list(value.items())[:40]} if depth < 4 else \
            {"n_keys": len(value)}
    if isinstance(value, (list, tuple)):
        return [diag_brief(v, depth + 1) for v in value] if len(value) <= 12 and depth < 4 else \
            {"n_items": len(value)}
    if isinstance(value, str):
        return value if len(value) <= 400 else value[:400] + " [...]"
    return value


def _diag_text(text) -> str:
    """Interpretation text of a diagnostics entry; a legacy alignment-floor wording is never repeated."""
    text = " ".join(str(text).split())
    return REGISTRATION_NULL_TEXT if "alignment floor" in text.lower() else text


def diagnostics_lines(diag) -> list:
    """Notes lines for the optional M3 diagnostics summary (matched-fold S0 parity, prior-only ``d_peri`` null,
    registration arms and search-window null). Statuses and interpretations are the recorded ones."""
    if not isinstance(diag, dict) or not diag:
        return []
    topics = (("Matched-fold `S0` parity", ("parity", "matched_fold", "s0_matched"), None),
              ("Prior-only `d_peri` null (descriptive; not a pass)", ("d_peri", "prior_only"), "UNRESOLVED"),
              ("Registration, 2 arms and search-window null", ("registration", "search_window"),
               None))
    lines, used = ["", "## M3 diagnostics (tune maps; descriptive)", ""], set()
    for title, tokens, default_status in topics:
        hits = [(k, v) for k, v in diag.items() if isinstance(v, dict) and k not in used
                and any(tok in k.lower() for tok in tokens)]
        if not hits:
            lines.append(f"- {title}: no entry in the diagnostics summary.")
            continue
        for key, entry in hits:
            used.add(key)
            status = entry.get("status", entry.get("verdict"))
            status = status if isinstance(status, str) else default_status
            reading = entry.get("interpretation")
            if reading is None and "registration" in tokens:
                reading = REGISTRATION_NULL_TEXT
            numbers = {k: v for k, v in entry.items()
                       if isinstance(v, (int, float)) and not isinstance(v, bool)}
            parts = [f"- {title} (`{key}`)"]
            if status is not None:
                parts.append(f"status `{status}`")
            if reading is not None:
                parts.append(_diag_text(reading))
            if numbers:
                parts.append(", ".join(f"{k} {fmt(v, 4)}" for k, v in list(numbers.items())[:8]))
            lines.append("; ".join(parts) + ".")
    for key in ("interpretation", "status"):
        if isinstance(diag.get(key), str):
            lines.append(f"- Summary {key}: {_diag_text(diag[key])}.")
    lines.append("- These diagnostics are descriptive and tune-only; none changes a frozen threshold.")
    return lines


def mc_lines(q: dict) -> list:
    """Table of the Q_acquire prefix metrics against the SHA-ordered uniform queue and the Monte-Carlo uniform
    baseline (mean and 95% percentile interval over the draws)."""
    mc = q.get("uniform_baseline_mc") or {}
    by_k, prefix = mc.get("by_k") or {}, q.get("prefix_benchmarks") or {}
    if not by_k:
        return ["- Monte-Carlo uniform baseline: not available for this k."]
    cell = lambda s: "NA" if not s else (f"{fmt(float(s['mean']), 3)} "  # noqa: E731
                                         f"[{fmt(float(s['ci95_low']), 3)}, {fmt(float(s['ci95_high']), 3)}]")
    val = lambda v: "NA" if v is None else fmt(float(v), 3)  # noqa: E731
    lines = [f"Uniform baseline over {mc['n_seeds']} seeded uniform draws without replacement (generator seed "
             f"{mc['seed']}): mean and 95% percentile interval, next to the `prefix_benchmarks` values of the "
             "queue and of the single SHA-ordered uniform queue. Proxy coverage and non-redundancy only.", "",
             "| K | metric | `Q_acquire` | uniform (one SHA order) | uniform MC mean [95% interval] |",
             "|---|---|---|---|---|"]
    for kk, row in by_k.items():
        bench = prefix.get(kk) or {}
        for name in MC_METRICS:
            lines.append(f"| {kk} | `{name}` | {val((bench.get('q_acquire') or {}).get(name))} | "
                         f"{val((bench.get('uniform') or {}).get(name))} | {cell(row.get(name))} |")
    return lines


RATIFIED_CLAUSES = {  # protocol section 10 item 9: clause -> (ratification flag, summary if no clause text is recorded)
    "classical_geometry_pass": ("classical_geometry_pass_ratified",
                                "the classical `S0` geometry is the `geometry_pass` input of `G4`"),
    "null_primary_2se_reporting_convention": ("null_primary_2se_convention_ratified", CONVENTION_2SE),
    "option1_l1_as_frozen": ("option1_l1_as_frozen_ratified",
                             "Option 1 (`L1-as-frozen`): the morphometry is not claimed and the frozen level is `L1`"),
    "mf05_mf06_residuals": ("mf05_mf06_residuals_acknowledged",
                            "the residual disclosures of `MF-05` and `MF-06` are acknowledged"),
}


def ratification_lines(bundle: dict) -> list:
    """NOTES section on protocol section 10: the recorded human ratification of a frozen bundle, otherwise the
    pending candidate items."""
    levels = bundle["g4_level_derivation"]
    if not bundle["g3_frozen"]:
        return [
            "", "## Protocol section 10 ratification candidate", "",
            f"- Pending item 1, classical `geometry_pass` predicate: the classical `S0` geometry is proposed as the "
            f"`geometry_pass` input of `G4`. Until a human reviewer ratifies it the strict level "
            f"`{levels['strict_level']}` governs; the bundle reports the strict level next to the ratified level "
            f"(`L1` under a valid ratification; now `{levels['ratified_level']}`).",
            "- Pending item 2, Option 1 (`L1-as-frozen`): the morphometry is not claimed and the frozen level is `L1` "
            "once ratified.",
            "- Pending item 3, `MF-05` / `MF-06`: the residual disclosures of both must be acknowledged in the "
            "ratification record (`mf05_mf06_residuals_acknowledged`).",
            f"- Dated convention: {CONVENTION_2SE}.",
            f"- State of this bundle: `{bundle['status']}`; the locked review read is "
            + ("allowed." if levels["m4_locked_read_allowed"] else "not allowed until all items are ratified.")]
    rat = levels["human_ratification"]
    clauses = rat.get("protocol_s10_clauses")
    clauses = clauses if isinstance(clauses, dict) else {}
    return [
        "", "## Protocol section 10 human ratification", "",
        f"- Ratified by `{rat.get('ratified_by')}` at `{rat.get('ratified_at_iso')}`; record status "
        f"`{rat.get('status')}`; `sealed_test_unlocked` `{rat.get('sealed_test_unlocked')}`.",
        f"- `strict_level` `{levels['strict_level']}`, `ratified_level` `{levels['ratified_level']}`; both are "
        f"reported. `m4_locked_read_allowed` `{levels['m4_locked_read_allowed']}`.",
        *(f"- `{name}` (`{flag}` `{rat.get(flag)}`): "
          + (" ".join(str(clauses[name]).split()) if clauses.get(name) else f"{summary}.")
          for name, (flag, summary) in RATIFIED_CLAUSES.items()),
        f"- State of this bundle: `{bundle['status']}`; the locked review read is "
        + ("allowed." if levels["m4_locked_read_allowed"] else "not allowed.")]


def render_notes(bundle: dict, q: dict, record: dict, extras: dict) -> str:
    st, budget, morph = record["firewall_selftest"], bundle["gpu_budget"], bundle["morphometry_g3_status"]
    scan_, check = record["scan"], record["bundle_verification"]
    levels, acc = bundle["g4_level_derivation"], bundle["gpu_accounting"]
    recon, p00, asym = bundle["track_s_reconciliation"], extras["p00"], extras["asymmetry"]
    train = [r for r in acc["runs"] if r["kind"] == "train"]
    provenance = q.get("signal_provenance") or {}
    lines = [
        "# 1.19 redesign, M3 step 3: `G3` frozen bundle, `Q_acquire` and benchmark artifact", "",
        f"All numbers are `{bundle['label']}` (split tag `{SPLIT_TAG}`). Tune maps of `dev_fold 0-1` only.", "",
        "## Provenance", "",
        f"- Command: `{record['command']}`",
        f"- Git head `{record['git_head']}`, seed {record['seed']}, {record['workers']} `forkserver` workers, "
        f"1 thread each, {fmt(record['wall_s'], 1)} s wall, {record['gpu_h']} GPU-h, smoke `{record['smoke']}`.",
        f"- Firewall `{st['mode']}`, locked `{st['locked']}`, self-test `{st['verdict']}` "
        f"({', '.join(f'{k}={v}' for k, v in st['probes'].items())}).",
        "- Inputs (SHA-256):", *(f"  - `{v['path']}` `{v['sha256']}`" for v in record["inputs"].values()),
        "", "## Frozen bundle", "",
        f"- Status `{bundle['status']}`; `g3_frozen` `{bundle['g3_frozen']}`.",
        f"- `g4_level_derivation`: strict level `{levels['strict_level']}`, ratified level "
        f"`{levels['ratified_level']}`, blocking ratifications "
        f"{', '.join(f'`{x}`' for x in levels.get('blocking_ratifications') or []) or 'none'}, "
        f"`m4_locked_read_allowed` `{levels['m4_locked_read_allowed']}`.",
        f"- `final_ledger_sha256` `{bundle['final_ledger_sha256']}`.",
        f"- `bundle_sha256` `{bundle['bundle_sha256']}`; verification ok `{check['ok']}` "
        f"(problems {check['problems']}).",
        f"- Detector track `{bundle['detector_track']}`; geometry track `{bundle['geometry_track']}`; Track S outcome "
        f"`{bundle['track_s_outcome']}`; `E4` `{bundle['e4']}`.",
        f"- Morphometry config `{bundle['morphometry_config']}`; `G3` morphometry status `{morph['status']}` on tier "
        f"`{morph['tier']}` ({morph['tier_role']}; floor met `{morph['floor_met']}`): "
        + ", ".join(f"{k} {v}" for k, v in morph["statuses"].items()) + ".",
        f"- GPU budget: cap {fmt(budget['hard_cap_gpu_h'])} GPU-h, spent before replay "
        f"{fmt(budget['gpu_h_spent_pre_replay'], 9)}, remaining {fmt(budget['remaining_gpu_h'], 9)}, replay reserve "
        f"{fmt(budget['replay_reserve_gpu_h'])} (intact `{budget['replay_reserve_intact']}`).",
        f"- Code hashes: {len(bundle['code_hashes'])} files.", "",
        "### GPU accounting", "",
        f"- `profiling_gpu_h` {fmt(float(acc['profiling_gpu_h']), 9)} + train "
        + " + ".join(f"{fmt(float(r['gpu_h']), 9)} (`{r['config_id']}`)" for r in train)
        + f" = `total_pre_replay_gpu_h` {fmt(float(acc['total_pre_replay_gpu_h']), 9)} GPU-h.",
        f"- `gpu_accounting_complete` `{acc['gpu_accounting_complete']}`; ledger `{acc['ledger']['path']}` "
        f"(pre-replay spend {acc['ledger']['pre_replay_spent_gpu_h']}, profile run in ledger "
        f"`{acc['ledger']['profile_run_in_ledger']}`); checks "
        + ", ".join(f"{k}={v}" for k, v in acc["ledger"]["checks"].items()) + ".",
        *([f"- Ledger note: {acc['ledger']['note']}."] if acc["ledger"].get("note") else []), "",
        "### Track S arms as run", "",
        "| Track S arm | rung | run status | `G3` admitted | GPU-h | reasons |", "|---|---|---|---|---|---|",
        *(f"| {a['arm']} | {a['rung']} | {a['run_status']} | {a['g3_admitted']} | {fmt(a['gpu_h'])} | "
          f"{'; '.join(a['g3_reasons'])} |" for a in bundle["track_s_arms"]),
        "", f"### `track_s_reconciliation` (all {len(recon['arms'])} arms of `{recon['source']}`)", "",
        "| arm | executed | status | rung | GPU-h | `G3` admitted | note |", "|---|---|---|---|---|---|---|",
        *(f"| `{arm}` | {a['executed']} | `{a['status']}` | {a.get('rung', '-')} | {fmt(a.get('gpu_h'))} | "
          f"{a.get('g3_admitted', '-')} | {'; '.join(a.get('g3_reasons') or []) or a.get('reason', '-')} |"
          for arm, a in recon["arms"].items()),
        "", f"Executed {recon['n_executed']}, `{freeze.ARM_NOT_RUN}` {recon['n_not_run']}. An arm without a run is "
        f"`{freeze.ARM_NOT_RUN}`; a pruning label is used only for an arm that ran.", "",
        "### Reading limits", "",
        f"- `S0` against `S1`: {asym['statement']}. `S0` scope: {asym['s0_scope']}; `S1` scope: "
        f"{asym['s1_scope']}; like-for-like `{asym['like_for_like']}`.",
        f"- `MF-02` (`UNRESOLVED`): {MF02_STATEMENT}.",
        f"- `{p00['method']}` on the presumed-intact {p00['membrane']} blocks: nominal threshold "
        f"{p00['nominal']['called']} of {p00['nominal']['n']} called; calibrated out-of-fold threshold "
        f"{p00['calibrated']['called']} of {p00['calibrated']['n']} called (same blocks `{p00['same_blocks']}`); "
        f"{p00['reading']}.",
        "", "## `Q_acquire` (classical 0-GPU scoring)", "",
        f"- Scan: {scan_['n_tiles']} tiles, {scan_['n_cells_with_blocks']} cells with blocks, {q['n_candidates']} "
        f"candidate blocks; {scan_['n_overlap_pairs']} overlap tile pairs gave {scan_['n_paired_arc_units']} paired "
        f"arc units on {scan_['n_cells_with_paired_disagreement']} cells.",
        f"- Mode `{q['mode']}`, k {q['k']}, filled {q['k_filled']}, weights {q['weights']}, GPU-h "
        f"{q['gpu_h_scoring']}.",
        f"- Missing signals (ranked at 0.5): {q['missing_signal_counts']}.",
        "- Signal provenance: " + ("; ".join(
            f"`{name}` missing on {s['missing_count']} of {q['n_candidates']} blocks "
            f"(fraction {fmt(float(s['missing_fraction']), 4)})" + (f", {s['note']}" if s.get("note") else "")
            for name, s in provenance.items()) or "not recorded") + ".",
        f"- Quotas {q['quotas']}; counts {q['quota_counts']}; shortfalls {q['shortfalls']}; cell cap "
        f"{q['max_per_cell']} per cell, relaxed `{q['relaxed_cell_cap']}`; no per-map cap.",
        "- Candidate blocks lie on rows outside the 64 px seam band (the eligibility rule removes that band), so a "
        "seam-quota shortfall is expected and is reported, not padded.",
        f"- Claim limit: {q['claim_limit']}.", "",
        "| rank | block | score | strata | phase |", "|---|---|---|---|---|",
        *(f"| {r['rank']} | `{r['id']}` | {fmt(r['score'])} | {', '.join(r['strata']) or '-'} | {r['phase']} |"
          for r in q["queue"]),
        "", "### Prefix benchmarks and uniform Monte-Carlo baseline", "",
        *mc_lines(q),
        "", "Prefix benchmarks against the uniform, uncertainty-only and diversity-only orders are in "
        "`q_acquire_summary.json` (`prefix_benchmarks`, `uniform_baseline_mc`; proxy coverage only).",
        *ratification_lines(bundle),
        *diagnostics_lines(extras.get("diagnostics")),
        "", "## Outputs", "",
        "- `frozen_bundle.json`, `q_acquire_summary.json`, `q_acquire_candidates.json`, `run_record.json`",
        "- `benchmark_artifact/`: " + ", ".join(f"`{n}`" for n in record["artifact_files"]),
        "- `figures_data/`: " + ", ".join(f"`{n}.json`" for n in FIGURES), "",
        "## Limits", "",
        "- No detector output exists: both membranes stopped at `G1a` in M1, so classes A3 and A4 hold 0 rows.",
        "- No learned geometry was admitted; the bundle freezes the classical geometry.",
        "- The queue is a proposal for prospective labelling. No learning gain has been measured.",
        "- No locked or sealed SearchMap file was opened by this run.", ""]
    return "\n".join(lines)


def banned_hits(paths) -> list:
    pattern = re.compile(r"\b(?:" + "|".join(re.escape(w) for w in BANNED) + r")\b", re.IGNORECASE)
    return sorted({f"{p.name}:{m.group(0).lower()}" for p in paths for m in pattern.finditer(p.read_text("utf-8"))})


def lint(path: Path) -> dict:
    """``claim_lint_1_19.py`` on one document (child process); claim-ceiling and export rules must stay at zero."""
    proc = subprocess.run([sys.executable, str(REPO / "scripts/claim_lint_1_19.py"), "--no-budgets", "--json",
                           str(path)], capture_output=True, text=True, timeout=300)
    try:
        rules = Counter(x["rule"] for x in json.loads(proc.stdout)["findings"])
    except (ValueError, KeyError):
        return {"ran": False, "returncode": proc.returncode, "claim_or_export_findings": None}
    return {"ran": True, "findings_by_rule": dict(rules),
            "claim_or_export_findings": sum(v for k, v in rules.items() if not k.startswith("de_dev:"))}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-root", default="data/challenges_2026/1.19")
    ap.add_argument("--out", required=True, help="a new (or empty) results folder; an existing one is refused")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=acquisition.SEED)
    ap.add_argument("--smoke", action="store_true", help=f"scan one SearchMap ({SMOKE_MAP}) only")
    ap.add_argument("--morph-summary", default=str(INPUTS["m3"]), help="M3 morphometry summary JSON")
    ap.add_argument("--profile-record", default=str(INPUTS["profile"]), help="run record of the profiling run")
    ap.add_argument("--diagnostics-summary", default=None, help="optional M3 diagnostics summary JSON")
    ap.add_argument("--ratification-json", default=None, help="optional human ratification record JSON")
    ap.add_argument("--ledger", default=LEDGER, help="final GPU budget ledger JSON")
    ap.add_argument("--uniform-mc-seeds", type=int, default=1000, help="draws of the uniform Q_acquire baseline")
    args = ap.parse_args(argv)
    if not 1 <= args.workers <= MAX_WORKERS:
        print(f"REFUSED: --workers must be within 1..{MAX_WORKERS} (CPU cap)", file=sys.stderr)
        return 2
    if args.uniform_mc_seeds < 1:
        print("REFUSED: --uniform-mc-seeds must be >= 1", file=sys.stderr)
        return 2
    out = Path(args.out) if Path(args.out).is_absolute() else REPO / args.out
    if os.path.lexists(out) and (not out.is_dir() or any(out.iterdir())):
        print(f"REFUSED: --out {out} is not a folder or already holds files; pass a new results folder",
              file=sys.stderr)
        return 2
    t0 = time.time()
    data_root = (REPO / args.data_root).resolve() if not Path(args.data_root).is_absolute() else Path(args.data_root)
    selftest = firewall_selftest(data_root)
    if not selftest["all_denied"]:
        print(f"REFUSED: firewall self-test failed: {selftest['probes']}", file=sys.stderr)
        return 2
    inputs = dict(INPUTS, m3=repo_path(args.morph_summary), profile=repo_path(args.profile_record))
    ledger_path = repo_path(args.ledger)
    diag_path = repo_path(args.diagnostics_summary) if args.diagnostics_summary else None
    rat_path = repo_path(args.ratification_json) if args.ratification_json else None
    sidecar = inputs["split"].with_suffix(".sha256")
    needed = {**inputs, "ledger": ledger_path, "split_sha256": sidecar,
              **({"diagnostics": diag_path} if diag_path else {}),
              **({"ratification": rat_path} if rat_path else {})}
    absent = [f"{k} ({p})" for k, p in needed.items() if not p.is_file()]
    if absent:
        print(f"REFUSED: missing input file(s): {', '.join(absent)}", file=sys.stderr)
        return 2
    try:
        loaded = {k: json.loads(p.read_text(encoding="utf-8")) for k, p in inputs.items()}
        ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
        diag_summary = json.loads(diag_path.read_text(encoding="utf-8")) if diag_path else None
        ratification = json.loads(rat_path.read_text(encoding="utf-8")) if rat_path else None
        prof_file = inputs["profile"].parent / "profile.json"
        prof_meta = json.loads(prof_file.read_text(encoding="utf-8")) if prof_file.is_file() else {}
    except (ValueError, OSError) as exc:
        print(f"REFUSED: an input is not readable JSON: {exc}", file=sys.stderr)
        return 2
    bad_type = [k for k, v in {**loaded, "ledger": ledger}.items() if not isinstance(v, dict)]
    if diag_path and not isinstance(diag_summary, dict):
        bad_type.append("diagnostics")
    if bad_type:
        print(f"REFUSED: input(s) not a JSON object: {', '.join(bad_type)}", file=sys.stderr)
        return 2
    if rat_path:                                      # an invalid ratification is refused, never coerced
        rat_bad = freeze.human_ratification_problems(ratification)
        if rat_bad:
            print(f"REFUSED: --ratification-json is not a valid ratification: {', '.join(rat_bad)}",
                  file=sys.stderr)
            return 2
    digests = {k: S.sha256_file(p) for k, p in inputs.items()}
    final_ledger_sha256 = S.sha256_file(ledger_path)
    diag_sha256 = S.sha256_file(diag_path) if diag_path else None
    if (sidecar.read_text().split() or [""])[0] != digests["split"]:
        print("REFUSED: split_1_19_v2.json does not match its recorded SHA-256", file=sys.stderr)
        return 2
    prof_arm = str(prof_meta["arm"]) if isinstance(prof_meta, dict) and prof_meta.get("arm") else "S11"
    m1, m3, tracks = loaded["m1"], loaded["m3"], [loaded["s10"], loaded["s11"]]
    maps = [SMOKE_MAP] if args.smoke else sorted(S.TUNE_IDS)
    try:
        accounting = gpu_accounting(tracks, loaded["profile"], prof_arm, ledger, final_ledger_sha256)
        reconciliation = track_s_reconciliation({"s10": loaded["s10"], "s11": loaded["s11"]},
                                                {"s10": digests["s10"], "s11": digests["s11"]})
        sections = frozen_sections(args, m1, m3, diag_sha256)
        variants = outcome_variants()
        p00 = p00_calls(m1, loaded["fig1b"])
        asym = s0_s1_asymmetry(tracks, accounting)
    except (Refusal, KeyError, TypeError, ValueError, OSError) as exc:
        print(f"REFUSED: the frozen inputs are incomplete or inconsistent: {exc!r}", file=sys.stderr)
        return 2
    extras = {"variants": variants, "p00": p00, "asymmetry": asym, "diagnostics": diag_summary}
    out.mkdir(parents=True, exist_ok=True)
    found = scan(data_root, maps, args.workers, m3["taxonomy"]["atlas"]["exemplars"])
    if not found["candidates"]:
        print("FAILED: the scan found no candidate block", file=sys.stderr)
        return 1
    q = clean(acquisition.select_q_acquire(found["candidates"], mode=freeze.CLASSICAL_AL_MODE,
                                           k=acquisition.DEFAULT_K, uniform_mc_seeds=args.uniform_mc_seeds))
    code = sorted(REPO.glob("src/mic_agent/tilebac_1_19/*.py")) + sorted(REPO.glob("scripts/tb_1_19_*.py"))
    try:
        bundle = freeze.build_frozen_bundle(
            split_digest=digests["split"], m0_census_digest=digests["census"], m1_summary=m1, m3_morph_summary=m3,
            track_s_records=tracks, q_acquire_summary=q,
            code_hashes={str(p.relative_to(REPO)): S.sha256_file(p) for p in code},
            gpu_h_spent_pre_replay=accounting["total_pre_replay_gpu_h"], gpu_accounting=accounting,
            replay_spec=sections["replay_spec"], baseline_spec=sections["baseline_spec"],
            calibration_record=sections["calibration_record"], q_eval_spec=sections["q_eval_spec"],
            final_ledger_sha256=final_ledger_sha256, track_s_reconciliation=reconciliation,
            m4_locked_outputs_manifest=sections["m4_locked_outputs_manifest"], human_ratification=ratification)
    except ValueError as exc:
        print(f"REFUSED: the frozen bundle cannot be built: {exc}", file=sys.stderr)
        return 2
    write_json(out / "frozen_bundle.json", bundle)
    write_json(out / "q_acquire_summary.json", q)
    write_json(out / "q_acquire_candidates.json", {"label": TAG, "scope": "TUNE_ONLY", "config": CFG, "maps": maps,
                                                   "candidates": found["candidates"]})
    bundle = json.loads((out / "frozen_bundle.json").read_text())
    verification = freeze.verify_frozen_bundle(bundle)

    art = out / "benchmark_artifact"
    art.mkdir()
    curves, atlas_data = s_of_l(m1), atlas(m3, found["crops"])
    write_json(art / "s_of_l_curve.json", curves)
    write_json(art / "artefact_atlas_a1_a5.json", atlas_data, compact=True)
    write_json(art / "leak_free_split_summary.json",
               split_summary(loaded["split"], digests["split"], loaded["census"], data_root))
    (art / "README.md").write_text(readme_text(bundle, curves, extras), encoding="utf-8")
    figs = figures(out / "figures_data", m1, m3, tracks, q, found["candidates"], found["overlay"], curves, atlas_data,
                   bundle, extras)

    argv_used = list(sys.argv[1:] if argv is None else argv)
    shown = lambda p: str(p.relative_to(REPO)) if p.is_relative_to(REPO) else str(p)  # noqa: E731
    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=60)
    record = {"argv": argv_used, "command": "python scripts/tb_1_19_freeze.py " + shlex.join(argv_used),
              "git_head": head.stdout.strip() or None, "wall_s": round(time.time() - t0, 1), "seed": args.seed,
              "gpu_h": 0, "workers": args.workers, "threads_per_worker": 1, "start_method": "forkserver",
              "firewall_selftest": selftest, "smoke": args.smoke, "stage": "m3_step3_freeze", "label": TAG,
              "maps_scanned": maps, "scan": {k: v for k, v in found.items() if k.startswith("n_")},
              "inputs": {**{k: {"path": shown(p), "sha256": digests[k]} for k, p in inputs.items()},
                         "ledger": {"path": shown(ledger_path), "sha256": final_ledger_sha256},
                         **({"diagnostics": {"path": shown(diag_path), "sha256": diag_sha256}} if diag_path else {}),
                         **({"ratification": {"path": shown(rat_path), "sha256": S.sha256_file(rat_path)}}
                            if rat_path else {})},
              "status": bundle["status"], "g3_frozen": bundle["g3_frozen"], "profile_arm": prof_arm,
              "total_pre_replay_gpu_h": accounting["total_pre_replay_gpu_h"],
              "uniform_mc_seeds": args.uniform_mc_seeds,
              "bundle_sha256": bundle["bundle_sha256"], "bundle_verification": verification, "figures": figs,
              "artifact_files": sorted(p.name for p in art.iterdir())}
    notes = out / "NOTES.md"
    notes.write_text(render_notes(bundle, json.loads((out / "q_acquire_summary.json").read_text()), clean(record),
                                  extras), encoding="utf-8")
    produced = sorted(p for p in out.rglob("*") if p.is_file())
    record["lint"] = {"NOTES.md": lint(notes), "benchmark_artifact/README.md": lint(art / "README.md")}
    record["banned_term_hits"] = banned_hits(produced)
    record["lock_files"] = sorted(str(p.relative_to(out)) for p in out.rglob("*.lock"))
    record["outputs_sha256"] = {str(p.relative_to(out)): S.sha256_file(p) for p in produced}
    write_json(out / "run_record.json", record)
    readme_lint, notes_lint = record["lint"]["benchmark_artifact/README.md"], record["lint"]["NOTES.md"]
    readme_bad = sum((readme_lint.get("findings_by_rule") or {}).values()) != 0 or not readme_lint.get("ran")
    notes_bad = notes_lint.get("claim_or_export_findings") != 0 or not notes_lint.get("ran")
    print(json.dumps(clean({"bundle_sha256": bundle["bundle_sha256"], "verification_ok": verification["ok"],
                            "status": bundle["status"], "g3_frozen": bundle["g3_frozen"],
                            "total_pre_replay_gpu_h": accounting["total_pre_replay_gpu_h"],
                            "track_s_outcome": bundle["track_s_outcome"], "geometry_track": bundle["geometry_track"],
                            "n_candidates": q["n_candidates"], "k_filled": q["k_filled"], "shortfalls": q["shortfalls"],
                            "missing_signal_counts": q["missing_signal_counts"], "lint": record["lint"],
                            "banned_term_hits": record["banned_term_hits"], "wall_s": record["wall_s"]})))
    if not verification["ok"] or record["banned_term_hits"] or readme_bad or notes_bad or record["lock_files"]:
        print("FAILED: bundle verification, banned wording, claim-lint findings or lock files", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
