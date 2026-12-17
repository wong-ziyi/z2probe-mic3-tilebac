# Copyright (c) 2026 Okayama University
# SPDX-License-Identifier: MIT
"""RD19-M3 step 1: Track M morphometry, paired repeatability census, classical S0 check and confound falsifiers
(tune SearchMaps only, CPU only, 0 GPU-h).

Reads the native MRC tiles of the ten tune SearchMaps, rebuilds the paired IM / OM cells and the packed 192-row
blocks of the M1 exploration (same cut DP, same ``MS4`` rule), and measures:

* the four ``E2`` fringe-centre methods ``M20..M23`` on the surviving ribbons (``d_peri``, ``H_d``, apparent fringe
  width, curvature at 102 nm with 51 / 204 nm as sensitivity checks, anomaly segments, contour-jitter stability);
* the paired-exposure repeatability of every method on the overlap arcs that pass the both-view QC, in three
  registration tiers and four unit sizes, against the frozen floor and bounds;
* the classical ``S0`` boundary metrics with the ``G3`` trigger, and the decomposition of the ``MS4`` exclusion;
* the falsifiers ``F1..F6`` and the closed artefact classes ``A1..A5`` (geometry-only mode: no detector ran).

Every number is tagged ``selection_biased_tune_oof``. The firewall is installed as ``TUNE_ONLY`` and locked before
numpy is imported, here and in every worker (this module is re-imported by ``forkserver``). ``--out`` must be a new
or empty folder. ``NOTES.md`` is rendered from the two JSON records that the run writes, by ``render_notes``.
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
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import multiprocessing as mp  # noqa: E402
import re  # noqa: E402
import shlex  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from collections import Counter  # noqa: E402

import numpy as np  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

from mic_agent.tilebac_1_19 import falsifiers, glrt, registration, taxonomy  # noqa: E402
from mic_agent.tilebac_1_19 import geometry as G  # noqa: E402
from mic_agent.tilebac_1_19 import morphometry as M  # noqa: E402
from mic_agent.tilebac_1_19 import schema as S  # noqa: E402

MAX_WORKERS = 24                                  # CPU cap
SMOKE_MAP = "20250630_200447"
M1_SUMMARY = REPO / "bench/results/2026-12-16-1-19-rd-m1-v3/m1_summary.json"
SPLIT = REPO / "bench/results/2026-12-16-1-19-rd-m0/split_1_19_v2.json"
TAG = M.LABEL_TUNE                                # "selection_biased_tune_oof"
SPLIT_TAG = "tune_oof (selection-biased)"
MEMBRANES = ("OM", "IM")
CONFIGS = tuple(M.E2_CONFIGS)
EXTRA = 8                                         # DP search half-width = extra ribbon margin (px), as in M1
BLOCK, FLANK = S.BLOCK_PX, S.FLANK_V2
WINDOW = (FLANK, FLANK + BLOCK)                   # block-level DP hold, as in M1
UNIT_ROWS = S.LENGTHS_NM[204]                     # 96-row cohort units (204 nm)
TIERS = {"strict_le_2px": 2.0, "relaxed_le_5px": 5.0, "all_both_view_qc": math.inf}
SELECTION_TIER, SELECTION_UNIT = "all_both_view_qc", "arc"
UNIT_SIZES = {"arc": None, "block_192": BLOCK, "segment_48": M.MIN_UNIT_ROWS}
N_BOOTSTRAP = 2000
CODES = {"MS0": "MS0_TILE_BORDER", "MS1": "MS1_QUADRANT_CUT", "MS2": "MS2_SEAM_BAND", "MS3": "MS3_CLUTTER_CONTACT"}
D_PERI_RULE3_LABEL = "UNRESOLVED (descriptive only under frozen Rule 3; L1-as-frozen)"
SUPERSEDED_RUN = "bench/results/2026-12-16-1-19-rd-m3-morph"     # superseded under B-10; kept for audit
DUPLICATE_CODE = "MS2_OVERLAP_DUPLICATE"
A1_CODES = tuple(CODES[k] for k in ("MS0", "MS1", "MS2")) + (DUPLICATE_CODE,)
A2_CODES = (CODES["MS3"], "MS4_DP_OFFSET", "dp_failed")
BANNED = ("thick" "ness", "rup" "ture", "les" "ion", "ly" "sis", "tur" "gor", "hoop" " stress")
PROVENANCE_FILES = ("scripts/tb_1_19_morphometry.py",) + tuple(
    f"src/mic_agent/tilebac_1_19/{name}.py" for name in ("taxonomy", "morphometry", "falsifiers", "geometry",
                                                          "registration", "glrt", "schema", "isolation"))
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
    proc = subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, timeout=60)
    return proc.stdout.strip() if proc.returncode == 0 else None


def med(values) -> float:
    """Median of the finite entries (NaN when there is none)."""
    v = np.asarray([math.nan if x is None else x for x in values], float)
    v = v[np.isfinite(v)]
    return float(np.median(v)) if len(v) else math.nan


def rank_corr(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3 or np.ptp(a[ok]) == 0 or np.ptp(b[ok]) == 0:
        return math.nan
    return float(np.corrcoef(rankdata(a[ok]), rankdata(b[ok]))[0, 1])


# ====================================================================== workers


def init_worker(data_root, maps):
    global INDEX
    assert isolation.current_mode() == "TUNE_ONLY" and isolation.is_locked()
    INDEX = G.TuneIndex(data_root, maps=maps)


def neighbour_distance(points, owner, cell) -> np.ndarray:
    """Distance (px) of every row (OM or IM prior, whichever is closer) to the nearest contour point of another
    cell, with the ownership rule of ``geometry.neighbour_rows``. NaN when the tile holds no other cell."""
    n = len(cell)
    if not len(points):
        return np.full(n, np.nan)
    own = set(cell.ann_ids)
    for curve in (cell.xy, cell.im_xy):
        tree = G.cKDTree(curve)
        for ann in np.unique(owner):
            d, _ = tree.query(points[owner == ann], distance_upper_bound=4.0)
            if np.isfinite(d).mean() > 0.3 and np.isfinite(d).sum() > 30:
                own.add(int(ann))
    others = points[~np.isin(owner, list(own))]
    if not len(others):
        return np.full(n, np.nan)
    tree = G.cKDTree(others)
    return np.minimum(tree.query(cell.xy)[0], tree.query(cell.im_xy)[0])


def s0_block(stack, cell, block) -> dict:
    """Classical ``S0`` of one block exactly as in the M1 exploration: the coupled cut DP across ``H = core (+) 24``
    with a search of ``+/- 8`` px, then the first-match status ``DP_FAILED`` / ``MF02_NAN`` / ``MS4_DP_OFFSET`` /
    ``MS5_UNREADABLE_SNR`` / ``OK`` per membrane, plus the covariates of the ``MS4`` decomposition and
    ``flank_snr`` (flank amplitude over its GLRT standard error; the ``F2`` covariate)."""
    rows = block.rows(FLANK)
    sep = np.maximum(-cell.im_offset[rows], 0.5)
    wide = {"OM": np.asarray(stack.om[rows], np.float64), "IM": np.asarray(stack.im[rows], np.float64)}
    try:
        dp = G.dp_cut_ribbon(wide["OM"], WINDOW, search_half=EXTRA, partner=wide["IM"], separation=sep)
    except (ValueError, FloatingPointError):
        return {m: {"status": "DP_FAILED"} for m in MEMBRANES}
    po = float(np.median(-sep + dp.partner_offset - dp.offset))
    parts = {"OM": (dp.offset, dp.ribbon, dp.valid, po), "IM": (dp.partner_offset, dp.partner_ribbon,
                                                               dp.partner_valid, -po)}
    out = {}
    for m, (offset, ribbon, valid, partner) in parts.items():
        prior = np.asarray(stack.core(m)[rows], np.float64)
        rec = {"offset": offset[FLANK:FLANK + BLOCK], "max_abs_offset": int(np.abs(offset).max()),
               "edge_hit_fraction": float((np.abs(offset) >= EXTRA).mean()),
               "mean_abs_step": float(np.abs(np.diff(offset)).mean()), "eta": math.nan, "flank_amplitude": math.nan,
               "flank_snr": math.nan}
        if dp.quality["dp_failed"]:
            rec["status"] = "DP_FAILED"
        elif not (G.ribbon_quality(prior)["usable"] and G.ribbon_quality(ribbon)["usable"]):
            rec["status"] = "MF02_NAN"
        else:
            try:
                hold = G.hold_rows(len(ribbon), WINDOW)
                res = glrt.glrt_score_segments(ribbon, [FLANK], [BLOCK], valid, partner_offset=partner,
                                               row_exclude=glrt.clutter_rows(ribbon, valid, hold=hold))
                rec["eta"], rec["flank_amplitude"] = float(res["eta"][0]), float(res["theta_flank"][0])
                sigma_flank = float(res["se"][0])                 # GLRT noise model: s.e. of the flank amplitude
                if math.isfinite(rec["flank_amplitude"]) and math.isfinite(sigma_flank):
                    rec["flank_snr"] = float(rec["flank_amplitude"] / max(sigma_flank, 1e-9))
            except (ValueError, FloatingPointError):
                pass
            if rec["max_abs_offset"] > G.MS4_MAX_DP_OFFSET_PX:
                rec["status"] = "MS4_DP_OFFSET"
            elif glrt.eta_status(rec["eta"]).startswith("MS5"):
                rec["status"] = "MS5_UNREADABLE_SNR"
            else:
                rec["status"] = "OK"
        out[m] = rec
    return out


def chunk_records(codes) -> list:
    """``(code, start, length)`` of every run of one code, cut into pieces of at most 192 rows."""
    codes = np.asarray(codes, dtype=object)
    edges = np.flatnonzero(np.r_[True, codes[1:] != codes[:-1], True])
    return [(str(codes[a]), int(s), int(min(BLOCK, b - s))) for a, b in zip(edges[:-1], edges[1:])
            for s in range(a, b, BLOCK)]


def cohort_units(measure, rows_ok, strict_complete, base, covariates, flank_snr=None) -> list:
    """96-row units of one cell: biomarkers of ``morphometry.summarise_rows`` plus the falsifier covariates. A
    unit needs 48 finite ``d_peri`` rows; its region is kept only on a complete cell without ``MS0..MS2`` rows.
    Every unit carries ``strict_complete`` and ``flank_snr`` (median over its rows of the per-row block value,
    the smaller of OM and IM; NaN when ``flank_snr`` is not given or not finite)."""
    units = []
    kappa = np.abs(measure["kappa_per_nm"][M.CURVATURE_PRIMARY_NM])
    for start in range(0, measure["n_rows"], UNIT_ROWS):
        rows = np.arange(start, min(start + UNIT_ROWS, measure["n_rows"]))
        rows = rows[rows_ok[rows]]
        if len(rows) < M.MIN_UNIT_ROWS:
            continue
        s = M.summarise_rows(measure, rows)
        if s["n_finite"] < M.MIN_UNIT_ROWS:
            continue
        unit = dict(base, unit=int(start), n_rows=s["n_finite"], d_peri_nm=s["d_peri_nm"], H_d=s["H_d"],
                    kappa_102=s["kappa_102"], region=s["region"] if strict_complete else None,
                    kappa_abs_102=float(np.nanmedian(kappa[rows])) if np.isfinite(kappa[rows]).any() else math.nan,
                    t=float(np.nanmean(measure["t"][rows])) if np.isfinite(measure["t"][rows]).any() else math.nan)
        unit.update({k: float(np.nanmin(v[rows])) if np.isfinite(v[rows]).any() else math.nan
                     for k, v in covariates.items()})
        unit["strict_complete"] = bool(strict_complete)
        unit[falsifiers.FLANK_SNR_KEY] = (float(np.nanmedian(flank_snr[rows]))
                                          if flank_snr is not None and np.isfinite(flank_snr[rows]).any() else math.nan)
        units.append(unit)
    return units


def jitter_units(stack, cell, cfg, rows_ok, strict_complete, base, kw) -> list:
    """``F4`` evidence of one cell: for each of the five ``morphometry.jitter_fields`` (+/- 2 px transverse shifts
    of both prior contours) the envelope is re-snapped with ``cfg`` and cut into the same 96-row units. Returns
    one slim unit list (``map``, ``cell``, ``region``, ``d_peri_nm``, ``H_d``) per jitter."""
    om, im = np.asarray(stack.om, np.float64), np.asarray(stack.im, np.float64)
    half = (om.shape[1] - 1) // 2 - M.JITTER_PX
    out = []
    for d_om, d_im in M.jitter_fields(len(cell), cell.closed, M.JITTER_PX, falsifiers.MIN_JITTERS):
        meas = M.measure_envelope(G._recentre(om, d_om, half)[0], G._recentre(im, d_im, half)[0],
                                  cell.xy + d_om[:, None] * cell.normal, cell.normal,
                                  cell.im_offset + d_im - d_om, cfg, **kw)
        out.append([{k: u[k] for k in ("map", "cell", "region", "d_peri_nm", "H_d")}
                    for u in cohort_units(meas, rows_ok, strict_complete, base, {})])
    return out


def cell_record(cell, image, points, owner, seams) -> dict:
    m, n = cell.searchmap, len(cell)
    part = G.row_partition(INDEX, cell, points, owner)
    duplicate = G.duplicate_rows(INDEX, cell)
    eligible = part["REST"] & ~duplicate
    blocks = G.block_layout(eligible, cell.closed)
    frame_complete = bool(cell.closed and not (part["MS0"] | part["MS1"]).any())    # reported count only
    strict_complete = bool(cell.closed and not (part["MS0"] | part["MS1"] | part["MS2"]).any())
    base ={"map": m, "cell": cell.cell_id, "tile": cell.tile, "stratum": INDEX.defocus_stratum(m),
            "media": INDEX.media[m]}
    rec = dict(base, uid=f"{m}:{cell.cell_id}", rows=n, closed=bool(cell.closed), frame_complete=frame_complete,
               strict_complete=strict_complete, eligible_rows=int(eligible.sum()), n_blocks=len(blocks),
               blocks=[], taxonomy=[], s0={}, track_m={}, continuity={}, colocalization=None)
    shared = np.full(n, "", dtype=object)
    for key in ("MS3", "MS2", "MS1", "MS0"):                      # written last = first match
        shared[part[key]] = CODES[key]
    shared[duplicate & (shared == "")] = DUPLICATE_CODE
    codes = {mem: shared.copy() for mem in MEMBRANES}
    ok_rows = {mem: np.zeros(n, bool) for mem in MEMBRANES}
    ms4_rows = {mem: np.zeros(n, bool) for mem in MEMBRANES}
    offsets = {mem: np.full(n, np.nan) for mem in MEMBRANES}
    snr = {mem: np.full(n, np.nan) for mem in MEMBRANES}
    packed = np.zeros(n, bool)
    stack = G.lwo_crop_stack(image, cell.xy, cell.normal, cell.im_offset, extra_margin=EXTRA) if blocks else None
    prior_kappa = np.abs(M.signed_curvature(cell.xy, M.CURVATURE_ROWS[M.CURVATURE_PRIMARY_NM], cell.closed))
    x, y = cell.xy.T
    covariates = {"d_edge_px": np.minimum(np.minimum(x, y), np.minimum(G.TILE_PX - 1 - x, G.TILE_PX - 1 - y)),
                  "d_quadrant_px": np.minimum(np.abs(x - S.QUAD_PX), np.abs(y - S.QUAD_PX)),
                  "d_seam_px": (np.min([G.seam_distance(cell.xy, s) for s in seams], axis=0) if seams
                                else np.full(n, np.nan))}
    near = neighbour_distance(points, owner, cell) if blocks else None
    for b in blocks:
        core = b.rows(0)
        packed[core] = True
        result = s0_block(stack, cell, b)
        for mem in MEMBRANES:
            r = result[mem]
            status = r["status"]
            codes[mem][core] = {"OK": "MS6_MEASURABLE", "DP_FAILED": "dp_failed"}.get(status, status)
            if status == "OK":
                ok_rows[mem][core] = True
                offsets[mem][core] = r["offset"]
            ms4_rows[mem][core] = status == "MS4_DP_OFFSET"
            snr[mem][core] = r.get("flank_snr", math.nan)
            item = dict(base, membrane=mem, start=int(b.start), status=status,
                        kappa_abs=float(np.nanmedian(prior_kappa[core]) / S.PIXEL_NM)
                        if np.isfinite(prior_kappa[core]).any() else math.nan,
                        ms3_dist_px=float(np.nanmin(near[core])) if np.isfinite(near[core]).any() else math.nan)
            if status in ("OK", "MS4_DP_OFFSET", "MS5_UNREADABLE_SNR"):
                item.update({k: r[k] for k in ("max_abs_offset", "edge_hit_fraction", "mean_abs_step", "eta",
                                               "flank_amplitude", "flank_snr")})
            else:
                item["exclusion"] = status
            rec["blocks"].append(item)
    both = ok_rows["OM"] & ok_rows["IM"]
    separation = -cell.im_offset + offsets["OM"] - offsets["IM"]
    for mem in MEMBRANES:
        rec["taxonomy"] += [(mem,) + c for c in chunk_records(codes[mem])]
        centre = offsets[mem] if mem == "OM" else cell.im_offset + offsets[mem]
        rec["s0"][mem] = {"pred": (cell.xy + centre[:, None] * cell.normal)[eligible].astype(np.float32),
                          "ref": cell.prior_xy(mem)[eligible].astype(np.float32),
                          "sep": np.where(both, separation, np.nan)[eligible].astype(np.float32)}
        masks = {"A1_tiling_border": np.isin(codes[mem], A1_CODES), "A2_segmentation": np.isin(codes[mem], A2_CODES)}
        c = M.support_bounded_continuity(ok_rows[mem], masks, detector_executed=False, closed=cell.closed)
        rec["continuity"][mem] = {k: c[k] for k in ("C_lo", "C_hi", "reason", "L_MS6_rows", "longest_ms6_run_rows",
                                                    "break_count", "l_min_status")}
    if packed.any():
        c = M.im_om_colocalization(ms4_rows["IM"], ms4_rows["OM"], packed, diagnostic_mode=True)
        rec["colocalization"] = dict({k: c[k] for k in ("jaccard", "p_value", "n_shifts", "null_mean", "status",
                                                        "n_support", "n_im", "n_om")},
                                     p_value_is_diagnostic_only=c.get("p_value_is_diagnostic_only", True))
    if both.sum() < M.MIN_UNIT_ROWS:
        return rec
    kw = dict(closed=cell.closed, complete=strict_complete, row_support=both)   # pole frame: strict cells only
    snr_rows = np.fmin(snr["OM"], snr["IM"])
    for cfg in CONFIGS:
        meas = M.measure_envelope(stack.om, stack.im, cell.xy, cell.normal, cell.im_offset, cfg, **kw)
        jit = M.jitter_2px_stability(stack.om, stack.im, cell.xy, cell.normal, cell.im_offset, cfg, **kw)
        kappa = meas["kappa_per_nm"]
        rec["track_m"][cfg] = {
            "n_valid": int(meas["valid"].sum()), "coverage": meas["coverage"],
            "ordering_error_fraction": meas["ordering_error_fraction"],
            "d_peri_median_nm": meas["d_peri_median_nm"], "H_d": meas["H_d"], "H_d_nm": meas["H_d_nm"],
            "anomaly_segments": meas["anomalies"]["segments"], "anomaly_threshold_nm": meas["anomalies"]["threshold_nm"],
            "anomaly_mad_nm": meas["anomalies"]["mad_nm"],
            "fringe_width_nm": {mem: meas["fringe_width"][mem]["median"] for mem in MEMBRANES},
            "fringe_width_relative_spread": {mem: meas["fringe_width"][mem]["relative_spread"] for mem in MEMBRANES},
            "kappa_abs_median_per_nm": {nm: float(np.nanmedian(np.abs(k))) if np.isfinite(k).any() else math.nan
                                        for nm, k in kappa.items()},
            "jitter": {k: jit[k] for k in ("stability_nm", "d_peri_abs_delta_p90_nm", "H_d_abs_delta_max",
                                           "kappa_102_rel_delta_median", "survival_fraction_25pct")},
            "units": cohort_units(meas, both, strict_complete, base, covariates, snr_rows),
            "jitter_units": jitter_units(stack, cell, cfg, both, strict_complete, base, kw),
            "rows": {"d_peri_nm": meas["d_peri_nm"].astype(np.float32), "t": meas["t"].astype(np.float32),
                     "kappa": {nm: k.astype(np.float32) for nm, k in kappa.items()},
                     "xy": meas["snapped_om_xy"].astype(np.float32)}}
    return rec


def tile_task(key):
    m, tile = key
    image = np.asarray(INDEX.load_tile(m, tile)[1], dtype=np.float32)
    points, owner = G.annotated_points(INDEX, m, tile)
    seams = INDEX.seams.get(m, {}).get(tile, [])
    return [cell_record(cell, image, points, owner, seams) for cell in G.build_cells(INDEX, m, tile)]


def arc_measure(image, cell, rows, shift, cfg, strict_complete):
    """``measure_envelope`` of the arc ``rows`` of one cell in one exposure (open curve, prior contour shifted by
    ``shift``). The region of each row comes from the pole frame of the whole prior contour with the snapped arc
    put in its place, so both exposures share every contour row outside the arc. Only a ``strict_complete`` cell
    (closed, no ``MS0`` / ``MS1`` / ``MS2`` row) has a pole frame, exactly as in ``cell_record``."""
    xy = cell.xy[rows] + shift
    stack = G.lwo_crop_stack(image, xy, cell.normal[rows], cell.im_offset[rows], extra_margin=EXTRA)
    meas = M.measure_envelope(stack.om, stack.im, xy, cell.normal[rows], cell.im_offset[rows], cfg, closed=False,
                              complete=False)
    whole = cell.xy.copy()
    whole[rows] = meas["snapped_om_xy"] - shift
    frame = M.polar_frame(whole, strict_complete)
    meas["region"], meas["t"] = frame["region"][rows], frame["t"][rows]
    return meas


def pair_task(i):
    pair = registration.load_tune_overlaps(INDEX)[i]
    m, earlier, later = pair.searchmap, pair.earlier_tile, pair.later_tile
    seam = next((s for s in INDEX.seams.get(m, {}).get(earlier, []) if s["neighbor_tile"] == later), None)
    if seam is None or (m, earlier) not in INDEX.annotations:
        return []
    cells = G.build_cells(INDEX, m, earlier)
    arcs = [(c, a, b) for c in cells for a, b in G.runs(G.in_overlap(c.xy, seam) & ~G.ms0_edge_mask(c.xy), 96)]
    if not arcs:
        return []
    img_t = np.asarray(INDEX.load_tile(m, earlier)[1], dtype=np.float32)
    img_f = np.asarray(INDEX.load_tile(m, later)[1], dtype=np.float32)
    out = []
    for cell, a, b in arcs:
        rows = slice(a, b)
        r = registration.register_block_views(img_t, img_f, pair, cell.xy, cell.normal, rows=rows)
        item = {"map": m, "cell": cell.cell_id, "arc": f"{m}:{cell.cell_id}:{earlier}>{later}:{a}", "rows": b - a,
                "passed_qc": bool(r.accepted), "reason": r.reason, "residual_px": math.nan, "units": {},
                "rows_valid_both": {}}
        if r.accepted:
            w = registration.measure_withheld_landmark_residual(img_t, img_f, pair.shift_t_to_f_yx, cell.xy,
                                                                rows=rows)
            item.update(residual_px=w["residual_px"], dx_est=w["dx_est"], dy_est=w["dy_est"],
                        dx_qc=r.dx_refined, dy_qc=r.dy_refined, measured=bool(w["measured"]))
            if math.isfinite(w["dx_est"]) and math.isfinite(w["dy_est"]):
                part = G.row_partition(INDEX, cell)
                strict_complete = bool(cell.closed and not (part["MS0"] | part["MS1"] | part["MS2"]).any())
                item["strict_complete"] = strict_complete
                shift = np.array([w["dx_est"], w["dy_est"]])
                for cfg in CONFIGS:
                    mt = arc_measure(img_t, cell, rows, 0.0, cfg, strict_complete)
                    mf = arc_measure(img_f, cell, rows, shift, cfg, strict_complete)
                    units = {name: M.paired_units(mt, mf, float(shift[0]), float(shift[1]), searchmap=m,
                                                  arc_id=item["arc"], unit_rows=size)
                             for name, size in UNIT_SIZES.items()}
                    for u in (u for group in units.values() for u in group):
                        u["cell"] = cell.cell_id
                    item["units"][cfg] = units
                    item["rows_valid_both"][cfg] = int((mt["valid"] & mf["valid"]).sum())
        out.append(item)
    return out


# ====================================================================== aggregation


def cell_units(arc_units) -> list:
    """One paired unit per cell: the row-weighted mean of its arc units; the region of its longest arc."""
    groups = {}
    for u in arc_units:
        groups.setdefault((u["map"], u["cell"]), []).append(u)
    out = []
    for (m, cell), group in sorted(groups.items()):
        w = np.array([u["n_rows"] for u in group], float)
        longest = max(group, key=lambda u: u["n_rows"])
        unit = {"map": m, "cell": cell, "n_rows": int(w.sum()), "region_T": longest["region_T"],
                "region_F": longest["region_F"]}
        for key in ("d_peri_T", "d_peri_F", "H_d_T", "H_d_F", "kappa_T", "kappa_F"):
            v = np.array([u[key] for u in group], float)
            ok = np.isfinite(v)
            unit[key] = float(np.average(v[ok], weights=w[ok])) if ok.any() else math.nan
        out.append(unit)
    return out


def paired_census(arcs) -> dict:
    """``evaluate_paired_morphometry`` per method, registration tier and unit size."""
    out = {}
    for cfg in CONFIGS:
        out[cfg] = {}
        for tier, limit in TIERS.items():
            used = [a for a in arcs if cfg in a["units"] and (math.isinf(limit) or (
                math.isfinite(a["residual_px"]) and round(a["residual_px"], 12) <= limit))]
            units = {name: [u for a in used for u in a["units"][cfg][name]] for name in UNIT_SIZES}
            units["cell"] = cell_units(units["arc"])
            out[cfg][tier] = {"n_arcs": len(used), "n_maps": len({a["map"] for a in used}),
                              "rows_valid_both": sum(a["rows_valid_both"][cfg] for a in used),
                              "rows_paired": sum(u["n_rows"] for u in units["arc"]),
                              "by_unit": {name: M.evaluate_paired_morphometry(units[name])
                                          for name in ("arc", "cell", "block_192", "segment_48")},
                              "arc_units": units["arc"]}
    return out


def select_e2(census, jitter) -> dict:
    """Rank-sum selection of one ``E2`` method on ``(MAE_pair, rank_correlation, jitter_2px_stability)``: lower
    paired MAE, higher rank correlation and a smaller jitter response are better; a missing value ranks last.
    Ties go to the lower paired MAE, then to the lower method id."""
    table = {}
    for cfg in CONFIGS:
        sel = census[cfg][SELECTION_TIER]["by_unit"][SELECTION_UNIT]["selection"]
        table[cfg] = {"MAE_pair": sel["MAE_pair"], "rank_correlation": sel["rank_correlation"],
                      "jitter_2px_stability": jitter[cfg]}
    total = np.zeros(len(CONFIGS))
    for key, sign in (("MAE_pair", 1.0), ("rank_correlation", -1.0), ("jitter_2px_stability", 1.0)):
        v = np.array([table[c][key] for c in CONFIGS], float)
        rank = rankdata(np.where(np.isfinite(v), sign * v, np.inf), method="min")
        for c, r in zip(CONFIGS, rank):
            table[c][f"rank_{key}"] = int(r)
        total += rank
    for c, r in zip(CONFIGS, total):
        table[c]["rank_sum"] = int(r)
    best = min(CONFIGS, key=lambda c: (table[c]["rank_sum"], table[c]["MAE_pair"]
                                       if math.isfinite(table[c]["MAE_pair"]) else math.inf, c))
    return {"selected": best, "select_on": list(M.E2_SELECT_ON), "tier": SELECTION_TIER, "unit": SELECTION_UNIT,
            "rule": "smallest sum of ranks; ties to the lower paired MAE, then the lower id", "table": table,
            "note": "the selected method was chosen on these same tune pairs; its repeatability is selection-biased"}


def bootstrap_effect(per_map, seed) -> dict:
    """SearchMap-level bootstrap (maps resampled, never cells) of the mean polar minus lateral difference."""
    v = np.array(list(per_map.values()), float)
    if len(v) < 3:
        return {"n_maps": int(len(v)), "ci95": None, "method": "SearchMap-level bootstrap"}
    draws = np.random.default_rng(seed).choice(v, size=(N_BOOTSTRAP, len(v)), replace=True).mean(axis=1)
    return {"n_maps": int(len(v)), "ci95": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))],
            "method": f"SearchMap-level bootstrap, {N_BOOTSTRAP} resamples of maps, percentile interval"}


def cohort_summary(cells, cfg) -> dict:
    rows = [c["track_m"][cfg] for c in cells if cfg in c["track_m"]]
    maps = {c["map"] for c in cells if cfg in c["track_m"]}
    segments = [s for r in rows for s in r["anomaly_segments"]]
    cell_d = np.array([r["d_peri_median_nm"] for r in rows], float)
    cell_d = cell_d[np.isfinite(cell_d)]
    k102 = [r["kappa_abs_median_per_nm"][M.CURVATURE_PRIMARY_NM] for r in rows]
    return {"n_cells": len(rows), "n_maps": len(maps), "n_valid_rows": sum(r["n_valid"] for r in rows),
            "n_units": sum(len(r["units"]) for r in rows), "d_peri_median_nm": med(cell_d),
            "d_peri_cell_iqr_nm": [float(q) for q in np.percentile(cell_d, [25, 75])] if len(cell_d) else None,
            "H_d_median": med(r["H_d"] for r in rows), "H_d_nm_median": med(r["H_d_nm"] for r in rows),
            "coverage_median": med(r["coverage"] for r in rows),
            "ordering_error_fraction_median": med(r["ordering_error_fraction"] for r in rows),
            "fringe_width": {"label": M.LABEL_FRINGE_WIDTH,
                             "median_nm": {m: med(r["fringe_width_nm"][m] for r in rows) for m in MEMBRANES},
                             "relative_spread_median": {m: med(r["fringe_width_relative_spread"][m] for r in rows)
                                                        for m in MEMBRANES}},
            "kappa_abs_median_per_nm": {str(nm): med(r["kappa_abs_median_per_nm"][nm] for r in rows)
                                        for nm in M.CURVATURE_ROWS},
            "kappa_sensitivity_rank_correlation_with_102nm": {
                str(nm): rank_corr(k102, [r["kappa_abs_median_per_nm"][nm] for r in rows])
                for nm in M.CURVATURE_SENSITIVITY_NM},
            "anomalies": {"rule": f"d_peri > cell median + {M.ANOMALY_K_MAD:g} MAD over >= {M.ANOMALY_MIN_ROWS} rows "
                                  "(51 nm)", "n_segments": len(segments),
                          "n_cells_with_segment": sum(bool(r["anomaly_segments"]) for r in rows),
                          "length_nm_median": med(s["length_nm"] for s in segments),
                          "max_excess_nm_median": med(s["max_excess_nm"] for s in segments)},
            "jitter_2px": {k: med(r["jitter"][k] for r in rows) for k in
                           ("stability_nm", "d_peri_abs_delta_p90_nm", "H_d_abs_delta_max",
                            "kappa_102_rel_delta_median", "survival_fraction_25pct")}}


def s0_metrics(cells, membranes, maps=None) -> dict:
    """``compute_s0_boundary_metrics`` of the classical ``S0`` curves of ``membranes`` on ``maps`` (default all)."""
    return M.compute_s0_boundary_metrics([
        {"pred_xy": c["s0"][m]["pred"], "ref_xy": c["s0"][m]["ref"], "separation_px": c["s0"][m]["sep"]}
        for c in cells if maps is None or c["map"] in maps for m in membranes if len(c["s0"][m]["ref"])])


def s0_summary(cells, eval_subsets=None) -> dict:
    """Pooled ``S0`` record and trigger, plus ``per_map`` and, for each named SearchMap subset of
    ``eval_subsets`` (the eval maps of a Track S rung), the same metrics pooled over exactly those maps, so that a
    learned arm scored on a subset can be compared with ``S0`` on the same maps."""
    strata = (("pooled", MEMBRANES), ("OM", ("OM",)), ("IM", ("IM",)))
    present = sorted({c["map"] for c in cells if any(len(c["s0"][m]["ref"]) for m in MEMBRANES)})
    extra = {"per_map": {m: {name: s0_metrics(cells, mems, {m}) for name, mems in strata} for m in present},
             "matched_eval_subsets": {
                 name: dict({n: {"metrics": s0_metrics(cells, mems, set(maps))} for n, mems in strata},
                            maps=sorted(maps))
                 for name, maps in (eval_subsets or {}).items() if maps and set(maps) <= set(present)}}
    return dict(_s0_pooled(cells), **extra)


def _s0_pooled(cells) -> dict:
    out = {"label": TAG, "definition": "coupled cut DP (b = 24, search +/- 8 px) on the packed 192-row blocks; a row "
           "is covered when its block passes the M1 first-match status; reference = annotated prior contour",
           "reference_caveat": "against the prior contour the displacement is bounded by the DP search range, so "
                               "BF1 and displacement measure agreement with the annotation, not accuracy"}
    for name, membranes in (("pooled", MEMBRANES), ("OM", ("OM",)), ("IM", ("IM",))):
        curves = [{"pred_xy": c["s0"][m]["pred"], "ref_xy": c["s0"][m]["ref"], "separation_px": c["s0"][m]["sep"]}
                  for c in cells for m in membranes if len(c["s0"][m]["ref"])]
        metrics = M.compute_s0_boundary_metrics(curves)
        out[name] = {"metrics": metrics, "trigger": M.evaluate_s0_trigger(metrics)}
    pooled = out["pooled"]["trigger"]
    out["g3_track_s_triggered"] = bool(pooled["valid"] and pooled["frozen_gate_launch"])
    out["g3_track_s_trigger_reasons"] = [r for r in pooled["reasons"] if r != "border_closures>0"]
    out["trigger_record"] = "pooled over both membranes (frozen four-criterion launch rule)"
    out["gpu_h_spent"] = 0
    return out


def ms4_summary(blocks, m1_survival) -> dict:
    out = {"label": TAG, "pooled": M.ms4_autopsy(blocks), "dp_rows_read_per_block": 2 * (FLANK - S.MARGIN_B_V2),
           "block_rows_with_flanks": BLOCK + 2 * FLANK, "covariates": list(M.MS4_COVARIATES),
           "note": "Descriptive ranking of associations with abs(dp_offset) > 6 px; it does not identify a cause. "
                   "The cut DP reads only the rows outside H = core (+) 24 (2 x 8 rows per block) and crosses H "
                   "on a straight line, so one off-prior end segment moves the whole block."}
    for m in MEMBRANES:
        mine = [b for b in blocks if b["membrane"] == m]
        out[m] = M.ms4_autopsy(mine)
        out[m]["status_counts"] = dict(Counter(b["status"] for b in mine))
        out[m]["max_abs_offset_histogram"] = dict(sorted(Counter(
            b["max_abs_offset"] for b in mine if "max_abs_offset" in b).items()))
        if m1_survival:
            out[m]["m1_v3_status_counts"] = m1_survival[m]["attrition_by_reason"]
            out[m]["matches_m1_v3"] = out[m]["status_counts"] == m1_survival[m]["attrition_by_reason"]
    status = {}
    for b in blocks:
        status.setdefault((b["map"], b["cell"], b["start"]), {})[b["membrane"]] = b["status"] == "MS4_DP_OFFSET"
    out["cross_tab_om_im"] = {f"OM_{'ms4' if a else 'other'}__IM_{'ms4' if b else 'other'}":
                              sum(v.get("OM") is a and v.get("IM") is b for v in status.values())
                              for a in (True, False) for b in (True, False)}
    return out


def taxonomy_summary(cells) -> dict:
    records = [{"id": f"{c['uid']}|{m}|{start}", "exclusions": [code] if code else [], "length_rows": length,
                "split_tag": SPLIT_TAG, "map": c["map"], "tile": c["tile"], "cell": c["cell"], "membrane": m,
                "start_row": start} for c in cells for m, code, start, length in c["taxonomy"]]
    result = taxonomy.classify_rows_and_blocks(records, geometry_only=True)
    atlas = taxonomy.extract_atlas_exemplars(records, result)
    total = sum(result["rows_by_class"].values())
    expected = 2 * sum(c["rows"] for c in cells)
    return {"label": TAG, "geometry_only": True, "reason_geometry_only": "no detector was executed (both membranes "
            "retired at G1a in M1), so only A1, A2 and A5 can be populated", "n_records": result["n"],
            "counts": result["counts"], "rows_by_class": result["rows_by_class"], "populated": result["populated"],
            "row_fractions": {k: v / total if total else math.nan for k, v in result["rows_by_class"].items()},
            "rows_total": total, "rows_expected": expected,
            "exhaustive": bool(result["exhaustive"] and total == expected),
            "reasons": dict(Counter(a["reason"] for a in result["assignments"])),
            "style": taxonomy.ARTEFACT_STYLE, "atlas": atlas}


def continuity_summary(cells) -> dict:
    out = {"label": TAG, "wording": M.LABEL_CONTINUITY, "detector_executed": False}
    for m in MEMBRANES:
        items = [c["continuity"][m] for c in cells]
        out[m] = {"n_cells": len(items), "n_with_bounds": sum(i["C_lo"] is not None for i in items),
                  "reasons": dict(Counter(str(i["reason"]) for i in items)),
                  "n_cells_with_192_row_ms6_block": sum(i["longest_ms6_run_rows"] >= BLOCK for i in items),
                  "break_count": None, "l_min_status": "L_min unresolved", "C_lo": None, "C_hi": None}
    return out


def colocalization_summary(cells) -> dict:
    items = [c["colocalization"] for c in cells if c["colocalization"]]
    scored = [i for i in items if i["jaccard"] is not None]
    tested = [i for i in scored if i["p_value"] is not None]
    return {"label": TAG, "break_colocalization": {"status": "NA_NO_EXECUTED_DETECTOR", "jaccard": None},
            "geometry_exclusion": {
                "definition": "rows of MS4-excluded blocks of IM against OM on the packed-block rows of one cell; "
                              "circular-shift null along the supported rows (all shifts, at most 9999)",
                "caveat": "both paths come from one coupled DP per block, so this overlap describes the "
                          "exclusion rule and carries no biological reading",
                "p_value_use": "diagnostic_mode of morphometry.im_om_colocalization: no detector is qualified, so "
                               "the p-values are diagnostic only and support no inference",
                "p_value_is_diagnostic_only": True, "n_cells": len(items), "n_cells_scored": len(scored),
                "jaccard_median": med(i["jaccard"] for i in scored),
                "null_mean_median": med(i["null_mean"] for i in scored), "n_cells_tested": len(tested),
                "n_cells_p_le_0.05": sum(i["p_value"] <= 0.05 for i in tested)}}


def pick_cell(cells, cfg):
    """Figure cell: among ``strict_complete`` cells (closed, no ``MS0`` / ``MS1`` / ``MS2`` row; the rule of
    ``cell_record`` and ``pair_task``), one with an anomaly segment if there is one, then the most valid rows,
    then the smallest id. Without any such cell a measured cell is shown and the figure records
    ``strict_complete = false`` (it has no pole frame)."""
    pool = [c for c in cells if cfg in c["track_m"]]
    pool = [c for c in pool if c["strict_complete"] is True] or pool
    return min(pool, key=lambda c: (not c["track_m"][cfg]["anomaly_segments"], -c["track_m"][cfg]["n_valid"],
                                    c["uid"])) if pool else None


def track_s_eval_subsets() -> dict:
    """Eval SearchMaps of the Track S rungs from the tracked split (``R1``: folds 0-1; ``R2``: folds 0-4); empty
    when the split file is absent."""
    if not SPLIT.is_file():
        return {}
    folds = json.loads(SPLIT.read_text()).get("folds") or []
    return {rung: sorted({m for k in ks if k < len(folds) for m in folds[k]["eval"]})
            for rung, ks in (("R1", (0, 1)), ("R2", (0, 1, 2, 3, 4)))}


def jitter_primary_effects(cells, cfg) -> dict:
    """``F4`` input: for each of the five jitters, the SearchMap-level polar minus lateral effect
    (``falsifiers.primary_effect``, the estimator of the primary effect) of ``d_peri_nm`` and ``H_d`` on the
    re-snapped units of ``jitter_units``. A non-finite effect is kept (as ``None`` in JSON) and is not counted by
    ``F4``, which then stays ``unresolved``."""
    out = {b: [] for b in falsifiers.BIOMARKERS}
    for j in range(falsifiers.MIN_JITTERS):
        table = falsifiers._as_table([u for c in cells if cfg in c["track_m"]
                                      for u in c["track_m"][cfg]["jitter_units"][j]])
        for b in falsifiers.BIOMARKERS:
            e = falsifiers.primary_effect(table, b)
            out[b].append({"jitter": j, "effect": e["effect"], "se_map": e["se_map"], "n_maps": e["n_maps"],
                           "n_units": len(table.units)})
    return out


def figures(out: Path, cells, cfg, cohort, falsifier, effects) -> dict:
    folder = out / "figures_data"
    folder.mkdir()
    cell = pick_cell(cells, cfg)
    if cell is None:
        return {}
    tm = cell["track_m"][cfg]
    rows = tm["rows"]
    head = {"split_tag": SPLIT_TAG, "label": TAG, "config": cfg, "map": cell["map"], "tile": cell["tile"],
            "cell": cell["cell"], "pixel_nm": S.PIXEL_NM, "closed": cell["closed"], "n_rows": cell["rows"],
            "strict_complete": cell["strict_complete"],
            "units": "nm on all spatial axes", "s_nm": np.round(np.arange(cell["rows"]) * S.PIXEL_NM, 2)}
    d = np.asarray(rows["d_peri_nm"], float)
    write_json(folder / "fig3b_dperi_track.json", dict(
        head, figure="fig3b_dperi_track", title="IM-OM fringe-centre separation track",
        axis_labels={"x": "arc position s (nm)", "y": M.LABEL_SEPARATION},
        d_peri_nm=np.round(d, 3), om_xy_px=np.round(np.asarray(rows["xy"], float), 2),
        median_nm=tm["d_peri_median_nm"], mad_nm=tm["anomaly_mad_nm"], threshold_nm=tm["anomaly_threshold_nm"],
        anomaly_rule=cohort["anomalies"]["rule"], anomaly_segments=tm["anomaly_segments"],
        H_d=tm["H_d"], H_d_label=M.LABEL_H_D, fringe_width_label=M.LABEL_FRINGE_WIDTH,
        fringe_width_median_nm=tm["fringe_width_nm"], cohort_anomalies=cohort["anomalies"],
        support="rows of packed blocks whose OM and IM both pass the classical S0 status; null elsewhere"))
    t = np.asarray(rows["t"], float)
    write_json(folder / "fig3c_curvature_polar.json", dict(
        head, figure="fig3c_curvature_polar", title="102 nm curvature & polar/lateral frame",
        axis_labels={"x": "arc position s (nm)", "y": "signed curvature at 102 nm (1/nm)"},
        kappa_102nm_per_nm=np.round(np.asarray(rows["kappa"][M.CURVATURE_PRIMARY_NM], float), 6),
        kappa_sensitivity_per_nm={str(nm): np.round(np.asarray(rows["kappa"][nm], float), 6)
                                  for nm in M.CURVATURE_SENSITIVITY_NM},
        sensitivity_note="51 / 204 nm are sensitivity checks only; 102 nm is the fixed primary window",
        t=np.round(t, 4), polar_rule="t <= 0.20 or t >= 0.80 on a closed cell without MS0 / MS1 / MS2 rows",
        polar=[bool(v <= M.POLAR_FRACTION or v >= 1.0 - M.POLAR_FRACTION) if math.isfinite(v) else None for v in t],
        inset={"comparison": "polar minus lateral, mean over SearchMaps of the within-map difference of unit medians",
               "error_bars": "SearchMap-level bootstrap (maps resampled, never cells), 95% percentile interval",
               "biomarkers": effects},
        confound_checks=falsifier["confound_checks"]))
    return {"fig3b_dperi_track": "figures_data/fig3b_dperi_track.json",
            "fig3c_curvature_polar": "figures_data/fig3c_curvature_polar.json",
            "cell": cell["uid"], "split_tag": SPLIT_TAG}


def run(args, out: Path, data_root: Path) -> dict:
    maps = [SMOKE_MAP] if args.smoke else sorted(S.TUNE_IDS)
    falsifiers.check_tune_scope(maps)
    index = G.TuneIndex(data_root, maps=maps)
    index.assert_tune_only()
    tiles = sorted(index.annotations)
    pairs = registration.load_tune_overlaps(index)
    registration.assert_tune_pairs(pairs, maps)
    ctx = mp.get_context("forkserver")
    with ctx.Pool(args.workers, initializer=init_worker, initargs=(str(data_root), maps)) as pool:
        pair_async = pool.map_async(pair_task, range(len(pairs)), chunksize=1)
        cells = [c for part in pool.imap_unordered(tile_task, tiles, chunksize=1) for c in part]
        arcs = [a for part in pair_async.get() for a in part]
    cells.sort(key=lambda c: c["uid"])
    arcs.sort(key=lambda a: a["arc"])
    passing = [a for a in arcs if a["passed_qc"]]
    blocks = [b for c in cells for b in c["blocks"]]
    m1 = json.loads(M1_SUMMARY.read_text()).get("survival") if M1_SUMMARY.is_file() and not args.smoke else None

    census = paired_census(passing)
    jitter = {cfg: med(c["track_m"][cfg]["jitter"]["stability_nm"] for c in cells if cfg in c["track_m"])
              for cfg in CONFIGS}
    selection = select_e2(census, jitter)
    cfg = selection["selected"]
    cohorts = {c: cohort_summary(cells, c) for c in CONFIGS}
    units = [u for c in cells if cfg in c["track_m"] for u in c["track_m"][cfg]["units"]]
    arc_units = census[cfg][SELECTION_TIER]["arc_units"]
    jitter_effects = jitter_primary_effects(cells, cfg)
    falsifier = falsifiers.run_falsifiers(units, arc_units, jitter_effects=jitter_effects, require_tune=True)
    kappa_effect = falsifiers.run_falsifiers(units, arc_units, biomarkers=("kappa_abs_102",))["primary_effects"]
    effects = {}
    for i, (key, e) in enumerate({**falsifier["primary_effects"], **kappa_effect}.items()):
        effects[key] = {"effect": e["effect"], "se_map": e["se_map"], "n_maps": e["n_maps"], "per_map": e["per_map"],
                        "evaluable": e["evaluable"], "bootstrap": bootstrap_effect(e["per_map"], [args.seed, i]),
                        "min_detectable_effect_2se": (2.0 * e["se_map"] if math.isfinite(e["se_map"])
                                                      else math.nan)}
    for c in CONFIGS:                                            # the unit lists are not part of the summary
        for tier in census[c].values():
            tier.pop("arc_units")
    primary = {tier: census[cfg][tier]["by_unit"]["arc"] for tier in TIERS}
    summary = {
        "schema": "tb_1_19_m3_morph_summary_v1", "label": TAG, "split": "tune dev_fold 0-1", "split_tag": SPLIT_TAG,
        "stage": "m3_step1", "smoke": bool(args.smoke), "maps": maps, "pixel_nm": S.PIXEL_NM, "gpu_h": 0,
        "tiles_read": len(tiles), "cells_built": len(cells), "blocks_packed": len(blocks) // 2,
        "cells_measured": cohorts[cfg]["n_cells"],
        "cells_complete": {"closed_without_ms0_ms1": sum(c["frame_complete"] for c in cells),
                           "also_without_ms2": sum(c["strict_complete"] for c in cells)},
        "e2": {"label": TAG, "configs": M.E2_CONFIGS, "selection": selection, "cohort_by_config": cohorts,
               "curvature_primary_nm": M.CURVATURE_PRIMARY_NM,
               "curvature_sensitivity_nm": list(M.CURVATURE_SENSITIVITY_NM),
               "support": "rows of packed 192-row blocks whose OM and IM both pass the classical S0 status"},
        "morphometry": {"label": TAG, "config": cfg, "cohort": cohorts[cfg],
                        "labels": {"separation": M.LABEL_SEPARATION, "fringe_width": M.LABEL_FRINGE_WIDTH,
                                   "H_d": M.LABEL_H_D, "continuity": M.LABEL_CONTINUITY},
                        "polar_vs_lateral": {
                            "label": TAG, "rule": "polar iff t <= 0.20 or t >= 0.80; complete cells without "
                            "MS0..MS2 rows only", "unit": f"{UNIT_ROWS}-row segments ({UNIT_ROWS * S.PIXEL_NM:.0f} nm)"
                            ", summarised per SearchMap first",
                            "n_units_by_region": dict(Counter(str(u["region"]) for u in units)), "effects": effects,
                            "null_primary_convention": {
                                "rule": "not_evaluable_null_primary if |effect| <= 2 * se_map",
                                "status": "dated conservative reporting convention (2026-12-16; not an originally "
                                          "frozen roadmap section 259-265 criterion)",
                                "se_clustering": "SearchMap-clustered standard error across maps with >= 3 polar "
                                                 "and >= 3 lateral units",
                                "kappa_sanity_limit": "rod poles physically have higher curvature than lateral "
                                                      "walls; a null kappa@102nm polar-vs-lateral contrast is "
                                                      "reported as a measurement/support sanity limit"}},
                        "colocalization": colocalization_summary(cells),
                        "continuity": continuity_summary(cells)},
        "paired_census": {
            "label": TAG, "criteria": dict(M.G3_MORPHOMETRY),
            "tiers": {k: (v if math.isfinite(v) else None) for k, v in TIERS.items()},
            "tier_definition": "withheld-landmark residual of the arc (px); all_both_view_qc = every arc that "
                               "passes the both-view ribbon QC",
            "registration": "each arc is registered by (dx_est, dy_est) of "
                            "registration.measure_withheld_landmark_residual (estimation pixels of that arc)",
            "design": {"shared_prior_contour": True, "note": "both exposures are sampled along the annotated "
                       "contour of the earlier exposure and snapped independently; rows whose snapped OM "
                       "positions differ by more than 2 px are not paired, and the polar / lateral label of both "
                       "exposures comes from one contour, so that agreement is not an independent check"},
            "arcs_tested": len(arcs), "arcs_passing_qc": len(passing),
            "arcs_by_tier": {t: census[cfg][t]["n_arcs"] for t in TIERS},
            "primary_unit": "arc", "non_independent_units": ["block_192", "segment_48"],
            "by_config": census, "selected_config": cfg,
            "selected_by_tier": {t: {"n_arcs": census[cfg][t]["n_arcs"], "n_maps": census[cfg][t]["n_maps"],
                                     "floor_met": primary[t]["floor_met"], "statuses": primary[t]["statuses"],
                                     "g3_morphometry_pass": primary[t]["g3_morphometry_pass"],
                                     "claim_level_if_this_tier_governs": "L2" if primary[t]["l2_morphometry_pass"]
                                     else "L1"} for t in TIERS},
            "governing_tier": "not chosen by this run",
            "m1_registration_rule3": "FAILED (withheld-landmark median above 2 px)",
            "d_peri_repeatability_label": D_PERI_RULE3_LABEL,
            "d_peri_repeatability_note": "the per-tier d_peri status below is the computed comparison with the "
                                         "frozen bounds; with registration rule 3 failed it is descriptive only"},
        "s0": s0_summary(cells, track_s_eval_subsets()),
        "ms4_autopsy": ms4_summary(blocks, m1),
        "falsifiers": dict(falsifier, n_pairs_f6=len(arc_units), jitter_effects={
            "config": cfg, "n_jitters": falsifiers.MIN_JITTERS, "amplitude_px": M.JITTER_PX,
            "definition": "per jitter: both prior contours shifted by the morphometry.jitter_fields field, the "
                          "envelope re-snapped with the selected config, then the SearchMap-level polar minus "
                          "lateral effect on the 96-row units of closed cells without MS0 / MS1 / MS2 rows",
            "effects": jitter_effects}),
        "unit_covariates": {
            "flank_snr": "flank amplitude over its GLRT standard error per packed block; per row the smaller of "
                         "OM and IM; per unit the median over its rows",
            "n_units_with_finite_flank_snr": sum(math.isfinite(u[falsifiers.FLANK_SNR_KEY]) for u in units),
            "n_units_strict_complete": sum(u["strict_complete"] for u in units), "n_units": len(units)},
        "supersedes": {"run": SUPERSEDED_RUN, "basis": "B-10", "note": "the earlier folder is kept unedited for "
                       "audit and is not an input of any later step"},
        "taxonomy": taxonomy_summary(cells),
    }
    summary["g3_track_s_triggered"] = summary["s0"]["g3_track_s_triggered"]
    summary["figures"] = figures(out, cells, cfg, cohorts[cfg], falsifier, effects)
    return summary


# ====================================================================== NOTES.md (rendered from the two records)


def fmt(value, digits: int = 3) -> str:
    if value is None:
        return "NA"
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, int):
        return str(value)
    return f"{value:.{digits}f}"


def brief(value, digits: int = 4, depth: int = 0):
    """Compact copy of a diagnostic record for ``NOTES.md``: floats rounded, per-map tables and long lists
    replaced by their length, nesting cut at four levels. The full record stays in the summary JSON."""
    if isinstance(value, dict):
        if depth >= 4:
            return f"<{len(value)} keys>"
        return {k: (f"<{len(v)} maps>" if k == "per_map" and isinstance(v, dict) else brief(v, digits, depth + 1))
                for k, v in value.items()}
    if isinstance(value, list):
        return [brief(v, digits, depth + 1) for v in value] if len(value) <= 6 else f"<{len(value)} items>"
    if isinstance(value, float):
        return round(value, digits)
    return value


def render_notes(summary: dict, record: dict) -> str:
    s, e2, cen = summary, summary["e2"], summary["paired_census"]
    cfg, crit = cen["selected_config"], cen["criteria"]
    cohort, s0, ms4, fal, tax = s["morphometry"]["cohort"], s["s0"], s["ms4_autopsy"], s["falsifiers"], s["taxonomy"]
    probes = record["firewall_selftest"]["probes"]
    iqr = cohort["d_peri_cell_iqr_nm"] or [None, None]
    lines = [
        f"# M3 step 1, Track M morphometry: tune `dev_fold 0-1`, {len(s['maps'])} SearchMap(s)" +
        (" (SMOKE RUN)" if s["smoke"] else ""), "",
        f"**Every number below is `{s['label']}` (split tag `{s['split_tag']}`; locked and sealed SearchMaps never "
        "opened).** This file is rendered by `render_notes` from `m3_morph_summary.json` and `run_record.json`.", "",
        "## Run", "",
        f"- Command: `{record['command']}`",
        f"- `git_head = {record['git_head']}`, `wall_s = {fmt(record['wall_s'], 1)}`, `workers = {record['workers']}` "
        f"(`{record['start_method']}`, {record['threads_per_worker']} thread per worker), seed `{record['seed']}`, "
        f"**`{record['gpu_h']} GPU-h`**.",
        f"- Firewall `{record['firewall_selftest']['mode']}`, locked `{fmt(record['firewall_selftest']['locked'])}`, "
        f"{sum(v == 'DENIED' for v in probes.values())}/{len(probes)} probes `DENIED`.",
        f"- Read: `{s['tiles_read']}` annotated tiles, `{s['cells_built']}` cells, `{s['blocks_packed']}` packed "
        f"blocks; `{s['cells_measured']}` cells measured; complete cells: "
        f"`{s['cells_complete']['closed_without_ms0_ms1']}` closed without `MS0`/`MS1` rows, "
        f"`{s['cells_complete']['also_without_ms2']}` also without `MS2` rows. Only the latter cells have a pole "
        "frame, in the cohort, in the paired arcs and in the figure cell.",
        f"- This run supersedes `{s['supersedes']['run']}` under `{s['supersedes']['basis']}`; "
        f"{s['supersedes']['note']}.", "",
        "## Headline", "",
        f"- `g3_track_s_triggered = {fmt(s['g3_track_s_triggered'])}` (reasons: "
        f"`{', '.join(s0['g3_track_s_trigger_reasons']) or 'none'}`). This run spent `0` GPU-h either way.",
        f"- `E2` selection: **`{cfg}`** ({e2['configs'][cfg]['correspondence']}, sub-pixel "
        f"{e2['configs'][cfg]['subpixel']}), chosen on the tune pairs it is then scored on.",
    ]
    for tier, t in cen["selected_by_tier"].items():
        lines.append(f"- Paired census `{tier}` (arc units): `{t['n_arcs']}` arcs over `{t['n_maps']}` maps, floor "
                     f"met `{fmt(t['floor_met'])}`, `g3_morphometry_pass = {fmt(t['g3_morphometry_pass'])}` -> "
                     f"`{t['claim_level_if_this_tier_governs']}` if this tier governs.")
    lines += [f"- Governing tier: {cen['governing_tier']}. M1 registration rule 3: {cen['m1_registration_rule3']}.",
              f"- `d_peri` paired repeatability: **`{cen['d_peri_repeatability_label']}`**. The per-tier lines above "
              "and the `d_peri` column of section 2 show the computed comparison with the frozen bounds; no tier "
              "of this run raises the level above `L1`.", "",
              "## 1. `E2` candidates `M20..M23`", "",
              f"Support: {e2['support']}. Selection tier `{e2['selection']['tier']}`, unit "
              f"`{e2['selection']['unit']}`; rule: {e2['selection']['rule']}.", "",
              "| config | paired MAE (nm) | rank correlation | jitter 2 px response, median (nm) | jitter 2 px "
              "response, P90 (nm) | rank sum | cells | median `d_peri` (nm) | median `H_d` |",
              "|---|---|---|---|---|---|---|---|---|"]
    for c, row in e2["selection"]["table"].items():
        co = e2["cohort_by_config"][c]
        lines.append(f"| `{c}`{' (selected)' if c == cfg else ''} | {fmt(row['MAE_pair'])} | "
                     f"{fmt(row['rank_correlation'])} | {fmt(row['jitter_2px_stability'])} | "
                     f"{fmt(co['jitter_2px']['d_peri_abs_delta_p90_nm'], 2)} | {row['rank_sum']} | "
                     f"{co['n_cells']} | {fmt(co['d_peri_median_nm'], 2)} | {fmt(co['H_d_median'])} |")
    an, fw, pl = cohort["anomalies"], cohort["fringe_width"], s["morphometry"]["polar_vs_lateral"]
    lines += ["", f"### Cohort with `{cfg}`", "",
              f"- {s['morphometry']['labels']['separation']}: median of cell medians "
              f"`{fmt(cohort['d_peri_median_nm'], 2)}` (cell IQR `{fmt(iqr[0], 2)}` to `{fmt(iqr[1], 2)}`), "
              f"`{cohort['n_cells']}` cells, `{cohort['n_maps']}` maps, `{cohort['n_valid_rows']}` rows.",
              f"- `H_d` ({s['morphometry']['labels']['H_d']}): median `{fmt(cohort['H_d_median'])}`.",
              f"- {fw['label']}: OM `{fmt(fw['median_nm']['OM'], 2)}` nm, IM `{fmt(fw['median_nm']['IM'], 2)}` nm. It "
              "describes the imaged fringe and is not a measurement of the membrane.",
              "- Median `abs(kappa)` (1/nm): " + ", ".join(
                  f"`{fmt(v, 5)}` at {nm} nm" for nm, v in cohort["kappa_abs_median_per_nm"].items()) +
              "; rank correlation of cell medians with the 102 nm value: " + ", ".join(
                  f"`{fmt(v)}` ({nm} nm)" for nm, v in
                  cohort["kappa_sensitivity_rank_correlation_with_102nm"].items()) +
              " (51 / 204 nm are sensitivity checks only).",
              f"- Anomaly segments ({an['rule']}): `{an['n_segments']}` segments in `{an['n_cells_with_segment']}` "
              f"cells; median length `{fmt(an['length_nm_median'], 1)}` nm.",
              f"- Contour jitter of 2 px: median response `{fmt(cohort['jitter_2px']['stability_nm'])}` nm, **P90 "
              f"`{fmt(cohort['jitter_2px']['d_peri_abs_delta_p90_nm'], 2)}` nm**, share of jitters keeping the median "
              f"within 25% `{fmt(cohort['jitter_2px']['survival_fraction_25pct'])}`. The centre search is on "
              "whole pixels, so the median is 0 whenever more than half of the rows return to the same centre; "
              "the P90 is the size of the response on the rows that do not, and the two are read together.", "",
              f"### Polar against lateral ({pl['rule']})", "",
              f"Units: {pl['unit']}; by region `{json.dumps(pl['n_units_by_region'], sort_keys=True)}`.", "",
              "| biomarker | polar minus lateral | map SE | min detectable (2 SE) | maps | "
              "95% interval (map bootstrap) | beyond 2 SE |",
              "|---|---|---|---|---|---|---|"]
    for key, e in pl["effects"].items():
        ci = e["bootstrap"]["ci95"]
        interval = "NA" if not ci else f"{fmt(ci[0], 5)} to {fmt(ci[1], 5)}"
        lines.append(f"| `{key}` | {fmt(e['effect'], 5)} | {fmt(e['se_map'], 5)} | "
                     f"{fmt(e['min_detectable_effect_2se'], 5)} | {e['n_maps']} | {interval} | "
                     f"{fmt(e['evaluable'])} |")
    conv = pl["null_primary_convention"]
    lines += ["", f"The map SE (`se_map`) is a {conv['se_clustering']}. The 2-SE rule (`{conv['rule']}`) is a "
              f"{conv['status']}."]
    kap = next((e for key, e in pl["effects"].items() if "kappa" in key), None)
    if kap is not None:
        limit = conv["kappa_sanity_limit"]
        lines += ["", f"`kappa@102nm` polar-vs-lateral contrast: effect `{fmt(kap['effect'], 5)}` against "
                  f"`2 * se_map` = `{fmt(kap['min_detectable_effect_2se'], 5)}` (beyond 2 SE "
                  f"`{fmt(kap['evaluable'])}`). {limit[0].upper()}{limit[1:]}."]
    co, cont = s["morphometry"]["colocalization"], s["morphometry"]["continuity"]
    ge = co["geometry_exclusion"]
    lines += ["", f"- IM-OM break co-localization: `{co['break_colocalization']['status']}`.",
              f"- Geometry-exclusion overlap (descriptive): median Jaccard `{fmt(ge['jaccard_median'])}` against a "
              f"shift-null mean of `{fmt(ge['null_mean_median'])}` over `{ge['n_cells_scored']}` cells; "
              f"`{ge['n_cells_p_le_0.05']}` of `{ge['n_cells_tested']}` tested cells have a diagnostic-only "
              f"shift-null p `<= 0.05` ({ge['p_value_use']}); {ge['caveat']}.",
              f"- Support-bounded continuity `[C_lo, C_hi]`: `null` for every cell (OM reasons "
              f"`{json.dumps(cont['OM']['reasons'], sort_keys=True)}`); `{cont['OM']['l_min_status']}`, break count "
              "not reported.", "",
              "## 2. Paired-unit repeatability census", "",
              f"Frozen floor and bounds: `>= {crit['min_paired_units']}` paired units over `>= {crit['min_maps']}` "
              f"maps; `d_peri` MAE `<= {crit['d_peri_mae_nm_max']}` nm and P90 `<= {crit['d_peri_p90_nm_max']}` nm; "
              f"`H_d` and `kappa@102 nm` Pearson `r >= {crit['r_min']}`; polar / lateral agreement `>= "
              f"{crit['polar_lateral_agreement_min']}`.", "",
              f"Registration: {cen['registration']}. Design: {cen['design']['note']}.", "",
              f"Arcs: `{cen['arcs_tested']}` tested, `{cen['arcs_passing_qc']}` pass the both-view QC. Config "
              f"`{cfg}`; `arc` is the primary unit, `cell` merges the arcs of one cell, and `"
              + "`, `".join(cen["non_independent_units"]) +
              "` split arcs into pieces that are not independent (descriptive only).", "",
              "| tier | unit | units | maps | MAE (nm) | P90 (nm) | `d_peri` | r `H_d` | `H_d` | r `kappa` | `kappa` | "
              "polar/lateral | status | all four pass |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for tier in cen["selected_by_tier"]:
        for unit, r in cen["by_config"][cfg][tier]["by_unit"].items():
            b = r["biomarkers"]
            lines.append(f"| `{tier}` | {unit} | {r['n_paired_units']} | {r['n_maps']} | "
                         f"{fmt(b['d_peri']['MAE_pair_nm'], 2)} | {fmt(b['d_peri']['P90_pair_nm'], 2)} | "
                         f"`{b['d_peri']['status']}` | {fmt(b['H_d']['pearson_r'])} | `{b['H_d']['status']}` | "
                         f"{fmt(b['kappa_102nm']['pearson_r'])} | `{b['kappa_102nm']['status']}` | "
                         f"{fmt(b['polar_lateral']['agreement'])} (n={b['polar_lateral']['n_paired_units']}) | "
                         f"`{b['polar_lateral']['status']}` | {fmt(r['g3_morphometry_pass'])} |")
    lines += ["", "Arc units of every config, tier `all_both_view_qc`:", "",
              "| config | units | maps | rows paired / rows valid in both | MAE (nm) | P90 (nm) | bias F-T (nm) | "
              "r `H_d` | r `kappa` | all four pass |", "|---|---|---|---|---|---|---|---|---|---|"]
    for c in e2["configs"]:
        t = cen["by_config"][c]["all_both_view_qc"]
        r = t["by_unit"]["arc"]
        b = r["biomarkers"]
        lines.append(f"| `{c}` | {r['n_paired_units']} | {r['n_maps']} | {t['rows_paired']} / {t['rows_valid_both']} "
                     f"| {fmt(b['d_peri']['MAE_pair_nm'], 2)} | {fmt(b['d_peri']['P90_pair_nm'], 2)} | "
                     f"{fmt(b['d_peri']['bias_F_minus_T_nm'], 2)} | {fmt(b['H_d']['pearson_r'])} | "
                     f"{fmt(b['kappa_102nm']['pearson_r'])} | {fmt(r['g3_morphometry_pass'])} |")
    lines += ["", "## 3. Classical `S0` and the `G3` trigger", "", f"{s0['definition']}. {s0['reference_caveat']}.", "",
              "| record | BF1@5px | coverage | median displacement (px) | ordering error | border closures | valid | "
              "frozen launch rule | reasons |", "|---|---|---|---|---|---|---|---|---|"]
    for name in ("pooled", "OM", "IM"):
        m, t = s0[name]["metrics"], s0[name]["trigger"]
        lines.append(f"| {name} | {fmt(m['BF1_5px'], 4)} | {fmt(m['coverage'], 4)} | {fmt(m['median_disp_px'])} | "
                     f"{fmt(m['ordering_error'], 4)} | {m['border_closures']} | {fmt(t['valid'])} | "
                     f"{fmt(t['frozen_gate_launch'])} | `{', '.join(t['reasons']) or 'none'}` |")
    lines += ["", f"**`g3_track_s_triggered = {fmt(s0['g3_track_s_triggered'])}`** ({s0['trigger_record']}). The "
              "trigger only permits a later learned-geometry run; nothing was trained here.", "",
              "### `MS4` decomposition (CPU)", "", ms4["note"], ""]
    for m in ("OM", "IM"):
        a = ms4[m]
        match = "" if "matches_m1_v3" not in a else f"; equal to the M1 v3 counts: `{fmt(a['matches_m1_v3'])}`"
        lines.append(f"- {m}: `{a['n_ms4']}` of `{a['n_blocks']}` blocks beyond 6 px (rate `{fmt(a['rate'])}`); "
                     f"status counts `{json.dumps(a['status_counts'], sort_keys=True)}`{match}; largest offset "
                     f"histogram `{json.dumps(a['max_abs_offset_histogram'], sort_keys=True)}`.")
    lines += [f"- OM x IM: `{json.dumps(ms4['cross_tab_om_im'], sort_keys=True)}`."]
    for factor, groups in ms4["pooled"]["by_factor"].items():
        lines.append(f"- By {factor}: " + ", ".join(f"{k} `{v['n_ms4']}/{v['n']}` (`{fmt(v['rate'])}`)"
                                                    for k, v in groups.items()) + ".")
    lines += ["", "| covariate | n | median in `MS4` | median elsewhere | AUC for `MS4` | rate by quartile (low to high) |",
              "|---|---|---|---|---|---|"]
    for name in ms4["pooled"]["ranking"]:
        c = ms4["pooled"]["covariates"][name]
        lines.append(f"| `{name}` | {c['n']} | {fmt(c['median_ms4'], 4)} | {fmt(c['median_other'], 4)} | "
                     f"{fmt(c['auc'])} | " + ", ".join(fmt(q["rate"], 2) for q in c["rate_by_quartile"]) + " |")
    lines += ["", "Covariates are ordered by `abs(AUC - 0.5)`. `edge_hit_fraction` and `mean_abs_step` are properties "
              "of the DP path itself, so their association with the exclusion is partly by construction.", "",
              "## 4. Falsifiers `F1..F6` and artefact classes `A1..A5`", "",
              f"`{fal['n_units']}` units, `{fal['n_cells']}` cells, `{fal['n_maps']}` maps, "
              f"`{fal['cross_map_pairs']['n_pairs']}` map pairs; `{fal['n_pairs_f6']}` paired arcs for `F6`.", "",
              "| check | status | reasons |", "|---|---|---|"]
    for fid in falsifiers.FALSIFIERS:                             # exact status of each check, never summarised
        r = fal["falsifiers"][fid]
        lines.append(f"| `{fid}` | `{r['status']}` | {', '.join(f'`{x}`' for x in r['reasons']) or 'none'} |")
    not_pass = [c["id"] for c in fal["confound_checks"] if c["status"] != "pass"]
    je, cov = fal["jitter_effects"], s["unit_covariates"]
    lines += ["", f"Checks with a status other than `pass`: {', '.join(f'`{x}`' for x in not_pass) or 'none'}. "
              f"`{falsifiers.NULL_PRIMARY}` means that the primary effect is within 2 map-level SE of zero (the "
              "SearchMap-clustered `se_map`; a dated conservative reporting convention of 2026-12-16, not an "
              "originally frozen roadmap section 259-265 criterion), so "
              f"there is nothing for the check to confirm; `{falsifiers.UNRESOLVED}` means that the evidence is "
              "missing or below the frozen floor. Neither is a `pass`.", "",
              f"- `F2` covariate: {cov['flank_snr']}; finite on `{cov['n_units_with_finite_flank_snr']}` of "
              f"`{cov['n_units']}` units (`{cov['n_units_strict_complete']}` units on cells with a pole frame).",
              f"- `F4` input (`{je['config']}`, {je['n_jitters']} jitters of {je['amplitude_px']} px; "
              f"{je['definition']}): " + "; ".join(
                  f"`{b}` " + ", ".join(fmt(x["effect"], 5) for x in rows) for b, rows in je["effects"].items()) + ".",
              "", "### Extra diagnostics (secondary; none is one of `F1..F6`)", ""]
    for name, diag in fal["extra_diagnostics"].items():
        lines.append(f"- `{name}`: `{json.dumps(brief(diag), sort_keys=True)}`")
    mode = f" (geometry-only: {tax['reason_geometry_only']})" if tax["geometry_only"] else ""
    lines += ["", f"Artefact classes{mode}: `{tax['n_records']}` records, `{tax['rows_total']}` membrane rows, "
              f"exhaustive `{fmt(tax['exhaustive'])}`.", "",
              "| class | records | rows | row share | colour | marker | exemplar |", "|---|---|---|---|---|---|---|"]
    exemplar = {x["class"]: x for x in tax["atlas"]["exemplars"]}
    for cls, n in tax["counts"].items():
        shown = f"`{exemplar[cls]['id']}`" if cls in exemplar else "none"
        lines.append(f"| `{cls}` | {n} | {tax['rows_by_class'][cls]} | {fmt(tax['row_fractions'][cls])} | "
                     f"`{tax['style'][cls]['color']}` | {tax['style'][cls]['marker']} | {shown} |")
    lines += ["", "## Outputs", "",
              "- `m3_morph_summary.json`, `run_record.json`, `NOTES.md`"
              + "".join(f", `{v}`" for k, v in sorted(s["figures"].items()) if k.startswith("fig")) +
              f" (figure cell `{s['figures'].get('cell')}`, split tag `{s['figures'].get('split_tag')}`).", "",
              "## Limits of these numbers", "",
              "- Tune maps only, and the `E2` method was selected on the same pairs: every value is selection-biased.",
              "- Paired repeatability uses one annotated contour for both exposures; it measures how the fringe-centre "
              "search repeats between exposures, not how an independent annotation would.",
              "- The `S0` reference is the annotated prior contour, so `BF1` and displacement are agreement measures.",
              "- No detector was executed: break counts, `L_min` and the continuity bounds stay unresolved.",
              "- The falsifier statuses are checks for confounds; a `pass` does not establish a biological effect.", ""]
    return "\n".join(lines)


def banned_hits(paths) -> list:
    pattern = re.compile(r"\b(?:" + "|".join(re.escape(w) for w in BANNED) + r")\b", re.IGNORECASE)
    return sorted({f"{p.name}:{m.group(0).lower()}" for p in paths for m in pattern.finditer(p.read_text("utf-8"))})


def lint_notes(path: Path) -> dict:
    """``claim_lint_1_19.py`` on the notes (child process). Internal identifiers are expected in a results note;
    the claim-ceiling and public-export rules must stay at zero."""
    proc = subprocess.run([sys.executable, str(REPO / "scripts/claim_lint_1_19.py"), "--no-budgets", "--json",
                           str(path)], capture_output=True, text=True, timeout=300)
    try:
        rules = Counter(x["rule"] for x in json.loads(proc.stdout)["findings"])
    except (ValueError, KeyError):
        return {"ran": False, "returncode": proc.returncode}
    return {"ran": True, "findings_by_rule": dict(rules),
            "claim_or_export_findings": sum(v for k, v in rules.items() if not k.startswith("de_dev:"))}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-root", default="data/challenges_2026/1.19")
    ap.add_argument("--out", required=True, help="a new (or empty) results folder; an existing one is refused")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=M.SEED)
    ap.add_argument("--smoke", action="store_true", help=f"one SearchMap ({SMOKE_MAP}) only")
    args = ap.parse_args(argv)
    if not 1 <= args.workers <= MAX_WORKERS:
        print(f"REFUSED: --workers must be within 1..{MAX_WORKERS} (CPU cap)", file=sys.stderr)
        return 2
    out = Path(args.out) if Path(args.out).is_absolute() else REPO / args.out
    reason = out_dir_refusal(out)
    if reason:
        print(f"REFUSED: --out {out} cannot be used, {reason}; pass a new results folder", file=sys.stderr)
        return 2
    t0 = time.time()
    data_root = (REPO / args.data_root).resolve() if not Path(args.data_root).is_absolute() else Path(args.data_root)
    selftest = firewall_selftest(data_root)
    if not selftest["all_denied"]:
        print(f"REFUSED: firewall self-test failed: {selftest['probes']}", file=sys.stderr)
        return 2
    out.mkdir(parents=True, exist_ok=True)
    summary = run(args, out, data_root)
    write_json(out / "m3_morph_summary.json", summary)
    argv_used = list(sys.argv[1:] if argv is None else argv)
    record = {"argv": argv_used, "command": "python scripts/tb_1_19_morphometry.py " + shlex.join(argv_used),
              "git_head": git("rev-parse", "HEAD"), "wall_s": round(time.time() - t0, 1), "seed": args.seed,
              "gpu_h": 0, "workers": args.workers, "threads_per_worker": 1, "start_method": "forkserver",
              "firewall_selftest": selftest, "smoke": args.smoke, "stage": "m3_step1", "label": TAG,
              "code_sha256": {name: sha256_file(REPO / name) for name in PROVENANCE_FILES},
              "code_git_status": (git("status", "--porcelain", "--", *PROVENANCE_FILES) or "").splitlines()}
    notes = out / "NOTES.md"
    notes.write_text(render_notes(json.loads((out / "m3_morph_summary.json").read_text()), clean(record)),
                     encoding="utf-8")
    produced = sorted(p for p in out.rglob("*") if p.is_file())
    record["notes_lint"] = lint_notes(notes)
    record["banned_term_hits"] = banned_hits(produced)
    record["outputs_sha256"] = {str(p.relative_to(out)): sha256_file(p) for p in produced}
    write_json(out / "run_record.json", record)
    print(json.dumps(clean({"g3_track_s_triggered": summary["g3_track_s_triggered"],
                            "e2_selected": summary["e2"]["selection"]["selected"],
                            "paired_census": summary["paired_census"]["selected_by_tier"],
                            "confound_checks": summary["falsifiers"]["confound_checks"],
                            "notes_lint": record["notes_lint"], "banned_term_hits": record["banned_term_hits"],
                            "wall_s": record["wall_s"]})))
    if record["banned_term_hits"] or record["notes_lint"].get("claim_or_export_findings"):
        print("FAILED: banned wording or claim-lint findings in the outputs", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
