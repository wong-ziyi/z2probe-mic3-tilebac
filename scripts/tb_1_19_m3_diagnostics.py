# Copyright (c) 2026 Okayama University
# SPDX-License-Identifier: MIT
"""RD19-M3 step 2B: three descriptive diagnostics on tune SearchMaps (CPU only, 0 GPU-h, non-gating).

1. ``s0_matched_fold_parity``: the classical ``S0`` (coupled cut DP on the packed 192-row blocks, as in the M1
   exploration and the M3 morphometry run) recomputed on exactly the eval SearchMaps of the Track S rung ``R1``
   (folds 0-1 of the tracked split), per map, as a SearchMap-macro average and pooled, with the same metric code
   and ``reference_kind`` the learned arms were scored with, plus the paired-exposure ``BF1@5px`` of ``S0`` on the
   overlap arcs of those maps. The recorded ``S10`` / ``S11`` results, the GPU-h spent and all five Track S arms
   of ``exploration_space.yaml`` are reconciled next to it.
2. ``prior_only_d_peri_null``: the paired ``d_peri`` census on the same overlap arcs with no pixel snapping at
   all (``u_OM = u_IM = 0``; ``d_peri`` is the annotated IM-OM separation of the prior contour). It shows how much
   of the paired agreement of the snapped ``M20`` method follows from the contour that both exposures share.
3. ``registration_search_window_null``: the withheld-landmark residual of ``registration.py`` split into
   tangential and radial parts, compared with a mismatched-partner null (the later-view crop comes from another
   arc, so no common signal exists) and with a known-shift synthetic recovery at matched noise.

Nothing here changes a frozen threshold or a gate: rule 3 stays as recorded and the ``d_peri`` entry is never a
pass. Every number is tagged ``selection_biased_tune_oof``. The firewall is installed as ``TUNE_ONLY`` and locked
before numpy is imported, here and in every worker (this module is re-imported by ``forkserver``). ``--out`` must
be a new or empty folder.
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
import resource  # noqa: E402
import shlex  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from collections import Counter  # noqa: E402

import numpy as np  # noqa: E402
from scipy import ndimage  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402
from scipy.stats import mannwhitneyu, rankdata  # noqa: E402

from mic_agent.tilebac_1_19 import falsifiers, freeze, glrt, registration  # noqa: E402
from mic_agent.tilebac_1_19 import geometry as G  # noqa: E402
from mic_agent.tilebac_1_19 import morphometry as M  # noqa: E402
from mic_agent.tilebac_1_19 import schema as S  # noqa: E402

MAX_WORKERS = 24                                  # CPU cap
SMOKE_MAP = "20250630_200447"
SCHEMA = "tb_1_19_m3_diagnostics_v1"
TAG = M.LABEL_TUNE                                # "selection_biased_tune_oof"
SPLIT_TAG = "tune_oof (selection-biased)"
SPLIT = REPO / "bench/results/2026-12-16-1-19-rd-m0/split_1_19_v2.json"
DEFAULTS = {
    "morph_summary": "bench/results/2026-12-16-1-19-rd-m3-morph-v2/m3_morph_summary.json",
    "s10_summary": "bench/results/2026-12-16-1-19-rd-m3-tracks-r1-s10/track_s_summary.json",
    "s11_summary": "bench/results/2026-12-16-1-19-rd-m3-tracks-r1-s11/track_s_summary.json",
    "profile_record": "bench/results/2026-12-16-1-19-rd-m3-tracks-prof/run_record.json",
    "exploration": "bench/results/2026-12-16-1-19-rd-m0/exploration_space.yaml",
}
MORPH_FALLBACK = "bench/results/2026-12-16-1-19-rd-m3-morph/m3_morph_summary.json"   # superseded run, same schema
MEMBRANES = ("OM", "IM")
STRATA = (("pooled", MEMBRANES), ("OM", ("OM",)), ("IM", ("IM",)))
S0_REPORT_KEYS = ("BF1_5px", "coverage", "median_disp_px", "ordering_error", "border_closures", "precision_5px",
                  "recall_5px")
REFERENCE_KIND = "prior_contour_eligible_rows"    # the reference_kind of the Track S scoring
EXTRA = 8                                         # DP search half-width = extra ribbon margin (px), as in M1
BLOCK, FLANK = S.BLOCK_PX, S.FLANK_V2
WINDOW = (FLANK, FLANK + BLOCK)                   # block-level DP hold, as in M1
M20 = "M20"                                       # the pixel-snapped E2 method the null is compared with
UNIT_SIZES = {"arc": None, "block_192": BLOCK, "segment_48": M.MIN_UNIT_ROWS}
D_PERI_STATUS = "UNRESOLVED (descriptive only under frozen Rule 3; L1-as-frozen)"
TRACK_S_CLOSED = "TRACK_S_CLOSED_R1_HEURISTIC_PRUNED"
TRACK_S_UNAVAILABLE = "TRACK_S_RECORDS_UNAVAILABLE"
RULE_3_STATUS, REGISTRATION_STATUS = "FAILED", "RULE_3_FAILED_UNCHANGED"
NOT_MEASURABLE = "registration residual not measurable above search-window null"
NULL_MARGIN_PX, NULL_ALPHA = 1.0, 0.05
SHIFT_KW = dict(max_shift=8.0, upsample_pad=2, lowpass_sigma_px=2.0,
                background_sigma_px=registration.LANDMARK_BACKGROUND_SIGMA_PX)
SYNTHETIC_SHIFTS_XY = ((0.0, 0.0), (1.0, 0.0), (2.0, 0.0), (4.0, 0.0), (2.0, 2.0))    # (dx_true, dy_true) px
SYNTHETIC_MAX_ARCS = 12
SYNTHETIC_BASES = {"raw_crop": 0.0, "lowpass_crop": 2.0}      # Gaussian sigma (px) applied to crop_t beforehand
BANNED = ("thick" "ness", "rup" "ture", "les" "ion", "ly" "sis", "tur" "gor", "hoop" " stress")
PROVENANCE_FILES = ("scripts/tb_1_19_m3_diagnostics.py",) + tuple(
    f"src/mic_agent/tilebac_1_19/{name}.py" for name in ("morphometry", "geometry", "registration", "glrt",
                                                          "freeze", "falsifiers", "schema", "isolation"))
INDEX = None
R1_MAPS = frozenset()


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


def repo_path(text) -> Path:
    return Path(text) if Path(text).is_absolute() else REPO / text


def display(path: Path) -> str:
    """Repo-relative text of ``path`` when it lies in the repository, else its file name only."""
    try:
        return str(Path(path).resolve().relative_to(REPO))
    except ValueError:
        return Path(path).name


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


def finite(values) -> np.ndarray:
    v = np.asarray([math.nan if x is None else x for x in list(values)], float).ravel()
    return v[np.isfinite(v)]


def med(values) -> float:
    v = finite(values)
    return float(np.median(v)) if len(v) else math.nan


def p90(values) -> float:
    v = finite(values)
    return float(np.percentile(v, 90)) if len(v) else math.nan


def dist(values) -> dict:
    """``n``, median and P90 of the finite entries."""
    v = finite(list(values))
    return {"n": int(len(v)), "median": med(v), "p90": p90(v)}


def rank_corr(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3 or np.ptp(a[ok]) == 0 or np.ptp(b[ok]) == 0:
        return math.nan
    return float(np.corrcoef(rankdata(a[ok]), rankdata(b[ok]))[0, 1])


def load_json(path: Path):
    """Parsed JSON of ``path``, or ``None`` when the file is absent or unreadable."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def r1_eval_maps(smoke: bool) -> list:
    """Eval SearchMaps of the Track S rung ``R1``: the sorted union of ``folds[0].eval`` and ``folds[1].eval``."""
    if smoke:
        return [SMOKE_MAP]
    folds = json.loads(SPLIT.read_text(encoding="utf-8"))["folds"]
    return sorted(set(folds[0]["eval"]) | set(folds[1]["eval"]))


# ====================================================================== workers


def init_worker(data_root, maps, r1_maps):
    global INDEX, R1_MAPS
    assert isolation.current_mode() == "TUNE_ONLY" and isolation.is_locked()
    INDEX, R1_MAPS = G.TuneIndex(data_root, maps=maps), frozenset(r1_maps)


def s0_block(stack, cell, block) -> dict:
    """Classical ``S0`` status and DP offsets of one packed block, with the rule of the M1 exploration and of
    ``tb_1_19_morphometry.py``: coupled cut DP across ``H = core (+) 24`` with a search of ``+/- 8`` px, then the
    first-match status ``DP_FAILED`` / ``MF02_NAN`` / ``MS4_DP_OFFSET`` / ``MS5_UNREADABLE_SNR`` / ``OK``."""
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
        rec = {"offset": offset[FLANK:FLANK + BLOCK]}
        if dp.quality["dp_failed"]:
            rec["status"] = "DP_FAILED"
        elif not (G.ribbon_quality(prior)["usable"] and G.ribbon_quality(ribbon)["usable"]):
            rec["status"] = "MF02_NAN"
        else:
            eta = math.nan
            try:
                hold = G.hold_rows(len(ribbon), WINDOW)
                res = glrt.glrt_score_segments(ribbon, [FLANK], [BLOCK], valid, partner_offset=partner,
                                               row_exclude=glrt.clutter_rows(ribbon, valid, hold=hold))
                eta = float(res["eta"][0])
            except (ValueError, FloatingPointError):
                pass
            if int(np.abs(offset).max()) > G.MS4_MAX_DP_OFFSET_PX:
                rec["status"] = "MS4_DP_OFFSET"
            elif glrt.eta_status(eta).startswith("MS5"):
                rec["status"] = "MS5_UNREADABLE_SNR"
            else:
                rec["status"] = "OK"
        out[m] = rec
    return out


def s0_cell(cell, image, points, owner) -> dict:
    """``S0`` curves of one cell on its eligible rows (``pred`` is NaN on a row that no passing block covers) and
    the block counts of the rule-2 retention path."""
    n = len(cell)
    part = G.row_partition(INDEX, cell, points, owner)
    eligible = part["REST"] & ~G.duplicate_rows(INDEX, cell)
    blocks = G.block_layout(eligible, cell.closed)
    ok_rows = {m: np.zeros(n, bool) for m in MEMBRANES}
    offsets = {m: np.full(n, np.nan) for m in MEMBRANES}
    statuses = {m: Counter() for m in MEMBRANES}
    packed = np.zeros(n, bool)
    stack = G.lwo_crop_stack(image, cell.xy, cell.normal, cell.im_offset, extra_margin=EXTRA) if blocks else None
    for b in blocks:
        core = b.rows(0)
        packed[core] = True
        result = s0_block(stack, cell, b)
        for m in MEMBRANES:
            statuses[m][result[m]["status"]] += 1
            if result[m]["status"] == "OK":
                ok_rows[m][core] = True
                offsets[m][core] = result[m]["offset"]
    both = ok_rows["OM"] & ok_rows["IM"]
    separation = -cell.im_offset + offsets["OM"] - offsets["IM"]
    rec = {"map": cell.searchmap, "uid": f"{cell.searchmap}:{cell.cell_id}", "eligible_rows": int(eligible.sum()),
           "packed_rows": int(packed.sum()), "packed_rows_outside_eligible": int((packed & ~eligible).sum()),
           "n_blocks": len(blocks), "blocks_ok": {m: int(statuses[m]["OK"]) for m in MEMBRANES}, "s0": {}}
    for m in MEMBRANES:
        centre = offsets[m] if m == "OM" else cell.im_offset + offsets[m]
        rec["s0"][m] = {"pred": (cell.xy + centre[:, None] * cell.normal)[eligible].astype(np.float32),
                        "ref": cell.prior_xy(m)[eligible].astype(np.float32),
                        "sep": np.where(both, separation, np.nan)[eligible].astype(np.float32)}
    return rec


def tile_task(key):
    m, tile = key
    image = np.asarray(INDEX.load_tile(m, tile)[1], dtype=np.float32)
    points, owner = G.annotated_points(INDEX, m, tile)
    return [s0_cell(cell, image, points, owner) for cell in G.build_cells(INDEX, m, tile)]


def s0_arc_view(image, xy, normal, im_offset):
    """Snapped ``S0`` curves ``{"OM", "IM"}`` of one arc in one exposure: the coupled cut DP (search ``+/- 8`` px,
    no hold window) along the given prior rows. A row is covered when both wide ribbons are finite there and its
    path stays within the ``MS4`` limit; ``None`` when the DP fails."""
    stack = G.lwo_crop_stack(image, xy, normal, im_offset, extra_margin=EXTRA)
    om, im = np.asarray(stack.om, np.float64), np.asarray(stack.im, np.float64)
    try:
        dp = G.dp_cut_ribbon(om, None, search_half=EXTRA, partner=im, separation=np.maximum(-im_offset, 0.5))
    except (ValueError, FloatingPointError):
        return None
    if dp.quality["dp_failed"]:
        return None
    readable = np.isfinite(om).all(axis=1) & np.isfinite(im).all(axis=1)
    out = {}
    for m, offset, base in (("OM", dp.offset, 0.0), ("IM", dp.partner_offset, im_offset)):
        keep = readable & (np.abs(offset) <= G.MS4_MAX_DP_OFFSET_PX)
        out[m] = (xy + (base + offset)[:, None] * normal)[keep]
    return out


def s0_paired_curves(img_t, img_f, cell, rows, shift_xy, m) -> list:
    """Paired ``S0`` curves of one overlap arc with the geometry of ``tb_1_19_track_s.py``: the later-view curve,
    traced along the prior contour moved by the overlap-table shift and mapped back by that shift, against the
    earlier-view curve as the reference."""
    shift = np.asarray(shift_xy, float)
    xy, normal, im_offset = cell.xy[rows], cell.normal[rows], cell.im_offset[rows]
    first = s0_arc_view(img_t, xy, normal, im_offset)
    second = s0_arc_view(img_f, xy + shift, normal, im_offset)
    empty = np.zeros((0, 2))
    out = []
    for mem in MEMBRANES:
        a = first[mem] if first else empty
        b = second[mem] - shift if second else empty
        if len(a) or len(b):
            out.append({"pred_xy": b.astype(np.float32), "ref_xy": a.astype(np.float32), "membrane": mem, "map": m})
    return out


def prior_only_measure(image, cell, rows, shift, strict_complete) -> dict:
    """Envelope-measurement mapping of one arc in one exposure with no pixel snapping: ``u_OM = u_IM = 0``, so
    ``d_peri`` is the annotated IM-OM separation of the prior. A row is valid when both ribbons are finite across
    the band that the snapped methods search and the separation is positive. The image decides validity only."""
    xy = cell.xy[rows] + shift
    stack = G.lwo_crop_stack(image, xy, cell.normal[rows], cell.im_offset[rows], extra_margin=EXTRA)
    om, im = np.asarray(stack.om, np.float64), np.asarray(stack.im, np.float64)
    centre, half = (om.shape[1] - 1) // 2, M.SEARCH_HALF_PX
    band = slice(centre - half - 1, centre + half + 2)
    d_px = -np.asarray(cell.im_offset[rows], float)
    valid = np.isfinite(om[:, band]).all(axis=1) & np.isfinite(im[:, band]).all(axis=1) & (d_px > 0)
    frame = M.polar_frame(cell.xy, strict_complete)
    kappa = M.curvature_scales(cell.xy[rows], False, S.PIXEL_NM)
    return {"n_rows": int(len(xy)), "valid": valid, "snapped_om_xy": xy,
            "d_peri_px": np.where(valid, d_px, np.nan), "d_peri_nm": np.where(valid, d_px * S.PIXEL_NM, np.nan),
            "kappa_per_nm": {nm: np.where(valid, k, np.nan) for nm, k in kappa.items()},
            "t": frame["t"][rows], "region": frame["region"][rows]}


def snapped_measure(image, cell, rows, shift, strict_complete) -> dict:
    """``measure_envelope`` (``M20``) of one arc in one exposure, exactly as ``tb_1_19_morphometry.arc_measure``."""
    xy = cell.xy[rows] + shift
    stack = G.lwo_crop_stack(image, xy, cell.normal[rows], cell.im_offset[rows], extra_margin=EXTRA)
    meas = M.measure_envelope(stack.om, stack.im, xy, cell.normal[rows], cell.im_offset[rows], M20, closed=False,
                              complete=False)
    whole = cell.xy.copy()
    whole[rows] = meas["snapped_om_xy"] - shift
    frame = M.polar_frame(whole, strict_complete)
    meas["region"], meas["t"] = frame["region"][rows], frame["t"][rows]
    return meas


def unit_frame(xy, normal):
    """Unit tangent (end to end; mean of the unit steps when the ends coincide) and unit normal (mean of the row
    normals, made orthogonal to the tangent) of one landmark span."""
    xy, normal = np.asarray(xy, float), np.asarray(normal, float)
    t = xy[-1] - xy[0]
    if not np.hypot(*t) > 1e-9:
        steps = np.diff(xy, axis=0)
        length = np.hypot(steps[:, 0], steps[:, 1])
        t = (steps[length > 0] / length[length > 0, None]).mean(axis=0) if (length > 0).any() else np.array([1.0, 0.0])
    t = t / max(float(np.hypot(*t)), 1e-12)
    n = normal.mean(axis=0)
    n = n - float(n @ t) * t
    if not np.hypot(*n) > 1e-6:
        n = np.array([-t[1], t[0]])
    return t, n / float(np.hypot(*n))


def decompose(dvec, t_hat, n_hat) -> dict:
    d = np.asarray(dvec, float)
    signed_tan, signed_rad = float(d @ t_hat), float(d @ n_hat)
    return {"residual_px": float(np.hypot(*d)), "tan_residual": abs(signed_tan), "rad_residual": abs(signed_rad),
            "signed_tan": signed_tan, "signed_rad": signed_rad}


def noise_sigma(crop_t, crop_f, in_band, est) -> float:
    """Per-pixel noise s.d. of one exposure from the two real views: the later crop is moved back by the estimated
    shift, the difference is high-passed (Gaussian background, 8 px) and its robust s.d. inside the arc band is
    divided by ``sqrt(2)`` (two independent exposures)."""
    back = ndimage.shift(np.nan_to_num(crop_f), (-est.dy, -est.dx), order=1, mode="nearest")
    diff = back - np.nan_to_num(crop_t)
    diff = diff - ndimage.gaussian_filter(diff, registration.LANDMARK_BACKGROUND_SIGMA_PX)
    v = diff[in_band & np.isfinite(crop_t) & np.isfinite(crop_f)]
    if len(v) < 100:
        return math.nan
    return float(1.4826 * np.median(np.abs(v - np.median(v))) / math.sqrt(2.0))


def landmark_record(img_t, img_f, pair, cell, rows) -> dict:
    """The masks, crops and shifts of ``registration.measure_withheld_landmark_residual`` for one arc, rebuilt
    step by step with the same private helpers so that a second later-view crop can be put through the same
    estimator. ``matches_library`` compares the result with the library function."""
    xy = np.asarray(cell.xy[rows], float)
    normal = np.asarray(cell.normal[rows], float)
    lib = registration.measure_withheld_landmark_residual(img_t, img_f, pair.shift_t_to_f_yx, cell.xy, rows=rows)
    out = {"measured": bool(lib["measured"]), "reason": lib["reason"], "residual_px": lib["residual_px"],
           "dx_est": lib["dx_est"], "dy_est": lib["dy_est"], "n_landmarks": lib["n_landmarks"], "landmarks": [],
           "est": None, "arrays": None, "matches_library": None}
    dy0, dx0 = float(pair.shift_t_to_f_yx[0]), float(pair.shift_t_to_f_yx[1])
    sx, sy = int(round(dx0)), int(round(dy0))
    window = registration._common_window(img_t, img_f, xy, (sx, sy), registration.LANDMARK_BAND_PX)
    if window is None:
        return out
    x0, y0, x1, y1 = window
    crop_t = np.array(img_t[y0:y1, x0:x1], dtype=np.float64)
    crop_f = np.array(img_f[y0 + sy:y1 + sy, x0 + sx:x1 + sx], dtype=np.float64)
    gy, gx = np.mgrid[y0:y1, x0:x1]
    distance, nearest = cKDTree(xy).query(np.column_stack((gx.ravel(), gy.ravel())))
    in_band = (distance <= float(registration.LANDMARK_BAND_PX)).reshape(crop_t.shape)
    nearest = nearest.reshape(crop_t.shape)
    layout = registration.landmark_layout(len(xy))
    withheld = in_band & layout["withheld"][nearest]
    away = ndimage.distance_transform_edt(~withheld) if withheld.any() else np.full(crop_t.shape, np.inf)
    estimation = in_band & layout["estimation"][nearest] & (away >= float(registration.LANDMARK_BUFFER_ROWS))
    est, _ = registration._masked_shift(crop_t, crop_f, estimation, **SHIFT_KW)
    if est is None:
        return out
    row = np.arange(len(xy))
    patches, spans, frames = [], [], []
    for a, e in layout["landmarks"]:
        patch = in_band & ((row >= a) & (row < e))[nearest]
        pc, n_px = registration._masked_shift(crop_t, crop_f, patch, **SHIFT_KW)
        if pc is None:
            continue
        t_hat, n_hat = unit_frame(xy[a:e], normal[a:e])
        item = dict(decompose((pc.dx - est.dx, pc.dy - est.dy), t_hat, n_hat), rows=[int(a), int(e)],
                    dx_residual=float(pc.dx - est.dx), dy_residual=float(pc.dy - est.dy),
                    peak_snr=float(pc.peak_snr), pixels=int(n_px))
        out["landmarks"].append(item)
        patches.append(np.packbits(patch))
        spans.append((int(a), int(e)))
        frames.append((t_hat, n_hat))
    out["est"] = {"dx": float(est.dx), "dy": float(est.dy), "peak_snr": float(est.peak_snr)}
    mine = float(np.median([k["residual_px"] for k in out["landmarks"]])) if out["landmarks"] else math.nan
    out["matches_library"] = bool(
        abs(sx + est.dx - lib["dx_est"]) < 1e-9 and abs(sy + est.dy - lib["dy_est"]) < 1e-9
        and len(out["landmarks"]) == lib["n_landmarks"]
        and (not out["landmarks"] or abs(mine - lib["residual_px"]) < 1e-9))
    out["arrays"] = {
        "shape": crop_t.shape, "crop_t": crop_t.astype(np.float32), "estimation": np.packbits(estimation),
        "patches": patches, "spans": spans, "frames": frames, "xy_local": (xy - np.array([x0, y0], float)),
        "normal": normal, "centre_f_yx": (0.5 * (y0 + y1) + sy, 0.5 * (x0 + x1) + sx),
        "sigma_noise": noise_sigma(crop_t, crop_f, in_band, est)}
    return out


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
    dy, dx = pair.shift_t_to_f_yx
    out = []
    for cell, a, b in arcs:
        rows = slice(a, b)
        item = {"map": m, "cell": cell.cell_id, "arc": f"{m}:{cell.cell_id}:{earlier}>{later}:{a}", "rows": b - a,
                "earlier": earlier, "later": later, "passed_qc": False, "reason": "", "residual_px": math.nan,
                "s0_paired": None, "reg": None, "prior_only": None, "snapped": None}
        if m in R1_MAPS:
            item["s0_paired"] = s0_paired_curves(img_t, img_f, cell, rows, (dx, dy), m)
        r = registration.register_block_views(img_t, img_f, pair, cell.xy, cell.normal, rows=rows)
        item.update(passed_qc=bool(r.accepted), reason=r.reason)
        if r.accepted:
            reg = landmark_record(img_t, img_f, pair, cell, rows)
            item.update(reg=reg, residual_px=reg["residual_px"])
            if math.isfinite(reg["dx_est"]) and math.isfinite(reg["dy_est"]):
                part = G.row_partition(INDEX, cell)
                strict = bool(cell.closed and not (part["MS0"] | part["MS1"] | part["MS2"]).any())
                shift = np.array([reg["dx_est"], reg["dy_est"]])
                for key, measure in (("prior_only", prior_only_measure), ("snapped", snapped_measure)):
                    mt = measure(img_t, cell, rows, 0.0, strict)
                    mf = measure(img_f, cell, rows, shift, strict)
                    item[key] = {name: M.paired_units(mt, mf, float(shift[0]), float(shift[1]), searchmap=m,
                                                      arc_id=item["arc"], unit_rows=size)
                                 for name, size in UNIT_SIZES.items()}
        out.append(item)
    return out


def fit_to_shape(crop, shape) -> np.ndarray:
    """Centre crop / symmetric NaN padding of ``crop`` to ``shape`` (used only when a tile is smaller than the
    wanted window; the estimator ignores non-finite pixels)."""
    out = np.full(shape, np.nan)
    h, w = min(shape[0], crop.shape[0]), min(shape[1], crop.shape[1])
    oy, ox = (shape[0] - h) // 2, (shape[1] - w) // 2
    cy, cx = (crop.shape[0] - h) // 2, (crop.shape[1] - w) // 2
    out[oy:oy + h, ox:ox + w] = crop[cy:cy + h, cx:cx + w]
    return out


def unpack(bits, shape) -> np.ndarray:
    return np.unpackbits(bits, count=shape[0] * shape[1]).astype(bool).reshape(shape)


def null_task(task) -> dict:
    """Mismatched-partner null of one arc ``i``: its earlier-view crop and masks against a later-view window of
    the same size cut around the overlap location of another arc ``j`` (no common signal)."""
    arrays, (map_j, later_j, centre_j) = task["arrays"], task["partner"]
    shape = tuple(arrays["shape"])
    crop_t = arrays["crop_t"].astype(np.float64)
    img = np.asarray(INDEX.load_tile(map_j, later_j)[1], dtype=np.float32)
    h, w = shape
    if h <= img.shape[0] and w <= img.shape[1]:
        y0 = int(min(max(round(centre_j[0] - h / 2.0), 0), img.shape[0] - h))
        x0 = int(min(max(round(centre_j[1] - w / 2.0), 0), img.shape[1] - w))
        crop_f, fitted = np.array(img[y0:y0 + h, x0:x0 + w], dtype=np.float64), False
    else:
        crop_f, fitted = fit_to_shape(np.asarray(img, np.float64), shape), True
    est, _ = registration._masked_shift(crop_t, crop_f, unpack(arrays["estimation"], shape), **SHIFT_KW)
    out = {"i": task["i"], "fitted": fitted, "est_null": None if est is None else
           {"dx": float(est.dx), "dy": float(est.dy), "peak_snr": float(est.peak_snr)}, "landmarks": []}
    for bits, (t_hat, n_hat) in zip(arrays["patches"], arrays["frames"]):
        pc, _ = registration._masked_shift(crop_t, crop_f, unpack(bits, shape), **SHIFT_KW)
        if pc is None:
            continue
        item = {"peak_snr": float(pc.peak_snr),
                "vs_est_obs": decompose((pc.dx - task["est_obs"]["dx"], pc.dy - task["est_obs"]["dy"]), t_hat, n_hat),
                "vs_est_null": None if est is None else decompose((pc.dx - est.dx, pc.dy - est.dy), t_hat, n_hat)}
        out["landmarks"].append(item)
    return out


def synthetic_task(task) -> list:
    """Known-shift recovery on one real earlier-view crop: the later view is the crop moved by a known shift
    (linear interpolation) and independent zero-mean Gaussian noise of the measured s.d. is added to both views.
    ``measure_withheld_landmark_residual`` then runs on the pair with the real arc geometry."""
    arrays, sigma = task["arrays"], task["sigma"]
    xy, normal = arrays["xy_local"], arrays["normal"]
    crop = np.nan_to_num(arrays["crop_t"].astype(np.float64))
    out = []
    for b, (base, smooth) in enumerate(SYNTHETIC_BASES.items()):
        clean_t = ndimage.gaussian_filter(crop, smooth) if smooth > 0 else crop
        for s, (dx_true, dy_true) in enumerate(SYNTHETIC_SHIFTS_XY):
            rng = np.random.default_rng([task["seed"], 2, task["k"], b, s])
            syn_t = clean_t + rng.normal(0.0, sigma, crop.shape)
            syn_f = ndimage.shift(clean_t, (dy_true, dx_true), order=1, mode="nearest") + rng.normal(0.0, sigma,
                                                                                                    crop.shape)
            w = registration.measure_withheld_landmark_residual(syn_t, syn_f, (0.0, 0.0), xy)
            rec = {"arc": task["arc"], "base": base, "shift_xy": [dx_true, dy_true], "measured": bool(w["measured"]),
                   "estimate_error_px": math.nan, "withheld_residual_px": w["residual_px"], "landmarks": []}
            if math.isfinite(w["dx_est"]) and math.isfinite(w["dy_est"]):
                rec["estimate_error_px"] = float(math.hypot(w["dx_est"] - dx_true, w["dy_est"] - dy_true))
                for lm in w["landmarks"]:
                    a, e = lm["rows"]
                    t_hat, n_hat = unit_frame(xy[a:e], normal[a:e])
                    truth = np.array([w["dx_est"] - dx_true, w["dy_est"] - dy_true])
                    vec = np.array([lm["dx_residual"], lm["dy_residual"]]) + truth       # landmark shift minus truth
                    rec["landmarks"].append(decompose(vec, t_hat, n_hat))
            out.append(rec)
    return out


TASKS = {"tile": tile_task, "pair": pair_task, "null": null_task, "synthetic": synthetic_task}


def timed(job):
    """Run one named task in a worker and return ``(result, CPU seconds of this task)``."""
    name, arg = job
    t0 = time.process_time()
    return TASKS[name](arg), time.process_time() - t0


# ====================================================================== section 1: matched-fold S0 parity


def s0_curves(cells, membranes, maps=None) -> list:
    return [{"pred_xy": c["s0"][m]["pred"], "ref_xy": c["s0"][m]["ref"], "separation_px": c["s0"][m]["sep"]}
            for c in cells if maps is None or c["map"] in maps for m in membranes if len(c["s0"][m]["ref"])]


def s0_metrics(cells, membranes, maps=None) -> dict:
    return M.compute_s0_boundary_metrics(s0_curves(cells, membranes, maps), reference_kind=REFERENCE_KIND)


def rule2_retention(cells, membranes, maps=None) -> dict:
    """Coverage by the rule-2 retention path: rows of the passing packed blocks over all eligible rows, counted
    from the block statuses (not from the curves)."""
    used = [c for c in cells if (maps is None or c["map"] in maps) and c["eligible_rows"]]
    covered = sum(BLOCK * c["blocks_ok"][m] for c in used for m in membranes)
    total = sum(c["eligible_rows"] for c in used) * len(membranes)
    return {"eligible_rows_covered": int(covered), "total_eligible_rows": int(total),
            "retention": covered / total if total else math.nan}


def macro_average(per_map, name) -> dict:
    """SearchMap-macro average: the unweighted mean over maps of each reported ``S0`` metric."""
    out = {}
    for key in S0_REPORT_KEYS:
        v = finite(per_map[m][name][key] for m in per_map)
        out[key] = float(v.mean()) if len(v) else math.nan
    out["n_maps"] = len(per_map)
    return out


def report(metrics) -> dict:
    return dict({k: metrics[k] for k in S0_REPORT_KEYS},
                **{k: metrics[k] for k in ("n_curves", "n_eligible_rows", "n_covered_rows", "n_reference_points",
                                           "reference_kind")})


def track_s_view(summary) -> dict | None:
    """The numbers of one recorded Track S summary that the parity table needs (``None`` without a summary)."""
    if not isinstance(summary, dict):
        return None
    s1 = summary.get("s1") or {}
    rep, prune = summary.get("repeatability") or {}, summary.get("r1_prune") or {}
    return {"arm": summary.get("arm"), "rung": summary.get("rung"), "run_status": summary.get("run_status"),
            "smoke": summary.get("smoke"), "seed": summary.get("seed"), "folds": summary.get("folds"),
            "maps_eval": summary.get("maps_eval"), "gpu_h": summary.get("gpu_h"),
            "g3_admission": summary.get("g3_admission"), "r1_prune_label": prune.get("label"),
            "r1_prune_note": prune.get("note"),
            "s1": {name: dict({k: (s1.get(name) or {}).get(k) for k in S0_REPORT_KEYS + ("reference_kind",)},
                              matched_only=(s1.get(name) or {}).get("matched_only")) for name, _ in STRATA},
            "per_map": summary.get("per_map"), "paired_bf1_5px": rep.get("paired_bf1_5px"),
            "paired_n_arcs": rep.get("n_arcs"), "paired_n_curves": rep.get("n_paired_curves")}


def media_disparity(per_map_bf1, media) -> dict | None:
    """Per-map ``BF1@5px`` grouped by growth medium (``r2a`` against ``MOPSglu``) and the difference of means."""
    if not isinstance(per_map_bf1, dict) or not per_map_bf1:
        return None
    groups = {}
    for m, value in sorted(per_map_bf1.items()):
        groups.setdefault(str(media.get(m, "unknown")), {})[m] = value
    means = {k: float(np.mean(list(v.values()))) for k, v in groups.items()}
    gap = means["r2a"] - means["MOPSglu"] if {"r2a", "MOPSglu"} <= set(means) else math.nan
    return {"by_medium": groups, "mean_by_medium": means, "r2a_minus_MOPSglu": gap,
            "note": "two maps per medium at most; descriptive, medium and SearchMap are confounded"}


def reconcile_arms(exploration, views) -> dict:
    """All Track S arms of ``exploration_space.yaml`` with what was executed. An arm without a run is ``not_run``."""
    listed = list((((exploration or {}).get("tracks") or {}).get("E3") or {}).get("arms") or []) if isinstance(
        exploration, dict) else []
    if not listed:
        listed = find_arms(exploration)
    arms = {}
    for arm in freeze.TRACK_S_ARMS:
        view = views.get(arm.split("_")[0])
        if view and view.get("smoke") is False and isinstance(view.get("gpu_h"), (int, float)):
            arms[arm] = {"executed": True, "status": str(view.get("r1_prune_label") or view.get("run_status")),
                         "rung": view.get("rung"), "gpu_h": float(view["gpu_h"]), "run_status": view.get("run_status"),
                         "admitted": bool((view.get("g3_admission") or {}).get("admitted") is True)}
        else:
            arms[arm] = {"executed": False, "status": freeze.ARM_NOT_RUN}
    return {"arms": arms, "arms_listed_in_exploration_space": listed,
            "exploration_lists_all_five_arms": sorted(listed) == sorted(freeze.TRACK_S_ARMS),
            "problems": freeze.track_s_reconciliation_problems({"arms": arms})}


def find_arms(node) -> list:
    """First ``arms`` list of a parsed YAML tree that names a Track S arm (the file layout is not assumed)."""
    if isinstance(node, dict):
        arms = node.get("arms")
        if isinstance(arms, list) and any(a in freeze.TRACK_S_ARMS for a in arms):
            return [str(a) for a in arms]
        for value in node.values():
            found = find_arms(value)
            if found:
                return found
    elif isinstance(node, list):
        for value in node:
            found = find_arms(value)
            if found:
                return found
    return []


def load_exploration(path: Path):
    try:
        import yaml
        return yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except Exception:                                    # absent file, absent parser or malformed YAML
        return None


def parity_section(cells, arcs, maps, inputs, media) -> dict:
    present = sorted({c["map"] for c in cells if any(len(c["s0"][m]["ref"]) for m in MEMBRANES)})
    per_map = {m: {name: report(s0_metrics(cells, mems, {m})) for name, mems in STRATA} for m in present}
    pooled = {name: report(s0_metrics(cells, mems)) for name, mems in STRATA}
    retention = {name: rule2_retention(cells, mems) for name, mems in STRATA}
    matches = {name: bool(math.isfinite(pooled[name]["coverage"]) and math.isfinite(retention[name]["retention"])
                          and abs(pooled[name]["coverage"] - retention[name]["retention"]) <= 1e-12)
               for name, _ in STRATA}
    per_map_matches = all(
        abs(per_map[m][name]["coverage"] - rule2_retention(cells, mems, {m})["retention"]) <= 1e-12
        for m in present for name, mems in STRATA)
    paired_curves = [c for a in arcs if a["map"] in maps and a["s0_paired"] for c in a["s0_paired"]]
    n_arcs = sum(1 for a in arcs if a["map"] in maps and a["s0_paired"] is not None)
    paired = {name: M.compute_s0_boundary_metrics([c for c in paired_curves if c["membrane"] in mems], tile_px=None,
                                                  reference_kind="earlier_exposure_s0_curve")
              for name, mems in STRATA}
    views = {k: track_s_view(inputs[k]) for k in ("S10", "S11")}
    recon = reconcile_arms(inputs["exploration"], views)
    gpu = {"profiling_gpu_h": (inputs["profile"] or {}).get("gpu_h") if isinstance(inputs["profile"], dict) else None,
           "s10_gpu_h": (views["S10"] or {}).get("gpu_h"), "s11_gpu_h": (views["S11"] or {}).get("gpu_h")}
    parts = [gpu["profiling_gpu_h"], gpu["s10_gpu_h"], gpu["s11_gpu_h"]]
    total = float(math.fsum(parts)) if all(isinstance(v, (int, float)) for v in parts) else math.nan
    s11 = views["S11"]
    s11_log = None
    if s11:
        s11_bf1 = {m: v.get("BF1_5px") for m, v in (s11.get("per_map") or {}).items()}
        s11_log = {"ordering_error": s11["s1"]["pooled"]["ordering_error"],
                   "border_closures": s11["s1"]["pooled"]["border_closures"],
                   "matched_only": {name: s11["s1"][name]["matched_only"] for name, _ in STRATA},
                   "matched_only_precision_5px": (s11["s1"]["pooled"]["matched_only"] or {}).get("precision_5px"),
                   "per_map_bf1_5px": s11_bf1, "media_disparity": media_disparity(s11_bf1, media)}
    executed = [v for v in views.values() if v]
    closed = (len(executed) == 2 and all(v["rung"] == "R1" and v["run_status"] == "HEURISTIC_PRUNED"
                                         and v["smoke"] is False for v in executed) and not recon["problems"])
    same_maps = all(sorted(v.get("maps_eval") or []) == sorted(maps) for v in executed) if executed else None
    not_run = [a for a, e in recon["arms"].items() if not e["executed"]]
    if closed:
        seeds = sorted({v["seed"] for v in executed})
        n_maps = len(executed[0].get("maps_eval") or [])
        reading = ("prior-corridor S0 vs whole-tile S1 is not like-for-like; S10 and S11 not admitted at R1 "
                   f"({total:.3f} GPU-h incl. profiling, {len(seeds)} seed, {n_maps} maps), "
                   "S12/Detectron2/StructN2V not_run")
    else:
        reading = ("prior-corridor S0 vs whole-tile S1 is not like-for-like; the recorded Track S summaries are "
                   "not all available to this run, so no Track S outcome is restated here")
    s0_bf1 = {m: per_map[m]["pooled"]["BF1_5px"] for m in present}
    out = {
        "cycle": "Cycle-7 1a", "label": TAG, "gating": False,
        "status": TRACK_S_CLOSED if closed else TRACK_S_UNAVAILABLE, "interpretation": reading,
        "maps": list(maps), "maps_with_s0_rows": present, "n_maps": len(present), "reference_kind": REFERENCE_KIND,
        "definition": "coupled cut DP (b = 24, search +/- 8 px) on the packed 192-row blocks; a row is covered when "
                      "its block passes the M1 first-match status; reference = annotated prior contour on the "
                      "eligible rows",
        "not_like_for_like": "S0 predicts only inside the corridor of the annotated prior contour (precision is "
                             "near 1 by construction, the displacement is bounded by the DP search range); the "
                             "learned arms trace whole tiles and are charged every false-positive point near a "
                             "cell. The matched maps remove the map-mix difference, not this one.",
        "s0_bf1_5px_pooled": pooled["pooled"]["BF1_5px"], "s0_coverage_pooled": pooled["pooled"]["coverage"],
        "s0_bf1_5px_macro": macro_average(per_map, "pooled")["BF1_5px"] if per_map else math.nan,
        "s0_paired_bf1_5px": paired["pooled"]["BF1_5px"],
        "s10_bf1_5px": ((views["S10"] or {}).get("s1") or {}).get("pooled", {}).get("BF1_5px"),
        "s11_bf1_5px": ((views["S11"] or {}).get("s1") or {}).get("pooled", {}).get("BF1_5px"),
        "s10_paired_bf1_5px": (views["S10"] or {}).get("paired_bf1_5px"),
        "s11_paired_bf1_5px": (views["S11"] or {}).get("paired_bf1_5px"),
        "total_gpu_h_including_profiling": total,
        "s0": {"per_map": per_map, "macro_average": {name: macro_average(per_map, name) for name, _ in STRATA},
               "pooled": pooled, "per_map_media": {m: media.get(m) for m in present},
               "media_disparity_bf1_5px": media_disparity(s0_bf1, media)},
        "coverage_rule2_retention_path": retention,
        "coverage_matches_rule2_retention_path": bool(all(matches.values()) and per_map_matches),
        "coverage_matches_rule2_retention_path_by_stratum": matches,
        "packed_rows_outside_eligible": sum(c["packed_rows_outside_eligible"] for c in cells),
        "s0_paired_overlap": {
            "definition": "per overlap arc of the matched maps and per membrane: the S0 DP curve of the later "
                          "exposure (prior contour moved by the overlap-table shift, mapped back by it) against "
                          "the S0 DP curve of the earlier exposure; a row is covered when both wide ribbons are "
                          "finite and its path is within 6 px of the prior; metric code and tolerance as for the "
                          "learned arms",
            "caveat": "both exposures are traced along the same annotated contour (the later one moved by the "
                      "overlap-table shift, which is not refined) within the DP search range, while the learned "
                      "arms trace freely; the paired values of S0 and of the learned arms are therefore not "
                      "like-for-like either",
            "n_arcs": n_arcs, "n_paired_curves": len(paired_curves),
            "metrics": {name: dict(report(paired[name]), repeatability_deg=(
                max(0.0, 1.0 - paired[name]["BF1_5px"]) if math.isfinite(paired[name]["BF1_5px"]) else math.nan))
                for name, _ in STRATA},
            "n_arcs_equals_track_s": {k: (v["paired_n_arcs"] == n_arcs) for k, v in views.items() if v}},
        "track_s": {"S10": views["S10"], "S11": views["S11"], "same_eval_maps_as_this_run": same_maps,
                    "s11_log": s11_log, "gpu_h": gpu, "seeds": sorted({v["seed"] for v in executed}),
                    "reconciliation": recon, "arms_not_run": not_run,
                    "note": "the R1 prune is a resource heuristic on 2 folds and 1 seed, not a scientific "
                            "rejection; an arm without a run is not_run"},
    }
    return out


# ====================================================================== section 2: prior-only d_peri null


def d_peri_numbers(units) -> dict:
    """The descriptive ``d_peri`` numbers of ``evaluate_paired_morphometry`` (its floor / bound status is left
    out on purpose: this entry is never a pass)."""
    d = M.evaluate_paired_morphometry(units)["biomarkers"]["d_peri"]
    return {k: d[k] for k in ("MAE_pair_nm", "P90_pair_nm", "rank_correlation", "pearson_r", "bias_F_minus_T_nm",
                              "n_paired_units", "n_maps")}


def morph_reference(morph, source) -> dict | None:
    """Pixel-snapped ``M20`` paired ``d_peri`` numbers (tier ``all_both_view_qc``) of a morphometry summary."""
    try:
        tier = morph["paired_census"]["by_config"][M20]["all_both_view_qc"]
        out = {name: {k: tier["by_unit"][name]["biomarkers"]["d_peri"].get(k) for k in
                      ("MAE_pair_nm", "P90_pair_nm", "rank_correlation", "pearson_r", "n_paired_units", "n_maps")}
               for name in UNIT_SIZES if name in tier["by_unit"]}
    except (KeyError, TypeError):
        return None
    return {"source": source, "config": M20, "tier": "all_both_view_qc", "n_arcs": tier.get("n_arcs"),
            "smoke": morph.get("smoke"), "by_unit": out}


def prior_only_section(arcs, morph_ref, n_maps_scanned) -> dict:
    used = [a for a in arcs if a["passed_qc"] and a["prior_only"] is not None]
    prior = {name: [u for a in used for u in a["prior_only"][name]] for name in UNIT_SIZES}
    snapped = {name: [u for a in used for u in a["snapped"][name]] for name in UNIT_SIZES}
    by_unit = {name: d_peri_numbers(prior[name]) for name in UNIT_SIZES}
    recomputed = {name: d_peri_numbers(snapped[name]) for name in UNIT_SIZES}
    # arc level: how far snapping moves the value from the prior, and whether the two exposures move it alike
    p = {u["arc"]: u for u in prior["arc"]}
    rows = [(p[u["arc"]]["d_peri_T"], u["d_peri_T"], u["d_peri_F"]) for u in snapped["arc"] if u["arc"] in p]
    rows = np.array([r for r in rows if all(isinstance(x, float) and math.isfinite(x) for x in r)],
                    float).reshape(-1, 3)
    shift_t, shift_f = rows[:, 1] - rows[:, 0], rows[:, 2] - rows[:, 0]
    snap = {"n_arcs": int(len(rows)), "median_abs_snap_shift_T_nm": med(np.abs(shift_t)),
            "median_abs_snap_shift_F_nm": med(np.abs(shift_f)),
            "median_signed_snap_shift_T_nm": med(shift_t), "median_signed_snap_shift_F_nm": med(shift_f),
            "rank_correlation_prior_vs_snapped_T": rank_corr(rows[:, 0], rows[:, 1]),
            "rank_correlation_prior_vs_snapped_F": rank_corr(rows[:, 0], rows[:, 2]),
            "rank_correlation_snap_shift_T_vs_F": rank_corr(shift_t, shift_f),
            "note": "snap shift = snapped M20 d_peri minus prior-only d_peri of the same arc; its T against F "
                    "rank correlation is the part of the M20 agreement that the shared contour does not supply"}
    arc, m20 = by_unit["arc"], recomputed["arc"]
    ref = (morph_ref or {}).get("by_unit", {}).get("arc") if morph_ref else None
    compare = None
    if ref and not (morph_ref or {}).get("smoke"):
        compare = {k: {"prior_only": arc[k], "m20_snapped": ref.get(k)} for k in
                   ("MAE_pair_nm", "P90_pair_nm", "rank_correlation", "n_paired_units", "n_maps")}

    def f(x, digits=3):
        return "NA" if x is None or not math.isfinite(x) else f"{x:.{digits}f}"

    reading = (
        f"prior-only paired d_peri: MAE {f(arc['MAE_pair_nm'])} nm, P90 {f(arc['P90_pair_nm'])} nm, rank "
        f"correlation {f(arc['rank_correlation'])} over {arc['n_paired_units']} arcs on {arc['n_maps']} maps; both "
        "exposures read the annotated separation of one shared contour on the same rows, so this agreement holds "
        "by construction and carries no image evidence. Pixel snapping (M20, same arcs, recomputed here) moves the "
        f"arc value by a median of {f(snap['median_abs_snap_shift_T_nm'])} nm from the prior and gives MAE "
        f"{f(m20['MAE_pair_nm'])} nm, P90 {f(m20['P90_pair_nm'])} nm, rank correlation "
        f"{f(m20['rank_correlation'])}; the snapped value follows the prior with rank correlation "
        f"{f(snap['rank_correlation_prior_vs_snapped_T'])}, and the snap shifts of the two exposures agree with "
        f"rank correlation {f(snap['rank_correlation_snap_shift_T_vs_F'])}. The first of these two correlations is "
        "the share of the M20 agreement that the shared contour supplies, the second the between-exposure "
        "agreement that it cannot supply; neither is a repeatability pass")
    return {
        "cycle": "Cycle-7 1b", "label": TAG, "gating": False, "status": D_PERI_STATUS, "interpretation": reading,
        "definition": "u_OM = u_IM = 0 in both exposures: d_peri_px = -im_offset of the annotated prior contour; "
                      "valid rows need finite OM and IM ribbons across the searched band (+/- 9 px) and a positive "
                      "separation; view F is the prior contour moved by (dx_est, dy_est) of the withheld-landmark "
                      "estimate; pairing and evaluation by morphometry.paired_units / evaluate_paired_morphometry",
        "MAE_pair_nm": arc["MAE_pair_nm"], "P90_pair_nm": arc["P90_pair_nm"],
        "rank_correlation": arc["rank_correlation"], "n_paired_units": arc["n_paired_units"], "n_maps": arc["n_maps"],
        "m20_MAE_pair_nm": m20["MAE_pair_nm"], "m20_rank_correlation": m20["rank_correlation"],
        "n_arcs": len(used), "n_maps_scanned": int(n_maps_scanned),
        "prior_only": {"by_unit": by_unit, "non_independent_units": ["block_192", "segment_48"]},
        "m20_recomputed_same_arcs": {"by_unit": recomputed, "config": M20},
        "snap_shift_vs_prior": snap, "m20_from_morph_summary": morph_ref,
        "comparison_with_morph_summary": compare,
        "frozen_floor": {"min_paired_units": M.G3_MORPHOMETRY["min_paired_units"],
                         "min_maps": M.G3_MORPHOMETRY["min_maps"],
                         "note": "floors and bounds are quoted for context only; this entry has no pass state"},
    }


# ====================================================================== section 3: registration null


def mismatched_partners(keys, seed):
    """Deterministic partner index ``j = perm[i]`` without a fixed point, preferring partners from another
    SearchMap and then another tile pair. ``keys[i] = (map, tile_pair)``. ``None`` for fewer than two arcs."""
    n = len(keys)
    if n < 2:
        return None, None
    rng, idx = np.random.default_rng(seed), np.arange(n)
    best, best_cost = None, None
    for _ in range(500):
        perm = rng.permutation(n)
        if (perm == idx).any():
            continue
        cost = sum(1000 * (keys[i][0] == keys[j][0]) + (keys[i] == keys[j]) for i, j in zip(idx, perm))
        if best is None or cost < best_cost:
            best, best_cost = perm, cost
        if cost == 0:
            break
    if best is None:
        best = np.roll(idx, 1)
        best_cost = sum(1000 * (keys[i][0] == keys[j][0]) + (keys[i] == keys[j]) for i, j in zip(idx, best))
    return [int(j) for j in best], {"same_map_pairs": int(best_cost // 1000),
                                    "same_tile_pair_pairs": int(best_cost % 1000)}


def mwu_less(observed, null):
    """One-sided Mann-Whitney U p-value for ``observed`` smaller than ``null`` (``None`` below 3 values a side)."""
    a, b = finite(observed), finite(null)
    if len(a) < 3 or len(b) < 3:
        return None
    return float(mannwhitneyu(a, b, alternative="less").pvalue)


def component_summary(landmarks) -> dict:
    return {"n_landmarks": len(landmarks), "residual_px": dist(k["residual_px"] for k in landmarks),
            "tan_residual_px": dist(k["tan_residual"] for k in landmarks),
            "rad_residual_px": dist(k["rad_residual"] for k in landmarks),
            "signed_tan_px_median": med(k["signed_tan"] for k in landmarks),
            "signed_rad_px_median": med(k["signed_rad"] for k in landmarks)}


def registration_section(arcs, nulls, pairing, synthetic, seed) -> dict:
    passing = [a for a in arcs if a["passed_qc"]]
    measured = [a for a in passing if a["reg"] and a["reg"]["est"] and a["reg"]["landmarks"]]
    obs_arc = [float(np.median([k["residual_px"] for k in a["reg"]["landmarks"]])) for a in measured]
    obs_lm = [k for a in measured for k in a["reg"]["landmarks"]]
    pair_vec, pair_mag = [], []
    for a in measured:
        lms = a["reg"]["landmarks"]
        for i in range(len(lms)):
            for j in range(i + 1, len(lms)):
                pair_vec.append(math.hypot(lms[i]["dx_residual"] - lms[j]["dx_residual"],
                                           lms[i]["dy_residual"] - lms[j]["dy_residual"]))
                pair_mag.append(abs(lms[i]["residual_px"] - lms[j]["residual_px"]))
    observed = dict(component_summary(obs_lm), per_arc_residual_px=dist(obs_arc),
                    est_peak_snr_median=med(a["reg"]["est"]["peak_snr"] for a in measured),
                    landmark_peak_snr_median=med(k["peak_snr"] for k in obs_lm),
                    n_arcs_le_2px=int(sum(v <= 2.0 for v in obs_arc)),
                    pairwise_landmark_disagreement={
                        "n_arcs_with_2_or_more_landmarks": sum(len(a["reg"]["landmarks"]) >= 2 for a in measured),
                        "n_pairs": len(pair_vec), "vector_px": dist(pair_vec),
                        "abs_residual_difference_px": dist(pair_mag),
                        "note": "the estimate cancels in the vector difference: two landmarks of one arc against "
                                "each other"})
    full_lm = [k["vs_est_null"] for n in nulls for k in n["landmarks"] if k["vs_est_null"]]
    only_lm = [k["vs_est_obs"] for n in nulls for k in n["landmarks"]]
    full_arc = [float(np.median([k["vs_est_null"]["residual_px"] for k in n["landmarks"]])) for n in nulls
                if n["landmarks"] and n["est_null"]]
    only_arc = [float(np.median([k["vs_est_obs"]["residual_px"] for k in n["landmarks"]])) for n in nulls
                if n["landmarks"]]
    p_full, p_only = mwu_less(obs_arc, full_arc), mwu_less(obs_arc, only_arc)
    null = {
        "definition": "each arc keeps its earlier-view crop and masks; the later-view crop is a window of the same "
                      "shape around the overlap location of another arc (its later tile), so the two crops share no "
                      "specimen content; the estimator and its +/- 8 px search are unchanged",
        "n_arcs": len(nulls), "pairing": pairing, "n_without_estimate": sum(n["est_null"] is None for n in nulls),
        "n_fitted_windows": sum(bool(n["fitted"]) for n in nulls),
        "full_mismatched_pair": dict(component_summary(full_lm), per_arc_residual_px=dist(full_arc),
                                     definition="|pc_null - est_null|: landmark and estimate both from the "
                                                "mismatched pair",
                                     mannwhitney_p_obs_lt_null=p_full),
        "landmark_only_shuffle": dict(component_summary(only_lm), per_arc_residual_px=dist(only_arc),
                                      definition="|pc_null - est_obs|: mismatched landmark against the real "
                                                 "estimate of the arc",
                                      mannwhitney_p_obs_lt_null=p_only),
        "est_peak_snr_median": med(n["est_null"]["peak_snr"] for n in nulls if n["est_null"]),
        "landmark_peak_snr_median": med(k["peak_snr"] for n in nulls for k in n["landmarks"]),
        "test": "Mann-Whitney U, one-sided (observed per-arc residuals smaller than the null), arcs as units; the "
                "two samples share the earlier-view crops, so the p-value is descriptive",
    }
    obs_median, null_median = med(obs_arc), med(full_arc)
    syn = synthetic_summary(synthetic)

    def f(x, digits=2):
        return "NA" if x is None or not math.isfinite(x) else f"{x:.{digits}f}"

    measurable = (len(obs_arc) >= 3 and len(full_arc) >= 3 and p_full is not None and p_full < NULL_ALPHA
                  and math.isfinite(obs_median) and math.isfinite(null_median)
                  and obs_median < null_median - NULL_MARGIN_PX)
    recovery = syn["by_base"].get("lowpass_crop", {}).get("overall", {}).get("estimate_error_px", {}).get("median")
    tail = (f"; known-shift synthetic recovery at matched noise: median estimate error {f(recovery)} px"
            if syn["n_arcs"] else "")
    if measurable:
        reading = (f"observed per-arc residual median {f(obs_median)} px is below the mismatched-partner null "
                   f"median {f(null_median)} px by {f(null_median - obs_median)} px (Mann-Whitney p "
                   f"{p_full:.2g}, {len(obs_arc)} against {len(full_arc)} arcs), so it is distinguishable from the "
                   f"search-window null; it stays above the rule-3 limits, two landmarks of one arc differ by a "
                   f"median of {f(med(pair_vec))} px, and rule 3 stays {RULE_3_STATUS}{tail}")
    else:
        detail = (f"observed median {f(obs_median)} px against null median {f(null_median)} px, Mann-Whitney p "
                  f"{'NA' if p_full is None else format(p_full, '.2g')}, {len(obs_arc)} against {len(full_arc)} arcs"
                  if obs_arc else "no measured arc")
        reading = f"{NOT_MEASURABLE} ({detail}){tail}"
    rule3 = registration.aggregate_withheld_residuals(
        [{"map": a["map"], "passed_qc": a["passed_qc"], "residual_px": a["residual_px"]} for a in arcs])
    checked = [a["reg"]["matches_library"] for a in passing if a["reg"] and a["reg"]["matches_library"] is not None]
    return {
        "cycle": "Cycle-7 1b + Cycle-8 #1", "label": TAG, "gating": False, "rule_3_status": RULE_3_STATUS,
        "status": REGISTRATION_STATUS, "interpretation": reading,
        "rule_3_note": "frozen rule 3 (withheld-landmark median <= 2 px, P90 <= 5 px, >= 30 arcs, >= 4 maps) failed "
                       "at M1 and is not re-decided here; this entry cannot change it",
        "n_arcs_tested": len(arcs), "n_arcs_passing_qc": len(passing), "n_arcs_measured": len(measured),
        "n_maps": len({a["map"] for a in measured}),
        "obs_median_px": obs_median, "obs_p90_px": p90(obs_arc), "null_median_px": null_median,
        "null_p90_px": p90(full_arc), "mannwhitney_p_obs_lt_null": p_full,
        "decision_rule": {"margin_px": NULL_MARGIN_PX, "alpha": NULL_ALPHA,
                          "text": "not measurable unless the observed median is more than 1 px below the null "
                                  "median and the one-sided p-value is below 0.05"},
        "residual_measurable_above_null": bool(measurable),
        "observed": observed, "mismatched_partner_null": null, "synthetic_known_shift": syn,
        "rule3_recomputed_on_these_arcs": {k: rule3[k] for k in ("median_px", "p90_px", "n_arcs_measured", "n_maps",
                                                                 "checks", "rule3_ok")},
        "replication_matches_library": bool(checked) and all(checked), "n_arcs_replication_checked": len(checked),
        "seed": int(seed),
    }


def synthetic_summary(records) -> dict:
    """Per-shift and overall recovery of the known-shift synthetic pairs, for each base image."""
    out = {"definition": "real earlier-view crops with the real arc geometry; view F = the crop moved by a known "
                         "(dx, dy) with linear interpolation; independent zero-mean Gaussian noise of the measured "
                         "per-exposure s.d. is added to both views; registration.measure_withheld_landmark_residual "
                         "runs unchanged (prior shift 0)",
           "caveat": "with base raw_crop the noise already in the crop moves with the content and acts as extra "
                     "texture, so that base is an optimistic bound; base lowpass_crop (Gaussian 2 px) removes "
                     "most of it first. A synthetic pair has no specimen change, drift or distortion between views",
           "shifts_xy_px": [list(s) for s in SYNTHETIC_SHIFTS_XY], "max_arcs": SYNTHETIC_MAX_ARCS,
           "n_arcs": len({r["arc"] for r in records}), "arcs": sorted({r["arc"] for r in records}),
           "sigma_noise_median": med(r["sigma"] for r in records), "by_base": {}}

    def block(rs):
        lms = [k for r in rs for k in r["landmarks"]]
        return {"n_pairs": len(rs), "n_measured": sum(r["measured"] for r in rs),
                "estimate_error_px": dist(r["estimate_error_px"] for r in rs),
                "withheld_residual_px": dist(r["withheld_residual_px"] for r in rs),
                "landmark_error_px": dist(k["residual_px"] for k in lms),
                "landmark_tan_error_px": dist(k["tan_residual"] for k in lms),
                "landmark_rad_error_px": dist(k["rad_residual"] for k in lms)}

    for base in SYNTHETIC_BASES:
        rs = [r for r in records if r["base"] == base]
        out["by_base"][base] = {"overall": block(rs), "by_shift": {
            f"dx{dx:g}_dy{dy:g}": block([r for r in rs if r["shift_xy"] == [dx, dy]])
            for dx, dy in SYNTHETIC_SHIFTS_XY}}
    return out


# ====================================================================== run


def run(args, data_root: Path, inputs: dict) -> dict:
    maps = [SMOKE_MAP] if args.smoke else sorted(S.TUNE_IDS)
    falsifiers.check_tune_scope(maps)
    r1 = r1_eval_maps(args.smoke)
    falsifiers.check_tune_scope(r1)
    index = G.TuneIndex(data_root, maps=maps)
    index.assert_tune_only()
    tiles = sorted(key for key in index.annotations if key[0] in r1)
    pairs = registration.load_tune_overlaps(index)
    registration.assert_tune_pairs(pairs, maps)
    n_workers = max(1, min(args.workers, max(len(tiles), 1)))
    media = dict(inputs["media"])
    media.update({m: index.media[m] for m in maps if m in getattr(index, "media", {})})
    ctx = mp.get_context("forkserver")
    with ctx.Pool(n_workers, initializer=init_worker, initargs=(str(data_root), maps, r1)) as pool:
        cpu_s = 0.0
        pair_async = pool.map_async(timed, [("pair", i) for i in range(len(pairs))], chunksize=1)
        cells = []
        for part, used in pool.imap_unordered(timed, [("tile", key) for key in tiles], chunksize=1):
            cells += part
            cpu_s += used
        arcs = []
        for part, used in pair_async.get():
            arcs += part
            cpu_s += used
        cells.sort(key=lambda c: c["uid"])
        arcs.sort(key=lambda a: a["arc"])
        ready = [a for a in arcs if a["passed_qc"] and a["reg"] and a["reg"]["arrays"] and a["reg"]["landmarks"]]
        keys = [(a["map"], f"{a['earlier']}>{a['later']}") for a in ready]
        perm, pairing = mismatched_partners(keys, args.seed)
        null_tasks = []
        for i, a in enumerate(ready if perm else []):
            b = ready[perm[i]]
            null_tasks.append({"i": i, "arrays": a["reg"]["arrays"], "est_obs": a["reg"]["est"],
                               "partner": (b["map"], b["later"], b["reg"]["arrays"]["centre_f_yx"])})
        usable = [a for a in ready if math.isfinite(a["reg"]["arrays"]["sigma_noise"])
                  and a["reg"]["arrays"]["sigma_noise"] > 0]
        pick = sorted({int(round(k)) for k in np.linspace(0, len(usable) - 1, min(SYNTHETIC_MAX_ARCS, len(usable)))}) \
            if usable else []
        syn_tasks = [{"k": k, "arc": usable[k]["arc"], "arrays": usable[k]["reg"]["arrays"],
                      "sigma": usable[k]["reg"]["arrays"]["sigma_noise"], "seed": int(args.seed)} for k in pick]
        null_async = pool.map_async(timed, [("null", t) for t in null_tasks], chunksize=1)
        syn_async = pool.map_async(timed, [("synthetic", t) for t in syn_tasks], chunksize=1)
        null_done, syn_done = null_async.get(), syn_async.get()
        cpu_s += sum(used for _, used in null_done) + sum(used for _, used in syn_done)
        nulls = sorted((n for n, _ in null_done), key=lambda n: n["i"])
        synthetic = [dict(r, sigma=t["sigma"]) for t, (part, _) in zip(syn_tasks, syn_done) for r in part]
    pairing = dict(pairing or {}, n=len(null_tasks), seed=int(args.seed),
                   partners=[[ready[i]["arc"], ready[perm[i]]["arc"]] for i in range(len(null_tasks))])
    for a in arcs:                                      # the pixel arrays are not part of the summary
        if a["reg"]:
            a["reg"]["arrays"] = None
    return {
        "schema": SCHEMA, "label": TAG, "split_tag": SPLIT_TAG, "split": "tune dev_fold 0-1", "gpu_h": 0.0,
        "gating": False, "stage": "m3_step2b", "smoke": bool(args.smoke), "maps": maps, "r1_eval_maps": r1,
        "pixel_nm": S.PIXEL_NM, "seed": int(args.seed), "tiles_read_for_s0": len(tiles), "cells_built": len(cells),
        "overlap_pairs": len(pairs), "worker_task_cpu_s": round(cpu_s, 1), "arcs_tested": len(arcs),
        "arcs_passing_qc": sum(a["passed_qc"] for a in arcs),
        "s0_matched_fold_parity": parity_section(cells, arcs, r1, inputs, media),
        "prior_only_d_peri_null": prior_only_section(arcs, inputs["morph_ref"], len(maps)),
        "registration_search_window_null": registration_section(arcs, nulls, pairing, synthetic, args.seed),
        "inputs": inputs["sources"],
        "note": "descriptive and tune-only; no frozen threshold, gate or claim level is changed by this run",
    }


# ====================================================================== notes


def fmt(value, digits: int = 3) -> str:
    if value is None:
        return "NA"
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return "NA" if not math.isfinite(value) else f"{value:.{digits}f}"
    return str(value)


def render_notes(summary: dict, record: dict) -> str:
    par, pri, reg = (summary[k] for k in ("s0_matched_fold_parity", "prior_only_d_peri_null",
                                          "registration_search_window_null"))
    st = record["firewall_selftest"]
    lines = [
        "# RD19-M3 step 2B: M3 diagnostics (tune maps, descriptive, non-gating)", "",
        f"Label `{summary['label']}`, split tag `{summary['split_tag']}`, `{summary['gpu_h']}` GPU-h, "
        f"`gating = {summary['gating']}`. Smoke run: `{summary['smoke']}`. Maps scanned: `{len(summary['maps'])}`; "
        f"matched `R1` eval maps: `{', '.join(summary['r1_eval_maps'])}`.", "",
        f"Command: `{record['command']}`", "",
        f"Firewall `{st['mode']}`, locked `{st['locked']}`, all probes denied `{st['all_denied']}`. "
        f"Workers `{record['workers']}` (forkserver, 1 thread each), wall `{record['wall_s']}` s, "
        f"CPU `{fmt(record['cpu_min'], 1)}` min.", "",
        "## 1. Matched-fold `S0` parity (`s0_matched_fold_parity`)", "",
        f"Status `{par['status']}`. {par['interpretation']}.", "",
        f"Reference kind `{par['reference_kind']}`. {par['not_like_for_like']}", "",
        "| scope | stratum | BF1@5px | coverage | median disp (px) | ordering error | border closures | precision | "
        "recall |", "|---|---|---|---|---|---|---|---|---|"]

    def row(scope, name, m):
        return (f"| {scope} | {name} | {fmt(m['BF1_5px'], 4)} | {fmt(m['coverage'], 4)} | "
                f"{fmt(m['median_disp_px'], 2)} | {fmt(m['ordering_error'], 4)} | {fmt(m['border_closures'], 1)} | "
                f"{fmt(m['precision_5px'], 4)} | {fmt(m['recall_5px'], 4)} |")

    for m, strata in par["s0"]["per_map"].items():
        lines += [row(f"`S0` {m}", name, strata[name]) for name in strata]
    lines += [row("`S0` SearchMap-macro", name, v) for name, v in par["s0"]["macro_average"].items()]
    lines += [row("`S0` pooled", name, v) for name, v in par["s0"]["pooled"].items()]
    for arm in ("S10", "S11"):
        view = par["track_s"][arm]
        if view:
            lines += [row(f"`{arm}` pooled (recorded)", name, v) for name, v in view["s1"].items()]
    po = par["s0_paired_overlap"]
    lines += ["",
              f"Coverage equals the rule-2 retention path: `{par['coverage_matches_rule2_retention_path']}` "
              f"(`{par['coverage_rule2_retention_path']['pooled']['eligible_rows_covered']}` of "
              f"`{par['coverage_rule2_retention_path']['pooled']['total_eligible_rows']}` eligible rows).", "",
              f"Paired exposures on `{po['n_arcs']}` overlap arcs (`{po['n_paired_curves']}` curves): `S0` paired "
              f"BF1@5px `{fmt(po['metrics']['pooled']['BF1_5px'], 4)}`; recorded `S10` "
              f"`{fmt(par['s10_paired_bf1_5px'], 4)}`, `S11` `{fmt(par['s11_paired_bf1_5px'], 4)}`. "
              f"{po['caveat']}.", ""]
    log = par["track_s"]["s11_log"]
    if log:
        gap = (log["media_disparity"] or {}).get("mean_by_medium") or {}
        lines += [f"`S11` (recorded): ordering error `{fmt(log['ordering_error'], 4)}`, border closures "
                  f"`{log['border_closures']}`, matched-only precision@5px "
                  f"`{fmt(log['matched_only_precision_5px'], 4)}`; per-map BF1@5px mean by medium: "
                  + ", ".join(f"`{k}` `{fmt(v, 3)}`" for k, v in gap.items()) + " (descriptive; medium and map are "
                  "confounded).", ""]
    lines += [f"GPU-h including profiling: `{fmt(par['total_gpu_h_including_profiling'], 9)}`.", "",
              "| Track S arm | executed | status | GPU-h |", "|---|---|---|---|"]
    for arm, e in par["track_s"]["reconciliation"]["arms"].items():
        lines.append(f"| `{arm}` | `{e['executed']}` | `{e['status']}` | {fmt(e.get('gpu_h'), 4)} |")
    arc = pri["prior_only"]["by_unit"]["arc"]
    m20 = pri["m20_recomputed_same_arcs"]["by_unit"]["arc"]
    ref = ((pri["m20_from_morph_summary"] or {}).get("by_unit") or {}).get("arc") or {}
    lines += ["", "## 2. Prior-only `d_peri` null (`prior_only_d_peri_null`)", "",
              f"Status `{pri['status']}`. This entry has no pass state.", "", f"{pri['interpretation']}.", "",
              "| method | MAE (nm) | P90 (nm) | rank correlation | paired arcs | maps |", "|---|---|---|---|---|---|",
              f"| prior only (no snapping) | {fmt(arc['MAE_pair_nm'])} | {fmt(arc['P90_pair_nm'])} | "
              f"{fmt(arc['rank_correlation'])} | {arc['n_paired_units']} | {arc['n_maps']} |",
              f"| `M20` snapped, recomputed on the same arcs | {fmt(m20['MAE_pair_nm'])} | {fmt(m20['P90_pair_nm'])} | "
              f"{fmt(m20['rank_correlation'])} | {m20['n_paired_units']} | {m20['n_maps']} |"]
    if ref:
        lines.append(f"| `M20` snapped, morphometry summary | {fmt(ref.get('MAE_pair_nm'))} | "
                     f"{fmt(ref.get('P90_pair_nm'))} | {fmt(ref.get('rank_correlation'))} | "
                     f"{fmt(ref.get('n_paired_units'))} | {fmt(ref.get('n_maps'))} |")
    obs, null, syn = reg["observed"], reg["mismatched_partner_null"], reg["synthetic_known_shift"]
    lines += ["", "## 3. Registration search-window null (`registration_search_window_null`)", "",
              f"Status `{reg['status']}`, rule 3 `{reg['rule_3_status']}`, `gating = {reg['gating']}`. "
              f"{reg['rule_3_note']}.", "", f"{reg['interpretation']}.", "",
              f"Arcs: `{reg['n_arcs_tested']}` tested, `{reg['n_arcs_passing_qc']}` pass the both-view QC, "
              f"`{reg['n_arcs_measured']}` measured on `{reg['n_maps']}` maps. Step-by-step replication equals the "
              f"library function: `{reg['replication_matches_library']}`.", "",
              "| quantity | n | median (px) | P90 (px) | tangential median | radial median |",
              "|---|---|---|---|---|---|"]

    def comp(name, block):
        return (f"| {name} | {block['per_arc_residual_px']['n']} | {fmt(block['per_arc_residual_px']['median'], 2)} | "
                f"{fmt(block['per_arc_residual_px']['p90'], 2)} | {fmt(block['tan_residual_px']['median'], 2)} | "
                f"{fmt(block['rad_residual_px']['median'], 2)} |")

    lines += [comp("observed (per arc)", obs), comp("null: full mismatched pair", null["full_mismatched_pair"]),
              comp("null: landmark-only shuffle", null["landmark_only_shuffle"])]
    pw = obs["pairwise_landmark_disagreement"]
    lines += ["", f"Landmark against landmark inside one arc (`{pw['n_pairs']}` pairs): median "
              f"`{fmt(pw['vector_px']['median'], 2)}` px, P90 `{fmt(pw['vector_px']['p90'], 2)}` px.",
              f"Mann-Whitney p (observed smaller than null): full pair "
              f"`{fmt(null['full_mismatched_pair']['mannwhitney_p_obs_lt_null'], 4)}`, landmark-only "
              f"`{fmt(null['landmark_only_shuffle']['mannwhitney_p_obs_lt_null'], 4)}`.", "",
              f"Known-shift synthetic recovery on `{syn['n_arcs']}` real crops ({syn['caveat']}):", "",
              "| base | shift (dx, dy) px | pairs | estimate error median (px) | P90 | landmark tangential median | "
              "landmark radial median |", "|---|---|---|---|---|---|---|"]
    for base, block in syn["by_base"].items():
        for name, b in list(block["by_shift"].items()) + [("overall", block["overall"])]:
            lines.append(f"| `{base}` | {name} | {b['n_pairs']} | {fmt(b['estimate_error_px']['median'], 3)} | "
                         f"{fmt(b['estimate_error_px']['p90'], 3)} | {fmt(b['landmark_tan_error_px']['median'], 3)} | "
                         f"{fmt(b['landmark_rad_error_px']['median'], 3)} |")
    lines += ["", "## Limits", "",
              "- Tune SearchMaps only; every number is selection-biased and descriptive.",
              "- No frozen threshold, gate or claim level changes: rule 3 stays as recorded and the `d_peri` entry "
              "is not a pass.",
              "- The `S0` reference is the annotated prior contour, so `BF1` and displacement are agreement measures.",
              "- An arm of Track S without a run is `not_run`; the `R1` prune is a resource heuristic.", ""]
    return "\n".join(lines)


def banned_hits(paths) -> list:
    pattern = re.compile(r"\b(?:" + "|".join(re.escape(w) for w in BANNED) + r")\b", re.IGNORECASE)
    return sorted({f"{p.name}:{m.group(0).lower()}" for p in paths for m in pattern.finditer(p.read_text("utf-8"))})


def lint_notes(path: Path) -> dict:
    """``claim_lint_1_19.py`` on the notes (child process). Internal identifiers are expected in a results note;
    the claim-ceiling and public-export rules must stay at zero."""
    try:
        proc = subprocess.run([sys.executable, str(REPO / "scripts/claim_lint_1_19.py"), "--no-budgets", "--json",
                               str(path)], capture_output=True, text=True, timeout=300)
        rules = Counter(x["rule"] for x in json.loads(proc.stdout)["findings"])
    except (OSError, subprocess.SubprocessError, ValueError, KeyError):
        return {"ran": False}
    return {"ran": True, "findings_by_rule": dict(rules),
            "claim_or_export_findings": sum(v for k, v in rules.items() if not k.startswith("de_dev:"))}


def load_inputs(args) -> dict:
    """The recorded inputs of the parity and null sections. A missing optional file gives ``None`` (logged)."""
    sources, loaded = {}, {}
    morph_path = repo_path(args.morph_summary)
    if not morph_path.is_file() and args.morph_summary == DEFAULTS["morph_summary"]:
        morph_path = repo_path(MORPH_FALLBACK)
    paths = {"morph": morph_path, "S10": repo_path(args.s10_summary), "S11": repo_path(args.s11_summary),
             "profile": repo_path(args.profile_record), "exploration": repo_path(args.exploration), "split": SPLIT}
    for key, path in paths.items():
        present = path.is_file()
        sources[key] = {"path": display(path), "present": present, "sha256": sha256_file(path) if present else None}
        loaded[key] = (load_exploration(path) if key == "exploration" else load_json(path)) if present else None
    split = loaded["split"] if isinstance(loaded["split"], dict) else {}
    media = split.get("media") if isinstance(split.get("media"), dict) else {}
    morph = loaded["morph"] if isinstance(loaded["morph"], dict) else None
    ref = morph_reference(morph, sources["morph"]["path"]) if morph else None
    return {"sources": sources, "S10": loaded["S10"], "S11": loaded["S11"], "profile": loaded["profile"],
            "exploration": loaded["exploration"], "media": {m: v for m, v in media.items() if m in S.TUNE_IDS},
            "morph_ref": ref}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-root", default="data/challenges_2026/1.19")
    ap.add_argument("--out", required=True, help="a new (or empty) results folder; an existing one is refused")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=119)
    ap.add_argument("--morph-summary", default=DEFAULTS["morph_summary"],
                    help="M3 morphometry summary JSON (pixel-snapped M20 reference; optional)")
    ap.add_argument("--s10-summary", default=DEFAULTS["s10_summary"], help="Track S summary of arm S10 at R1")
    ap.add_argument("--s11-summary", default=DEFAULTS["s11_summary"], help="Track S summary of arm S11 at R1")
    ap.add_argument("--profile-record", default=DEFAULTS["profile_record"], help="run record of the profiling run")
    ap.add_argument("--exploration", default=DEFAULTS["exploration"], help="exploration_space.yaml (Track S arms)")
    ap.add_argument("--smoke", action="store_true", help=f"scan one SearchMap ({SMOKE_MAP}) only")
    args = ap.parse_args(argv)
    if not 1 <= args.workers <= MAX_WORKERS:
        print(f"REFUSED: --workers must be within 1..{MAX_WORKERS} (CPU cap)", file=sys.stderr)
        return 2
    out = repo_path(args.out)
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
    inputs = load_inputs(args)
    out.mkdir(parents=True, exist_ok=True)
    summary = run(args, data_root, inputs)
    write_json(out / "m3_diagnostics_summary.json", summary)
    own = resource.getrusage(resource.RUSAGE_SELF)
    cpu_s = own.ru_utime + own.ru_stime + summary["worker_task_cpu_s"]
    argv_used = list(sys.argv[1:] if argv is None else argv)
    record = {"argv": argv_used, "command": "python scripts/tb_1_19_m3_diagnostics.py " + shlex.join(argv_used),
              "git_head": git("rev-parse", "HEAD"), "wall_s": round(time.time() - t0, 1),
              "cpu_min": round(cpu_s / 60.0, 2), "cpu_min_upper_bound": round(
                  (time.time() - t0) * (min(args.workers, MAX_WORKERS) + 1) / 60.0, 2),
              "cpu_min_definition": "main process plus the CPU time of every worker task (worker start-up is not "
                                    "counted; the upper bound is wall time x (workers + 1))", "seed": args.seed,
              "gpu_h": 0.0, "workers": args.workers, "threads_per_worker": 1, "start_method": "forkserver",
              "firewall_selftest": selftest, "smoke": bool(args.smoke), "stage": "m3_step2b", "label": TAG,
              "scope": "TUNE_ONLY", "gating": False, "inputs": inputs["sources"],
              "code_sha256": {name: sha256_file(REPO / name) for name in PROVENANCE_FILES
                              if (REPO / name).is_file()},
              "code_git_status": (git("status", "--porcelain", "--", *PROVENANCE_FILES) or "").splitlines()}
    notes = out / "NOTES.md"
    notes.write_text(render_notes(json.loads((out / "m3_diagnostics_summary.json").read_text()), clean(record)),
                     encoding="utf-8")
    produced = sorted(p for p in out.rglob("*") if p.is_file())
    record["notes_lint"] = lint_notes(notes)
    record["banned_term_hits"] = banned_hits(produced)
    record["outputs_sha256"] = {str(p.relative_to(out)): sha256_file(p) for p in produced}
    write_json(out / "run_record.json", record)
    record["banned_term_hits"] = banned_hits(produced + [out / "run_record.json"])
    if record["banned_term_hits"]:
        write_json(out / "run_record.json", record)
    par, pri, reg = (summary[k] for k in ("s0_matched_fold_parity", "prior_only_d_peri_null",
                                          "registration_search_window_null"))
    print(json.dumps(clean({
        "s0_matched_fold_parity": {k: par[k] for k in ("status", "s0_bf1_5px_pooled", "s0_paired_bf1_5px",
                                                       "coverage_matches_rule2_retention_path",
                                                       "total_gpu_h_including_profiling")},
        "prior_only_d_peri_null": {k: pri[k] for k in ("status", "MAE_pair_nm", "rank_correlation",
                                                       "n_paired_units", "n_maps")},
        "registration_search_window_null": {k: reg[k] for k in ("status", "rule_3_status", "gating", "obs_median_px",
                                                                "null_median_px", "mannwhitney_p_obs_lt_null")},
        "notes_lint": record["notes_lint"], "banned_term_hits": record["banned_term_hits"],
        "wall_s": record["wall_s"], "cpu_min": record["cpu_min"]})))
    if record["banned_term_hits"] or record["notes_lint"].get("claim_or_export_findings"):
        print("FAILED: banned wording or claim-lint findings in the outputs", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
