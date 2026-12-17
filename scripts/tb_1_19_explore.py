# Copyright (c) 2026 Okayama University
# SPDX-License-Identifier: MIT
"""RD19-M1 real-pixel exploration (tune SearchMaps only, CPU only, 0 GPU-h).

Reads the native 4096 x 4096 MRC tiles of the ten tune SearchMaps, builds the paired IM / OM cells, extracts the
leave-window-out ribbons (b = 24, flank = 32, block = 192 rows), snaps them with the cut DP and measures: post-MRC
attrition, eligible arc-length retention, surviving single-view ``n_c``, overlap registration residuals, the
analytic ``G1a`` score ``D_m(L)``, the step-orthogonal AR(1) GLRT over the 28 frozen search windows and the seven
``E0`` baselines, on un-injected ribbons and on synthetic breaks. One injected trial ``(block, membrane, L)`` is one
deterministic draw and one perturbation of the pixels, shared by the GLRT and by every baseline.

Every number is a tune out-of-fold number (``selection_biased_tune_oof``): fold ``k`` evaluates group ``G[k]`` with a
threshold calibrated on the two maps of ``G[k + 1]`` only. The firewall is installed as ``TUNE_ONLY`` and locked
before numpy is imported, here and in every worker (this module is re-imported by ``forkserver``). ``--out`` must
be a new or empty folder: an existing result folder is never written to.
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
import base64  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import multiprocessing as mp  # noqa: E402
import shlex  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
import zlib  # noqa: E402
from collections import Counter  # noqa: E402

import numpy as np  # noqa: E402
from scipy.special import erf  # noqa: E402

from mic_agent.tilebac_1_19 import geometry as G  # noqa: E402
from mic_agent.tilebac_1_19 import glrt, ledger, registration  # noqa: E402
from mic_agent.tilebac_1_19 import schema as S  # noqa: E402

MAX_WORKERS = 24                                  # CPU cap
SMOKE_MAP = "20250630_200447"
M0_DIR = REPO / "bench/results/2026-12-16-1-19-rd-m0"
FIG_SPECS = REPO / "submission/challenge_1_19/figure_specs.json"
TAG = "selection_biased_tune_oof"
SPLIT_TAG = "tune_oof (selection-biased)"
MEMBRANES = ("OM", "IM")
SCAN_LENGTHS = glrt.SCAN_LENGTHS_PX               # (24, 48, 96, 192): the 28 frozen search windows
INJ_LENGTHS = glrt.INJECTION_LENGTHS_PX           # (24, 48, 96, 144, 192): splice lengths; 144 is never scanned
G1A_ROWS = S.G1A_ROWS                             # (96, 144, 192)
METHODS = ("GLRT",) + glrt.E0_BASELINES
SHAM_ROWS = 96
EXTRA = 8                                         # DP search half-width = extra ribbon margin (px)
FLANK, BLOCK = S.FLANK_V2, S.BLOCK_PX
N_ROWS = BLOCK + 2 * FLANK
WINDOW = (FLANK, FLANK + BLOCK)                   # block-level DP hold: H = core (+) 24 contains H of every window
HALF = S.MARGIN_B_V2
ACF_LAGS = 13
NAIVE_Z = 2.326                                   # nominal one-sided 1% point used by the naive rule
REG_MAX_PX = 2.0
BORDER_CHORD_PX = 4.0
CONTEXT_RADIUS_PX = 256.0
ROI_PX, ROI_BIN = 1024, 2
MF02_ROWS = G1A_ROWS                              # splice lengths of the density-step rule (L >= 204 nm)
DIAG_LENGTH = BLOCK                               # the S02 / kernel diagnostic is run on the 192-row splice only
LOO_GUARD = FLANK                                 # core rows this close to a neighbouring block are not pooled
# statistic variants of the diagnostic: (whitening, partner columns projected out, leave-window-out clutter rows)
DIAG_VARIANTS = {"glrt": ("sigma_s_x_sigma_u", True, True), "whitened_no_partner": ("sigma_s_x_sigma_u", False, True),
                 "unwhitened_partner": ("none", True, True), "unwhitened_no_partner": ("none", False, True),
                 "s02_as_run": ("none", False, False)}
KERNEL_VARIANTS = {"glrt_empirical_kernel": "glrt", "s02_empirical_kernel": "s02_as_run"}
MC_BLOCKS, MC_RHO_S, MC_RHO_U, MC_TARGET_D96, MC_TOLERANCE = 2000, 0.5, 0.55, 3.0, 0.10
REPLICATED_FLOORS = {"N_intact": 100, "n_c": S.CONFORMAL_MIN_NC}
SUPERSEDED_RUNS = {"bench/results/2026-12-16-1-19-rd-m1": "INVALID_EVALUATOR: leave-window-out clutter leak before "
                                                          "the fix; superseded",
                   "bench/results/2026-12-16-1-19-rd-m1-r2": "stopped at rule 1: coordinate round trip 0.528 px with "
                                                             "the nearest-row inverse"}
PROVENANCE_FILES = ("scripts/tb_1_19_explore.py", "src/mic_agent/tilebac_1_19/glrt.py",
                    "src/mic_agent/tilebac_1_19/geometry.py", "src/mic_agent/tilebac_1_19/registration.py",
                    "src/mic_agent/tilebac_1_19/ledger.py", "src/mic_agent/tilebac_1_19/schema.py",
                    "src/mic_agent/tilebac_1_19/isolation.py")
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


# ====================================================================== leave-window-out block pipeline


def recentre(wide, offset, half: int = HALF):
    """Integer gather of the rows of ``wide`` around ``centre + offset`` (``NaN`` outside the ribbon)."""
    wide = np.asarray(wide, dtype=np.float64)
    centre = (wide.shape[1] - 1) // 2
    cols = centre + np.asarray(offset, int)[:, None] + np.arange(-half, half + 1)[None, :]
    inside = (cols >= 0) & (cols < wide.shape[1])
    return np.where(inside, np.take_along_axis(wide, np.clip(cols, 0, wide.shape[1] - 1), axis=1), np.nan)


def scatter_rows(wide, rectified, offset, rows, half: int = HALF):
    """Copy of ``wide`` in which ``rows`` carry ``rectified`` at the columns ``recentre`` reads them from, so that
    ``recentre(result, offset)[rows]`` equals ``rectified[rows]`` exactly (the inverse integer gather)."""
    out = np.array(wide, dtype=np.float64)
    centre = (out.shape[1] - 1) // 2
    for s in rows:
        lo = centre + int(offset[s]) - half
        if lo < 0 or lo + 2 * half + 1 > out.shape[1]:
            raise ValueError("the snapped path leaves the wide ribbon")
        out[s, lo:lo + 2 * half + 1] = rectified[s]
    return out


def rectify(wide, sep):
    """Coupled cut DP of the two prior-centred wide ribbons across ``H = core (+) 24``: only the outer ``2 x 8``
    rows are read, and ``H`` contains ``H`` of every scan, diagnostic and injection window of the block."""
    dp = G.dp_cut_ribbon(wide["OM"], WINDOW, search_half=EXTRA, partner=wide["IM"], separation=sep)
    partner_om = float(np.median(-sep + dp.partner_offset - dp.offset))       # IM centre relative to the OM centre
    geo = {"OM": {"ribbon": dp.ribbon, "valid": dp.valid, "offset": dp.offset, "po": partner_om,
                  "beyond": dp.quality["fraction_beyond_ms4"]},
           "IM": {"ribbon": dp.partner_ribbon, "valid": dp.partner_valid, "offset": dp.partner_offset,
                  "po": -partner_om, "beyond": dp.quality["partner_fraction_beyond_ms4"]}}
    return geo, bool(dp.quality["dp_failed"])


def window_stats(ribbon, valid, po, start, length):
    """Leave-window-out clutter mask (``hold = H``) and the GLRT of one window with that mask applied."""
    hold = G.hold_rows(len(ribbon), (start, start + length))
    clutter = glrt.clutter_rows(ribbon, valid, hold=hold)
    res = glrt.glrt_score_segments(ribbon, [start], [length], valid, partner_offset=po, row_exclude=clutter)
    return hold, clutter, res


def pre_status(prior, geo, dp_failed):
    """Block status from data outside ``H = core (+) 24`` and from finiteness only, plus the reference estimates."""
    ref = {}
    if dp_failed:
        return "DP_FAILED", ref
    if not (G.ribbon_quality(prior)["usable"] and G.ribbon_quality(geo["ribbon"])["usable"]):
        return "MF02_NAN", ref
    if geo["beyond"] > 0:
        return "MS4_DP_OFFSET", ref
    _, _, res = window_stats(geo["ribbon"], geo["valid"], geo["po"], *WINDOW[:1], BLOCK)
    ref = {"eta": float(res["eta"][0]), "eta_status": glrt.eta_status(res["eta"][0]),
           "rho_u": float(res["rho_u"][0]), "rho_s": float(res["rho_s"][0])}
    return ("MS5_UNREADABLE_SNR" if ref["eta_status"].startswith("MS5") else "OK"), ref


def scan(geo):
    return glrt.glrt_scan_block(geo["ribbon"], geo["valid"], partner_offset=geo["po"], lwo_clutter=True)


INVARIANT_KEYS = ("theta_flank", "se", "rho_u", "rho_s", "d_prime_analytic", "eta", "n_flank")


def lwo_invariance(wide, sep, geo, membranes, windows, rng) -> dict:
    """End-to-end leave-window-out check on one real block: the pixels of ``W`` are permuted along the membrane,
    then also rescaled, shifted and drowned in noise, in both wide ribbons. Bit-identical must stay: both DP
    paths, the rectified rows outside ``W``, the clutter mask of ``hold = H`` and every outside-``H`` estimate of
    the window (``INVARIANT_KEYS``). ``T(W)`` itself reads ``W`` and is expected to move (``n_t_changed``)."""
    out = {"n_checked": 0, "n_failed": 0, "n_t_changed": 0}
    scale = float(np.nanstd(wide["OM"])) or 1.0
    for start, length in windows:
        rows = np.arange(start, start + length)
        order = start + rng.permutation(length)
        base = {m: window_stats(geo[m]["ribbon"], geo[m]["valid"], geo[m]["po"], start, length) for m in membranes}
        for massive in (False, True):
            mutated = {}
            for name, ribbon in wide.items():
                x = np.array(ribbon, dtype=np.float64)
                x[rows] = x[order]
                if massive:
                    x[rows] = -7.0 * x[rows] + 1.0e3 + 50.0 * scale * rng.standard_normal(x[rows].shape)
                mutated[name] = x
            geo2, failed2 = rectify(mutated, sep)
            keep = np.ones(N_ROWS, bool)
            keep[rows] = False
            for m in membranes:
                _, clutter, res = base[m]
                _, clutter2, res2 = window_stats(geo2[m]["ribbon"], geo2[m]["valid"], geo2[m]["po"], start, length)
                same = (not failed2 and all(np.array_equal(geo2[k]["offset"], geo[k]["offset"]) for k in geo)
                        and geo2[m]["ribbon"][keep].tobytes() == geo[m]["ribbon"][keep].tobytes()
                        and np.array_equal(clutter, clutter2)
                        and all(np.asarray(res[k]).tobytes() == np.asarray(res2[k]).tobytes()
                                for k in INVARIANT_KEYS))
                out["n_checked"] += 1
                out["n_failed"] += not same
                out["n_t_changed"] += np.asarray(res["T"]).tobytes() != np.asarray(res2["T"]).tobytes()
    return out


def roundtrip_px(cell, rows, centre_offset, **inverse) -> float:
    """Largest image-space residual (px) of ribbon -> image -> ribbon -> image at the snapped membrane centres."""
    points = G.ribbon_to_image(cell.xy, cell.normal, rows, np.asarray(centre_offset, float))
    row, u = G.image_to_ribbon(cell.xy, cell.normal, points, **inverse)
    back = G.ribbon_to_image(cell.xy, cell.normal, row, u)
    return float(np.hypot(*(back - points).T).max())


def roundtrip_record(cell, rows, centre_offset) -> dict:
    """The gating round trip (``geometry.image_to_ribbon`` as shipped) and, reported only, the same check with the
    Euclidean nearest row (the inverse of the two earlier runs) and with the 16-row ray projection alone."""
    return {"roundtrip_px": roundtrip_px(cell, rows, centre_offset),
            "roundtrip_nearest_row_px": roundtrip_px(cell, rows, centre_offset, neighbours=1, reach=-1.0),
            "roundtrip_16_rows_only_px": roundtrip_px(cell, rows, centre_offset, reach=-1.0)}


# ====================================================================== diagnostics (reported only, never gating)

_TH = glrt.TEMPLATE_HALF
_U = np.arange(-_TH, _TH + 1, dtype=float)
STEP_DESIGN = np.column_stack((np.ones(2 * _TH + 1), _U / _TH, erf(_U / glrt.STEP_WIDTH_PX),
                               glrt.estimate_template_ctf_informed(2 * _TH + 1)))


def step_fit(ribbon, rows) -> tuple:
    """``(density_step, fringe_kernel)`` coefficients of the mean profile of ``rows`` in ``[1, u, erf(u / w),
    kernel]`` (least squares on the 21 central columns); ``NaN`` when fewer than two rows are finite."""
    band = np.asarray(ribbon, dtype=np.float64)[rows][:, HALF - _TH:HALF + _TH + 1]
    usable = np.isfinite(band).all(axis=1)
    if usable.sum() < 2:
        return math.nan, math.nan
    coef = np.linalg.lstsq(STEP_DESIGN, band[usable].mean(axis=0), rcond=None)[0]
    return float(coef[2]), float(coef[3])


def g1a_parts(geo) -> dict:
    """The pieces of the analytic ``G1a`` score per window length: medians of ``theta_flank``, ``SE``, ``rho_s``
    and the baseline row count over the scorable diagnostic windows (same windows and clutter rows as
    ``glrt.analytic_d_prime``)."""
    x, ok = glrt._as_ribbon(geo["ribbon"], geo["valid"])
    starts, sizes = glrt.diagnostic_windows(BLOCK, G1A_ROWS, FLANK)
    exclude, _, bad = glrt._clutter_exclusion(x, ok, starts, sizes, S.MARGIN_B_V2, glrt.CLUTTER_MAX_FRACTION)
    res = glrt.glrt_score_segments(x, starts, sizes, ok, partner_offset=geo["po"], row_exclude=exclude)
    good = res["ok"] & ~bad
    keys = ("theta_flank", "se", "rho_s", "n_flank", "d_prime_analytic")
    return {L: {k: float(np.median(np.asarray(res[k], float)[good & (sizes == L)])) if (good & (sizes == L)).any()
                else math.nan for k in keys} for L in G1A_ROWS}


def variant_scan(ribbon, valid, po, variant, template=None) -> dict:
    """The frozen 28-window scan of one ribbon under a statistic variant (``DIAG_VARIANTS``); nothing is tuned."""
    whitening, partner, clutter = DIAG_VARIANTS[variant]
    res = glrt.glrt_scan_block(ribbon, valid, template=template, whitening=whitening, lwo_clutter=clutter,
                               partner_offset=po if partner else None)
    return {"T": float(res["T_scan"]), "T192": float(res["scores_by_length"][BLOCK]), "best": int(res["best_length"]),
            "eta": float(res["eta"])}


def variant_pair(geo, injected, variant, template=None) -> dict:
    """Intact and 192-row-splice scan of one block under one variant. ``s02_as_run`` gets no validity mask, as
    the baseline does (non-finite samples carry it)."""
    valid = None if variant == "s02_as_run" else geo["valid"]
    return {"intact": variant_scan(geo["ribbon"], valid, geo["po"], variant, template),
            "inj": variant_scan(injected, valid, geo["po"], variant, template)}


def loo_kernel(ribbons, skip):
    """Empirical 21-px kernel for block ``skip`` from the intact core rows of the other blocks of the same tile,
    ``LOO_GUARD`` rows away from their ends (so no row of block ``skip``, flanks included, is pooled)."""
    inner = slice(FLANK + LOO_GUARD, FLANK + BLOCK - LOO_GUARD)
    others = [r[inner] for i, r in enumerate(ribbons) if i != skip]
    return glrt.estimate_template_empirical(others) if others else None


def raw_offsets(index, cell):
    """Integer offsets (px, along the prior normals) from the smoothed priors to the raw, un-smoothed annotation
    polygons: OM from the joined raw chain, IM from the raw IM annotation points. ``NaN`` where no raw point
    exists for a row (interpolated IM stretches)."""
    n = len(cell)
    row, u = G.image_to_ribbon(cell.xy, cell.normal, cell.raw_xy)
    total = np.bincount(row, weights=u, minlength=n)
    count = np.bincount(row, minlength=n)
    seen = count > 0
    om = np.interp(np.arange(n), np.flatnonzero(seen), total[seen] / count[seen]) if seen.any() else np.zeros(n)
    im = np.full(n, np.nan)
    rings = [G.resample_closed(item["xy"]) for item in index.annotations.get((cell.searchmap, cell.tile), [])
             if item["boundary"] == "IM"]
    if rings:
        tree = G.cKDTree(np.vstack(rings))
        nearest = np.full(n, 1.5)
        for r in G.IM_SEARCH_OFFSETS:
            d, _ = tree.query(cell.xy + r * cell.normal, distance_upper_bound=1.5)
            hit = d < nearest
            im[hit], nearest[hit] = r - cell.im_offset[hit], d[hit]
    return {"OM": np.rint(om), "IM": np.rint(im)}


def raw_ribbon(wide, raw_offset):
    """Ribbon centred on the raw annotation polygon: the same pixels as the prior ribbon, re-centred per row."""
    known = np.isfinite(raw_offset)
    out = recentre(wide, np.where(known, raw_offset, 0).astype(int))
    out[~known] = np.nan
    return out


# ====================================================================== workers


def init_worker(data_root, maps):
    global INDEX
    assert isolation.current_mode() == "TUNE_ONLY" and isolation.is_locked()
    INDEX = G.TuneIndex(data_root, maps=maps)


def sham_ribbon(ribbon, start):
    """Splice control: the ``SHAM_ROWS`` rows from ``start`` in reversed order (membrane kept, two splice joins)."""
    out = np.array(ribbon, dtype=np.float64)
    out[start:start + SHAM_ROWS] = out[start:start + SHAM_ROWS][::-1]
    return out


def _acf(ribbon):
    """Out-of-band (``|u| > 10``) autocorrelation along the membrane, lags ``0 .. ACF_LAGS - 1``."""
    half = ribbon.shape[1] // 2
    x = ribbon[:, np.abs(np.arange(ribbon.shape[1]) - half) > glrt.TEMPLATE_HALF]
    x = x - np.nanmean(x, axis=0)
    var = np.nanmean(x * x)
    return [1.0] + [float(np.nanmean(x[k:] * x[:-k]) / var) for k in range(1, ACF_LAGS)]


def e0_scores(m, wide_m, raw_offset, rectified):
    """The seven ``E0`` scores of one membrane: prior-centred core, raw-polygon ribbon and the shared DP ribbon."""
    e = wide_m.shape[1] // 2 - HALF
    core = wide_m[:, e:wide_m.shape[1] - e]
    return glrt.score_e0_baselines({m: core}, raw_ribbons={m: raw_ribbon(wide_m, raw_offset)},
                                   rectified={m: rectified})[m]


def block_record(cell, stack, block, uid, raw_off):
    rows = block.rows(FLANK)
    sep = np.maximum(-cell.im_offset[rows], 0.5)
    wide = {"OM": np.asarray(stack.om[rows], dtype=np.float64), "IM": np.asarray(stack.im[rows], dtype=np.float64)}
    prior = {m: np.asarray(stack.core(m)[rows], dtype=np.float64) for m in MEMBRANES}
    seed = [zlib.crc32(uid.encode()), int(block.start)]
    # one deterministic draw per (block, L): shared by both membranes, the GLRT and all seven baselines
    draw = np.random.default_rng(seed + [0])
    starts = {L: FLANK + int(draw.integers(0, BLOCK - L + 1)) for L in INJ_LENGTHS}
    rec = {"start": int(block.start), "xy": cell.xy[rows[len(rows) // 2]].tolist(), "mem": {},
           "inj_start": starts, "rows": [int(rows[FLANK]), int(rows[-FLANK - 1])],
           "lwo": {"n_checked": 0, "n_failed": 0, "n_t_changed": 0, "n_dp_reruns": 0, "n_dp_mismatch": 0}}
    try:
        geo, dp_failed = rectify(wide, sep)
    except (ValueError, FloatingPointError) as exc:
        for m in MEMBRANES:
            rec["mem"][m] = {"status": "DP_FAILED", "detail": type(exc).__name__}
        return rec
    ok = []
    for m in MEMBRANES:
        status, ref = pre_status(prior[m], geo[m], dp_failed)
        out = dict(ref, status=status, max_abs_offset=int(np.abs(geo[m]["offset"]).max()))
        if status == "OK":
            res = scan(geo[m])
            out.update(T=res["T_scan"], best_length=res["best_length"], n_candidates=res["n_candidates"],
                       n_scorable=res["n_scorable"], n_clutter_dropped=res["n_clutter_dropped"],
                       clutter_fraction=res["clutter_fraction"],
                       T_by_length={int(k): v for k, v in res["scores_by_length"].items()},
                       d_analytic=glrt.analytic_d_prime(geo[m]["ribbon"], geo[m]["valid"], partner_offset=geo[m]["po"]))
            if not res["mf02_valid"] or not math.isfinite(float(res["T_scan"])):
                out["status"] = "MF02_SCAN"
        if out["status"] == "OK":
            ok.append(m)
            centre = geo[m]["offset"] if m == "OM" else cell.im_offset[rows] + geo[m]["offset"]
            out.update(roundtrip_record(cell, rows, centre))
            out["g1a_parts"] = g1a_parts(geo[m])
            out["mf02"], out["diag"], out["T_fixed"] = {}, {}, {}
            out["profile"] = np.nanmean(geo[m]["ribbon"], axis=0).tolist()
            out["acf_s"] = _acf(geo[m]["ribbon"])
            out["T_sham"] = scan(dict(geo[m], ribbon=sham_ribbon(geo[m]["ribbon"], starts[SHAM_ROWS])))["T_scan"]
            out["e0"] = {"intact": e0_scores(m, wide[m], raw_off[m][rows], geo[m]["ribbon"])}
            out["T_inj"], out["abstained"] = {}, {}
            for L in INJ_LENGTHS:
                try:
                    inj = glrt.inject_synthetic_break(geo[m]["ribbon"], starts[L], L, 1.0, geo[m]["valid"],
                                                      rng=np.random.default_rng(seed + [1 + MEMBRANES.index(m), L]))
                    wide2 = dict(wide, **{m: scatter_rows(wide[m], inj, geo[m]["offset"],
                                                           range(starts[L], starts[L] + L))})
                except ValueError as exc:                     # too little support outside H: every method abstains
                    out["T_inj"][L], out["abstained"][L] = math.nan, str(exc)[:60]
                    out["e0"][L] = {name: math.nan for name in glrt.E0_BASELINES}
                    continue
                geo2, failed2 = rectify(wide2, sep)           # the cut DP is run again on the perturbed pixels
                rec["lwo"]["n_dp_reruns"] += 1
                same = (not failed2 and all(np.array_equal(geo2[k]["offset"], geo[k]["offset"]) for k in geo)
                        and geo2[m]["ribbon"].tobytes() == inj.tobytes())
                rec["lwo"]["n_dp_mismatch"] += not same
                out["T_inj"][L] = scan(geo2[m])["T_scan"]
                out["e0"][L] = e0_scores(m, wide2[m], raw_off[m][rows], geo2[m]["ribbon"])
                # the splice window itself, scored as one fixed window before and after the splice (no scan)
                out["T_fixed"][L] = {
                    "intact": float(window_stats(geo[m]["ribbon"], geo[m]["valid"], geo[m]["po"], starts[L], L)[2]["T"][0]),
                    "inj": float(window_stats(geo2[m]["ribbon"], geo2[m]["valid"], geo2[m]["po"], starts[L], L)[2]["T"][0])}
                if L in MF02_ROWS:                            # density step of the splice rows, before and after
                    gap = slice(starts[L], starts[L] + L)
                    before, after = step_fit(geo[m]["ribbon"], gap), step_fit(inj, gap)
                    out["mf02"][L] = {"step_before": before[0], "step_after": after[0],
                                      "kernel_before": before[1], "kernel_after": after[1]}
                if L == DIAG_LENGTH:
                    out["diag"] = {v: variant_pair(geo[m], geo2[m]["ribbon"], v) for v in DIAG_VARIANTS}
                    rec.setdefault("_keep", {})[m] = (geo[m], geo2[m]["ribbon"])
        rec["mem"][m] = out
    if ok:
        check = lwo_invariance(wide, sep, geo, ok, [WINDOW[:1] + (BLOCK,), (starts[SHAM_ROWS], SHAM_ROWS)],
                               np.random.default_rng(seed + [9]))
        for key, value in check.items():
            rec["lwo"][key] += int(value)
    return rec


def tile_task(key):
    m, tile = key
    _, image = INDEX.load_tile(m, tile)
    image = np.asarray(image, dtype=np.float32)
    points, owner = G.annotated_points(INDEX, m, tile)
    out = []
    for cell in G.build_cells(INDEX, m, tile):
        part = G.row_partition(INDEX, cell, points, owner)
        duplicate = G.duplicate_rows(INDEX, cell)
        eligible = G.eligible_mask(INDEX, cell, points, owner)
        blocks = G.block_layout(eligible, cell.closed)
        x, y = cell.xy.T
        edge = np.minimum(np.minimum(x, y), np.minimum(G.TILE_PX - 1 - x, G.TILE_PX - 1 - y)) <= BORDER_CHORD_PX
        chord = part["MS0"] | part["MS1"] | edge
        uid = f"{m}:{cell.cell_id}"
        rec = {"cell": uid, "map": m, "tile": tile, "rows": len(cell), "closed": cell.closed,
               "ms_rows": {k: int(v.sum()) for k, v in part.items()}, "duplicate_rows": int(duplicate.sum()),
               "eligible_rows": int(eligible.sum()), "blocks": []}
        if blocks:
            stack = G.lwo_crop_stack(image, cell.xy, cell.normal, cell.im_offset, extra_margin=EXTRA)
            raw_off = raw_offsets(INDEX, cell)
            for b in blocks:
                item = block_record(cell, stack, b, uid, raw_off)
                used = b.rows(FLANK)
                item.update(border_chord_rows=int(chord[used].sum()), duplicate_rows=int(duplicate[used].sum()),
                            ineligible_rows=int((~eligible[used]).sum()))
                rec["blocks"].append(item)
        out.append(rec)
    for m in MEMBRANES:                                       # diagnostic: empirical kernel, leave one block out
        kept = [b for rec in out for b in rec["blocks"] if m in b.get("_keep", {})]
        ribbons = [b["_keep"][m][0]["ribbon"] for b in kept]
        for i, b in enumerate(kept):
            kernel = loo_kernel(ribbons, i)
            if kernel is not None:
                geo_m, injected = b["_keep"][m]
                b["mem"][m]["diag"].update({name: variant_pair(geo_m, injected, base, kernel)
                                            for name, base in KERNEL_VARIANTS.items()})
    for rec in out:
        for b in rec["blocks"]:
            b.pop("_keep", None)
    return out


def reg_task(i):
    pair = registration.load_tune_overlaps(INDEX)[i]
    m, t, f = pair.searchmap, pair.earlier_tile, pair.later_tile
    seam = next((s for s in INDEX.seams.get(m, {}).get(t, []) if s["neighbor_tile"] == f), None)
    if seam is None or (m, t) not in INDEX.annotations:
        return []
    cells = G.build_cells(INDEX, m, t)
    arcs = [(c, a, b) for c in cells for a, b in G.runs(G.in_overlap(c.xy, seam) & ~G.ms0_edge_mask(c.xy), 96)]
    if not arcs:
        return []
    img_t = np.asarray(INDEX.load_tile(m, t)[1], dtype=np.float32)
    img_f = np.asarray(INDEX.load_tile(m, f)[1], dtype=np.float32)
    out = []
    for cell, a, b in arcs:
        r = registration.register_block_views(img_t, img_f, pair, cell.xy, cell.normal, rows=slice(a, b))
        item = {"map": m, "cell": f"{m}:{cell.cell_id}", "rows": b - a, "accepted": bool(r.accepted),
                "passed_qc": bool(r.accepted), "prior_delta_px": r.residual_px, "reason": r.reason,
                "ncc_before": r.ncc_before, "ncc_after": r.ncc_after, "peak_snr": r.peak_snr,
                "blocks_packed": G.blocks_in_run(b - a)[0], "residual_px": math.nan, "withheld": None}
        if r.accepted:                                        # rule 3: withheld landmarks of every QC-passing arc
            w = registration.measure_withheld_landmark_residual(img_t, img_f, pair.shift_t_to_f_yx, cell.xy,
                                                                rows=slice(a, b))
            item.update(residual_px=w["residual_px"], withheld=w)
        out.append(item)
    return out


# ====================================================================== aggregation


def finite(values):
    v = np.asarray(values, dtype=np.float64)
    return v[np.isfinite(v)]


def one_block_per_cell(units, member, scores, seed, fold):
    """Indices of one seeded block per cell among ``member`` units with a finite score (the conformal unit)."""
    by_cell = {}
    for i in np.flatnonzero(member & np.isfinite(scores)):
        by_cell.setdefault(units[i]["cell"], []).append(int(i))
    rng = np.random.default_rng([int(seed), int(fold)])
    return np.array([ids[int(rng.integers(len(ids)))] for _, ids in sorted(by_cell.items())], dtype=int)


def oof_curve(units, intact, inj, sham=None, seed=119):
    """Five-fold tune CV exactly as frozen: fold ``k`` evaluates ``G[k]`` against a threshold calibrated on the two
    maps of ``G[(k + 1) % 5]`` only, with one seeded block per calibration cell as the conformal unit. With
    ``n_c < 99`` cells the 1% rank does not exist: the threshold is then the largest calibration score and the
    fold is an ``observed_screen_only`` at ``alpha_min = 1 / (n_c + 1)``. ``threshold_all_blocks`` (every
    calibration block, cell-clustered) is a sensitivity reading of the same two maps."""
    intact = np.asarray(intact, dtype=np.float64)
    groups = np.array([u["group"] for u in units])
    n_groups = len(S.TUNE_GROUPS)
    in_sample = len(set(groups.tolist())) < 2
    names = ["intact", "sham", *inj]
    calls, calls_all = ({k: [] for k in names} for _ in range(2))
    folds = []
    for k in sorted(set(groups.tolist())):
        ev = groups == k
        cal_group = k if in_sample else (k + 1) % n_groups
        cal = groups == cal_group
        chosen = one_block_per_cell(units, cal, intact, seed, k)
        thr = glrt.empirical_threshold(intact[chosen], S.INTACT_MAX)
        thr_all = glrt.empirical_threshold(intact[cal], S.INTACT_MAX)
        tau, tau_all = thr["threshold"], thr_all["threshold"]
        folds.append({"fold": int(k), "eval_group": int(k), "calibration_group": int(cal_group),
                      "calibration_maps": sorted({u["map"] for u, c in zip(units, cal) if c}),
                      "eval_maps": sorted({u["map"] for u, e in zip(units, ev) if e}),
                      "calibration_n_c": int(thr["n_c"]), "calibration_blocks_all": int(cal.sum()),
                      "n_eval_blocks": int(ev.sum()), "threshold": tau, "rank": thr["rank"],
                      "resolvable_1pct": thr["resolvable"], "alpha_min": thr["alpha_min"],
                      "status": "CONFORMAL_1PCT_RESOLVABLE" if thr["resolvable"] else "observed_screen_only",
                      "threshold_all_blocks": tau_all})
        for store, t in ((calls, tau), (calls_all, tau_all)):
            store["intact"] += (finite(intact[ev]) > t).tolist()
            if sham is not None:
                store["sham"] += (finite(np.asarray(sham, float)[ev]) > t).tolist()
            for L, scores in inj.items():
                store[L] += (finite(np.asarray(scores, float)[ev]) > t).tolist()
    rate = lambda c: float(np.mean(c)) if len(c) else math.nan  # noqa: E731
    return {"label": TAG, "in_sample_smoke_only": in_sample, "calibration": "G[(k+1)%5], 2 maps, 1 seeded block/cell",
            "calibration_status": "observed_screen_only" if not all(f["resolvable_1pct"] for f in folds)
            else "CONFORMAL_1PCT_RESOLVABLE", "folds": folds,
            "fpr_intact": rate(calls["intact"]), "n_intact": len(calls["intact"]), "f_intact": int(sum(calls["intact"])),
            "fpr_sham": rate(calls["sham"]) if sham is not None else None, "n_sham": len(calls["sham"]),
            "f_sham": int(sum(calls["sham"])),
            "S": {L: rate(calls[L]) for L in inj}, "n_trials": {L: len(calls[L]) for L in inj},
            "h": {L: int(sum(calls[L])) for L in inj},
            "d_prime": {L: glrt.compute_d_prime(inj[L], intact) for L in inj},
            "auc_vs_intact": {L: glrt.compute_auc(finite(inj[L]), finite(intact)) for L in inj},
            "sensitivity_all_calibration_blocks": {
                "fpr_intact": rate(calls_all["intact"]), "f_intact": int(sum(calls_all["intact"])),
                "fpr_sham": rate(calls_all["sham"]) if sham is not None else None,
                "S": {L: rate(calls_all[L]) for L in inj}}}


def pooled_curve(units, intact, inj, sham=None, seed=119):
    """Cross-check on all tune maps pooled: one seeded block per cell calibrates the threshold (the unit of the
    final frozen threshold), every other block is scored. The same cells calibrate and evaluate, so this is not
    out-of-fold; it shows only what the threshold does once ``n_c >= 99`` makes the 1% rank exist."""
    intact = np.asarray(intact, dtype=np.float64)
    chosen = one_block_per_cell(units, np.ones(len(units), bool), intact, seed, 99)
    thr = glrt.empirical_threshold(intact[chosen], S.INTACT_MAX)
    rest = np.ones(len(units), bool)
    rest[chosen] = False
    tau = thr["threshold"]
    rate = lambda v: float((finite(np.asarray(v, float)[rest]) > tau).mean()) if rest.any() else math.nan  # noqa: E731
    return {"label": TAG, "note": "pooled maps, same cells calibrate and evaluate: cross-check, not out-of-fold",
            "n_c": int(thr["n_c"]), "rank": thr["rank"], "resolvable_1pct": thr["resolvable"],
            "status": S.conformal_status(int(thr["n_c"]))["status"], "threshold": tau,
            "n_eval_blocks": int(rest.sum()), "fpr_intact": rate(intact),
            "fpr_sham": rate(sham) if sham is not None else None, "S": {L: rate(v) for L, v in inj.items()},
            "n_trials": {L: int(np.isfinite(np.asarray(v, float)[rest]).sum()) for L, v in inj.items()}}


def quantiles(values):
    v = finite(values)
    if not len(v):
        return {"n": 0}
    q = np.percentile(v, [5, 25, 50, 75, 95])
    return {"n": len(v), "p05": q[0], "p25": q[1], "median": q[2], "p75": q[3], "p95": q[4], "mean": v.mean()}


def git(*args):
    out = subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, timeout=120)
    return out.stdout.strip() if out.returncode == 0 else "unknown"


def e0_config(i, name):
    return {"C": f"E{i:02d}", "P": "single_view", "S": {"architecture": name, "block_px": BLOCK, "flank_px": FLANK},
            "D": "none", "F": len(S.TUNE_GROUPS), "E": "E0", "R": 119}


def method_score(unit, method, variant):
    if method == "GLRT":
        return unit["T"] if variant == "intact" else unit["T_inj"][variant]
    return unit["e0"][variant][method]


def paired_counts(injected, intact) -> dict:
    """Within-block comparison of one method: on how many blocks the spliced score exceeds the un-spliced score
    of the same block. ``paired_auc = (k + ties / 2) / n``; ``ratio`` is the exact ``k/n``."""
    a, b = np.asarray(injected, dtype=np.float64), np.asarray(intact, dtype=np.float64)
    both = np.isfinite(a) & np.isfinite(b)
    k, ties, n = int((a[both] > b[both]).sum()), int((a[both] == b[both]).sum()), int(both.sum())
    return {"k": k, "ties": ties, "n": n, "ratio": f"{k}/{n}", "paired_auc": (k + 0.5 * ties) / n if n else math.nan}


def fitted_profile(units_m) -> dict:
    """Least squares of the mean rectified profile of the surviving blocks on ``[1, u, erf(u / w), kernel]``."""
    mean = np.mean([x["profile"] for x in units_m], axis=0)[HALF - _TH:HALF + _TH + 1]
    coef, *_ = np.linalg.lstsq(STEP_DESIGN, mean, rcond=None)
    return {"n_blocks": len(units_m), "mean_profile_raw_counts": mean,
            "coefficients": dict(zip(("constant", "slope", "density_step", "fringe_kernel"), coef)),
            "step_profile": coef[2] * STEP_DESIGN[:, 2], "fringe_profile": coef[3] * STEP_DESIGN[:, 3],
            "residual_rms": float(np.sqrt(np.mean((mean - STEP_DESIGN @ coef) ** 2)))}


def _ar1(rng, shape, rho, axis, burn: int = 64):
    """Unit-variance stationary AR(1) noise along ``axis`` (a burn-in is drawn and cut off)."""
    full = list(shape)
    full[axis] += burn
    e = rng.standard_normal(full) * math.sqrt(1.0 - rho * rho)
    x = np.moveaxis(e, axis, 0).copy()
    for i in range(1, len(x)):
        x[i] += rho * x[i - 1]
    return np.moveaxis(x[burn:], 0, axis)


def mc_sanity(seed: int, n_blocks: int = MC_BLOCKS) -> dict:
    """Analytic against empirical ``d'`` of the frozen GLRT window statistic on clean synthetic blocks.

    Stationary noise, AR(1) along the membrane (``MC_RHO_S``) and across it (``MC_RHO_U``, an AR(1) filter of the
    along-membrane series), plus the CTF kernel at one fixed amplitude on the centre column; no step, no partner,
    no clutter. The amplitude is set once so that the median analytic ``d'`` of a 96-row window is
    ``MC_TARGET_D96`` on a pilot set. Per case, ``n_blocks`` intact blocks give the analytic ``theta_flank / SE``
    and the null ``T``; ``n_blocks`` independent blocks without the kernel on the window rows give the ``T`` of
    a complete break. ``empirical`` is ``compute_d_prime`` of the two ``T`` samples. ``192_long_baseline`` is the
    same 192-row window with 2 x 104 baseline rows instead of 2 x 8. Nothing of the GLRT is changed."""
    rng = np.random.default_rng([int(seed), 1904])
    width = 2 * HALF + 1
    kernel = np.zeros(width)
    kernel[HALF - _TH:HALF + _TH + 1] = glrt.estimate_template_ctf_informed(2 * _TH + 1)
    kernel /= np.linalg.norm(kernel)

    def noise(n_rows):
        x = _ar1(rng, (n_rows, width), MC_RHO_S, 0)
        y = x.copy()
        for j in range(1, width):
            y[:, j] = MC_RHO_U * y[:, j - 1] + math.sqrt(1.0 - MC_RHO_U ** 2) * x[:, j]
        return y

    def score(n_rows, start, length, amplitude, broken):
        keep = np.ones(n_rows)
        if broken:
            keep[start:start + length] = 0.0
        res = glrt.glrt_score_segments(noise(n_rows) + amplitude * keep[:, None] * kernel[None, :], [start], [length])
        return float(res["T"][0]), float(res["d_prime_analytic"][0]), float(res["rho_s"][0]), int(res["n_flank"][0])

    pilot = [score(N_ROWS, FLANK + 48, 96, 1.0, False)[1] for _ in range(200)]
    amplitude = MC_TARGET_D96 / float(np.median(pilot))
    cases = {"96": (N_ROWS, FLANK + 48, 96), "144": (N_ROWS, FLANK + 24, 144), "192": (N_ROWS, FLANK, 192),
             "192_long_baseline": (BLOCK + 2 * (HALF + 104), HALF + 104, 192)}
    out = {}
    for name, (n_rows, start, length) in cases.items():
        intact = np.array([score(n_rows, start, length, amplitude, False) for _ in range(n_blocks)])
        broken = np.array([score(n_rows, start, length, amplitude, True) for _ in range(n_blocks)])
        analytic, empirical = float(np.median(intact[:, 1])), glrt.compute_d_prime(broken[:, 0], intact[:, 0])
        deviation = analytic / empirical - 1.0
        out[name] = {"window_rows": length, "block_rows": n_rows, "baseline_rows_outside_H": int(intact[0, 3]),
                     "analytic_d_prime_median": analytic, "analytic_d_prime_mean": float(intact[:, 1].mean()),
                     "analytic_d_prime_iqr": float(np.subtract(*np.percentile(intact[:, 1], [75, 25]))),
                     "empirical_d_prime": empirical, "analytic_over_empirical_minus_1": deviation,
                     "within_10pct": bool(abs(deviation) <= MC_TOLERANCE),
                     "null_T_mean": float(intact[:, 0].mean()), "null_T_variance": float(intact[:, 0].var(ddof=1)),
                     "null_share_above_2p326": float((intact[:, 0] > NAIVE_Z).mean()),
                     "break_T_mean": float(broken[:, 0].mean()), "break_T_variance": float(broken[:, 0].var(ddof=1)),
                     "rho_s_estimated_median": float(np.median(intact[:, 2])), "rho_s_true": MC_RHO_S}
    gate_rows = [str(r) for r in G1A_ROWS]
    return {"definition": "clean synthetic stationary blocks, whitening sigma_s_x_sigma_u, fixed amplitude; analytic "
                          "= median theta_flank / SE over intact blocks, empirical = d' between complete-break and "
                          "intact T of the same fixed window",
            "n_blocks_per_arm": n_blocks, "seed": [int(seed), 1904], "rho_s": MC_RHO_S, "rho_u": MC_RHO_U,
            "amplitude": amplitude, "tolerance": MC_TOLERANCE, "cases": out,
            "within_10pct_by_g1a_rows": {r: out[r]["within_10pct"] for r in gate_rows},
            "within_10pct_all_g1a_rows": all(out[r]["within_10pct"] for r in gate_rows),
            "gating": False}


def physics_diagnostics(units, glrt_out, matched, seed) -> dict:
    """Reported-only readings of why the numbers look as they do. No statistic, scale, basis or threshold of the
    GLRT is changed: every variant is the frozen scan run with a different documented switch."""
    out = {"label": TAG, "gating": False, "glrt_retuned": False, "by_membrane": {}}
    for m in MEMBRANES:
        u = units[m]
        if not u:
            continue
        col = lambda key, L: np.array([S._num(x["g1a_parts"][L][key]) for x in u])  # noqa: E731
        med = lambda v: float(np.median(finite(v))) if len(finite(v)) else math.nan  # noqa: E731
        d = {L: col("d_prime_analytic", L) for L in G1A_ROWS}
        n_flank = {L: med(col("n_flank", L)) for L in G1A_ROWS}
        with np.errstate(invalid="ignore", divide="ignore"):
            per_block_ratio = d[192] / d[96]
            expected_se_ratio = math.sqrt((1 / 192 + 1 / n_flank[192]) / (1 / 96 + 1 / n_flank[96]))
        fixed = {L: {"empirical_d_prime_fixed_window": glrt.compute_d_prime(
                         [x["T_fixed"].get(L, {}).get("inj", math.nan) for x in u],
                         [x["T_fixed"].get(L, {}).get("intact", math.nan) for x in u]),
                     "null_T_variance_fixed_window": float(np.var(finite(
                         [x["T_fixed"].get(L, {}).get("intact", math.nan) for x in u]), ddof=1)),
                     "null_T_mean_fixed_window": float(np.mean(finite(
                         [x["T_fixed"].get(L, {}).get("intact", math.nan) for x in u]))),
                     "auc_fixed_window": glrt.compute_auc(
                         finite([x["T_fixed"].get(L, {}).get("inj", math.nan) for x in u]),
                         finite([x["T_fixed"].get(L, {}).get("intact", math.nan) for x in u]))}
                 for L in INJ_LENGTHS}
        growth = {
            "analytic_D_m_median": {L: med(d[L]) for L in G1A_ROWS},
            "analytic_D_m_iqr_across_blocks": {L: float(np.subtract(*np.percentile(finite(d[L]), [75, 25])))
                                               for L in G1A_ROWS},
            "ratio_192_over_96_of_medians": med(d[192]) / med(d[96]),
            "ratio_192_over_96_median_of_block_ratios": med(per_block_ratio[np.isfinite(per_block_ratio)
                                                                              & (d[96] > 0)]),
            "sqrt2_reference": math.sqrt(2.0),
            "baseline_rows_outside_H_median": n_flank,
            "theta_flank_median": {L: med(col("theta_flank", L)) for L in G1A_ROWS},
            "se_median": {L: med(col("se", L)) for L in G1A_ROWS},
            "rho_s_median": {L: med(col("rho_s", L)) for L in G1A_ROWS},
            "se_192_over_96_measured": med(col("se", 192)) / med(col("se", 96)),
            "se_192_over_96_expected_from_row_counts_equal_noise": expected_se_ratio,
            "fixed_window": fixed,
            "analytic_over_empirical_fixed_window_minus_1": {
                L: med(d[L]) / fixed[L]["empirical_d_prime_fixed_window"] - 1.0 for L in G1A_ROWS},
            "scan_injected_d_prime_oof": {L: glrt_out[m]["oof_curve"]["d_prime"][L] for L in INJ_LENGTHS},
            "consistency_max_abs_diff_vs_analytic_d_prime": float(np.nanmax(np.abs(np.concatenate(
                [d[L] - np.array([S._num(x["d_analytic"][L]) for x in u]) for L in G1A_ROWS]))))}

        ratios, kept, rows_mf02 = {}, {}, {}
        for L in (*MF02_ROWS, "pooled"):
            picks = [x["mf02"][k] for x in u for k in (MF02_ROWS if L == "pooled" else (L,)) if k in x["mf02"]]
            before = np.array([S._num(p["step_before"]) for p in picks])
            after = np.array([S._num(p["step_after"]) for p in picks])
            with np.errstate(invalid="ignore", divide="ignore"):
                v = after / before
                k_ratio = (np.array([S._num(p["kernel_after"]) for p in picks])
                           / np.array([S._num(p["kernel_before"]) for p in picks]))
            n_all = len(u) * (len(MF02_ROWS) if L == "pooled" else 1)
            nan_fraction = 1.0 - float(np.isfinite(v).sum()) / n_all if n_all else 1.0
            v_med = med(v)
            both = np.isfinite(before) & np.isfinite(after)
            rows_mf02[L] = {"n_splices": n_all, "n_finite": int(np.isfinite(v).sum()), "nan_fraction": nan_fraction,
                            "step_kept_v_median": v_med, "abs_v_minus_1": abs(v_med - 1.0),
                            "step_kept_v_quantiles": quantiles(v),
                            "step_kept_pooled_slope": float((after[both] @ before[both]) / (before[both] @ before[both]))
                            if both.any() else math.nan,
                            "step_before_median_counts": med(before), "step_after_median_counts": med(after),
                            "fringe_kernel_kept_median": med(k_ratio),
                            "tolerance": S.MF02_TOL, "max_nan": S.MF02_MAX_NAN,
                            "status": S.mf02_status(v_med, nan_fraction)}
        mf02 = {"definition": "v = density-step coefficient of the mean profile of the splice rows after the splice "
                              "/ before it, fit [1, u, erf(u / 1.5 px), kernel] on 21 columns; the median over "
                              "the accepted splices of 96 / 144 / 192 rows per membrane is compared with "
                              "|v - 1| <= 0.15 and NaN <= 10%",
                "shared_by": "the GLRT and S02_coupled_dp_b24 score the same spliced pixels of the same rectified "
                             "ribbon, so one v describes both",
                "by_rows": rows_mf02, "status": rows_mf02["pooled"]["status"]}

        variants = {}
        for name in (*DIAG_VARIANTS, *KERNEL_VARIANTS):
            sel = [x["diag"][name] for x in u if name in x.get("diag", {})]
            if not sel:
                continue
            t_i, t_j = [s["intact"]["T"] for s in sel], [s["inj"]["T"] for s in sel]
            f_i, f_j = [s["intact"]["T192"] for s in sel], [s["inj"]["T192"] for s in sel]
            best_i = Counter(s["intact"]["best"] for s in sel)
            best_j = Counter(s["inj"]["best"] for s in sel)
            variants[name] = {
                "n_blocks": len(sel),
                "switches": dict(zip(("whitening", "partner_columns_projected", "lwo_clutter_rows"),
                                     DIAG_VARIANTS[KERNEL_VARIANTS.get(name, name)])),
                "kernel": "empirical, tile-level leave-one-block-out" if name in KERNEL_VARIANTS
                          else "CTF-informed (frozen)",
                "auc_scan_192": glrt.compute_auc(finite(t_j), finite(t_i)),
                "auc_fixed_192": glrt.compute_auc(finite(f_j), finite(f_i)),
                "d_prime_scan_192": glrt.compute_d_prime(t_j, t_i),
                "d_prime_fixed_192": glrt.compute_d_prime(f_j, f_i),
                "paired_scan_192": paired_counts(t_j, t_i), "paired_fixed_192": paired_counts(f_j, f_i),
                "null_scan_T_median": med(t_i), "null_fixed_192_T_variance": float(np.var(finite(f_i), ddof=1)),
                "eta_median": med([s["intact"]["eta"] for s in sel]),
                "null_scan_won_by_rows": {L: best_i.get(L, 0) for L in SCAN_LENGTHS},
                "null_scan_share_won_by_24_rows": best_i.get(24, 0) / len(sel),
                "splice_scan_share_won_by_192_rows": best_j.get(192, 0) / len(sel)}
        check = {"glrt_variant_vs_T": float(np.nanmax(np.abs([x["diag"]["glrt"]["intact"]["T"] - x["T"]
                                                             for x in u if "glrt" in x.get("diag", {})] or [0.0]))),
                 "s02_variant_vs_e0_score": float(np.nanmax(np.abs(
                     [x["diag"]["s02_as_run"]["intact"]["T"] - x["e0"]["intact"]["S02_coupled_dp_b24"]
                      for x in u if "s02_as_run" in x.get("diag", {})] or [0.0])))}
        pooled = glrt_out[m]["pooled_10map_crosscheck"]
        out["by_membrane"][m] = {
            "growth_96_to_192": growth, "mf02_density_step": mf02,
            "s02_vs_glrt": {"variants": variants, "consistency_max_abs_diff": check,
                            "matched_auc_192": {k: matched[m]["methods"][k]["auc_vs_intact"][192]
                                                for k in ("GLRT", "S02_coupled_dp_b24")} if m in matched else {},
                            "ctf_kernel_fit_residual_rms_counts": fitted_profile(u)["residual_rms"],
                            "baseline_rows_outside_H_at_192": 2 * (FLANK - S.MARGIN_B_V2)},
            "conformal_rank_note": {
                "n_c": pooled["n_c"], "rank_1pct": pooled["rank"],
                "threshold_is_calibration_maximum": pooled["rank"] == pooled["n_c"],
                "smallest_n_c_with_rank_below_maximum": 199,
                "note": "rank = ceil((n_c + 1) * 0.99); for 99 <= n_c <= 198 the rank equals n_c, so the 1% "
                        "threshold is the single largest calibration score"}}
    out["analytic_vs_mc_synthetic"] = mc_sanity(seed)
    return out


RULE_TEXT = {
    1: "Integrity: coordinate round-trip <= 0.5 px, 0 SearchMap/overlap leaks, 0 border chords, LWO invariance "
       "bit-identical; else INVALID_EVALUATOR",
    2: "Geometry retention: >= 50% of eligible annotated arc length retained (both membranes); else GREP",
    3: "Registration: withheld-landmark residual median <= 2 px (P90 <= 5 px), >= 30 paired arcs over >= 4 tune "
       "maps; on failure continue single-view only (fusion/IUT disabled)",
    4: "G1a per membrane on D_m(L) = max(d'_single, d'_fused) (single only if rule 3 failed): D_m(192) < 2.58 -> "
       "RETIRED_G1A; elif D_m(96) < 2.58 -> M2_COARSE; elif D_m(192) < 3.28 -> M2_MARGINAL; else M2_FULL; both "
       "retired -> SKIPP, else M2_PROCEED"}


def ordered_rules(g1, integrity, arc, reg, d_m, mc) -> list:
    """``G1`` rules 1-4 in their frozen order, each with the frozen text, the measured numbers and the verdict
    taken from ``glrt.evaluate_g1_g1a`` (nothing is decided here)."""
    r1, r2, r3 = g1["rule1_integrity"], g1["rule2_arc_retention"], g1["rule3_registration"]
    lwo = integrity["lwo_invariance"]
    rules = [
        {"rule": 1, "name": "Integrity", "text": RULE_TEXT[1], "evaluated": True,
         "measured": {"coordinate_roundtrip_max_px": integrity["coordinate_roundtrip_max_px"], "limit_px": 0.5,
                      "lwo_checked": lwo["n_checked"], "lwo_failed": lwo["n_failed"],
                      "searchmap_leaks": integrity["searchmap_leaks"], "overlap_leaks": integrity["overlap_leaks"],
                      "border_chords": integrity["border_chords"]},
         "verdict": "PASS" if r1["ok"] else "INVALID_EVALUATOR"},
        {"rule": 2, "name": "Geometry retention", "text": RULE_TEXT[2], "evaluated": bool(r2["evaluated"]),
         "measured": {m: arc[m]["retention_fraction"] for m in arc}, "limit": glrt.ARC_RETENTION_MIN,
         "verdict": ("PASS" if r2["ok"] else "GREP") if r2["evaluated"] else "NOT_EVALUATED"},
        {"rule": 3, "name": "Registration", "text": RULE_TEXT[3], "evaluated": bool(r3["evaluated"]),
         "measured": {k: reg.get(k) for k in ("withheld_landmarks_measured", "median_px", "p90_px",
                                               "n_arcs_passing_qc", "n_arcs_measured", "n_maps")},
         "limits": reg.get("thresholds"),
         "verdict": (("PASS: PAIRED_MORPHOMETRY_ELIGIBLE" if r3["ok"] else "FAILED: SINGLE_VIEW_DIAGNOSTIC")
                     if r3["evaluated"] else "NOT_EVALUATED")},
        {"rule": 4, "name": "G1a", "text": RULE_TEXT[4], "evaluated": g1["rule4_g1a"] is not None,
         "measured": {"analytic_D_m": d_m, "D_m_source": g1["d_m_source"],
                      "analytic_vs_mc_within_10pct": mc["within_10pct_by_g1a_rows"],
                      "analytic_vs_mc_gating": False},
         "limits": {"d_prime_single": S.D_PRIME_SINGLE, "d_prime_scan": S.D_PRIME_SCAN},
         "verdict": ({"membranes": g1["membrane_status"], "decision": g1["decision"]}
                     if g1["rule4_g1a"] is not None else "NOT_EVALUATED")}]
    return rules


def run(args, out: Path, data_root: Path, selftest: dict) -> dict:
    maps = [SMOKE_MAP] if args.smoke else sorted(S.TUNE_IDS)
    index = G.TuneIndex(data_root, maps=maps)
    index.assert_tune_only()
    group_of = {m: g for g, grp in enumerate(S.TUNE_GROUPS) for m in grp}
    census = json.loads((M0_DIR / "tune_cell_census.json").read_text())
    m0_cells = [c for c in census["cells"] if c["searchmap"] in maps]
    m0 = {"cells": len(m0_cells), "n_c_upper_bound": sum(c["blocks_packed_excl_ms0123"] > 0 for c in m0_cells),
          "blocks_packed": sum(c["blocks_packed_excl_ms0123"] for c in m0_cells),
          "eligible_rows": sum(c["eligible_rows_excl_ms0123"] for c in m0_cells)}
    ledger_path = out / "exploration_ledger.jsonl"
    configs = [e0_config(i, name) for i, name in enumerate(glrt.E0_BASELINES)]
    ledger.precommit_configs(ledger_path, configs, stage="E0")
    tiles = sorted(index.annotations)
    pairs = registration.load_tune_overlaps(index)
    registration.assert_tune_pairs(pairs, maps)
    ctx = mp.get_context("forkserver")
    t0 = time.time()
    with ctx.Pool(args.workers, initializer=init_worker, initargs=(str(data_root), maps)) as pool:
        reg_async = pool.map_async(reg_task, range(len(pairs)), chunksize=1)
        cells = [c for part in pool.imap_unordered(tile_task, tiles, chunksize=1) for c in part]
        arcs = [a for part in reg_async.get() for a in part]
    scoring_wall = time.time() - t0
    cells.sort(key=lambda c: c["cell"])
    units = {m: [] for m in MEMBRANES}
    attrition = {m: Counter() for m in MEMBRANES}
    lwo = Counter()
    for c in cells:
        for b in sorted(c["blocks"], key=lambda b: b["start"]):
            lwo.update(b["lwo"])
            for m in MEMBRANES:
                rec = b["mem"][m]
                attrition[m][rec["status"]] += 1
                if rec["status"] == "OK":
                    units[m].append(dict(rec, cell=c["cell"], map=c["map"], tile=c["tile"], xy=b["xy"],
                                         inj_start=b["inj_start"], block_start=b["start"],
                                         group=group_of[c["map"]], media=index.media[c["map"]],
                                         stratum=index.defocus_stratum(c["map"])))

    # ---- attrition, n_c, cross-tab
    n_c = {m: len({u["cell"] for u in units[m]}) for m in MEMBRANES}
    upper = m0["n_c_upper_bound"]
    eligible_rows = sum(c["eligible_rows"] for c in cells)
    survival = {m: {"blocks_m0_packed": int(sum(attrition[m].values())), "blocks_surviving": len(units[m]),
                    "attrition_by_reason": dict(attrition[m]), "n_c_cells": n_c[m], "n_c_m0_upper_bound": upper,
                    "retention_pct_of_m0": 100.0 * n_c[m] / upper if upper else math.nan,
                    "n_c_ge_99": n_c[m] >= S.CONFORMAL_MIN_NC, "n_maps": len({u["map"] for u in units[m]}),
                    "windows_dropped_for_clutter": int(sum(u["n_clutter_dropped"] for u in units[m])),
                    "blocks_with_a_clutter_dropped_window": int(sum(u["n_clutter_dropped"] > 0 for u in units[m]))}
                for m in MEMBRANES}
    arc = {m: {"eligible_rows_m0_annotation": eligible_rows, "eligible_rows_m0_census": m0["eligible_rows"],
               "rows_in_packed_blocks": BLOCK * int(sum(attrition[m].values())),
               "surviving_eligible_rows": BLOCK * len(units[m]),
               "retention_fraction": BLOCK * len(units[m]) / eligible_rows if eligible_rows else math.nan,
               "threshold": glrt.ARC_RETENTION_MIN,
               "retention_of_packed_block_rows": len(units[m]) / max(sum(attrition[m].values()), 1),
               "definition": "core rows of surviving 192-row blocks (not MS0..MS5) / eligible annotated rows "
                             "(not MS0..MS3, not duplicated); rows outside a packed block count as not retained"}
           for m in MEMBRANES}
    crosstab = {m: {f"{med} x {st}": {"cells": len({u["cell"] for u in sel}), "blocks": len(sel),
                                       "maps": len({u["map"] for u in sel})}
                    for med in sorted(set(index.media.values())) for st in ("-5um", "-10um")
                    for sel in [[u for u in units[m] if u["media"] == med and u["stratum"] == st]]}
                for m in MEMBRANES}

    # ---- overlap registration: rule 3 on withheld-landmark residuals of the arcs that pass the both-view QC
    ok_arcs = [a for a in arcs if a["accepted"] and math.isfinite(a["residual_px"]) and a["residual_px"] <= REG_MAX_PX]
    prior_delta = [a["prior_delta_px"] for a in arcs if a["accepted"]]
    reg = dict(registration.aggregate_withheld_residuals(arcs, S.PIXEL_NM), label=TAG,
               residual_definition=registration.WITHHELD_RESIDUAL_DEFINITION)
    reg.update({
        "status": "MEASURED_WITHHELD_LANDMARKS" if reg["withheld_landmarks_measured"] else "INCOMPLETE",
        "overlap_pairs": len(pairs), "arcs_ge96_tested": len(arcs),
        "arcs_accepted_both_views_qc": sum(a["accepted"] for a in arcs), "arcs_accepted_le_2px": len(ok_arcs),
        "arcs_accepted_le_2px_ge256": sum(a["rows"] >= N_ROWS for a in ok_arcs),
        "replicated_blocks_packed": sum(a["blocks_packed"] for a in ok_arcs),
        "replicated_n_c_cells": len({a["cell"] for a in ok_arcs if a["blocks_packed"]}),
        "maps_with_accepted_arcs": len({a["map"] for a in ok_arcs}),
        "residual_px": quantiles([a["residual_px"] for a in arcs if a["accepted"]]), "threshold_px": REG_MAX_PX,
        "arcs_measured_by_map": dict(Counter(a["map"] for a in arcs if a["accepted"]
                                             and math.isfinite(a["residual_px"]))),
        "landmarks_measured": sum(a["withheld"]["n_landmarks"] for a in arcs if a["withheld"]),
        "landmark_regions_disjoint_all": all(a["withheld"]["regions_disjoint"] is True for a in arcs
                                             if a["withheld"] and a["withheld"]["measured"]),
        "not_measured_reasons": dict(Counter(a["withheld"]["reason"] for a in arcs
                                             if a["withheld"] and not a["withheld"]["measured"])),
        "prior_delta_px_not_rule3": dict(quantiles(prior_delta), definition="refined-minus-prior translation of "
                                         "the QC-passing arcs; reported only, never used for rule 3"),
        "reject_reasons": dict(Counter(a["reason"] or "accepted" for a in arcs))})

    # ---- GLRT: un-injected behaviour, G[k+1] out-of-fold curve, pooled cross-check, analytic D_m(L)
    glrt_out, d_m = {}, {}
    for m in MEMBRANES:
        u = units[m]
        if not u:
            continue
        intact = [x["T"] for x in u]
        inj = {L: [x["T_inj"][L] for x in u] for L in INJ_LENGTHS}
        sham = [x["T_sham"] for x in u]
        d_m[m] = {L: float(np.median(finite([x["d_analytic"][L] for x in u]))) if len(finite(
            [x["d_analytic"][L] for x in u])) else math.nan for L in G1A_ROWS}
        glrt_out[m] = {
            "label": TAG, "scan_lengths_rows": list(SCAN_LENGTHS), "scan_candidates": glrt.N_SCAN_CANDIDATES,
            "oof_curve": oof_curve(u, intact, inj, sham, args.seed),
            "pooled_10map_crosscheck": pooled_curve(u, intact, inj, sham, args.seed),
            "analytic_D_m": {"definition": "median over surviving blocks of the block median of theta_flank / SE "
                                           "over the G1a windows of L rows (stride 24), rows outside H only",
                             "median": d_m[m],
                             "quantiles": {L: quantiles([x["d_analytic"][L] for x in u]) for L in G1A_ROWS},
                             "share_blocks_ge_2p58": {L: float(np.mean(np.asarray(
                                 [x["d_analytic"][L] for x in u], float) >= S.D_PRIME_SINGLE)) for L in G1A_ROWS},
                             "n_blocks_non_finite": {L: int((~np.isfinite(np.asarray(
                                 [x["d_analytic"][L] for x in u], float))).sum()) for L in G1A_ROWS}},
            "uninjected": {"n_blocks": len(u), "T_scan": quantiles(intact),
                           "call_rate_nominal_z_2p326": float(np.mean(np.asarray(intact) > NAIVE_Z)),
                           "rho_s_lag1_core_window": quantiles([x["rho_s"] for x in u]),
                           "rho_u_lag1_core_window": quantiles([x["rho_u"] for x in u]),
                           "eta": quantiles([x["eta"] for x in u]),
                           "eta_status": dict(Counter(x["eta_status"] for x in u)),
                           "eta_status_before_exclusion_MS5": attrition[m].get("MS5_UNREADABLE_SNR", 0),
                           "n_candidates": dict(Counter(int(x["n_candidates"]) for x in u)),
                           "max_window_clutter_fraction": quantiles([x["clutter_fraction"] for x in u]),
                           "best_length_rows": dict(Counter(int(x["best_length"]) for x in u))}}

    # ---- G1 rule 1 (integrity), measured
    roundtrip = [u["roundtrip_px"] for m in MEMBRANES for u in units[m]]
    all_blocks = [b for c in cells for b in c["blocks"]]
    fold_leaks = 0
    for k in range(len(S.TUNE_GROUPS)):
        roles = S.tune_fold(k)
        used = [set(roles[r]) for r in ("eval", "calibration", "early_stop", "fit")]
        fold_leaks += sum(len(a & b) for i, a in enumerate(used) for b in used[i + 1:])
        fold_leaks += int(set(roles["calibration"]) != set(S.TUNE_GROUPS[(k + 1) % len(S.TUNE_GROUPS)]))
    protected = set(S.LOCKED_IDS) | set(S.SEALED_IDS)
    seen_maps = {c["map"] for c in cells} | {a["map"] for a in arcs} | {p.searchmap for p in pairs}
    integrity = {
        "coordinate_roundtrip_max_px": float(np.max(roundtrip)) if roundtrip else math.nan,
        "coordinate_roundtrip": dict(quantiles(roundtrip), max=float(np.max(roundtrip)) if roundtrip else math.nan,
                                     definition="image-space residual of ribbon_to_image -> image_to_ribbon -> "
                                                "ribbon_to_image at the snapped OM and IM centres, every row of "
                                                "every surviving block"),
        "searchmap_leaks": int(len(seen_maps & protected) + len(seen_maps - set(maps)) + fold_leaks
                               + (0 if selftest["all_denied"] else 1)),
        "searchmap_leak_parts": {"protected_maps_seen": len(seen_maps & protected),
                                 "maps_outside_run": len(seen_maps - set(maps)), "fold_role_overlaps": fold_leaks,
                                 "firewall_mode": selftest["mode"], "firewall_probes_denied": selftest["all_denied"]},
        "overlap_leaks": int(sum(b["duplicate_rows"] for b in all_blocks)
                             + sum(p.searchmap not in maps for p in pairs)),
        "overlap_leak_parts": {"duplicate_exposure_rows_in_blocks": int(sum(b["duplicate_rows"] for b in all_blocks)),
                               "overlap_pairs_outside_run": int(sum(p.searchmap not in maps for p in pairs)),
                               "note": "an overlap pair lies inside one SearchMap and folds never split a SearchMap"},
        "border_chords": int(sum(b["border_chord_rows"] for b in all_blocks)),
        "border_chord_definition": f"block rows (core and flanks, all {len(all_blocks)} laid-out blocks) in MS0 or "
                                   f"MS1, or within {BORDER_CHORD_PX} px of the outer tile edge",
        "ineligible_rows_in_blocks": int(sum(b["ineligible_rows"] for b in all_blocks)),
        "lwo_invariance": {"n_checked": int(lwo["n_checked"]), "n_failed": int(lwo["n_failed"])
                           + int(lwo["n_dp_mismatch"]), "n_window_statistic_changed": int(lwo["n_t_changed"]),
                           "n_dp_reruns_on_injected_pixels": int(lwo["n_dp_reruns"]),
                           "n_dp_reruns_not_bit_identical": int(lwo["n_dp_mismatch"]),
                           "invariant_quantities": ["dp_offset_OM", "dp_offset_IM", "rectified_rows_outside_W",
                                                    "clutter_mask_hold_H", *INVARIANT_KEYS],
                           "mutations": ["row permutation inside W", "permutation, x -> -7x + 1000, 50 sd noise"],
                           "windows": ["core (192 rows)", f"the drawn {SHAM_ROWS}-row window"]}}
    diagnostics = {m: {"n_c": n_c[m], "n_c_ge_99": n_c[m] >= S.CONFORMAL_MIN_NC,
                       "S_oof": glrt_out[m]["oof_curve"]["S"], "d_prime_injected_oof": glrt_out[m]["oof_curve"]["d_prime"],
                       "fpr_intact_oof": glrt_out[m]["oof_curve"]["fpr_intact"],
                       "fpr_sham_oof": glrt_out[m]["oof_curve"]["fpr_sham"],
                       "S_pooled_10map": glrt_out[m]["pooled_10map_crosscheck"]["S"]} for m in glrt_out}
    g1 = glrt.evaluate_g1_g1a(d_m, integrity=integrity, arc_retention={m: arc[m]["retention_fraction"] for m in arc},
                              registration=reg["registration_gate_input"], diagnostics=diagnostics)
    rule3 = g1["rule3_registration"]
    if bool(rule3["ok"]) != bool(reg["rule3_ok"]):
        raise RuntimeError("rule 3: the registration aggregate and the gate disagree")
    reg.update(rule3_status=rule3["status"], rule3_ok=bool(rule3["ok"]), rule3_evaluated=bool(rule3["evaluated"]))
    floors_met = (reg["replicated_blocks_packed"] >= REPLICATED_FLOORS["N_intact"]
                  and reg["replicated_n_c_cells"] >= REPLICATED_FLOORS["n_c"])
    replicated_state = {
        "rule3_status": rule3["status"], "paired_morphometry_eligible": bool(rule3["ok"]),
        "replicated_break_blocks": "UNRESOLVED", "fused_d_prime_computed": False,
        "replicated_blocks_packed": reg["replicated_blocks_packed"],
        "replicated_n_c_cells": reg["replicated_n_c_cells"], "floors": REPLICATED_FLOORS,
        "floors_met_geometry_only": bool(floors_met)}
    g1.update(label=TAG, integrity_measured=integrity, arc_retention_measured=arc, replicated_modes=replicated_state,
              fused_d_prime=f"not computed (rule 3 is {rule3['status']}): no replicated shams or injections were "
                            f"scored and {reg['replicated_blocks_packed']} packed replicated blocks on "
                            f"{reg['replicated_n_c_cells']} cells stand against floors of "
                            f"{REPLICATED_FLOORS['N_intact']} blocks and {REPLICATED_FLOORS['n_c']} cells, so "
                            "D_m = single view and the replicated modes stay UNRESOLVED")

    # ---- matched E0 comparison: one trial set per (membrane, L) for the GLRT and the seven baselines
    e0, matched = {name: {} for name in glrt.E0_BASELINES}, {}
    for m in MEMBRANES:
        u_all = units[m]
        base_ok = [x for x in u_all if all(math.isfinite(S._num(method_score(x, k, "intact"))) for k in METHODS)]
        if not base_ok:
            continue
        trial_ok = {L: np.array([all(math.isfinite(S._num(method_score(x, k, L))) for k in METHODS) for x in base_ok])
                    for L in INJ_LENGTHS}
        curves = {}
        for k in METHODS:
            intact = [method_score(x, k, "intact") for x in base_ok]
            inj = {L: np.where(trial_ok[L], np.array([S._num(method_score(x, k, L)) for x in base_ok]), np.nan)
                   for L in INJ_LENGTHS}
            curves[k] = oof_curve(base_ok, intact, inj, None, args.seed)
        n_trials = {k: curves[k]["n_trials"] for k in METHODS}
        matched[m] = {
            "label": TAG, "n_blocks_surviving": len(u_all), "n_blocks_matched": len(base_ok),
            "n_blocks_dropped_non_finite_intact": len(u_all) - len(base_ok),
            "n_trials": n_trials, "trial_parity": all(n_trials[k] == n_trials["GLRT"] for k in METHODS),
            "n_trials_abstained_no_support_outside_H": {L: int(sum(L in x["abstained"] for x in base_ok))
                                                        for L in INJ_LENGTHS},
            "n_trials_dropped_non_finite_score": {L: int((~trial_ok[L]).sum() - sum(L in x["abstained"]
                                                                                   for x in base_ok))
                                                  for L in INJ_LENGTHS},
            "non_finite_by_method": {k: {L: int(sum(not math.isfinite(S._num(method_score(x, k, L)))
                                                    for x in base_ok)) for L in INJ_LENGTHS} for k in METHODS},
            "shared": "start row, injected pixels, cut-DP path and calibration cells are identical for all methods",
            "methods": {k: {"S": curves[k]["S"], "h": curves[k]["h"], "d_prime": curves[k]["d_prime"],
                            "auc_vs_intact": curves[k]["auc_vs_intact"], "fpr_intact": curves[k]["fpr_intact"],
                            "f_intact": curves[k]["f_intact"], "n_intact": curves[k]["n_intact"],
                            "n_trials": curves[k]["n_trials"], "folds": curves[k]["folds"],
                            "in_sample_smoke_only": curves[k]["in_sample_smoke_only"]} for k in METHODS}}
        for name in glrt.E0_BASELINES:
            c = curves[name]
            e0[name][m] = dict(matched[m]["methods"][name], label=TAG, n_blocks=len(base_ok),
                               uninjected_score=quantiles([method_score(x, name, "intact") for x in base_ok]))
    for cfg, name in zip(configs, glrt.E0_BASELINES):
        metrics = {"label": TAG, "n_maps": len(maps)}
        for m in e0[name]:
            c = e0[name][m]
            row = {"auc": c["auc_vs_intact"][192], "S_204": c["S"][96], "S_306": c["S"][144], "S_408": c["S"][192],
                   "intact_rate": c["fpr_intact"], "n_blocks": c["n_blocks"], "n_c": n_c[m], "f_intact": c["f_intact"]}
            metrics[m] = {k: v for k, v in clean(row).items() if v is not None}
        ledger.append_outcome(ledger_path, cfg, "PASSED", metrics, scoring_wall / len(configs), 0.0, stage="E0")
    ledger.finalize_ledger(ledger_path, stage="E0")
    export = out / "exploration_ledger_export.jsonl"
    n_rows = ledger.sanitize_ledger_for_export(ledger_path, export)
    ledger.assert_export_clean(export.read_bytes())
    for lock in sorted(out.glob("*.lock")):               # flock sidecars made by this run in its own new folder
        lock.unlink()

    # ---- denominators: single view is frozen; replicated modes are geometry-only upper bounds
    def single(sel):
        return {m: {"n_c": len({u["cell"] for u in sel[m]}), "N_intact": len(sel[m]), "N_sham": len(sel[m]),
                    "N_maps": len({u["map"] for u in sel[m]}),
                    "N_inj": {L: int(np.isfinite([u["T_inj"][L] for u in sel[m]]).sum()) for L in INJ_LENGTHS}}
                for m in MEMBRANES}

    def replicated(sel_arcs):
        return {"n_c": len({a["cell"] for a in sel_arcs if a["blocks_packed"]}),
                "N_intact_blocks_geometry_only": sum(a["blocks_packed"] for a in sel_arcs), "arcs": len(sel_arcs),
                "N_sham": None, "N_inj": None}

    folds = range(len(S.TUNE_GROUPS))
    rep_mode = {"frozen": False, "status": "UNRESOLVED", "geometry_only_upper_bound": True,
                "reason": f"withheld landmarks: rule 3 is {rule3['status']}; no replicated shams or injections "
                          "were scored, so nothing but geometry is known: counts are packed blocks on arcs that "
                          f"pass the both-view QC with a withheld-landmark residual <= {REG_MAX_PX} px, shared by "
                          "IM and OM",
                "paired_morphometry_eligible": bool(rule3["ok"]), "floors": REPLICATED_FLOORS,
                "floors_met_geometry_only": bool(floors_met),
                "pooled": replicated(ok_arcs),
                "by_fold": {g: replicated([a for a in ok_arcs if group_of[a["map"]] == g]) for g in folds}}
    n_final = {"label": TAG, "primary_mode_for_m2": "single_view",
               "single_view": {"frozen": True, "status": "FROZEN_AT_M1", "pooled": single(units),
                               "by_fold": {g: single({m: [u for u in units[m] if u["group"] == g] for m in MEMBRANES})
                                           for g in folds}},
               "fused_T_F": rep_mode, "IUT": rep_mode}

    figure_notes = figures(out, index, units, arcs, reg, glrt_out)
    physics = physics_diagnostics(units, glrt_out, matched, args.seed)
    rules = ordered_rules(g1, integrity, arc, reg, d_m, physics["analytic_vs_mc_synthetic"])
    return {"schema": "tb_1_19_m1_summary_v2", "stage": "m1", "smoke": bool(args.smoke), "label": TAG,
            "split": "tune dev_fold 0-1 only; locked and sealed SearchMaps never opened", "maps": maps,
            "tiles_read": len(tiles), "cells_built": len(cells), "pixel_nm": S.PIXEL_NM, "m0_reference": m0,
            "detector": {"scan_lengths_rows": list(SCAN_LENGTHS), "scan_strides_rows": [S.STRIDE_PX[L] for L in
                                                                                       SCAN_LENGTHS],
                         "scan_candidates": glrt.N_SCAN_CANDIDATES, "injection_lengths_rows": list(INJ_LENGTHS),
                         "g1a_rows": list(G1A_ROWS), "margin_b": S.MARGIN_B_V2, "flank": FLANK, "block": BLOCK,
                         "dp_hold": "H = core (+) 24 for the whole block (contains H of every window)",
                         "clutter": "per window, hold = H of that window, rows outside H only"},
            "block_exclusion_rules": {"MF02_NAN": "NaN > 0.10 or finite rows < 0.85 (prior or rectified ribbon)",
                                      "MS4_DP_OFFSET": f"any DP row beyond {G.MS4_MAX_DP_OFFSET_PX} px of the prior",
                                      "MS5_UNREADABLE_SNR": "template retention eta < 0.25 (core window, outside H)",
                                      "MF02_SCAN": "no scorable scan window",
                                      "clutter": f"per window: more than {glrt.CLUTTER_MAX_FRACTION} clutter rows "
                                                 f"outside H drops the window; fewer than {glrt.CLUTTER_MIN_ROWS} "
                                                 "rows outside H are not assessable (no block-level clutter rule)"},
            "survival": survival, "arc_retention": arc, "medium_x_defocus": crosstab, "registration": reg,
            "n_final": n_final, "glrt": glrt_out, "g1_g1a": g1, "ordered_rules": rules,
            "physics_diagnostics": physics, "superseded_runs": SUPERSEDED_RUNS,
            "e0_matched": matched, "e0_baselines": e0,
            "ledger_export_rows": n_rows, "figures": figure_notes,
            "sham_definition": f"row-reversed {SHAM_ROWS}-row window inside the core (splice control), GLRT only",
            "e0_note": "P00..P03 and S01 score the prior-centred ribbon, S00 the ribbon re-centred on the raw "
                       "annotation polygon (integer px along the prior normals; NaN where no raw point exists), "
                       "S02 and the GLRT the ribbon rectified by the shared coupled cut DP"}


# ====================================================================== lightweight figure data


def pick_roi(index, per_tile):
    """Display tile and a 1024 x 1024 native window that touches a tile border, holds a quadrant cut and a seam
    band, and has the most contour rows among such windows of the tiles with surviving blocks."""
    lo, hi = G.TILE_PX // 2 - ROI_PX // 2, G.TILE_PX - ROI_PX
    windows = [(lo, 0), (lo, hi), (0, lo), (hi, lo)]
    grid = np.stack(np.meshgrid(np.arange(8, ROI_PX, 16.0), np.arange(8, ROI_PX, 16.0)), axis=-1).reshape(-1, 2)
    best = None
    for key in sorted(per_tile) or sorted(index.annotations)[:1]:
        tile_cells = G.build_cells(index, *key)
        if not tile_cells:
            continue
        points = np.vstack([c.xy for c in tile_cells])
        seams = index.seams.get(key[0], {}).get(key[1], [])
        for x0, y0 in windows:
            inside = ((points[:, 0] >= x0) & (points[:, 0] < x0 + ROI_PX) & (points[:, 1] >= y0)
                      & (points[:, 1] < y0 + ROI_PX))
            seam = any(G.seam_band_mask(grid + (x0, y0), s).any() for s in seams)
            score = (int(seam), int(inside.sum()), per_tile.get(key, 0))
            if best is None or score > best[0]:
                best = (score, key, (x0, y0), tile_cells)
    return best


def encode_image(binned):
    """8-bit, zlib, base64 of a 2-D array (robust 0.5 .. 99.5 percentile range)."""
    lo, hi = (float(v) for v in np.nanpercentile(binned, [0.5, 99.5]))
    q = np.clip(np.rint(255.0 * (np.nan_to_num(binned, nan=lo) - lo) / max(hi - lo, 1e-12)), 0, 255).astype(np.uint8)
    return q, lo, hi


def hazard_context(index, unit):
    """Nearest imaging hazard of a block centre within ``CONTEXT_RADIUS_PX``; otherwise a contrast label."""
    x, y = unit["xy"]
    seams = index.seams.get(unit["map"], {}).get(unit["tile"], [])
    half = G.TILE_PX // 2
    dist = {"tile_border": float(min(x, y, G.TILE_PX - 1 - x, G.TILE_PX - 1 - y)),
            "quadrant_cut": float(min(abs(x - half), abs(y - half))),
            "seam": float(min((G.seam_distance(np.array([[x, y]]), s)[0] for s in seams), default=math.inf))}
    name = min(sorted(dist), key=lambda k: dist[k])
    if dist[name] > CONTEXT_RADIUS_PX:
        name = "low_contrast" if not S._num(unit["d_analytic"][192]) >= S.D_PRIME_SINGLE else "ice_noise"
    return name, dist


def figures(out, index, units, arcs, reg, glrt_out) -> dict:
    fig = out / "figures_data"
    fig.mkdir(parents=True, exist_ok=True)
    banned = [b.split(" (")[0].lower() for b in json.loads(FIG_SPECS.read_text())["global_rules"]["banned_labels"]]
    sizes = {}

    def emit(name, payload):
        payload = dict(payload, split_tag=SPLIT_TAG, label=TAG, pixel_nm=S.PIXEL_NM)
        text = json.dumps(clean(payload), sort_keys=True, allow_nan=False)
        hits = [b for b in banned if b in text.lower()]
        if hits:
            raise ValueError(f"banned label in {name}: {hits}")
        (fig / name).write_text(text + "\n", encoding="utf-8")
        sizes[name] = len(text) + 1

    per_tile = Counter((u["map"], u["tile"]) for u in units["OM"])
    _, key, (x0, y0), tile_cells = pick_roi(index, per_tile)
    image = np.asarray(index.load_tile(*key)[1], dtype=np.float64)
    flat, _ = G.masked_flat_field(image, G.membrane_band_mask(image.shape, [c.xy for c in tile_cells]))
    crop = flat[y0:y0 + ROI_PX, x0:x0 + ROI_PX]
    side = ROI_PX // ROI_BIN
    binned = np.nanmean(crop.reshape(side, ROI_BIN, side, ROI_BIN), axis=(1, 3))
    q, lo, hi = encode_image(binned)

    def in_roi(xy):
        xy = np.asarray(xy, float)
        keep = (xy[:, 0] >= x0) & (xy[:, 0] < x0 + ROI_PX) & (xy[:, 1] >= y0) & (xy[:, 1] < y0 + ROI_PX)
        return np.round((xy[keep] - (x0, y0)) / ROI_BIN, 1)[::4]

    half = G.TILE_PX // 2
    panel = {"searchmap": key[0], "tile": key[1], "bin": ROI_BIN, "shape": [side, side],
             "roi_native_px": {"x0": x0, "y0": y0, "x1": x0 + ROI_PX, "y1": y0 + ROI_PX},
             "encoding": "uint8 rows, zlib, base64; value = lo + (hi - lo) * byte / 255",
             "value_range": {"lo": lo, "hi": hi}, "quantity": "masked flat-fielded counts, 2 x 2 mean",
             "seam_bands": index.seams.get(key[0], {}).get(key[1], []), "seam_band_half_px": G.MS2_SEAM_PX,
             "border_band_px": G.MS0_EDGE_PX,
             "tile_border_in_roi": {"x0": x0 == 0, "y0": y0 == 0, "x1": x0 + ROI_PX == G.TILE_PX,
                                    "y1": y0 + ROI_PX == G.TILE_PX},
             "quadrant_cut_native_px": S.QUAD_PX,
             "quadrant_cut_in_roi_binned": {"x": (half - x0) / ROI_BIN if x0 <= half < x0 + ROI_PX else None,
                                            "y": (half - y0) / ROI_BIN if y0 <= half < y0 + ROI_PX else None},
             "scale_bar_nm": 200, "scale_bar_binned_px": 200.0 / (S.PIXEL_NM * ROI_BIN),
             "contours_om_binned": [p for p in (in_roi(c.xy) for c in tile_cells) if len(p)],
             "contours_im_binned": [p for p in (in_roi(c.im_xy) for c in tile_cells) if len(p)]}
    for level in range(9, 0, -1):                             # a compression level whose text holds no banned word
        data = base64.b64encode(zlib.compress(q.tobytes(), level)).decode("ascii")
        if not any(b in data.lower() for b in banned):
            break
    emit("fig1a_tile_hazards.json", dict(panel, zlib_level=level, image_b64=data))

    naive = []
    for u in units["OM"]:
        context, dist = hazard_context(index, u)
        score = u["e0"]["intact"]["P00_legacy_5px_snr"]
        on_tile = (u["map"], u["tile"]) == key
        x, y = u["xy"]
        naive.append({"xy": np.round(u["xy"], 1), "score": score, "T_glrt": u["T"],
                      "called": bool(S._num(score) > NAIVE_Z), "on_display_tile": on_tile,
                      "in_roi": bool(on_tile and x0 <= x < x0 + ROI_PX and y0 <= y < y0 + ROI_PX),
                      "context": context, "hazard_distance_px": {k: round(v, 1) if math.isfinite(v) else None
                                                                 for k, v in dist.items()}})
    called = [n for n in naive if n["called"]]
    emit("fig1b_naive_calls.json", {
        "rule": f"P00 legacy 5-px contrast score > {NAIVE_Z} on un-injected presumed-intact blocks",
        "context_rule": f"nearest of tile_border / quadrant_cut / seam within {CONTEXT_RADIUS_PX:.0f} px of the block "
                        "centre; otherwise low_contrast if the analytic d'(192 rows) is below 2.58, else ice_noise",
        "context_values": ["seam", "tile_border", "quadrant_cut", "ice_noise", "low_contrast"],
        "n_blocks": len(naive), "n_called": len(called), "n_called_displayed": sum(n["on_display_tile"] for n in called),
        "called_by_context": dict(Counter(n["context"] for n in called)),
        "call_rate_observed_cell_clustered": float(np.mean([n["called"] for n in naive])) if naive else None,
        "glrt_call_rate_same_cut": glrt_out.get("OM", {}).get("uninjected", {}).get("call_rate_nominal_z_2p326"),
        "display_tile": list(key), "blocks": naive})

    u_px = np.arange(2 * HALF + 1) - HALF
    k = np.linspace(0.0, 0.5 / S.PIXEL_NM, 200)
    profiles = {f"{m}_{st}": {"n_blocks": len(sel), "mean_profile": np.mean([x["profile"] for x in sel], axis=0)}
                for m in MEMBRANES for st in ("-5um", "-10um")
                for sel in [[x for x in units[m] if x["stratum"] == st]] if sel}
    emit("fig1c_normal_profile.json", {
        "u_nm": u_px * S.PIXEL_NM, "profiles_raw_counts": profiles, "nyquist_nm": 2 * S.PIXEL_NM,
        "nyquist_per_nm": 0.5 / S.PIXEL_NM, "k_per_nm": k,
        "ctf_abs_sin_chi": {f"{d}um": np.abs(np.sin(np.pi * glrt.ELECTRON_WAVELENGTH_PM * 1e-3 * abs(d) * 1e3 * k * k))
                            for d in (-5, -10)},
        "ctf_first_zero_per_nm": {f"{d}um": glrt.ctf_first_zero_per_nm(d) for d in (-5, -10)}})

    th = glrt.TEMPLATE_HALF
    template = glrt.estimate_template_ctf_informed(2 * th + 1)
    u_t = np.arange(-th, th + 1, dtype=float)
    step = erf(u_t / glrt.STEP_WIDTH_PX)
    design = np.column_stack((np.ones(2 * th + 1), u_t / th, step, template))
    fitted = {}
    for m in MEMBRANES:
        if not units[m]:
            continue
        mean = np.mean([x["profile"] for x in units[m]], axis=0)[HALF - th:HALF + th + 1]
        coef, *_ = np.linalg.lstsq(design, mean, rcond=None)
        fitted[m] = {"n_blocks": len(units[m]), "mean_profile_raw_counts": mean,
                     "coefficients": dict(zip(("constant", "slope", "density_step", "fringe_kernel"), coef)),
                     "step_profile": coef[2] * step, "fringe_profile": coef[3] * template,
                     "residual_rms": float(np.sqrt(np.mean((mean - design @ coef) ** 2)))}
    emit("fig1d_noise_acf.json", {
        "lag_px": np.arange(ACF_LAGS),
        "acf_along_membrane_out_of_band": {m: {"n_blocks": len(units[m]),
                                               "mean": np.mean([x["acf_s"] for x in units[m]], axis=0)}
                                           for m in MEMBRANES if units[m]},
        "amplitude_rho_s_lag1": {m: glrt_out[m]["uninjected"]["rho_s_lag1_core_window"] for m in glrt_out},
        "pixel_rho_u_lag1": {m: glrt_out[m]["uninjected"]["rho_u_lag1_core_window"] for m in glrt_out},
        "template_u_px": u_t, "ctf_fringe_kernel": template,
        "fitted_density_step": {"u_px": u_t, "step_width_px": glrt.STEP_WIDTH_PX, "step_basis_erf": step,
                                "fit": "least squares of the mean rectified profile on [1, u, erf(u / w), kernel]",
                                "by_membrane": fitted},
        "nuisance_basis_projected_out": glrt.nuisance_basis(2 * th + 1).T})
    def arc_row(a):
        w = a["withheld"] or {}
        px = a["residual_px"]
        return {"map": a["map"], "cell": a["cell"], "rows": a["rows"], "passed_qc": a["passed_qc"],
                "qc_reason": a["reason"], "measured": bool(w.get("measured", False)),
                "not_measured_reason": w.get("reason") or None,
                "residual_px": px, "residual_nm": px * S.PIXEL_NM if math.isfinite(px) else None,
                "n_landmarks": w.get("n_landmarks", 0), "landmarks": w.get("landmarks", []),
                "dx_est": w.get("dx_est"), "dy_est": w.get("dy_est"), "est_peak_snr": w.get("est_peak_snr"),
                "estimation_rows": w.get("estimation_rows"), "withheld_rows": w.get("withheld_rows"),
                "estimation_pixels": w.get("estimation_pixels"), "min_separation_px": w.get("min_separation_px"),
                "regions_disjoint": w.get("regions_disjoint"), "prior_delta_px_not_rule3": a["prior_delta_px"],
                "ncc_before": a["ncc_before"], "ncc_after": a["ncc_after"]}

    emit("fig4b_reg_qc.json", {
        "status": "MEASURED_WITHHELD_LANDMARKS" if reg["withheld_landmarks_measured"] else "INCOMPLETE",
        "withheld_landmarks_measured": reg["withheld_landmarks_measured"],
        "paired_exposure_images_included": False,
        "residual_definition": registration.WITHHELD_RESIDUAL_DEFINITION,
        "rule3_status": reg["rule3_status"], "rule3_ok": reg["rule3_ok"],
        "median_px": reg["median_px"], "p90_px": reg["p90_px"], "median_nm": reg["median_nm"],
        "p90_nm": reg["p90_nm"], "n_arcs_measured": reg["n_arcs_measured"], "n_maps": reg["n_maps"],
        "checks": reg["checks"], "thresholds": reg["thresholds"],
        "threshold_px": REG_MAX_PX, "threshold_nm": REG_MAX_PX * S.PIXEL_NM,
        "summary": {k: v for k, v in reg.items() if k != "residual_definition"},
        "arcs": [arc_row(a) for a in arcs]})
    return {"bytes": sizes, "status": "intermediate panel inputs, not finished panels", "display_tile": list(key),
            "fig1a_roi_native_px": [x0, y0, x0 + ROI_PX, y0 + ROI_PX]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage", default="m1", choices=["m1"])
    ap.add_argument("--data-root", default="data/challenges_2026/1.19")
    ap.add_argument("--out", required=True, help="a new (or empty) results folder; an existing one is refused")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=119)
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
    verdict = json.loads((M0_DIR / "g0_verdict.json").read_text())
    if verdict.get("g0", {}).get("status") != "G0_PASS":
        print("REFUSED: G0 verdict is not G0_PASS", file=sys.stderr)
        return 2
    selftest = firewall_selftest(data_root)
    if not selftest["all_denied"]:
        print(f"REFUSED: firewall self-test failed: {selftest['probes']}", file=sys.stderr)
        return 2
    out.mkdir(parents=True, exist_ok=True)
    summary = run(args, out, data_root, selftest)
    write_json(out / "m1_summary.json", summary)
    wall = time.time() - t0
    argv_used = list(sys.argv[1:] if argv is None else argv)
    produced = sorted(p for p in out.rglob("*") if p.is_file())
    write_json(out / "run_record.json", {
        "argv": argv_used, "command": "python scripts/tb_1_19_explore.py " + shlex.join(argv_used),
        "git_head": git("rev-parse", "HEAD"), "wall_s": round(wall, 1), "seed": args.seed, "gpu_h": 0,
        "workers": args.workers, "threads_per_worker": 1, "start_method": "forkserver",
        "firewall_selftest": selftest, "smoke": args.smoke, "stage": args.stage, "label": TAG,
        "code_sha256": {name: sha256_file(REPO / name) for name in PROVENANCE_FILES},
        "code_git_status": git("status", "--porcelain", "--", *PROVENANCE_FILES).splitlines(),
        "outputs_sha256": {str(p.relative_to(out)): sha256_file(p) for p in produced}})
    g1 = summary["g1_g1a"]
    print(json.dumps(clean({"decision": g1["decision"], "membrane_status": g1["membrane_status"],
                            "n_c": {m: summary["survival"][m]["n_c_cells"] for m in MEMBRANES},
                            "wall_s": round(wall, 1)})))
    return 0


if __name__ == "__main__":
    sys.exit(main())
