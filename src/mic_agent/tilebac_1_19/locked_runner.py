# Copyright (c) 2026 Okayama University
# SPDX-License-Identifier: MIT
"""Partition runner of the locked evaluation: classical ``S0`` geometry, integrity (rule 1), retention (rule 2),
analytic ``D_m(L)`` with the matched ``E0`` comparison, ``M20`` morphometry with paired repeatability, taxonomy
and falsifiers on one partition (``TUNE_ONLY`` or ``LOCKED_DEV_ONCE``). Nothing is fitted or recalibrated here.
The firewall is installed in ``init_worker`` only; importing this module has no side effect."""
from __future__ import annotations

import itertools
import math
import multiprocessing
import zlib
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import mannwhitneyu, spearmanr

from . import falsifiers, glrt, isolation, locked_eval, registration
from . import geometry as G
from . import morphometry as M
from . import schema as S

MEMBRANES = ("OM", "IM")
BLOCK, FLANK, EXTRA, UNIT_ROWS = 192, 32, 8, 96
N_ROWS = BLOCK + 2 * FLANK
WINDOW = (FLANK, FLANK + BLOCK)
G1A_ROWS = (96, 144, 192)
INJ_LENGTHS = (24, 48, 96, 144, 192)
SHAM_ROWS = 48
BORDER_CHORD_PX = 6
CROP_PX = 192
N_BOOTSTRAP = 2000
UNIT_SIZES = {"arc": None, "block_192": 192, "segment_48": 48}
TIERS = {"all_both_view_qc": math.inf, "relaxed_le_5px": 5.0, "strict_le_2px": 2.0}
A1_CODES = ("MS0", "MS1", "MS2", "MS2_OVERLAP_DUPLICATE")
A2_CODES = ("MS3", "MS4_DP_OFFSET", "dp_failed")
A5_CODES = ("MS5_UNREADABLE_SNR", "MF02_NAN", "UNPACKED", "MS6_MEASURABLE", "")
INVARIANT_KEYS = ("theta_flank", "se", "rho_u", "rho_s", "d_prime_analytic", "eta", "n_flank")
METHODS = ("GLRT",) + tuple(glrt.E0_BASELINES)
SEAM_EDGE_PX = 64
D_PERI_NOTE = "UNRESOLVED (descriptive only under frozen Rule 3; L1-as-frozen)"

_INDEX = None
_PAIRS = None
_CFG = "M20"


# ====================================================================== small helpers

def _finite(v):
    v = np.asarray([math.nan if x is None else x for x in v], float)
    return v[np.isfinite(v)]


def med(v) -> float:
    v = _finite(list(v))
    return float(np.median(v)) if len(v) else math.nan


def quantiles(v) -> dict:
    v = _finite(list(v))
    if not len(v):
        return {"n": 0, "p10": math.nan, "p25": math.nan, "median": math.nan, "p75": math.nan, "p90": math.nan}
    q = np.percentile(v, [10, 25, 50, 75, 90])
    return dict(zip(("p10", "p25", "median", "p75", "p90"), map(float, q)), n=int(len(v)))


def rank_corr(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3 or np.ptp(a[ok]) == 0 or np.ptp(b[ok]) == 0:
        return math.nan
    return float(spearmanr(a[ok], b[ok])[0])


def _jsonable(x):
    if isinstance(x, dict):
        return {(k if isinstance(k, str) else str(k)): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set, frozenset)):
        return [_jsonable(v) for v in (sorted(x) if isinstance(x, (set, frozenset)) else x)]
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, np.generic):
        return x.item()
    return x


# ====================================================================== workers

def init_worker(data_root, maps, mode):
    """Install and lock the firewall of ``mode`` in this process, then open the partition index."""
    global _INDEX
    current = isolation.current_mode()
    if current is None:
        isolation.install_audit_hook(mode, repo_root=Path(__file__).resolve().parents[3])
    elif current != mode:
        raise RuntimeError(f"firewall already installed in mode {current!r}; requested {mode!r}")
    isolation.lock_firewall_permanently()
    _INDEX = (G.TuneIndex(data_root, maps=maps) if mode == "TUNE_ONLY"
              else locked_eval.LockedDevIndex(data_root, maps=maps))


def _init_pool(data_root, maps, mode, pairs, cfg):
    global _PAIRS, _CFG
    init_worker(data_root, maps, mode)
    _PAIRS, _CFG = pairs, cfg


def rectify(wide, sep):
    dp = G.dp_cut_ribbon(wide["OM"], WINDOW, search_half=EXTRA, partner=wide["IM"], separation=sep)
    partner_om = float(np.median(-sep + dp.partner_offset - dp.offset))
    geo = {"OM": {"ribbon": dp.ribbon, "valid": dp.valid, "offset": dp.offset, "po": partner_om,
                  "beyond": dp.quality["fraction_beyond_ms4"]},
           "IM": {"ribbon": dp.partner_ribbon, "valid": dp.partner_valid, "offset": dp.partner_offset,
                  "po": -partner_om, "beyond": dp.quality["partner_fraction_beyond_ms4"]}}
    return geo, bool(dp.quality["dp_failed"])


def window_stats(ribbon, valid, po, start, length):
    hold = G.hold_rows(len(ribbon), (start, start + length))
    clutter = glrt.clutter_rows(ribbon, valid, hold=hold)
    res = glrt.glrt_score_segments(ribbon, [start], [length], valid, partner_offset=po, row_exclude=clutter)
    return hold, clutter, res


def scan(geo):
    return glrt.glrt_scan_block(geo["ribbon"], geo["valid"], partner_offset=geo["po"], lwo_clutter=True)


def lwo_invariance(wide, sep, geo, membranes, windows, rng) -> dict:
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


def roundtrip_px(cell, rows, centre_offset) -> float:
    points = G.ribbon_to_image(cell.xy, cell.normal, rows, np.asarray(centre_offset, float))
    row, u = G.image_to_ribbon(cell.xy, cell.normal, points)
    back = G.ribbon_to_image(cell.xy, cell.normal, row, u)
    return float(np.hypot(*(back - points).T).max())


def g1a_parts(geo) -> dict:
    x, ok = glrt._as_ribbon(geo["ribbon"], geo["valid"])
    starts, sizes = glrt.diagnostic_windows(BLOCK, G1A_ROWS, FLANK)
    exclude, _, bad = glrt._clutter_exclusion(x, ok, starts, sizes, S.MARGIN_B_V2, glrt.CLUTTER_MAX_FRACTION)
    res = glrt.glrt_score_segments(x, starts, sizes, ok, partner_offset=geo["po"], row_exclude=exclude)
    good = res["ok"] & ~bad
    keys = ("theta_flank", "se", "rho_s", "n_flank", "d_prime_analytic")
    return {L: {k: float(np.median(np.asarray(res[k], float)[good & (sizes == L)])) if (good & (sizes == L)).any()
                else math.nan for k in keys} for L in G1A_ROWS}


def raw_offsets(index, cell):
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
        tree = cKDTree(np.vstack(rings))
        nearest = np.full(n, 1.5)
        for r in G.IM_SEARCH_OFFSETS:
            d, _ = tree.query(cell.xy + r * cell.normal, distance_upper_bound=1.5)
            hit = d < nearest
            im[hit], nearest[hit] = r - cell.im_offset[hit], d[hit]
    return {"OM": np.rint(om), "IM": np.rint(im)}


def _raw_ribbon(wide_m, raw_offset):
    """Ribbon centred on the raw polygon; rows without a raw point, or further than the crop margin, are NaN."""
    half = wide_m.shape[1] // 2 - EXTRA
    known = np.isfinite(raw_offset)
    known &= np.abs(np.where(known, raw_offset, 0)) <= EXTRA
    out = np.array(G._recentre(wide_m, np.where(known, raw_offset, 0).astype(int), half)[0], dtype=np.float64)
    out[~known] = np.nan
    return out


def _scatter_rows(wide_m, injected, offset, rows):
    """Write ``rows`` of the rectified ribbon back into the wide ribbon along the DP path. The pixel map is taken
    from ``geometry._recentre`` applied to a flat index grid, so it is the exact inverse of that re-centring."""
    half = wide_m.shape[1] // 2 - EXTRA
    grid = np.arange(wide_m.size, dtype=np.float64).reshape(wide_m.shape)
    idx = np.asarray(G._recentre(grid, np.asarray(offset).astype(int), half)[0])
    out = np.array(wide_m, dtype=np.float64)
    r = np.asarray(list(rows))
    out.flat[np.rint(idx[r]).astype(np.int64)] = np.asarray(injected)[r]
    return out


def e0_scores(m, wide_m, raw_offset, rectified):
    e = EXTRA
    core = wide_m[:, e:wide_m.shape[1] - e]
    return glrt.score_e0_baselines({m: core}, raw_ribbons={m: _raw_ribbon(wide_m, raw_offset)},
                                   rectified={m: rectified})[m]


def g1_block(cell, stack, block, uid, raw_off) -> dict:
    """Integrity, analytic ``D_m`` and the single-pass matched ``E0`` trials of one block (same draws for the GLRT
    and the seven baselines: seed ``crc32(uid), block.start``)."""
    rows = block.rows(FLANK)
    sep = np.maximum(-cell.im_offset[rows], 0.5)
    wide = {"OM": np.asarray(stack.om[rows], dtype=np.float64), "IM": np.asarray(stack.im[rows], dtype=np.float64)}
    prior = {m: np.asarray(stack.core(m)[rows], dtype=np.float64) for m in MEMBRANES}
    seed = [zlib.crc32(uid.encode()), int(block.start)]
    draw = np.random.default_rng(seed + [0])
    starts = {L: FLANK + int(draw.integers(0, BLOCK - L + 1)) for L in INJ_LENGTHS}
    rec = {"start": int(block.start), "mem": {},
           "lwo": {"n_checked": 0, "n_failed": 0, "n_t_changed": 0, "n_dp_reruns": 0, "n_dp_mismatch": 0}}
    try:
        geo, dp_failed = rectify(wide, sep)
    except (ValueError, FloatingPointError) as exc:
        rec["mem"] = {m: {"status": "DP_FAILED", "detail": type(exc).__name__} for m in MEMBRANES}
        return rec
    ok = []
    for m in MEMBRANES:
        g = geo[m]
        out = {"max_abs_offset": int(np.abs(g["offset"]).max())}
        if dp_failed:
            out["status"] = "DP_FAILED"
        elif not (G.ribbon_quality(prior[m])["usable"] and G.ribbon_quality(g["ribbon"])["usable"]):
            out["status"] = "MF02_NAN"
        elif g["beyond"] > 0:
            out["status"] = "MS4_DP_OFFSET"
        else:
            eta = float(window_stats(g["ribbon"], g["valid"], g["po"], FLANK, BLOCK)[2]["eta"][0])
            out.update(eta=eta, status="MS5_UNREADABLE_SNR" if glrt.eta_status(eta).startswith("MS5") else "OK")
        if out["status"] == "OK":
            res = scan(g)
            out.update(T=float(res["T_scan"]),
                       d_analytic=glrt.analytic_d_prime(g["ribbon"], g["valid"], partner_offset=g["po"]))
            if not res["mf02_valid"] or not math.isfinite(out["T"]):
                out["status"] = "MF02_SCAN"
        if out["status"] == "OK":
            ok.append(m)
            centre = g["offset"] if m == "OM" else cell.im_offset[rows] + g["offset"]
            out["roundtrip_px"] = roundtrip_px(cell, rows, centre)
            out["g1a_parts"] = g1a_parts(g)
            out["e0"] = {"intact": e0_scores(m, wide[m], raw_off[m][rows], g["ribbon"])}
            out["T_inj"], out["abstained"] = {}, {}
            for L in INJ_LENGTHS:
                try:
                    inj = glrt.inject_synthetic_break(g["ribbon"], starts[L], L, 1.0, g["valid"],
                                                      rng=np.random.default_rng(seed + [1 + MEMBRANES.index(m), L]))
                    wide2 = dict(wide, **{m: _scatter_rows(wide[m], inj, g["offset"],
                                                           range(starts[L], starts[L] + L))})
                except ValueError as exc:
                    out["T_inj"][L], out["abstained"][L] = math.nan, str(exc)[:60]
                    out["e0"][L] = {name: math.nan for name in glrt.E0_BASELINES}
                    continue
                geo2, failed2 = rectify(wide2, sep)
                rec["lwo"]["n_dp_reruns"] += 1
                same = (not failed2 and all(np.array_equal(geo2[k]["offset"], geo[k]["offset"]) for k in geo)
                        and geo2[m]["ribbon"].tobytes() == inj.tobytes())
                rec["lwo"]["n_dp_mismatch"] += not same
                out["T_inj"][L] = float(scan(geo2[m])["T_scan"])
                out["e0"][L] = e0_scores(m, wide2[m], raw_off[m][rows], geo2[m]["ribbon"])
        rec["mem"][m] = out
    if ok:
        check = lwo_invariance(wide, sep, geo, ok, [(FLANK, BLOCK), (starts[SHAM_ROWS], SHAM_ROWS)],
                               np.random.default_rng(seed + [9]))
        for key, value in check.items():
            rec["lwo"][key] += int(value)
    return rec


def s0_block(stack, cell, block) -> dict:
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
                sigma_flank = float(res["se"][0])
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
    codes = np.asarray(codes, dtype=object)
    edges = np.flatnonzero(np.r_[True, codes[1:] != codes[:-1], True])
    return [(str(codes[a]), int(s), int(min(BLOCK, b - s))) for a, b in zip(edges[:-1], edges[1:])
            for s in range(a, b, BLOCK)]


def cohort_units(measure, rows_ok, strict_complete, base, covariates, flank_snr=None) -> list:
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


def cell_record(cell, image, points, owner, seams, cfg) -> dict:
    index = _INDEX
    m, n = cell.searchmap, len(cell)
    part = G.row_partition(index, cell, points, owner)
    duplicate = G.duplicate_rows(index, cell)
    eligible = part["REST"] & ~duplicate
    blocks = G.block_layout(eligible, cell.closed)
    strict_complete = bool(cell.closed and not (part["MS0"] | part["MS1"] | part["MS2"]).any())
    base = {"map": m, "cell": cell.cell_id, "tile": cell.tile, "stratum": index.defocus_stratum(m),
            "media": index.media[m]}
    uid = f"{m}:{cell.cell_id}"
    rec = dict(base, uid=uid, rows=n, closed=bool(cell.closed), strict_complete=strict_complete,
               frame_complete=bool(cell.closed and not (part["MS0"] | part["MS1"]).any()),
               eligible_rows=int(eligible.sum()), n_blocks=len(blocks), blocks=[], g1_blocks=[], taxonomy=[], s0={},
               track_m={}, continuity={}, colocalization=None, crop_rows={})
    shared = np.full(n, "", dtype=object)
    for key in ("MS3", "MS2", "MS1", "MS0"):                      # written last = first match
        shared[part[key]] = key
    shared[duplicate & (shared == "")] = "MS2_OVERLAP_DUPLICATE"
    shared[shared == ""] = "UNPACKED"
    codes = {mem: shared.copy() for mem in MEMBRANES}
    ok_rows = {mem: np.zeros(n, bool) for mem in MEMBRANES}
    ms4_rows = {mem: np.zeros(n, bool) for mem in MEMBRANES}
    offsets = {mem: np.full(n, np.nan) for mem in MEMBRANES}
    snr = {mem: np.full(n, np.nan) for mem in MEMBRANES}
    packed = np.zeros(n, bool)
    stack = G.lwo_crop_stack(image, cell.xy, cell.normal, cell.im_offset, extra_margin=EXTRA) if blocks else None
    raw_off = raw_offsets(index, cell) if blocks else None
    prior_kappa = np.abs(M.signed_curvature(cell.xy, M.CURVATURE_ROWS[M.CURVATURE_PRIMARY_NM], cell.closed))
    x, y = cell.xy.T
    d_edge = np.minimum(np.minimum(x, y), np.minimum(G.TILE_PX - 1 - x, G.TILE_PX - 1 - y))
    chord = part["MS0"] | part["MS1"] | (d_edge <= BORDER_CHORD_PX)
    covariates = {"d_edge_px": d_edge,
                  "d_quadrant_px": np.minimum(np.abs(x - S.QUAD_PX), np.abs(y - S.QUAD_PX)),
                  "d_seam_px": (np.min([G.seam_distance(cell.xy, s) for s in seams], axis=0) if seams
                                else np.full(n, np.nan))}
    for b in blocks:
        core, used = b.rows(0), b.rows(FLANK)
        packed[core] = True
        result = s0_block(stack, cell, b)
        g1 = g1_block(cell, stack, b, uid, raw_off)
        g1.update(border_chord_rows=int(chord[used].sum()), duplicate_rows=int(duplicate[used].sum()),
                  ineligible_rows=int((~eligible[used]).sum()))
        rec["g1_blocks"].append(g1)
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
                        if np.isfinite(prior_kappa[core]).any() else math.nan, ms3_dist_px=math.nan)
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
    for cls, group in (("A1", A1_CODES), ("A2", A2_CODES), ("A5", ("MS5_UNREADABLE_SNR", "MF02_NAN", "UNPACKED"))):
        hit = np.flatnonzero(np.isin(codes["OM"], group) | np.isin(codes["IM"], group))
        if cls == "A5" and not len(hit):                          # no unresolved exclusion row: show a measurable one
            hit = np.flatnonzero((codes["OM"] == "MS6_MEASURABLE") | (codes["IM"] == "MS6_MEASURABLE"))
        if len(hit):
            rec["crop_rows"][cls] = int(hit[len(hit) // 2])
    if packed.any():
        c = M.im_om_colocalization(ms4_rows["IM"], ms4_rows["OM"], packed, diagnostic_mode=True)
        rec["colocalization"] = dict({k: c[k] for k in ("jaccard", "p_value", "n_shifts", "null_mean", "status",
                                                        "n_support", "n_im", "n_om")},
                                     p_value_is_diagnostic_only=c.get("p_value_is_diagnostic_only", True))
    if both.sum() < M.MIN_UNIT_ROWS:
        return rec
    kw = dict(closed=cell.closed, complete=strict_complete, row_support=both)
    meas = M.measure_envelope(stack.om, stack.im, cell.xy, cell.normal, cell.im_offset, cfg, **kw)
    jit = M.jitter_2px_stability(stack.om, stack.im, cell.xy, cell.normal, cell.im_offset, cfg, **kw)
    kappa = meas["kappa_per_nm"]
    units = cohort_units(meas, both, strict_complete, base, covariates, np.fmin(snr["OM"], snr["IM"]))
    for cls in ("polar", "lateral"):
        first = next((u for u in units if u["region"] == cls), None)
        if first is not None:
            rec["crop_rows"][cls] = int(min(first["unit"] + UNIT_ROWS // 2, n - 1))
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
        "units": units, "jitter_units": jitter_units(stack, cell, cfg, both, strict_complete, base, kw),
        "rows": {"d_peri_nm": meas["d_peri_nm"].astype(np.float32), "t": meas["t"].astype(np.float32),
                 "kappa": {nm: k.astype(np.float32) for nm, k in kappa.items()},
                 "xy": meas["snapped_om_xy"].astype(np.float32), "prior_xy": cell.xy.astype(np.float32)}}
    return rec


def _crop(image, centre_xy) -> dict:
    """``192 x 192`` native crop around one prior contour point, 1st-99th percentile normalised to ``[0, 1]``."""
    h, w = image.shape
    x0 = int(np.clip(round(float(centre_xy[0])) - CROP_PX // 2, 0, max(w - CROP_PX, 0)))
    y0 = int(np.clip(round(float(centre_xy[1])) - CROP_PX // 2, 0, max(h - CROP_PX, 0)))
    c = np.asarray(image[y0:y0 + CROP_PX, x0:x0 + CROP_PX], np.float64)
    lo, hi = np.percentile(c, [1, 99])
    return {"x0": x0, "y0": y0, "size_px": CROP_PX,
            "image": np.clip((c - lo) / max(hi - lo, 1e-9), 0.0, 1.0).astype(np.float16)}


def tile_task(key):
    m, tile = key
    image = np.asarray(_INDEX.load_tile(m, tile)[1], dtype=np.float32)
    points, owner = G.annotated_points(_INDEX, m, tile)
    seams = _INDEX.seams.get(m, {}).get(tile, [])
    cells = G.build_cells(_INDEX, m, tile)
    out = [cell_record(cell, image, points, owner, seams, _CFG) for cell in cells]
    for cls in ("A1", "A2", "A5", "polar", "lateral"):           # one candidate per class and tile: smallest id
        have = [(rec["uid"], i) for i, rec in enumerate(out) if cls in rec["crop_rows"]]
        if have:
            _, i = min(have)
            out[i].setdefault("crops", {})[cls] = dict(_crop(image, cells[i].xy[out[i]["crop_rows"][cls]]),
                                                       row=out[i]["crop_rows"][cls])
    return out


def overlay_task(arg):
    """Normalised image crop of the bounding box of one cell (figure payload)."""
    m, tile, cell_id, pad = arg
    image = np.asarray(_INDEX.load_tile(m, tile)[1], dtype=np.float32)
    cell = next(c for c in G.build_cells(_INDEX, m, tile) if c.cell_id == cell_id)
    h, w = image.shape
    x0, y0 = (max(int(v) - pad, 0) for v in cell.xy.min(axis=0))
    x1, y1 = min(int(cell.xy[:, 0].max()) + pad, w), min(int(cell.xy[:, 1].max()) + pad, h)
    c = np.asarray(image[y0:y1, x0:x1], np.float64)
    lo, hi = np.percentile(c, [1, 99])
    return {"x0": x0, "y0": y0, "image": np.clip((c - lo) / max(hi - lo, 1e-9), 0.0, 1.0).astype(np.float16)}


def arc_measure(image, cell, rows, shift, cfg, strict_complete):
    xy = cell.xy[rows] + shift
    stack = G.lwo_crop_stack(image, xy, cell.normal[rows], cell.im_offset[rows], extra_margin=EXTRA)
    meas = M.measure_envelope(stack.om, stack.im, xy, cell.normal[rows], cell.im_offset[rows], cfg, closed=False,
                              complete=False)
    whole = cell.xy.copy()
    whole[rows] = meas["snapped_om_xy"] - shift
    frame = M.polar_frame(whole, strict_complete)
    meas["region"], meas["t"] = frame["region"][rows], frame["t"][rows]
    return meas


def _view_e0(image, cell, rows, shift, raw_off):
    """The seven ``E0`` scores of the first 256 rows of an overlap arc in one exposure (``None`` when the DP fails)."""
    stack = G.lwo_crop_stack(image, cell.xy[rows] + shift, cell.normal[rows], cell.im_offset[rows],
                             extra_margin=EXTRA)
    wide = {"OM": np.asarray(stack.om, np.float64), "IM": np.asarray(stack.im, np.float64)}
    try:
        geo, failed = rectify(wide, np.maximum(-cell.im_offset[rows], 0.5))
    except (ValueError, FloatingPointError):
        return None
    if failed:
        return None
    return {m: e0_scores(m, wide[m], raw_off[m][rows], geo[m]["ribbon"]) for m in MEMBRANES}


def pair_task(i):
    index, cfg = _INDEX, _CFG
    pair = (_PAIRS if _PAIRS is not None else registration.load_tune_overlaps(index))[i]
    m, earlier, later = pair.searchmap, pair.earlier_tile, pair.later_tile
    seam = next((s for s in index.seams.get(m, {}).get(earlier, []) if s["neighbor_tile"] == later), None)
    if seam is None or (m, earlier) not in index.annotations:
        return []
    cells = G.build_cells(index, m, earlier)
    arcs = [(c, a, b) for c in cells for a, b in G.runs(G.in_overlap(c.xy, seam) & ~G.ms0_edge_mask(c.xy), 96)]
    if not arcs:
        return []
    img_t = np.asarray(index.load_tile(m, earlier)[1], dtype=np.float32)
    img_f = np.asarray(index.load_tile(m, later)[1], dtype=np.float32)
    img_null = np.ascontiguousarray(img_f[::-1, ::-1])           # mismatched partner: the later view rotated 180 deg
    measure = registration.measure_withheld_landmark_residual
    out = []
    for cell, a, b in arcs:
        rows = slice(a, b)
        r = registration.register_block_views(img_t, img_f, pair, cell.xy, cell.normal, rows=rows)
        item = {"map": m, "cell": cell.cell_id, "arc": f"{m}:{cell.cell_id}:{earlier}>{later}:{a}", "rows": b - a,
                "passed_qc": bool(r.accepted), "accepted": bool(r.accepted), "reason": r.reason,
                "residual_px": math.nan, "withheld": None, "units": {}, "rows_valid_both": {}}
        if r.accepted:
            w = measure(img_t, img_f, pair.shift_t_to_f_yx, cell.xy, rows=rows)
            item.update(residual_px=w["residual_px"], dx_est=w["dx_est"], dy_est=w["dy_est"], withheld=w,
                        dx_qc=r.dx_refined, dy_qc=r.dy_refined, measured=bool(w["measured"]))
            item["null_residual_px"] = float(measure(img_t, img_null, pair.shift_t_to_f_yx, cell.xy,
                                                     rows=rows)["residual_px"])
            if math.isfinite(w["dx_est"]) and math.isfinite(w["dy_est"]):
                shift = np.array([w["dx_est"], w["dy_est"]])
                delta = shift - np.array([r.dx_refined, r.dy_refined], float)
                normal = cell.normal[rows].mean(axis=0)
                normal = normal / max(float(np.hypot(*normal)), 1e-9)
                item["radial_px"] = float(delta @ normal)
                item["tangential_px"] = float(delta @ np.array([-normal[1], normal[0]]))
                lms = w.get("landmarks") or []
                item["two_landmark_cosine"] = math.nan
                if len(lms) >= 2:
                    v = [np.array([lm["dx_residual"], lm["dy_residual"]], float) for lm in (lms[0], lms[-1])]
                    n0, n1 = float(np.hypot(*v[0])), float(np.hypot(*v[1]))
                    if n0 > 0 and n1 > 0:
                        item["two_landmark_cosine"] = float(v[0] @ v[1] / (n0 * n1))
                part = G.row_partition(index, cell)
                strict_complete = bool(cell.closed and not (part["MS0"] | part["MS1"] | part["MS2"]).any())
                item["strict_complete"] = strict_complete
                mt = arc_measure(img_t, cell, rows, 0.0, cfg, strict_complete)
                mf = arc_measure(img_f, cell, rows, shift, cfg, strict_complete)
                units = {name: M.paired_units(mt, mf, float(shift[0]), float(shift[1]), searchmap=m,
                                              arc_id=item["arc"], unit_rows=size)
                         for name, size in UNIT_SIZES.items()}
                for u in (u for group in units.values() for u in group):
                    u["cell"] = cell.cell_id
                item["units"][cfg] = units
                item["rows_valid_both"][cfg] = int((mt["valid"] & mf["valid"]).sum())
                if b - a >= N_ROWS:
                    head, raw_off = slice(a, a + N_ROWS), raw_offsets(index, cell)
                    item["e0_overlap"] = {"T": _view_e0(img_t, cell, head, 0.0, raw_off),
                                          "F": _view_e0(img_f, cell, head, shift, raw_off)}
        out.append(item)
    return out


# ====================================================================== aggregation

def cell_units(arc_units) -> list:
    groups = {}
    for u in arc_units:
        groups.setdefault((u["map"], u["cell"]), []).append(u)
    out = []
    for (m, cell), group in sorted(groups.items()):
        w = np.array([u["n_rows"] for u in group], float)
        longest = max(group, key=lambda u: u["n_rows"])
        unit = {"map": m, "cell": cell, "n_rows": int(w.sum()), "region_T": longest["region_T"],
                "region_F": longest["region_F"]}
        # One shared finite mask per biomarker pair: both weighted means use the same arcs.
        for t_key, f_key in (("d_peri_T", "d_peri_F"), ("H_d_T", "H_d_F"), ("kappa_T", "kappa_F")):
            vt = np.array([u[t_key] for u in group], float)
            vf = np.array([u[f_key] for u in group], float)
            ok = np.isfinite(vt) & np.isfinite(vf)
            unit[t_key] = float(np.average(vt[ok], weights=w[ok])) if ok.any() else math.nan
            unit[f_key] = float(np.average(vf[ok], weights=w[ok])) if ok.any() else math.nan
        out.append(unit)
    return out


def paired_census(arcs, cfg) -> dict:
    out = {cfg: {}}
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


def sanitize_d_peri(node) -> int:
    """Rule 3 as frozen: no ``d_peri`` entry may carry ``PASS``. Every other field of the entry is kept."""
    n = 0
    if isinstance(node, dict):
        unit_hit = False
        for key, value in list(node.items()):
            if key in ("d_peri", "d_peri_status") and isinstance(value, str) and value == "PASS":
                node[key] = "UNRESOLVED"            # a flat status stored beside the unit's pass flags
                n += 1
                unit_hit = True
                continue
            if key == "d_peri" and isinstance(value, dict) and value.get("status") == "PASS":
                value.update(status="UNRESOLVED", suppressed_under_rule3=True, status_note=D_PERI_NOTE)
                n += 1
            child = sanitize_d_peri(value)
            if key in ("biomarkers", "statuses") and child:
                unit_hit = True
            n += child
        if unit_hit:                                # a suppressed d_peri can never leave the unit passing
            for flag in ("g3_morphometry_pass", "l2_morphometry_pass"):
                if flag in node:
                    node[flag] = False
    elif isinstance(node, (list, tuple)):
        n += sum(sanitize_d_peri(v) for v in node)
    return n


def s0_metrics(cells, membranes, maps=None) -> dict:
    return M.compute_s0_boundary_metrics([
        {"pred_xy": c["s0"][m]["pred"], "ref_xy": c["s0"][m]["ref"], "separation_px": c["s0"][m]["sep"]}
        for c in cells if maps is None or c["map"] in maps for m in membranes if len(c["s0"][m]["ref"])])


def s0_summary(cells, maps=None) -> dict:
    """Pooled and per-membrane ``S0`` metrics, and the same per SearchMap.

    With ``maps`` (the expected inventory) every expected map gets a ``per_map`` entry, also one with no cell or
    no eligible row; such a map carries ``zero_eligible`` true instead of being left out. The pooled values do
    not depend on ``maps``."""
    strata = (("pooled", MEMBRANES), ("OM", ("OM",)), ("IM", ("IM",)))
    out = {}
    for name, mems in strata:
        metrics = s0_metrics(cells, mems)
        out[name] = {"metrics": metrics, "trigger": M.evaluate_s0_trigger(metrics)}
    if maps is None:
        present = sorted({c["map"] for c in cells if any(len(c["s0"][m]["ref"]) for m in MEMBRANES)})
        out["per_map"] = {m: {name: s0_metrics(cells, mems, {m}) for name, mems in strata} for m in present}
    else:
        with_cells = {c["map"] for c in cells}
        out["per_map"] = {}
        for m in sorted(set(maps) | with_cells):
            entry = {name: s0_metrics(cells, mems, {m}) for name, mems in strata}
            entry["zero_eligible"] = bool(int(entry["pooled"]["n_eligible_rows"]) == 0)
            entry["has_cells"] = m in with_cells
            out["per_map"][m] = entry
        out["expected_maps"] = sorted(set(maps))
        out["maps_with_cells"] = sorted(with_cells)
        out["missing_maps"] = sorted(set(maps) - with_cells)
        out["zero_eligible_maps"] = sorted(m for m in set(maps) if out["per_map"][m]["zero_eligible"])
    out["gpu_h_spent"] = 0
    return out


def cohort_summary(cells, cfg) -> dict:
    rows = [c["track_m"][cfg] for c in cells if cfg in c["track_m"]]
    maps = {c["map"] for c in cells if cfg in c["track_m"]}
    segments = [s for r in rows for s in r["anomaly_segments"]]
    cell_d = _finite([r["d_peri_median_nm"] for r in rows])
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
            "anomalies": {"n_segments": len(segments),
                          "n_cells_with_segment": sum(bool(r["anomaly_segments"]) for r in rows),
                          "length_nm_median": med(s["length_nm"] for s in segments),
                          "max_excess_nm_median": med(s["max_excess_nm"] for s in segments)},
            "jitter_2px": {k: med(r["jitter"][k] for r in rows) for k in
                           ("stability_nm", "d_peri_abs_delta_p90_nm", "H_d_abs_delta_max",
                            "kappa_102_rel_delta_median", "survival_fraction_25pct")}}


def polar_vs_lateral(units, seed) -> dict:
    """Polar minus lateral on the units of ``strict_complete`` cells, clustered by SearchMap (maps, never cells)."""
    strict = [u for u in units if u["strict_complete"] and u["region"] in ("polar", "lateral")]
    out = {"n_units": len(strict), "n_cells": len({(u["map"], u["cell"]) for u in strict})}
    for key in ("d_peri_nm", "H_d"):
        per_map = {}
        for m in sorted({u["map"] for u in strict}):
            p = _finite([u[key] for u in strict if u["map"] == m and u["region"] == "polar"])
            q = _finite([u[key] for u in strict if u["map"] == m and u["region"] == "lateral"])
            if len(p) and len(q):
                per_map[m] = float(p.mean() - q.mean())
        v = np.array(list(per_map.values()), float)
        se = float(v.std(ddof=1) / math.sqrt(len(v))) if len(v) >= 2 else None
        ci = None
        if len(v) >= 3:
            draws = np.random.default_rng(seed).choice(v, size=(N_BOOTSTRAP, len(v)), replace=True).mean(axis=1)
            ci = [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]
        out[key] = {"n_maps": int(len(v)), "mean_diff": float(v.mean()) if len(v) else None, "se_map": se,
                    "min_detectable_effect_2se": 2.0 * se if se is not None else None, "ci95_map_bootstrap": ci,
                    "per_map": per_map, "method": f"SearchMap-level bootstrap, {N_BOOTSTRAP} resamples of maps"}
    out["kappa_102nm"] = {r: {"n_units": sum(u["region"] == r for u in strict),
                              "median": med(u["kappa_102"] for u in strict if u["region"] == r),
                              "abs_median": med(u["kappa_abs_102"] for u in strict if u["region"] == r)}
                          for r in ("polar", "lateral")}
    return out


def _folds(index, mode, maps):
    if mode == "TUNE_ONLY":
        roles = [S.tune_fold(k) for k in range(len(S.TUNE_GROUPS))]
        return [(set(r["eval"]), set(r["calibration"])) for r in roles], True
    groups = {}
    for m in maps:
        groups.setdefault(index.fold[m], set()).add(m)
    parts = [groups[k] for k in sorted(groups)]
    if len(parts) >= 2:
        return [(a, set().union(*(b for b in parts if b is not a))) for a in parts], True
    return [(set(maps), set(maps))], False


def oof_curve(units, intact, inj, folds, oof_valid) -> dict:
    """Out-of-fold operating curve: the threshold is the 95th percentile of the intact scores of the calibration
    maps of a fold and is applied to the eval maps of that fold. Higher score = break. No value is tuned."""
    maps = np.array([u["map"] for u in units])
    intact = np.asarray(intact, float)
    hits, n_inj = {L: 0 for L in INJ_LENGTHS}, {L: 0 for L in INJ_LENGTHS}
    false, n_int, used = 0, 0, 0
    for eval_maps, cal_maps in folds:
        cal = intact[np.isin(maps, sorted(cal_maps)) & np.isfinite(intact)]
        ev = np.isin(maps, sorted(eval_maps))
        if not len(cal) or not ev.any():
            continue
        used += 1
        thr = float(np.percentile(cal, 95))
        false += int((intact[ev & np.isfinite(intact)] > thr).sum())
        n_int += int((ev & np.isfinite(intact)).sum())
        for L in INJ_LENGTHS:
            v = np.asarray(inj[L], float)[ev]
            v = v[np.isfinite(v)]
            hits[L] += int((v > thr).sum())
            n_inj[L] += len(v)
    fin = intact[np.isfinite(intact)]
    sd = float(fin.std(ddof=1)) if len(fin) > 1 else math.nan
    d_prime, auc = {}, {}
    for L in INJ_LENGTHS:
        v = _finite(inj[L])
        d_prime[L] = float((v.mean() - fin.mean()) / sd) if len(v) and sd and math.isfinite(sd) else math.nan
        auc[L] = float(mannwhitneyu(v, fin).statistic / (len(v) * len(fin))) if len(v) and len(fin) else math.nan
    h = {L: hits[L] / n_inj[L] if n_inj[L] else math.nan for L in INJ_LENGTHS}
    return {"S": h, "h": h, "S_definition": "hit rate at the out-of-fold 95th-percentile intact threshold",
            "d_prime": d_prime, "auc_vs_intact": auc, "fpr_intact": false / n_int if n_int else math.nan,
            "n_intact": n_int, "n_trials": n_inj, "folds": used, "oof_valid": bool(oof_valid and used > 0),
            "in_sample_smoke_only": not oof_valid}


def method_score(x, k, which):
    if k == "GLRT":
        return x["T"] if which == "intact" else x["T_inj"][which]
    return x["e0"][which][k]


def _num(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return math.nan


def g1a_summary(cells, index, mode) -> dict:
    units = {m: [dict(b["mem"][m], map=c["map"], cell=c["uid"]) for c in cells for b in c["g1_blocks"]
                 if b["mem"][m]["status"] == "OK"] for m in MEMBRANES}
    out = {"analytic_D_m": {}, "matched_e0": {}, "attrition": {
        m: dict(Counter(b["mem"][m]["status"] for c in cells for b in c["g1_blocks"])) for m in MEMBRANES},
        "threshold_recalibration": "none (both detectors retired at G1a; scores are reported as frozen)"}
    for m in MEMBRANES:
        u = units[m]
        if not u:
            continue
        folds, oof_valid = _folds(index, mode, sorted({x["map"] for x in u}))
        d = {L: [x["d_analytic"][L] for x in u] for L in G1A_ROWS}
        out["analytic_D_m"][m] = {
            "n_blocks": len(u), "median": {L: med(d[L]) for L in G1A_ROWS},
            "quantiles": {L: quantiles(d[L]) for L in G1A_ROWS},
            "share_blocks_ge_2p58": {L: float(np.mean(np.asarray(d[L], float) >= S.D_PRIME_SINGLE))
                                     for L in G1A_ROWS},
            "parts_median": {L: {k: med(x["g1a_parts"][L][k] for x in u) for k in ("theta_flank", "se", "rho_s")}
                             for L in G1A_ROWS}}
        base_ok = [x for x in u if all(math.isfinite(_num(method_score(x, k, "intact"))) for k in METHODS)]
        if not base_ok:
            continue
        trial_ok = {L: np.array([all(math.isfinite(_num(method_score(x, k, L))) for k in METHODS)
                                 for x in base_ok]) for L in INJ_LENGTHS}
        curves = {}
        for k in METHODS:
            intact = [_num(method_score(x, k, "intact")) for x in base_ok]
            inj = {L: np.where(trial_ok[L], np.array([_num(method_score(x, k, L)) for x in base_ok]), np.nan)
                   for L in INJ_LENGTHS}
            curves[k] = oof_curve(base_ok, intact, inj, folds, oof_valid)
        out["matched_e0"][m] = {
            "n_blocks_surviving": len(u), "n_blocks_matched": len(base_ok), "oof_valid": bool(oof_valid),
            "trial_parity": all(curves[k]["n_trials"] == curves["GLRT"]["n_trials"] for k in METHODS),
            "n_trials_abstained": {L: int(sum(L in x["abstained"] for x in base_ok)) for L in INJ_LENGTHS},
            "shared": "start row, injected pixels, cut-DP path and calibration maps are identical for all methods",
            "methods": curves}
    return out


def e0_overlap_agreement(arcs) -> dict:
    out = {}
    for m in MEMBRANES:
        out[m] = {}
        for name in glrt.E0_BASELINES:
            pairs = [(_num(a["e0_overlap"]["T"][m][name]), _num(a["e0_overlap"]["F"][m][name])) for a in arcs
                     if a.get("e0_overlap") and a["e0_overlap"]["T"] and a["e0_overlap"]["F"]]
            t, f = (np.array(v, float) for v in zip(*pairs)) if pairs else (np.array([]), np.array([]))
            ok = np.isfinite(t) & np.isfinite(f)
            out[m][name] = {"n_blocks": int(ok.sum()), "rank_correlation": rank_corr(t, f),
                            "median_abs_diff": med(np.abs(t - f)[ok])}
    return out


def registration_summary(arcs, pairs) -> dict:
    qc = [a for a in arcs if a["accepted"]]
    matched = _finite([a["residual_px"] for a in qc])
    null = _finite([a.get("null_residual_px", math.nan) for a in qc])
    out = dict(registration.aggregate_withheld_residuals(arcs, S.PIXEL_NM),
               residual_definition=registration.WITHHELD_RESIDUAL_DEFINITION, overlap_pairs=len(pairs),
               arcs_ge96_tested=len(arcs), arcs_accepted_both_views_qc=len(qc), residual_px=quantiles(matched),
               reject_reasons=dict(Counter(a["reason"] or "accepted" for a in arcs)),
               tangential_px=quantiles(a.get("tangential_px", math.nan) for a in qc),
               radial_px=quantiles(a.get("radial_px", math.nan) for a in qc),
               abs_tangential_px=quantiles(abs(a.get("tangential_px", math.nan)) for a in qc),
               abs_radial_px=quantiles(abs(a.get("radial_px", math.nan)) for a in qc),
               two_landmark_cosine=quantiles(a.get("two_landmark_cosine", math.nan) for a in qc))
    control = {"definition": "withheld-landmark residual against the later view rotated by 180 degrees "
                             "(mismatched partner); one-sided Mann-Whitney, matched < mismatched",
               "n_matched": int(len(matched)), "n_mismatched": int(len(null)), "matched_px": quantiles(matched),
               "mismatched_px": quantiles(null), "p_value": None, "auc_matched_below": None}
    if len(matched) and len(null):
        test = mannwhitneyu(matched, null, alternative="less")
        control.update(p_value=float(test.pvalue),
                       auc_matched_below=1.0 - float(test.statistic) / (len(matched) * len(null)))
    out["null_control_mismatched_partner"] = control
    return out


def taxonomy_summary(cells, mode: str = "LOCKED_DEV_ONCE") -> dict:
    """Row-exhaustive artefact classes, delegated to the frozen taxonomy module (geometry-only)."""
    from . import taxonomy as T
    rows, records = Counter(), []
    split_tag = T.SPLIT_TAGS[0] if mode == "TUNE_ONLY" else T.SPLIT_TAGS[1]
    for c in cells:
        for mem, code, start, length in c["taxonomy"]:
            rows[code] += length
            records.append({"id": f"{c['uid']}|{mem}|{start}", "exclusions": [code] if code else [],
                            "length_rows": int(length), "split_tag": split_tag, "map": c["map"], "tile": c["tile"],
                            "cell": c["cell"], "membrane": mem, "start_row": int(start)})
    result = T.classify_rows_and_blocks(records, geometry_only=True)
    by_class = {k: int(result["rows_by_class"].get(k, 0)) for k in T.ARTEFACT_CLASSES}
    total = sum(by_class.values())
    expected = 2 * sum(c["rows"] for c in cells)

    def frac(prefix):
        return sum(v for k, v in by_class.items() if k.startswith(prefix)) / total if total else math.nan

    atlas = result.get("atlas")
    if atlas is None and records:
        atlas = T.extract_atlas_exemplars(records, result)
    return {"geometry_only": True, "split_tag": split_tag, "rows_by_code": dict(rows), "rows_by_class": by_class,
            "rows_total": total, "total_rows": total, "rows_expected": expected,
            "rows_MS6_measurable": rows["MS6_MEASURABLE"],
            "class_codes": {"A1": list(A1_CODES), "A2": list(A2_CODES), "A5": list(A5_CODES)},
            "frac_A1": frac("A1"), "frac_A2": frac("A2"), "frac_A3": 0.0, "frac_A4": 0.0, "frac_A5": frac("A5"),
            "exhaustive": bool(total == expected), "atlas": atlas, "style": T.ARTEFACT_STYLE}


def ms4_summary(blocks) -> dict:
    out = {"pooled": M.ms4_autopsy(blocks), "covariates": list(M.MS4_COVARIATES),
           "note": "descriptive ranking of associations with abs(dp_offset) > 6 px; ms3_dist_px is not computed"}
    for m in MEMBRANES:
        mine = [b for b in blocks if b["membrane"] == m]
        out[m] = dict(M.ms4_autopsy(mine), status_counts=dict(Counter(b["status"] for b in mine)))
    return out


def falsifier_summary(units, tune_morph_summary) -> dict:
    """``F1..F5`` on the partition table and ``F6``; a falsifier that cannot be evaluated is ``unresolved`` and
    carries the reason (never a pass)."""
    out, table = {}, None
    try:
        table = falsifiers._Table(units)
    except Exception as exc:                                  # empty stratum / no complete cell in a fixture
        out["table_error"] = f"{type(exc).__name__}: {exc}"[:200]
    for i in range(1, 6):
        fn = next((getattr(falsifiers, n) for n in sorted(dir(falsifiers)) if n.startswith(f"f{i}_")), None)
        if table is None or not callable(fn):
            out[f"F{i}"] = {"status": "unresolved", "reason": "no table" if table is None else "not available"}
            continue
        try:
            out[f"F{i}"] = fn(table)
        except Exception as exc:
            out[f"F{i}"] = {"status": "unresolved", "reason": f"{type(exc).__name__}: {exc}"[:200]}
    try:
        out["F6"] = falsifiers.f6_media_clustering(table, allow_post_g4=True, require_tune=False)
    except Exception as exc:
        out["F6"] = {"status": "unresolved", "reason": f"{type(exc).__name__}: {exc}"[:200]}
    mine = {}
    for m in sorted({u["map"] for u in units}):
        sel = [u for u in units if u["map"] == m]
        mine[m] = {"media": sel[0]["media"], "d_peri_nm": med(u["d_peri_nm"] for u in sel),
                   "H_d": med(u["H_d"] for u in sel)}
    out["map_medians"] = mine
    tune = (tune_morph_summary or {}).get("map_medians") if isinstance(tune_morph_summary, dict) else None
    both = dict(tune or {}, **mine)
    if not tune or len(tune) < 10 or len(both) != 16:
        out["f6_post_g4_16map"] = {"status": "unresolved_missing_tune_map_medians", "n_tune_maps": len(tune or {}),
                                   "n_partition_maps": len(mine), "n_maps": len(both)}
        return out
    res = {"status": "descriptive_post_g4", "n_maps": 16, "n_pairs": 120, "biomarkers": {}}
    for key in ("d_peri_nm", "H_d"):
        same, other = [], []
        for a, b in itertools.combinations(sorted(both), 2):
            d = abs(_num(both[a][key]) - _num(both[b][key]))
            if math.isfinite(d):
                (same if both[a]["media"] == both[b]["media"] else other).append(d)
        p = float(mannwhitneyu(same, other, alternative="less").pvalue) if same and other else None
        res["biomarkers"][key] = {"n_same_media_pairs": len(same), "n_cross_media_pairs": len(other),
                                  "median_abs_diff_same": med(same), "median_abs_diff_cross": med(other),
                                  "p_value_descriptive": p}
    out["f6_post_g4_16map"] = res
    return out


def pick_cell(cells, cfg):
    pool = [c for c in cells if cfg in c["track_m"]]
    pool = [c for c in pool if c["strict_complete"] is True] or pool
    return min(pool, key=lambda c: (not c["track_m"][cfg]["anomaly_segments"], -c["track_m"][cfg]["n_valid"],
                                    c["uid"])) if pool else None


def q_eval_candidates(cells, cfg) -> list:
    out = []
    for c in cells:
        track = c["track_m"].get(cfg)
        if not track:
            continue
        spans = [(s.get("start_row", s.get("start")), s.get("end_row", s.get("end")))
                 for s in track["anomaly_segments"]]
        for u in track["units"]:
            lo, hi = u["unit"], u["unit"] + UNIT_ROWS
            anomaly = any(a is not None and b is not None and a < hi and b > lo for a, b in spans)
            near = min(_num(u.get("d_seam_px")), _num(u.get("d_edge_px")))
            near = _num(u.get("d_edge_px")) if math.isnan(near) else near
            stratum = "geometry_anomaly" if anomaly else "seam_edge" if near <= SEAM_EDGE_PX else "intact"
            out.append({"physical_arc_id": f"{c['uid']}:{lo}", "id": f"{c['uid']}|{c['tile']}|{lo}", "map": c["map"],
                        "cell": c["cell"], "readable": True, "length_nm": float(u["n_rows"] * S.PIXEL_NM),
                        "stratum": stratum})
    return sorted(out, key=lambda q: q["id"])


def evaluate_partition(index, pairs, *, data_root, mode, cfg="M20", workers=12, seed=119,
                       tune_morph_summary=None) -> dict:
    """Run every annotated tile and overlap pair of ``index`` in a ``forkserver`` pool and return one
    JSON-serialisable record of the partition."""
    pairs, maps = list(pairs), list(index.maps)
    ctx = multiprocessing.get_context("forkserver")
    with ctx.Pool(max(int(workers), 1), initializer=_init_pool,
                  initargs=(str(data_root), maps, mode, pairs, cfg)) as pool:
        cells = [c for group in pool.map(tile_task, sorted(index.annotations), chunksize=1) for c in group]
        arcs = [a for group in pool.map(pair_task, range(len(pairs)), chunksize=1) for a in group]
        best = pick_cell(cells, cfg)
        overlay = pool.apply(overlay_task, ((best["map"], best["tile"], best["cell"], 24),)) if best else None

    # ---- rule 1: integrity and leave-window-out invariance
    blocks = [b for c in cells for b in c["g1_blocks"]]
    lwo = Counter()
    for b in blocks:
        lwo.update(b["lwo"])
    roundtrip = [b["mem"][m]["roundtrip_px"] for b in blocks for m in MEMBRANES if "roundtrip_px" in b["mem"][m]]
    roundtrip_max = float(np.max(roundtrip)) if roundtrip else math.nan
    seen = {c["map"] for c in cells} | {a["map"] for a in arcs} | {p.searchmap for p in pairs}
    forbidden = set(S.SEALED_IDS) | set(S.TUNE_IDS if mode == "LOCKED_DEV_ONCE" else S.LOCKED_IDS)
    searchmap_leaks = int(len(seen - set(maps)) + len(seen & forbidden))
    duplicate = int(sum(b["duplicate_rows"] for b in blocks))
    overlap_leaks = int(duplicate + sum(p.searchmap not in maps for p in pairs))
    border_chords = int(sum(b["border_chord_rows"] for b in blocks))
    lwo_failed = int(lwo["n_failed"]) + int(lwo["n_dp_mismatch"])
    rule1_ok = bool(math.isfinite(roundtrip_max) and roundtrip_max <= 0.5 and lwo_failed == 0
                    and searchmap_leaks == 0 and overlap_leaks == 0 and border_chords == 0)
    integrity = {"coordinate_roundtrip_max_px": roundtrip_max, "coordinate_roundtrip": quantiles(roundtrip),
                 "lwo_invariance": {"n_checked": int(lwo["n_checked"]), "n_failed": lwo_failed,
                                    "n_window_statistic_changed": int(lwo["n_t_changed"]),
                                    "n_dp_reruns_on_injected_pixels": int(lwo["n_dp_reruns"]),
                                    "n_dp_reruns_not_bit_identical": int(lwo["n_dp_mismatch"])},
                 "border_chords": border_chords, "duplicate_rows": duplicate, "searchmap_leaks": searchmap_leaks,
                 "overlap_leaks": overlap_leaks, "n_blocks": len(blocks), "maps_seen": sorted(seen),
                 "ineligible_rows_in_blocks": int(sum(b["ineligible_rows"] for b in blocks)), "rule1_ok": rule1_ok}

    # ---- classical S0 and rule 2
    s0 = s0_summary(cells, maps)
    pooled = s0["pooled"]["metrics"]
    rule2_om, rule2_im = float(s0["OM"]["metrics"]["coverage"]), float(s0["IM"]["metrics"]["coverage"])
    rule2_per_map = {m: {k: float(v[k]["coverage"]) for k in ("OM", "IM", "pooled")}
                     for m, v in sorted(s0["per_map"].items())}      # every expected map, also a zero-eligible one
    integrity.update(expected_maps=sorted(maps), maps_with_cells=sorted({c["map"] for c in cells}),
                     missing_maps=sorted(set(maps) - {c["map"] for c in cells}),
                     zero_eligible_maps=sorted(m for m in maps
                                               if s0["per_map"][m]["pooled"]["n_eligible_rows"] == 0))
    geometry_pass = bool(
        pooled["n_eligible_rows"] > 0 and rule1_ok and round(rule2_om, 12) >= 0.50 and round(rule2_im, 12) >= 0.50
        and math.isfinite(pooled["median_disp_px"]) and round(pooled["median_disp_px"], 12) <= 5.0
        and math.isfinite(pooled["ordering_error"]) and round(pooled["ordering_error"], 12) <= 0.02
        and int(pooled["border_closures"]) == 0)

    # ---- morphometry, repeatability, registration
    units = [u for c in cells if cfg in c["track_m"] for u in c["track_m"][cfg]["units"]]
    census = paired_census(arcs, cfg)
    n_suppressed = sanitize_d_peri(census)
    continuity = {m: {"n_cells": len(cells), "reasons": dict(Counter(str(c["continuity"][m]["reason"]) for c in cells)),
                      "n_cells_with_192_row_ms6_block": sum(c["continuity"][m]["longest_ms6_run_rows"] >= BLOCK
                                                            for c in cells),
                      "break_count": None, "l_min_status": "L_min unresolved", "C_lo": None, "C_hi": None}
                  for m in MEMBRANES}
    coloc = [c["colocalization"] for c in cells if c["colocalization"]]
    scored = [i for i in coloc if i["jaccard"] is not None]
    morph = {"cfg": cfg, "cohort": cohort_summary(cells, cfg), "polar_vs_lateral": polar_vs_lateral(units, seed),
             "n_units": len(units), "n_strict_complete_cells": sum(c["strict_complete"] for c in cells),
             "continuity": dict(continuity, detector_executed=False, wording=M.LABEL_CONTINUITY),
             "colocalization": {"break_colocalization": {"status": "NA_NO_EXECUTED_DETECTOR", "jaccard": None},
                                "p_value_is_diagnostic_only": True, "n_cells": len(coloc),
                                "n_cells_scored": len(scored), "jaccard_median": med(i["jaccard"] for i in scored),
                                "null_mean_median": med(i["null_mean"] for i in scored)},
             "paired_census": census, "d_peri_pass_statuses_suppressed": n_suppressed}

    # ---- display crops and figure payloads
    crops = {}
    for cls in ("A1", "A2", "A5", "polar", "lateral"):
        have = [c for c in cells if cls in c.get("crops", {}) and c["map"] not in S.SEALED_IDS]
        if have:
            c = min(have, key=lambda c: c["uid"])
            crops[cls] = dict(c["crops"][cls], unit_id=c["uid"], map=c["map"], tile=c["tile"], cell=c["cell"],
                              normalisation="1st-99th percentile to [0, 1]")
    figures = {"best_cell_overlay": None, "dperi_track_cell": None, "curvature_cell": None}
    if best is not None:
        track, rows = best["track_m"][cfg], best["track_m"][cfg]["rows"]
        ident = {"uid": best["uid"], "map": best["map"], "tile": best["tile"], "cell": best["cell"], "cfg": cfg,
                 "strict_complete": best["strict_complete"]}
        figures["best_cell_overlay"] = dict(ident, crop=overlay, prior_om_xy=rows["prior_xy"],
                                            snapped_om_xy=rows["xy"], d_peri_nm=rows["d_peri_nm"],
                                            anomaly_segments=track["anomaly_segments"])
        figures["dperi_track_cell"] = dict(ident, t=rows["t"], d_peri_nm=rows["d_peri_nm"],
                                           d_peri_median_nm=track["d_peri_median_nm"], H_d=track["H_d"],
                                           anomaly_threshold_nm=track["anomaly_threshold_nm"],
                                           anomaly_segments=track["anomaly_segments"])
        figures["curvature_cell"] = dict(ident, t=rows["t"], kappa_per_nm=rows["kappa"],
                                         primary_nm=M.CURVATURE_PRIMARY_NM,
                                         kappa_abs_median_per_nm=track["kappa_abs_median_per_nm"])

    g1a = g1a_summary(cells, index, mode)
    g1a["e0_overlap_agreement"] = e0_overlap_agreement(arcs)
    return _jsonable({
        "mode": mode, "cfg": cfg, "seed": int(seed), "maps": sorted(maps), "n_tiles": len(index.annotations),
        "n_cells": len(cells), "n_overlap_pairs": len(pairs), "n_arcs": len(arcs), "gpu_h_spent": 0,
        "integrity": integrity, "rule1_ok": rule1_ok, "s0": s0, "rule2_om": rule2_om, "rule2_im": rule2_im,
        "rule2_per_map": rule2_per_map, "locked_classical_geometry_pass": geometry_pass, "g1a": g1a,
        "morphometry": morph, "registration": registration_summary(arcs, pairs),
        "taxonomy": taxonomy_summary(cells, mode),
        "ms4_autopsy": ms4_summary([b for c in cells for b in c["blocks"]]),
        "falsifiers": falsifier_summary(units, tune_morph_summary), "display_crops": crops, **figures,
        "q_eval_candidates": q_eval_candidates(cells, cfg)})
