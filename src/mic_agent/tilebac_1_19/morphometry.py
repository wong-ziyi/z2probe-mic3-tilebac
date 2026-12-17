# Copyright (c) 2026 Okayama University
# SPDX-License-Identifier: MIT
"""Track M morphometry on coupled IM / OM ribbons (CPU only): fringe-centre correspondence and sub-pixel methods
``M20..M23``, the IM-OM fringe-centre separation ``d_peri``, its relative heterogeneity ``H_d``, the apparent
fringe width, signed curvature at 102 nm (51 / 204 nm as sensitivity checks only), the polar / lateral frame,
co-localization and support-bounded continuity, paired-exposure repeatability, contour-jitter stability, the
classical ``S0`` boundary metrics with the ``G3`` trigger, and the ``MS4`` autopsy.

Conventions. A ribbon is ``[N, W]`` (odd ``W``) centred on a prior curve; the OM ribbon is centred on ``xy`` and the
IM ribbon on ``xy + im_offset * normal`` with ``im_offset < 0`` (IM inside OM). A fringe centre is a transverse
offset ``u`` from its own prior, so the separation is ``d_peri = -im_offset + u_OM - u_IM`` pixels.

Wording. The width of a fringe at 2.13 nm / px and these defocus values is set by the contrast transfer function,
not by the bilayer. It is reported only as ``"apparent fringe width (CTF-dominated)"``. ``H_d`` is the frozen
relative heterogeneity of ``d_peri``, ``1.4826 MAD(d_peri) / median(d_peri)``; the heterogeneity of the apparent
fringe width is a separate, explicitly named diagnostic.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import savgol_filter
from scipy.spatial import cKDTree
from scipy.stats import rankdata

from . import geometry
from . import schema as S
from .schema import BLOCK_PX, LENGTHS_NM, PIXEL_NM, TILE_PX

# ------------------------------------------------------------------ frozen constants

E2_CONFIGS = {
    "M20": {"correspondence": "normal_intersection", "subpixel": "off"},
    "M21": {"correspondence": "normal_intersection", "subpixel": "parabolic"},
    "M22": {"correspondence": "monotone_DP", "subpixel": "off"},
    "M23": {"correspondence": "monotone_DP", "subpixel": "parabolic"},
}
E2_SELECT_ON = ("MAE_pair", "rank_correlation", "jitter_2px_stability")
CORRESPONDENCES = ("normal_intersection", "monotone_DP")
SUBPIXEL_MODES = ("off", "parabolic")

CURVATURE_PRIMARY_NM = 102
CURVATURE_SENSITIVITY_NM = (51, 204)                 # logged as sensitivity checks, never searched
CURVATURE_ROWS = {nm: LENGTHS_NM[nm] for nm in (CURVATURE_PRIMARY_NM,) + CURVATURE_SENSITIVITY_NM}

ANOMALY_MIN_ROWS = LENGTHS_NM[51]                    # 24 rows = 51 nm
ANOMALY_K_MAD = 3.0
POLAR_FRACTION = 0.20                                # polar iff t <= 0.20 or t >= 0.80 on a complete cell
SEED = 119                                           # exploration_space.yaml constants.seed
SEARCH_HALF_PX = 8
MIN_SEPARATION_PX = 3.0
JITTER_PX = 2
N_JITTERS = 5
MIN_UNIT_ROWS = LENGTHS_NM[102]                      # a paired unit needs at least 48 aligned rows
PAIR_MAX_DIST_PX = 2.0

G3_MORPHOMETRY = {"d_peri_mae_nm_max": 6.4, "d_peri_p90_nm_max": 15.0, "r_min": 0.60,
                  "polar_lateral_agreement_min": 0.90, "min_paired_units": 30, "min_maps": 4}

LABEL_SEPARATION = "IM-OM fringe-centre separation d_peri (nm)"
LABEL_FRINGE_WIDTH = "apparent fringe width (CTF-dominated)"
LABEL_H_D = "relative heterogeneity of d_peri, 1.4826 MAD / median"
LABEL_CONTINUITY = "observed fringe-contrast continuity"
LABEL_TUNE = "selection_biased_tune_oof"

S0_KEYS = ("BF1_5px", "coverage", "median_disp_px", "ordering_error", "border_closures")
_ALIASES = {"BF1_5px": "bf1_5px", "median_disp_px": "med_disp_px", "ordering_error": "ordering_err",
            "repeatability_deg": "repeatability_degradation"}


def _config(config) -> dict:
    if isinstance(config, str):
        if config not in E2_CONFIGS:
            raise ValueError(f"unknown E2 config {config!r}; expected one of {sorted(E2_CONFIGS)}")
        return dict(E2_CONFIGS[config], id=config)
    cfg = dict(config)
    if cfg.get("correspondence") not in CORRESPONDENCES or cfg.get("subpixel") not in SUBPIXEL_MODES:
        raise ValueError("an E2 config needs a known correspondence and subpixel mode")
    cfg.setdefault("id", next((k for k, v in E2_CONFIGS.items() if v["correspondence"] == cfg["correspondence"]
                               and v["subpixel"] == cfg["subpixel"]), "custom"))
    return cfg


def _mad(x) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.median(np.abs(x - np.median(x)))) if len(x) else math.nan


def _median(x) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.median(x)) if len(x) else math.nan


def _r12(x) -> float:
    return round(float(x), 12) if math.isfinite(float(x)) else math.nan


# ------------------------------------------------------------------ fringe centres (E2: M20..M23)


def parabolic_vertex(score, index) -> np.ndarray:
    """Sub-pixel shift in ``[-0.5, 0.5]`` of the vertex of the parabola through ``score[r, index[r] + (-1, 0, 1)]``.
    Rows whose three samples do not form a maximum (or touch the ribbon edge) return ``0``."""
    score = np.asarray(score, float)
    index = np.asarray(index, int)
    n, w = score.shape
    rows = np.arange(n)
    i = np.clip(index, 1, w - 2)
    a, b, c = score[rows, i - 1], score[rows, i], score[rows, i + 1]
    den = a - 2.0 * b + c
    ok = (index >= 1) & (index <= w - 2) & np.isfinite(den) & (den < 0)
    delta = np.where(ok, 0.5 * (a - c) / np.where(ok, den, 1.0), 0.0)
    return np.clip(delta, -0.5, 0.5)


def locate_fringe_centres(om_ribbon, im_ribbon, separation, config="M23", *, search_half: int = SEARCH_HALF_PX,
                          closed: bool = False, min_separation: float = MIN_SEPARATION_PX, max_step: int = 1,
                          step_penalty: float = 1.0, sigma_u: float = 1.5, sigma_s: float = 2.0) -> dict:
    """Fringe-centre offsets ``u_OM``, ``u_IM`` (px from each prior) of two prior-centred ribbons.

    ``normal_intersection`` takes, row by row and for each membrane on its own, the strongest ridge response
    (the minimum of the raw profile) within ``+/- search_half`` along the OM normal. ``monotone_DP`` solves both
    paths jointly with ``geometry.dp_cut_ribbon`` (bounded step, step penalty, and a hard floor ``min_separation``
    on the IM-OM distance, so the two paths cannot cross). ``subpixel = "parabolic"`` refines each integer centre
    with a three-point parabola on the ridge response; ``"off"`` keeps the integer centre.

    Returns ``om_centre``, ``im_centre`` (NaN where a row is not finite across the searched columns),
    ``d_peri_px`` (NaN where a centre is missing or the order is violated), ``valid`` and ``ordering_error``.
    """
    cfg = _config(config)
    om = np.asarray(om_ribbon, np.float64)
    im = np.asarray(im_ribbon, np.float64)
    if om.ndim != 2 or om.shape != im.shape or om.shape[1] % 2 == 0:
        raise ValueError("the OM and IM ribbons must share one [N, W] shape with odd W")
    n, w = om.shape
    centre = (w - 1) // 2
    search = int(search_half)
    if not 1 <= search <= centre - 1:
        raise ValueError("search_half must leave one column on each side of the searched range")
    sep = np.broadcast_to(np.asarray(separation, float), (n,)).astype(float)
    lo, hi = centre - search, centre + search + 1
    score_om = geometry.ridge_response(om, sigma_u=sigma_u, sigma_s=sigma_s, wrap=closed)
    score_im = geometry.ridge_response(im, sigma_u=sigma_u, sigma_s=sigma_s, wrap=closed)
    if cfg["correspondence"] == "normal_intersection":
        col_om = lo + np.argmax(score_om[:, lo:hi], axis=1)
        col_im = lo + np.argmax(score_im[:, lo:hi], axis=1)
    else:
        dp = geometry.dp_cut_ribbon(om, None, search_half=search, out_half=min(S.MARGIN_B_V2, centre - search),
                                    closed=closed, partner=im, separation=sep, min_separation=min_separation,
                                    max_step=max_step, step_penalty=step_penalty, sigma_u=sigma_u, sigma_s=sigma_s)
        col_om, col_im = centre + dp.offset, centre + dp.partner_offset
    u_om, u_im = (col_om - centre).astype(float), (col_im - centre).astype(float)
    if cfg["subpixel"] == "parabolic":
        u_om = u_om + parabolic_vertex(score_om, col_om)
        u_im = u_im + parabolic_vertex(score_im, col_im)
    finite = np.isfinite(om[:, lo - 1:hi + 1]).all(axis=1) & np.isfinite(im[:, lo - 1:hi + 1]).all(axis=1)
    finite &= np.isfinite(sep)
    d = np.where(finite, sep + u_om - u_im, np.nan)
    ordering = finite & ~(d > 0)
    valid = finite & ~ordering
    return {"config": cfg["id"], "correspondence": cfg["correspondence"], "subpixel": cfg["subpixel"],
            "om_centre": np.where(finite, u_om, np.nan), "im_centre": np.where(finite, u_im, np.nan),
            "d_peri_px": np.where(valid, d, np.nan), "valid": valid, "ordering_error": ordering,
            "n_finite_rows": int(finite.sum())}


# ------------------------------------------------------------------ apparent fringe width


def apparent_fringe_width(ribbon, centre, *, reach: int = SEARCH_HALF_PX, sigma_s: float = 4.0,
                          closed: bool = False, polarity: int = geometry.RIDGE_POLARITY) -> np.ndarray:
    """Full width at half depth (px) of the fringe around ``centre[s]``: the apparent fringe width (CTF-dominated).

    The ribbon is averaged along ``s`` (Gaussian, ``sigma_s`` rows), the row median is the baseline, and the two
    half-depth crossings are found by linear interpolation on a quarter-pixel grid within ``+/- reach``. Rows
    without a finite profile, a positive depth or both crossings return NaN. The value describes the imaged
    fringe; it is not a measurement of the membrane itself.
    """
    x = np.asarray(ribbon, np.float64)
    n, w = x.shape
    mid = (w - 1) // 2
    centre = np.asarray(centre, float)
    row_ok = np.isfinite(x).all(axis=1) & np.isfinite(centre)
    filled = np.where(np.isfinite(x), x, 0.0)
    weight = gaussian_filter1d(row_ok.astype(float), sigma_s, axis=0, mode="wrap" if closed else "nearest")
    smooth = gaussian_filter1d(filled * row_ok[:, None], sigma_s, axis=0, mode="wrap" if closed else "nearest")
    smooth = smooth / np.maximum(weight, 1e-9)[:, None]
    depth = float(polarity) * (smooth - np.median(smooth, axis=1, keepdims=True))
    step = 0.25
    offsets = np.arange(-reach, reach + step / 2, step)
    pos = mid + np.where(row_ok, centre, 0.0)[:, None] + offsets[None, :]
    inside = (pos >= 0) & (pos <= w - 1)
    i0 = np.clip(np.floor(pos).astype(int), 0, w - 2)
    frac = np.clip(pos - i0, 0.0, 1.0)
    prof = (1 - frac) * np.take_along_axis(depth, i0, axis=1) + frac * np.take_along_axis(depth, i0 + 1, axis=1)
    prof = np.where(inside, prof, -np.inf)
    k0 = len(offsets) // 2
    peak = prof[:, k0]
    half = 0.5 * peak

    def crossing(side):
        seg = prof[:, k0:] if side > 0 else prof[:, k0::-1]
        below = seg < half[:, None]
        k = np.argmax(below, axis=1)
        found = below.any(axis=1) & (k > 0)
        rows = np.arange(n)
        hi_v, lo_v = seg[rows, np.maximum(k - 1, 0)], seg[rows, k]
        ok = found & np.isfinite(lo_v) & (hi_v > lo_v)
        t = np.where(ok, (hi_v - half) / np.where(ok, hi_v - lo_v, 1.0), np.nan)
        return np.where(ok, (k - 1 + t) * step, np.nan)

    width = crossing(+1) + crossing(-1)
    return np.where(row_ok & (peak > 0), width, np.nan)


def spread_summary(values) -> dict:
    """Median, MAD, IQR and relative robust spread (``1.4826 MAD / median``) of the finite entries."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if not len(v):
        return {"n": 0, "median": math.nan, "mad": math.nan, "iqr": math.nan, "relative_spread": math.nan}
    med, mad = float(np.median(v)), _mad(v)
    q25, q75 = np.percentile(v, [25, 75])
    return {"n": int(len(v)), "median": med, "mad": mad, "iqr": float(q75 - q25),
            "relative_spread": 1.4826 * mad / med if med > 0 else math.nan}


def relative_heterogeneity(d_peri) -> float:
    """``H_d = 1.4826 MAD(d_peri) / median(d_peri)`` over the finite rows (dimensionless)."""
    return spread_summary(d_peri)["relative_spread"]


# ------------------------------------------------------------------ anomalies, curvature, polar frame


def anomaly_segments(d_peri_nm, *, min_rows: int = ANOMALY_MIN_ROWS, k_mad: float = ANOMALY_K_MAD,
                     closed: bool = False, pixel_nm: float = PIXEL_NM) -> dict:
    """Localized separation anomalies: runs of at least ``min_rows`` (24 rows, 51 nm) consecutive rows with
    ``d_peri > median + k_mad * MAD`` (the cell's own median and unscaled MAD over finite rows). A NaN row ends a
    run. On a ``closed`` ring a run may wrap past the last row."""
    d = np.asarray(d_peri_nm, float)
    med, mad = _median(d), _mad(d)
    threshold = med + k_mad * mad if math.isfinite(med) else math.nan
    above = np.isfinite(d) & (d > threshold) if math.isfinite(threshold) else np.zeros(len(d), bool)
    if closed:
        spans = [(a, length) for a, length in geometry.circular_runs(above) if length >= min_rows]
    else:
        spans = [(a, b - a) for a, b in geometry.runs(above, min_rows)]
    segments = []
    for start, length in spans:
        rows = (start + np.arange(length)) % len(d)
        segments.append({"start_row": int(start), "length_rows": int(length), "length_nm": float(length * pixel_nm),
                         "max_excess_nm": float(np.max(d[rows]) - threshold),
                         "mean_d_peri_nm": float(np.mean(d[rows]))})
    mask = np.zeros(len(d), bool)
    for start, length in spans:
        mask[(start + np.arange(length)) % len(d)] = True
    return {"median_nm": med, "mad_nm": mad, "threshold_nm": threshold, "min_rows": int(min_rows),
            "k_mad": float(k_mad), "segments": segments, "mask": mask, "n_rows_above": int(above.sum())}


def signed_curvature(xy, window_rows: int, closed: bool) -> np.ndarray:
    """Signed curvature (1 / px) from a local quadratic fit over ``window_rows + 1`` points centred on each row.
    Positive where a positively oriented contour (outward normals as in ``geometry.outward_normals``) is convex.
    On an open curve the first and last ``window_rows / 2`` rows are NaN; a curve shorter than the window is NaN."""
    xy = np.asarray(xy, float)
    n = len(xy)
    length = int(window_rows) + 1 - (int(window_rows) % 2)          # odd number of points
    if n < length or not np.isfinite(xy).all():
        return np.full(n, np.nan)
    mode = "wrap" if closed else "interp"
    d1 = savgol_filter(xy, length, 2, deriv=1, axis=0, mode=mode)
    d2 = savgol_filter(xy, length, 2, deriv=2, axis=0, mode=mode)
    speed = np.maximum(d1[:, 0] ** 2 + d1[:, 1] ** 2, 1e-18) ** 1.5
    kappa = (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / speed
    if not closed:
        half = length // 2
        kappa[:half] = np.nan
        kappa[n - half:] = np.nan
    return kappa


def curvature_scales(xy, closed: bool, pixel_nm: float = PIXEL_NM) -> dict:
    """Signed curvature (1 / nm) at the primary 102 nm window and at the 51 / 204 nm sensitivity windows only."""
    return {nm: signed_curvature(xy, rows, closed) / pixel_nm for nm, rows in CURVATURE_ROWS.items()}


def polar_frame(xy, complete: bool, fraction: float = POLAR_FRACTION) -> dict:
    """Normalized cell-arc coordinate ``t in [0, 1]`` (position along the long axis of the contour) and the region
    of each row: ``"polar"`` iff the cell is complete and ``t <= fraction`` or ``t >= 1 - fraction``, else
    ``"lateral"``. An incomplete cell has no pole frame: every row is ``"undefined"`` and ``t`` is NaN."""
    xy = np.asarray(xy, float)
    n = len(xy)
    if not complete or n < 3 or not np.isfinite(xy).all():
        return {"t": np.full(n, np.nan), "region": np.full(n, "undefined", dtype=object), "complete": False,
                "polar_fraction": math.nan}
    centred = xy - xy.mean(axis=0)
    axis = np.linalg.svd(centred, full_matrices=False)[2][0]
    t = centred @ axis
    span = float(np.ptp(t))
    t = (t - t.min()) / span if span > 0 else np.full(n, 0.5)
    polar = (t <= fraction) | (t >= 1.0 - fraction)
    region = np.where(polar, "polar", "lateral").astype(object)
    return {"t": t, "region": region, "complete": True, "polar_fraction": float(polar.mean())}


# ------------------------------------------------------------------ co-localization and continuity


def _joint_shift_count(lengths, cap: int) -> int:
    """Number of distinct non-identity joint shifts ``prod(L_s) - 1`` over strata of length ``L_s`` (each stratum
    shifts independently modulo its own length), saturated at ``cap + 1`` so that the product never overflows."""
    total = 1
    for length in lengths:
        total *= max(int(length), 1)
        if total - 1 > cap:
            return cap + 1
    return total - 1


def im_om_colocalization(im_mask, om_mask, support, *, region=None, n_shifts: int = 9999, seed: int = SEED,
                         min_valid_shifts: int = 100, detector_qualified: bool = False,
                         diagnostic_mode: bool = False) -> dict:
    """Overlap of IM and OM row masks on the common support ``S_valid`` with a circular-shift null.

    The statistic is the Jaccard index of the two masks restricted to ``support``; it is ``None`` (``NA``) when the
    union is empty there. The null shifts the IM mask circularly along the supported rows only, separately inside
    each ``region`` value when one is given, so the support mask and the polar / lateral membership are preserved.
    Each stratum of length ``L_s`` receives its own shift in ``[0, L_s)``; a joint shift is the tuple of stratum
    shifts and the all-zero tuple (the observed arrangement) is excluded. All ``prod(L_s) - 1`` distinct joint
    shifts are enumerated when there are at most ``n_shifts`` of them, otherwise ``n_shifts`` joint shifts are
    drawn with ``seed``. ``max_distinct_shifts`` reports that count (saturated at ``n_shifts + 1``).

    A p-value is inferential output and is given only if ``detector_qualified is True`` or
    ``diagnostic_mode is True`` and at least ``min_valid_shifts`` distinct joint shifts exist. With neither flag
    the null is not computed and the status is ``SUPPRESSED_DETECTOR_UNQUALIFIED``. A p-value produced under
    ``diagnostic_mode`` alone is marked ``p_value_is_diagnostic_only``.
    """
    support = np.asarray(support, bool)
    a, b = np.asarray(im_mask, bool) & support, np.asarray(om_mask, bool) & support
    union = int((a | b).sum())
    allowed = detector_qualified is True or diagnostic_mode is True
    out = {"n_support": int(support.sum()), "n_im": int(a.sum()), "n_om": int(b.sum()), "union": union,
           "jaccard": None, "overlap_rows": int((a & b).sum()), "p_value": None, "n_shifts": 0,
           "n_shifts_valid": 0, "max_distinct_shifts": 0, "stratum_lengths": [],
           "null_mean": None, "status": "NA_EMPTY_UNION", "detector_qualified": detector_qualified is True,
           "diagnostic_mode": diagnostic_mode is True, "inferential_suppressed": not allowed,
           "p_value_is_diagnostic_only": False}
    if union == 0:
        return out
    labels = np.zeros(len(support), int) if region is None else np.unique(np.asarray(region).astype(str),
                                                                          return_inverse=True)[1]
    groups = [np.flatnonzero(support & (labels == g)) for g in np.unique(labels[support])]
    lengths = [len(g) for g in groups]
    observed = float((a & b).sum() / union)
    n_distinct = _joint_shift_count(lengths, int(n_shifts))
    out.update(jaccard=observed, status="OK_NO_PVALUE", stratum_lengths=lengths, max_distinct_shifts=n_distinct)
    if not allowed:
        out["status"] = "SUPPRESSED_DETECTOR_UNQUALIFIED"
        return out
    if n_distinct < 1:
        return out
    if n_distinct <= n_shifts:
        # enumerate every joint shift except the identity (mixed-radix index 0)
        joint = np.stack(np.unravel_index(np.arange(1, n_distinct + 1), lengths), axis=1)
    else:
        rng = np.random.default_rng(seed)
        low = 1 if len(lengths) == 1 else 0              # one stratum: draw non-zero shifts directly
        joint = np.stack([rng.integers(low, length, size=n_shifts) for length in lengths], axis=1)
        zero = ~joint.any(axis=1)
        while zero.any():                                # redraw the identity so every null draw is a real shift
            joint[zero] = np.stack([rng.integers(0, length, size=int(zero.sum())) for length in lengths], axis=1)
            zero = ~joint.any(axis=1)
    null = np.empty(len(joint))
    for i, shift in enumerate(joint):
        shifted = np.zeros(len(support), bool)
        for g, k in zip(groups, shift):
            shifted[g] = np.roll(a[g], int(k))
        u = (shifted | b).sum()
        null[i] = (shifted & b).sum() / u if u else 0.0
    out.update(n_shifts=int(len(joint)), n_shifts_valid=int(min(n_distinct, len(joint))),
               null_mean=float(null.mean()))
    if out["n_shifts_valid"] >= min_valid_shifts:
        out.update(p_value=float((1 + (null >= observed - 1e-12).sum()) / (1 + len(joint))), status="OK",
                   p_value_is_diagnostic_only=detector_qualified is not True)
    return out


def support_bounded_continuity(ms6, class_masks: Mapping, *, detector_executed: bool, closed: bool = False,
                               l_min_resolved: bool = False, pixel_nm: float = PIXEL_NM) -> dict:
    """Support-bounded continuity ``[C_lo, C_hi]`` of one membrane.

    ``ms6`` is the measurable-row mask and ``class_masks`` maps ``A1..A5`` class names to row masks of merged
    calls (first match in ``A1..A5`` order wins where they overlap). With ``L_Ak = |I_Ak and MS6|``:
    ``C_lo = 1 - (L_A3 + L_A4 + L_A5) / L_MS6`` and ``C_hi = 1 - L_A4 / L_MS6``, so ``0 <= C_lo <= C_hi <= 1``.
    Both are ``None`` unless a detector was executed and ``MS6`` holds at least one contiguous 192-row block.
    ``break_count`` and ``missing_length_nm`` are ``None`` while ``L_min`` is unresolved (never zero).
    """
    from .taxonomy import ARTEFACT_CLASSES

    ms6 = np.asarray(ms6, bool)
    unknown = set(class_masks) - set(ARTEFACT_CLASSES)
    if unknown:
        raise ValueError(f"unknown artefact classes: {sorted(unknown)}")
    taken = np.zeros(len(ms6), bool)
    lengths = {}
    for cls in ARTEFACT_CLASSES:
        mask = np.asarray(class_masks.get(cls, np.zeros(len(ms6), bool)), bool) & ms6 & ~taken
        taken |= mask
        lengths[cls] = int(mask.sum())
    l_ms6 = int(ms6.sum())
    if closed:
        longest = max((length for _, length in geometry.circular_runs(ms6)), default=0)
    else:
        longest = max((b - a for a, b in geometry.runs(ms6)), default=0)
    out = {"label": LABEL_CONTINUITY, "L_MS6_rows": l_ms6, "L_rows": lengths, "longest_ms6_run_rows": int(longest),
           "C_lo": None, "C_hi": None, "reason": None, "break_count": None, "missing_length_nm": None,
           "l_min_status": "resolved" if l_min_resolved else "L_min unresolved"}
    if not detector_executed:
        out["reason"] = "no_executed_detector"
    elif longest < BLOCK_PX:
        out["reason"] = "no_contiguous_192_row_block_in_MS6"
    else:
        low = lengths["A3_unconfirmed_single_view"] + lengths["A4_replicated_candidate"] + lengths["A5_unresolved"]
        out["C_lo"] = 1.0 - low / l_ms6
        out["C_hi"] = 1.0 - lengths["A4_replicated_candidate"] / l_ms6
        if l_min_resolved:
            out["missing_length_nm"] = [lengths["A4_replicated_candidate"] * pixel_nm, low * pixel_nm]
    return out


# ------------------------------------------------------------------ one envelope


def measure_envelope(om_ribbon, im_ribbon, xy, normal, im_offset, config="M23", *, closed: bool = False,
                     complete=None, row_support=None, om_base_offset=None, im_base_offset=None,
                     search_half: int = SEARCH_HALF_PX, pixel_nm: float = PIXEL_NM,
                     curvature_source: str = "snapped", **locate_kwargs) -> dict:
    """Track M measurements of one coupled envelope with one ``E2`` config.

    ``om_ribbon`` / ``im_ribbon`` are prior-centred (or, with ``om_base_offset`` / ``im_base_offset``, rectified by
    those integer offsets) and share the rows of the contour ``xy`` with unit ``normal`` and IM prior offset
    ``im_offset``. ``row_support`` (default all rows) marks the rows measurable for both membranes; everything is
    NaN outside it. ``complete`` (default ``closed``) says whether the cell has a pole frame.

    Returns per-row arrays (``om_centre_px``, ``im_centre_px``, ``d_peri_px``, ``d_peri_nm``,
    ``fringe_width_nm`` per membrane, ``kappa_per_nm`` at 102 / 51 / 204 nm, ``t``, ``region``, ``valid``) and
    summaries (``d_peri_median_nm``, ``H_d``, ``H_d_nm``, ``anomalies``, ``fringe_width``,
    ``ordering_error_fraction``, ``coverage``).
    """
    if curvature_source not in ("snapped", "prior"):
        raise ValueError("curvature_source must be 'snapped' or 'prior'")
    xy, normal = np.asarray(xy, float), np.asarray(normal, float)
    n = len(xy)
    im_offset = np.broadcast_to(np.asarray(im_offset, float), (n,)).astype(float)
    base_om = np.zeros(n) if om_base_offset is None else np.asarray(om_base_offset, float)
    base_im = np.zeros(n) if im_base_offset is None else np.asarray(im_base_offset, float)
    support = np.ones(n, bool) if row_support is None else np.asarray(row_support, bool)
    complete = bool(closed) if complete is None else bool(complete)
    sep = -im_offset + base_om - base_im                # distance between the two ribbon centres
    loc = locate_fringe_centres(om_ribbon, im_ribbon, sep, config, search_half=search_half, closed=closed,
                                **locate_kwargs)
    valid = loc["valid"] & support
    u_om = np.where(valid, loc["om_centre"], np.nan)
    u_im = np.where(valid, loc["im_centre"], np.nan)
    d_px = np.where(valid, loc["d_peri_px"], np.nan)
    d_nm = d_px * pixel_nm
    widths = {"OM": apparent_fringe_width(om_ribbon, u_om, reach=search_half, closed=closed) * pixel_nm,
              "IM": apparent_fringe_width(im_ribbon, u_im, reach=search_half, closed=closed) * pixel_nm}
    om_total = base_om + u_om                           # snapped OM position relative to the prior xy
    if curvature_source == "snapped" and valid.sum() >= 2:
        idx = np.arange(n)
        filled = np.interp(idx, idx[valid], om_total[valid], period=n if closed else None)
        curve = xy + filled[:, None] * normal
    else:
        curve = xy
    kappa = {nm: np.where(valid, k, np.nan) for nm, k in curvature_scales(curve, closed, pixel_nm).items()}
    frame = polar_frame(curve, complete)
    stats = spread_summary(d_nm)
    considered = support & (loc["valid"] | loc["ordering_error"])
    return {
        "config": loc["config"], "correspondence": loc["correspondence"], "subpixel": loc["subpixel"],
        "label": LABEL_SEPARATION, "pixel_nm": float(pixel_nm), "n_rows": int(n), "closed": bool(closed),
        "complete": complete, "valid": valid, "om_centre_px": u_om, "im_centre_px": u_im,
        "om_snapped_offset_px": om_total, "snapped_om_xy": curve, "d_peri_px": d_px, "d_peri_nm": d_nm,
        "d_peri_median_nm": stats["median"], "H_d": stats["relative_spread"], "H_d_label": LABEL_H_D,
        "H_d_nm": 1.4826 * stats["mad"] if stats["n"] else math.nan,
        "anomalies": anomaly_segments(d_nm, closed=closed, pixel_nm=pixel_nm),
        "fringe_width_nm": widths, "fringe_width_label": LABEL_FRINGE_WIDTH,
        "fringe_width": {m: spread_summary(w) for m, w in widths.items()},
        "kappa_per_nm": kappa, "kappa_primary_nm": CURVATURE_PRIMARY_NM,
        "kappa_sensitivity_nm": CURVATURE_SENSITIVITY_NM, "curvature_source": curvature_source,
        "t": frame["t"], "region": frame["region"],
        "coverage": float(valid.sum() / support.sum()) if support.any() else math.nan,
        "ordering_error_fraction": (float((loc["ordering_error"] & support).sum() / considered.sum())
                                    if considered.any() else math.nan),
    }


def summarise_rows(measure: Mapping, rows=None) -> dict:
    """Unit-level biomarkers of ``measure`` over ``rows`` (default all): median ``d_peri`` (nm), ``H_d``, the mean
    signed curvature at 102 nm (1 / nm), and the majority region (``None`` without a pole frame)."""
    rows = np.arange(measure["n_rows"]) if rows is None else np.asarray(rows, int)
    d = np.asarray(measure["d_peri_nm"], float)[rows]
    kappa = np.asarray(measure["kappa_per_nm"][CURVATURE_PRIMARY_NM], float)[rows]
    region = np.asarray(measure["region"], dtype=object)[rows]
    n_polar, n_lateral = int((region == "polar").sum()), int((region == "lateral").sum())
    majority = None if n_polar + n_lateral == 0 else ("polar" if n_polar > n_lateral else "lateral")
    return {"n_rows": int(len(rows)), "n_finite": int(np.isfinite(d).sum()), "d_peri_nm": _median(d),
            "H_d": relative_heterogeneity(d),
            "kappa_102": float(np.nanmean(kappa)) if np.isfinite(kappa).any() else math.nan, "region": majority}


# ------------------------------------------------------------------ paired exposures


def align_paired_rows(xy_t, xy_f, dx: float, dy: float, max_dist: float = PAIR_MAX_DIST_PX) -> tuple:
    """Row correspondence of one arc seen in the earlier view ``T`` and the later view ``F``.

    ``(dx, dy)`` maps a point of ``T`` to ``(x + dx, y + dy)`` in ``F`` (the convention of
    ``registration.RibbonRegistration``). Each ``T`` row is matched to its nearest ``F`` row in ``T`` coordinates;
    matches further than ``max_dist`` px are dropped. Returns ``(rows_t, rows_f, distance_px)``.
    """
    xy_t, xy_f = np.asarray(xy_t, float), np.asarray(xy_f, float)
    if not (len(xy_t) and len(xy_f)) or not (math.isfinite(dx) and math.isfinite(dy)):
        return np.zeros(0, int), np.zeros(0, int), np.zeros(0)
    dist, idx = cKDTree(xy_f - np.array([dx, dy], float)).query(xy_t)
    keep = np.isfinite(dist) & (dist <= max_dist)
    return np.flatnonzero(keep), idx[keep], dist[keep]


def paired_units(measure_t: Mapping, measure_f: Mapping, dx: float, dy: float, *, searchmap, arc_id=None,
                 unit_rows=None, min_rows: int = MIN_UNIT_ROWS, max_dist: float = PAIR_MAX_DIST_PX) -> list:
    """Paired units of one overlap arc: the aligned rows of the two views (snapped OM curves, registered by
    ``(dx, dy)``), cut into chunks of ``unit_rows`` aligned rows (default: the whole arc is one unit). A unit
    needs at least ``min_rows`` rows that are valid in both views."""
    rows_t, rows_f, dist = align_paired_rows(measure_t["snapped_om_xy"], measure_f["snapped_om_xy"], dx, dy, max_dist)
    both = measure_t["valid"][rows_t] & measure_f["valid"][rows_f]
    rows_t, rows_f, dist = rows_t[both], rows_f[both], dist[both]
    size = len(rows_t) if unit_rows is None else int(unit_rows)
    units = []
    for k, start in enumerate(range(0, len(rows_t), max(size, 1))):
        sel = slice(start, start + size)
        if len(rows_t[sel]) < min_rows:
            continue
        a, b = summarise_rows(measure_t, rows_t[sel]), summarise_rows(measure_f, rows_f[sel])
        units.append({"map": searchmap, "arc": arc_id, "unit": k, "n_rows": int(len(rows_t[sel])),
                      "median_align_dist_px": float(np.median(dist[sel])),
                      "d_peri_T": a["d_peri_nm"], "d_peri_F": b["d_peri_nm"], "H_d_T": a["H_d"], "H_d_F": b["H_d"],
                      "kappa_T": a["kappa_102"], "kappa_F": b["kappa_102"],
                      "region_T": a["region"], "region_F": b["region"]})
    return units


def _corr(a, b, rank: bool = False) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3:
        return math.nan
    if rank:
        a, b = rankdata(a), rankdata(b)
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return math.nan
    return float(np.corrcoef(a, b)[0, 1])


def _floor_status(n_units: int, n_maps: int, ok) -> str:
    g = G3_MORPHOMETRY
    if n_units < g["min_paired_units"] or n_maps < g["min_maps"]:
        return "UNRESOLVED_FLOOR"
    return "PASS" if ok else "FAIL"


def evaluate_paired_morphometry(units) -> dict:
    """Paired-exposure repeatability of the Track M biomarkers and the frozen ``G3`` morphometry criteria.

    ``units`` are paired-unit records (see ``paired_units``) with ``map`` and the ``T`` / ``F`` values of
    ``d_peri`` (nm), ``H_d``, ``kappa`` (102 nm) and ``region``. Per biomarker, on the units where both views are
    finite: ``d_peri`` needs paired MAE ``<= 6.4 nm`` and P90 ``<= 15.0 nm``; ``H_d`` and ``kappa@102 nm`` need
    Pearson ``r >= 0.60``; polar / lateral needs agreement ``>= 90%``. Each also needs ``>= 30`` paired units over
    ``>= 4`` maps, else its status is ``UNRESOLVED_FLOOR``. Comparisons are inclusive after rounding to 12
    decimals. ``g3_morphometry_pass`` (the morphometry input of ``G4`` / ``L2``) is true only if all four pass.
    Spearman rank correlations are reported for ``E2`` selection.
    """
    units = [u for u in units if isinstance(u, Mapping)]
    n_input = len(units)
    # a unit without a real SearchMap id cannot be counted towards the map floor (None must not become "None")
    units = [u for u in units if isinstance(u.get("map"), str) and u["map"].strip()]
    g = G3_MORPHOMETRY

    def column(key):
        return np.array([float(u[key]) if isinstance(u.get(key), (int, float)) and not isinstance(u.get(key), bool)
                         else math.nan for u in units], float)

    maps = np.array([u["map"].strip() for u in units], dtype=object)
    out = {"label": LABEL_TUNE, "n_units_input": n_input, "n_units_rejected_bad_map": n_input - len(units),
           "criteria": dict(g), "biomarkers": {}}

    def support(mask):
        return int(mask.sum()), int(len(set(maps[mask])))

    t, f = column("d_peri_T"), column("d_peri_F")
    ok = np.isfinite(t) & np.isfinite(f)
    n, n_maps = support(ok)
    diff = np.abs(t[ok] - f[ok])
    mae = float(diff.mean()) if n else math.nan
    p90 = float(np.percentile(diff, 90)) if n else math.nan
    passed = n > 0 and _r12(mae) <= g["d_peri_mae_nm_max"] and _r12(p90) <= g["d_peri_p90_nm_max"]
    out["biomarkers"]["d_peri"] = {
        "label": LABEL_SEPARATION, "n_paired_units": n, "n_maps": n_maps, "MAE_pair_nm": mae, "P90_pair_nm": p90,
        "bias_F_minus_T_nm": float((f[ok] - t[ok]).mean()) if n else math.nan,
        "pearson_r": _corr(t[ok], f[ok]), "rank_correlation": _corr(t[ok], f[ok], rank=True),
        "status": _floor_status(n, n_maps, passed)}
    for name, key in (("H_d", "H_d"), ("kappa_102nm", "kappa")):
        t, f = column(f"{key}_T"), column(f"{key}_F")
        ok = np.isfinite(t) & np.isfinite(f)
        n, n_maps = support(ok)
        r = _corr(t[ok], f[ok])
        passed = math.isfinite(r) and _r12(r) >= g["r_min"]
        out["biomarkers"][name] = {"n_paired_units": n, "n_maps": n_maps, "pearson_r": r,
                                   "rank_correlation": _corr(t[ok], f[ok], rank=True),
                                   "MAE_pair": float(np.abs(t[ok] - f[ok]).mean()) if n else math.nan,
                                   "status": _floor_status(n, n_maps, passed)}
    region_t = np.array([u.get("region_T") for u in units], dtype=object)
    region_f = np.array([u.get("region_F") for u in units], dtype=object)
    ok = np.array([a in ("polar", "lateral") and b in ("polar", "lateral") for a, b in zip(region_t, region_f)], bool)
    n, n_maps = support(ok)
    agreement = float((region_t[ok] == region_f[ok]).mean()) if n else math.nan
    passed = n > 0 and _r12(agreement) >= g["polar_lateral_agreement_min"]
    out["biomarkers"]["polar_lateral"] = {"n_paired_units": n, "n_maps": n_maps, "agreement": agreement,
                                          "status": _floor_status(n, n_maps, passed)}
    any_pair = np.isfinite(column("d_peri_T")) & np.isfinite(column("d_peri_F"))
    out["n_paired_units"], out["n_maps"] = support(any_pair)
    out["floor_met"] = bool(out["n_paired_units"] >= g["min_paired_units"] and out["n_maps"] >= g["min_maps"])
    statuses = {k: v["status"] for k, v in out["biomarkers"].items()}
    out["statuses"] = statuses
    out["g3_morphometry_pass"] = all(s == "PASS" for s in statuses.values())
    out["l2_morphometry_pass"] = out["g3_morphometry_pass"]
    out["selection"] = {"MAE_pair": out["biomarkers"]["d_peri"]["MAE_pair_nm"],
                        "rank_correlation": out["biomarkers"]["d_peri"]["rank_correlation"]}
    return out


# ------------------------------------------------------------------ contour-jitter stability


def jitter_fields(n: int, closed: bool, amplitude: int = JITTER_PX, n_jitters: int = N_JITTERS,
                  seed: int = SEED) -> list:
    """``n_jitters`` deterministic integer transverse perturbations ``(delta_OM, delta_IM)`` within
    ``+/- amplitude`` px: both priors out, both in, opposite directions, then smooth seeded random fields."""
    const = [(amplitude, amplitude), (-amplitude, -amplitude), (amplitude, -amplitude)]
    fields = [(np.full(n, a, int), np.full(n, b, int)) for a, b in const[:n_jitters]]
    rng = np.random.default_rng(seed)
    while len(fields) < n_jitters:
        pair = []
        for _ in range(2):
            raw = gaussian_filter1d(rng.normal(size=n), 16.0, mode="wrap" if closed else "nearest")
            peak = float(np.abs(raw).max())
            pair.append(np.rint(amplitude * raw / peak).astype(int) if peak > 0 else np.zeros(n, int))
        fields.append(tuple(pair))
    return fields


def jitter_2px_stability(om_ribbon, im_ribbon, xy, normal, im_offset, config="M23", *, closed: bool = False,
                         amplitude: int = JITTER_PX, n_jitters: int = N_JITTERS, seed: int = SEED,
                         search_half: int = SEARCH_HALF_PX, pixel_nm: float = PIXEL_NM, **measure_kwargs) -> dict:
    """Sensitivity of ``d_peri``, ``H_d`` and ``kappa@102 nm`` to ``+/- amplitude`` px transverse perturbations of
    the two prior contours, each followed by a fresh centre search with ``config``.

    A transverse shift of a prior along its own normals re-reads the same samples at shifted columns, so each
    perturbed ribbon is an integer gather of the input (which must therefore be at least
    ``search_half + amplitude + 1`` px wide on each side). Reported: the median and P90 over rows of
    ``|delta d_peri|`` (nm) per jitter and pooled, ``|delta H_d|``, the median ``|delta kappa|`` relative to the
    median ``|kappa|``, the share of jitters whose median ``d_peri`` stays within 25% of the unperturbed value, and
    ``stability_nm`` (the pooled median ``|delta d_peri|``; smaller is more stable) for ``E2`` selection.
    """
    om, im = np.asarray(om_ribbon, np.float64), np.asarray(im_ribbon, np.float64)
    n, w = om.shape
    half = (w - 1) // 2 - int(amplitude)
    if half < search_half + 1:
        raise ValueError("ribbons are too narrow for the search range plus the jitter amplitude")
    xy, normal = np.asarray(xy, float), np.asarray(normal, float)
    im_offset = np.broadcast_to(np.asarray(im_offset, float), (n,)).astype(float)
    zero = np.zeros(n, int)
    kw = dict(closed=closed, search_half=search_half, pixel_nm=pixel_nm, **measure_kwargs)
    base = measure_envelope(geometry._recentre(om, zero, half)[0], geometry._recentre(im, zero, half)[0], xy, normal,
                            im_offset, config, **kw)
    k_base = base["kappa_per_nm"][CURVATURE_PRIMARY_NM]
    k_scale = _median(np.abs(k_base))
    per_jitter, pooled = [], []
    for d_om, d_im in jitter_fields(n, closed, amplitude, n_jitters, seed):
        m = measure_envelope(geometry._recentre(om, d_om, half)[0], geometry._recentre(im, d_im, half)[0],
                             xy + d_om[:, None] * normal, normal, im_offset + d_im - d_om, config, **kw)
        delta = np.abs(m["d_peri_nm"] - base["d_peri_nm"])
        delta = delta[np.isfinite(delta)]
        pooled.append(delta)
        dk = np.abs(m["kappa_per_nm"][CURVATURE_PRIMARY_NM] - k_base)
        med_change = (abs(m["d_peri_median_nm"] - base["d_peri_median_nm"]) / base["d_peri_median_nm"]
                      if base["d_peri_median_nm"] > 0 and math.isfinite(m["d_peri_median_nm"]) else math.nan)
        per_jitter.append({
            "d_peri_abs_delta_median_nm": _median(delta),
            "d_peri_abs_delta_p90_nm": float(np.percentile(delta, 90)) if len(delta) else math.nan,
            "d_peri_median_nm": m["d_peri_median_nm"], "d_peri_median_rel_change": med_change,
            "H_d_abs_delta": abs(m["H_d"] - base["H_d"]) if math.isfinite(m["H_d"]) else math.nan,
            "kappa_102_rel_delta": _median(dk) / k_scale if k_scale and math.isfinite(k_scale) else math.nan,
            "coverage": m["coverage"], "n_rows_compared": int(len(delta))})
    pooled = np.concatenate(pooled) if pooled else np.zeros(0)
    survived = [p["d_peri_median_rel_change"] <= 0.25 for p in per_jitter]
    return {"config": base["config"], "amplitude_px": int(amplitude), "amplitude_nm": float(amplitude * pixel_nm),
            "n_jitters": len(per_jitter), "per_jitter": per_jitter,
            "d_peri_base_median_nm": base["d_peri_median_nm"], "H_d_base": base["H_d"],
            "stability_nm": _median(pooled),
            "d_peri_abs_delta_p90_nm": float(np.percentile(pooled, 90)) if len(pooled) else math.nan,
            "H_d_abs_delta_max": max((p["H_d_abs_delta"] for p in per_jitter), default=math.nan),
            "kappa_102_rel_delta_median": _median([p["kappa_102_rel_delta"] for p in per_jitter]),
            "survival_fraction_25pct": float(np.mean(survived)) if survived else math.nan}


# ------------------------------------------------------------------ classical S0 and the G3 trigger


def compute_s0_boundary_metrics(curves, *, tolerance_px: float = 5.0, tile_px: int = TILE_PX,
                                border_margin_px: float = 4.0, min_chord_rows: int = 8,
                                reference_kind: str = "prior_contour") -> dict:
    """Boundary metrics of classical ``S0`` curves (for example the ``dp_cut_ribbon`` snapped paths) against
    reference curves, pooled over all ``curves``.

    Each curve is a mapping with ``pred_xy`` ``[N, 2]`` (one row per eligible contour row; a non-finite row is not
    covered), ``ref_xy`` ``[M, 2]`` (the reference: the prior contour, or the corroborated dual-exposure curve
    where one exists) and, where both membranes were snapped, ``separation_px`` ``[N]`` (signed IM-to-OM distance).

    * ``BF1_5px``: boundary F1 at ``tolerance_px``; precision is the share of covered predicted points within the
      tolerance of a reference point, recall the share of reference points within it of a covered predicted point.
    * ``coverage``: covered predicted rows / eligible rows.
    * ``median_disp_px``: median distance of the covered predicted points to the reference curve.
    * ``ordering_error``: share of rows with a finite ``separation_px`` that is not positive; NaN when no curve
      carries a separation (so the trigger refuses the record instead of assuming a correct order).
    * ``border_closures``: runs of at least ``min_chord_rows`` covered predicted points within
      ``border_margin_px`` of the outer tile edge (an artificial closing chord counted as membrane).

    ``reference_kind`` is recorded as given. Against the prior contour the displacement is bounded by the DP search
    range, so that comparison measures agreement with the annotation, not accuracy.
    """
    n_rows = n_cov = n_ref = hit_p = hit_r = n_sep = n_bad = closures = 0
    disp = []
    for c in curves:
        pred = np.asarray(c["pred_xy"], float).reshape(-1, 2)
        ref = np.asarray(c["ref_xy"], float).reshape(-1, 2)
        ref = ref[np.isfinite(ref).all(axis=1)]
        covered = np.isfinite(pred).all(axis=1)
        n_rows += len(pred)
        n_cov += int(covered.sum())
        n_ref += len(ref)
        if covered.any() and len(ref):
            d_pred = cKDTree(ref).query(pred[covered])[0]
            d_ref = cKDTree(pred[covered]).query(ref)[0]
            hit_p += int((d_pred <= tolerance_px).sum())
            hit_r += int((d_ref <= tolerance_px).sum())
            disp.append(d_pred)
        if c.get("separation_px") is not None:
            sep = np.asarray(c["separation_px"], float)
            n_sep += int(np.isfinite(sep).sum())
            n_bad += int((np.isfinite(sep) & ~(sep > 0)).sum())
        if tile_px is not None and covered.any():
            edge = np.minimum(np.minimum(pred[:, 0], pred[:, 1]),
                              np.minimum(tile_px - 1 - pred[:, 0], tile_px - 1 - pred[:, 1]))
            closures += len(geometry.runs(covered & (np.nan_to_num(edge, nan=np.inf) <= border_margin_px),
                                          min_chord_rows))
    precision = hit_p / n_cov if n_cov else math.nan
    recall = hit_r / n_ref if n_ref else math.nan
    if math.isfinite(precision) and math.isfinite(recall):
        bf1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    else:
        bf1 = math.nan
    return {"BF1_5px": bf1, "coverage": n_cov / n_rows if n_rows else math.nan,
            "median_disp_px": float(np.median(np.concatenate(disp))) if disp else math.nan,
            "ordering_error": n_bad / n_sep if n_sep else math.nan, "border_closures": int(closures),
            "precision_5px": precision, "recall_5px": recall, "n_curves": len(curves) if hasattr(curves, "__len__")
            else None, "n_eligible_rows": int(n_rows), "n_covered_rows": int(n_cov), "n_reference_points": int(n_ref),
            "n_separation_rows": int(n_sep), "tolerance_px": float(tolerance_px), "reference_kind": reference_kind}


def _canonical(metrics) -> dict:
    """Schema-named copy of a metrics mapping; ``None`` if it is not a mapping or an alias conflicts with its
    canonical key."""
    if not isinstance(metrics, Mapping):
        return None
    out = {}
    for key, value in metrics.items():
        name = _ALIASES.get(key, key)
        if name in out and not (out[name] is value or out[name] == value):
            return None
        out[name] = value
    return out


def evaluate_s0_trigger(s0_metrics) -> dict:
    """Classical ``S0`` bottleneck check of ``G3`` on a complete, finite, in-domain measurement.

    Needs ``BF1_5px``, ``coverage`` and ``ordering_error`` in ``[0, 1]``, ``median_disp_px >= 0`` and an integer
    ``border_closures >= 0`` (schema key names are accepted too). Anything missing, non-numeric, non-finite or out
    of domain returns ``valid = False``, ``triggered = False`` and reason ``s0_metrics_incomplete_or_invalid``.
    Otherwise every value is rounded to 12 decimals and ``triggered = BF1_5px < 0.75 or coverage < 0.70 or
    median_disp_px > 5.0 or ordering_error > 0.02 or border_closures > 0``.

    ``frozen_gate_launch`` is the result of ``schema.eval_g3_track_s_trigger`` on the same record: the frozen GPU
    launch rule, which has the first four criteria only. ``border_closure_only`` marks a record that is triggered
    here by border closures alone; such a record does not satisfy the frozen launch rule.
    """
    m = _canonical(s0_metrics)
    closures = None if m is None else m.get("border_closures")
    if m is None or not S.s0_metrics_valid(m) or isinstance(closures, bool) or not isinstance(closures, int) \
            or closures < 0:
        return {"valid": False, "triggered": False, "reasons": ["s0_metrics_incomplete_or_invalid"],
                "frozen_gate_launch": False, "border_closure_only": False, "rounded": None}
    r = {k: round(float(m[k]), 12) for k in ("bf1_5px", "coverage", "med_disp_px", "ordering_err")}
    t = S.S0_TRIGGER
    reasons = []
    if r["bf1_5px"] < t["bf1_5px_min"]:
        reasons.append("bf1_5px<0.75")
    if r["coverage"] < t["coverage_min"]:
        reasons.append("coverage<0.70")
    if r["med_disp_px"] > t["med_disp_max"]:
        reasons.append("med_disp>5.0")
    if r["ordering_err"] > t["ordering_err_max"]:
        reasons.append("ordering_err>0.02")
    four = bool(reasons)
    if closures > 0:
        reasons.append("border_closures>0")
    return {"valid": True, "triggered": bool(reasons), "reasons": reasons,
            "frozen_gate_launch": bool(S.eval_g3_track_s_trigger(m)[0]),
            "border_closure_only": bool(closures > 0 and not four), "rounded": dict(r, border_closures=closures)}


def evaluate_s1_admission(s0, s1) -> dict:
    """``G3`` admission of a learned geometry ``s1`` over classical ``s0`` (note the argument order).

    The decision is ``schema.eval_g3_admission``, the single implementation of the frozen rule: ``BF1 >= 0.75``,
    median displacement ``<= 5 px``, coverage ``>= 0.70``, ordering error ``<= 0.02``, ``0`` border closures,
    repeatability degradation ``<= 0.10``, a win over ``S0`` of ``>= +0.03`` BF1 or a ``>= 15%`` drop of
    ``loc_error_px``, metric regression ``<= 0.02`` and coverage loss ``<= 5 pp``, with the comparative quantities
    rounded to 12 decimals before the inclusive comparison. Missing or out-of-domain evidence on either side is
    refused. This wrapper only maps the Track M key names (``BF1_5px``, ``median_disp_px``, ``ordering_error``,
    ``repeatability_deg``) to the schema names.
    """
    c0, c1 = _canonical(s0), _canonical(s1)
    if c0 is None or c1 is None:
        reasons = (["s1_metrics_incomplete_or_invalid"] if c1 is None else []) + \
                  (["s0_metrics_incomplete_or_invalid"] if c0 is None else [])
        return {"admitted": False, "reasons": reasons}
    admitted, reasons = S.eval_g3_admission(c1, c0)
    return {"admitted": bool(admitted), "reasons": list(reasons)}


# ------------------------------------------------------------------ MS4 autopsy

MS4_COVARIATES = ("kappa_abs", "edge_hit_fraction", "mean_abs_step", "ms3_dist_px", "eta", "flank_amplitude")


def _is_ms4(record: Mapping):
    """True / False from ``max_abs_offset`` or ``dp_offset`` (``|offset| > 6 px``), else from the exclusion code;
    ``None`` when the record carries neither."""
    for key in ("max_abs_offset", "dp_offset"):
        if record.get(key) is not None:
            v = np.atleast_1d(np.asarray(record[key], float))
            if len(v) and np.isfinite(v).all():
                return bool(np.abs(v).max() > geometry.MS4_MAX_DP_OFFSET_PX)
    code = record.get("exclusion", record.get("status"))
    return None if code is None else str(code).startswith("MS4")


def _auc(pos, neg) -> float:
    """Probability that a value from ``pos`` exceeds one from ``neg`` (ties count half)."""
    if not (len(pos) and len(neg)):
        return math.nan
    ranks = rankdata(np.r_[pos, neg])
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def ms4_autopsy(block_records) -> dict:
    """Decomposition of the ``MS4_DP_OFFSET`` exclusion (a DP path further than 6 px from the prior).

    Each block record gives ``max_abs_offset`` (or ``dp_offset``, or an ``exclusion`` code) and, where known,
    ``stratum`` (``-5um`` / ``-10um``), ``media``, ``membrane`` and the covariates ``kappa_abs``,
    ``edge_hit_fraction``, ``mean_abs_step``, ``ms3_dist_px`` (distance to the nearest neighbouring contour),
    ``eta`` and ``flank_amplitude``. Returned: the overall rate, the rate by stratum, medium and membrane, and per
    covariate the medians inside and outside ``MS4``, the AUC of the covariate for ``MS4`` membership and the rate
    by covariate quartile. Records whose ``MS4`` state cannot be derived are counted in ``n_undetermined``. The
    table is descriptive; it ranks associations and does not identify a cause.
    """
    rows, undetermined = [], 0
    for r in block_records:
        flag = _is_ms4(r)
        if flag is None:
            undetermined += 1
        else:
            rows.append((r, flag))
    flags = np.array([f for _, f in rows], bool)

    def rate(mask):
        n = int(mask.sum())
        k = int((flags & mask).sum())
        return {"n": n, "n_ms4": k, "rate": k / n if n else math.nan}

    out = {"definition": "abs(dp_offset) > 6 px", "n_blocks": len(rows), "n_undetermined": undetermined,
           "n_ms4": int(flags.sum()), "rate": float(flags.mean()) if len(rows) else math.nan,
           "by_factor": {}, "covariates": {}, "ranking": []}
    for factor in ("stratum", "media", "membrane"):
        values = np.array([str(r.get(factor)) if r.get(factor) is not None else "" for r, _ in rows], dtype=object)
        out["by_factor"][factor] = {v: rate(values == v) for v in sorted(set(values)) if v}
    for name in MS4_COVARIATES:
        x = np.array([float(r[name]) if isinstance(r.get(name), (int, float)) and not isinstance(r.get(name), bool)
                      else math.nan for r, _ in rows], float)
        ok = np.isfinite(x)
        inside, outside = x[ok & flags], x[ok & ~flags]
        auc = _auc(inside, outside)
        quartiles = []
        if ok.sum() >= 8:
            edges = np.percentile(x[ok], [0, 25, 50, 75, 100])
            which = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, 3)
            quartiles = [dict(rate(ok & (which == q)), lo=float(edges[q]), hi=float(edges[q + 1])) for q in range(4)]
        out["covariates"][name] = {"n": int(ok.sum()), "n_missing": int((~ok).sum()),
                                   "median_ms4": _median(inside), "median_other": _median(outside), "auc": auc,
                                   "rate_by_quartile": quartiles}
        if math.isfinite(auc):
            out["ranking"].append((name, abs(auc - 0.5)))
    out["ranking"] = [name for name, _ in sorted(out["ranking"], key=lambda kv: (-kv[1], kv[0]))]
    return out
