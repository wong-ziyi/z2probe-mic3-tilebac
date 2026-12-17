# Copyright (c) 2026 Okayama University
# SPDX-License-Identifier: MIT
"""RD19-M1 single-view break statistics: E0 baselines, the whitened flank-minus-window GLRT, synthetic breaks,
the ``S(L)`` detectability curve and the ``G1`` / ``G1a`` triage.

Ribbons. Every function takes a rectified ribbon ``[N, W]`` (odd ``W``) from ``geometry``: row ``s`` runs along the
membrane, column ``u`` across it, and the membrane sits on the centre column. A *block* ribbon is ``flank + core +
flank`` rows (``32 + 192 + 32``). Non-finite samples and samples with ``valid == False`` are ignored.

Statistic. For a candidate gap ``W`` of ``L`` rows and ``H = W (+) 24``, the per-row membrane amplitude is the
projection of the transverse profile on the template ``h`` after removing the nuisance columns
``Z = [1, u, erf(u / w)]`` (plus, with ``partner_offset``, the step and the kernel of the opposite membrane), and

    T(W) = (theta_flank - theta(W)) / SE(W)

with ``theta_flank`` taken from the rows outside ``H`` only. The noise parameters (``rho_u``, ``rho_s`` and the
amplitude variance) are also estimated outside ``H``, on samples displaced away from the membrane, so nothing that
enters ``T(W)`` except ``theta(W)`` reads a pixel of ``H``. The three whitening arms follow the roadmap:

* ``none``                unwhitened profile and tangential mean; the standard error carries the measured variance of
                          the projected amplitude (the radial covariance sandwich) and the finite-length ``VIF``.
* ``sigma_u``             radial Prais-Winsten whitening of profile, template and nuisance; tangential ``VIF``.
* ``sigma_s_x_sigma_u``   radial whitening plus tangential Prais-Winsten GLS of the amplitude series (lag 1) with the
                          innovation variance measured on the doubly whitened null series; ``VIF := 1``.

``vif_correction=False`` drops the ``VIF`` factor of the first two arms (the naive independent-rows error), which is
kept only to show the false-alarm inflation that the correction and the two-axis arm remove.

Scales. The detector scans the frozen search scales only: 24 / 48 / 96 / 192 rows with strides 12 / 24 / 24 / 192,
28 windows on a 192-row core (``SCAN_LENGTHS_PX``). 144 rows (306 nm) is a splice length and a ``G1a`` row count
(``INJECTION_LENGTHS_PX``, ``analytic_d_prime``), never a search scale.

The module needs numpy and scipy only. It opens no file: callers hand in arrays.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Mapping

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.special import erf
from scipy.stats import rankdata

from . import geometry
from . import schema as S
from .schema import (BLOCK_PX, CONFORMAL_MIN_NC, D_PRIME_SCAN, D_PRIME_SINGLE, ETA_ABSTAIN, ETA_WARN, FLANK_V2,
                     G1A_ROWS, INTACT_MAX, MARGIN_B_V2, MF02_MAX_NAN, MF02_TOL, PIXEL_NM, REACH_REGISTRY, SCALES_PX,
                     S_MIN, STRIDE_PX)

E0_BASELINES = ("P00_legacy_5px_snr", "P01_ridge_untuned", "P02_frozen_v1_raw_ncc", "P03_detrended_local_contrast",
                "S00_raw_open_polygon", "S01_ridge_snap", "S02_coupled_dp_b24")
WHITENING_MODES = ("none", "sigma_u", "sigma_s_x_sigma_u")
SCAN_LENGTHS_PX = tuple(SCALES_PX)                   # frozen detector search scales (24, 48, 96, 192): 28 windows
DEFAULT_SCAN_SCALES = SCAN_LENGTHS_PX
INJECTION_LENGTHS_PX = (24, 48, 96, 144, 192)        # synthetic splice lengths; 144 rows is never a search scale
DEFAULT_LENGTHS = INJECTION_LENGTHS_PX               # lengths of the S(L) curve (injections), not of the scan
N_SCAN_CANDIDATES = 28                               # 15 + 7 + 5 + 1 windows on a 192-row core
G1A_STRIDE_PX = 24                                   # step of the G1a diagnostic windows (96 / 144 / 192 rows)
CLUTTER_MIN_ROWS = 4 * (2 * REACH_REGISTRY["clutter_rolling_half"] + 1)   # 36: fewer rows cannot be standardised
CLUTTER_MAX_FRACTION = MF02_TOL                      # a window with more clutter rows outside H is not scored
ROUNDTRIP_MAX_PX = 0.5
ARC_RETENTION_MIN = 0.50
assert SCAN_LENGTHS_PX == (24, 48, 96, 192) and 144 not in SCAN_LENGTHS_PX and set(G1A_ROWS) <= set(INJECTION_LENGTHS_PX)
TEMPLATE_HALF = 10                                   # the joint profile spans u in [-10, +10] px
AR1_LAG = REACH_REGISTRY["ar1_whitening_lag"]
CLUTTER_HALF = REACH_REGISTRY["clutter_rolling_half"]
CLUTTER_DILATION = REACH_REGISTRY["clutter_dilation"]
RIDGE_SIGMA_S = REACH_REGISTRY["ridge_gaussian_4sigma"] / 4.0
PHI_MAX = 0.95
MIN_VALID_FRACTION = geometry.MIN_VALID_FRACTION     # 0.85
MIN_FLANK_ROWS = 8
D_PRIME_CAP = 1.0e3
STEP_WIDTH_PX = 1.5
LEGACY_SCALE_PX = 5
E0_WINDOW_ROWS = 48                                  # 102 nm: the window of the sliding E0 contrast baselines
E0_SNAP_SEARCH_PX = 6
E0_DP_SEARCH_PX = 8
ELECTRON_WAVELENGTH_PM = 1.969                       # 300 kV
AMPLITUDE_CONTRAST = 0.07
assert AR1_LAG == 1


# ====================================================================== small helpers


def _as_ribbon(ribbon, valid=None):
    """``(values, ok)``: float64 ribbon ``[N, W]`` (odd ``W``) and the mask of usable samples."""
    x = np.asarray(ribbon, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] % 2 == 0:
        raise ValueError("ribbon must be [N, W] with odd W")
    ok = np.isfinite(x)
    if valid is not None:
        v = np.asarray(valid, bool)
        if v.shape == (x.shape[0],):
            v = v[:, None]
        elif v.shape != x.shape:
            raise ValueError("valid must have shape [N] or [N, W]")
        ok = ok & v
    return x, ok


def _centre_crop(x, half: int):
    centre = (x.shape[1] - 1) // 2
    half = min(int(half), centre)
    return x[:, centre - half:centre + half + 1]


def _unit(vector):
    v = np.asarray(vector, dtype=np.float64)
    norm = float(np.linalg.norm(v))
    return v / norm if norm > 0 and math.isfinite(norm) else np.zeros_like(v)


def _ridge_fallback(width: int, polarity: int, sigma: float = 1.5):
    """Zero-mean unit-norm ridge (second derivative of a Gaussian) with the sign of ``polarity`` at the centre."""
    u = np.arange(width, dtype=float) - (width - 1) / 2.0
    k = (1.0 - (u / sigma) ** 2) * np.exp(-0.5 * (u / sigma) ** 2)
    return _unit(k - k.mean()) * (1.0 if polarity >= 0 else -1.0)


def _pool_rows(stack, dtype):
    """Rows of one ribbon ``[N, W]``, of a stack ``[K, N, W]`` or of a list of ribbons, pooled into ``[R, W]``."""
    if isinstance(stack, (list, tuple)):
        return np.concatenate([np.asarray(r, dtype=dtype).reshape(-1, np.shape(r)[-1]) for r in stack])
    a = np.asarray(stack, dtype=dtype)
    return a.reshape(-1, a.shape[-1])


def _odd_width(width) -> int:
    width = int(width)
    if width < 5 or width % 2 == 0:
        raise ValueError("template width must be an odd number >= 5")
    return width


def vif_ar1(n, rho):
    """Variance inflation of the mean of ``n`` AR(1) samples: ``1 + 2 sum_{k=1}^{n-1} (1 - k / n) rho^k``."""
    n = np.asarray(n, dtype=np.float64)
    rho = np.clip(np.asarray(rho, dtype=np.float64), 0.0, PHI_MAX)
    safe = np.maximum(n, 1.0)
    return (1.0 + rho) / (1.0 - rho) - 2.0 * rho * (1.0 - rho ** safe) / (safe * (1.0 - rho) ** 2)


# ====================================================================== transverse templates


def ctf_first_zero_per_nm(defocus_um: float, wavelength_pm: float = ELECTRON_WAVELENGTH_PM) -> float:
    """Spatial frequency (1 / nm) of the first zero of ``sin(pi lambda df k^2)``: ``1 / sqrt(lambda |df|)``."""
    df_nm = abs(float(defocus_um)) * 1e3
    return 1.0 / math.sqrt(wavelength_pm * 1e-3 * df_nm) if df_nm > 0 else math.inf


def estimate_template_ctf_informed(width, defocus_um: float = -5.0, pixel_nm: float = PIXEL_NM, polarity: int = -1, *,
                                   thickness_nm: float = 4.0, b_factor_nm2: float = 40.0,
                                   amplitude_contrast: float = AMPLITUDE_CONTRAST,
                                   wavelength_pm: float = ELECTRON_WAVELENGTH_PM) -> np.ndarray:
    """Defocus-informed transverse kernel of a thin edge-on membrane, zero-mean and unit-norm, ``[width]`` (odd).

    ``h(u) = F^-1[-(sqrt(1 - A^2) sin chi(k) + A cos chi(k)) exp(-B k^2 / 4) sinc(t k)](u)`` with
    ``chi(k) = pi lambda |df| k^2`` (underfocus; spherical aberration is negligible below the Nyquist frequency of
    2.13 nm pixels): a ridge at ``u = 0`` with side fringes of the opposite sign. The result is oriented so that the
    centre sample has the sign of ``polarity`` (``-1``: dark membrane, the raw-count convention of ``geometry``).
    """
    width = _odd_width(width)
    if not (pixel_nm > 0 and math.isfinite(defocus_um)):
        raise ValueError("pixel_nm must be positive and defocus_um finite")
    n = 4096
    k = np.fft.rfftfreq(n, d=float(pixel_nm))
    chi = math.pi * wavelength_pm * 1e-3 * abs(float(defocus_um)) * 1e3 * k ** 2
    a = float(amplitude_contrast)
    spectrum = -(math.sqrt(1.0 - a * a) * np.sin(chi) + a * np.cos(chi))
    spectrum = spectrum * np.exp(-b_factor_nm2 * k ** 2 / 4.0) * np.sinc(thickness_nm * k)
    full = np.fft.fftshift(np.fft.irfft(spectrum, n))
    half = (width - 1) // 2
    h = full[n // 2 - half:n // 2 + half + 1]
    h = _unit(h - h.mean())
    if not h.any():
        return _ridge_fallback(width, polarity)
    return h * (1.0 if h[half] * polarity > 0 else -1.0)


@functools.lru_cache(maxsize=16)
def _default_template(width: int, polarity: int) -> np.ndarray:
    h = estimate_template_ctf_informed(width, polarity=polarity)
    h.setflags(write=False)
    return h


def estimate_template_empirical(ribbons, valid=None, polarity: int = -1, *, width: int = None,
                                trim: float = 0.1) -> np.ndarray:
    """Empirical transverse template from intact rows: background-referenced, zero-mean and unit-norm.

    ``ribbons`` is ``[N, W]`` or a stack ``[K, N, W]`` (or a list of ribbons of one width). Rows that are finite
    (and ``valid``) across the central ``width`` columns (default ``min(21, W)``) are pooled; the profile is the
    per-column ``trim``-trimmed mean (the median for ``trim >= 0.5``), from which the constant and the linear trend
    in ``u`` are projected out. The sign is whatever the data show; ``polarity`` only orients the analytic ridge
    that is returned when fewer than four usable rows exist or the profile is flat.
    """
    x = _pool_rows(ribbons, np.float64)
    if x.ndim != 2 or x.shape[1] % 2 == 0:
        raise ValueError("ribbons must have an odd width")
    ok = np.isfinite(x)
    if valid is not None:
        v = _pool_rows(valid, bool)
        if v.shape != x.shape:
            raise ValueError("valid must match the ribbons sample by sample")
        ok = ok & v
    width = _odd_width(min(2 * TEMPLATE_HALF + 1, x.shape[1]) if width is None else width)
    half = (width - 1) // 2
    rows = _centre_crop(ok, half).all(axis=1)
    if rows.sum() < 4:
        return _ridge_fallback(width, polarity)
    block = np.sort(_centre_crop(x, half)[rows], axis=0)
    cut = int(math.floor(min(max(float(trim), 0.0), 0.5) * len(block)))
    profile = np.median(block, axis=0) if 2 * cut >= len(block) else block[cut:len(block) - cut].mean(axis=0)
    u = np.arange(-half, half + 1, dtype=float)
    basis = np.column_stack((np.ones(width), u / half))
    profile = profile - basis @ np.linalg.lstsq(basis, profile, rcond=None)[0]
    if float(np.linalg.norm(profile)) <= 1e-12 * max(1.0, float(np.abs(block).max())):
        return _ridge_fallback(width, polarity)
    return _unit(profile)


# ====================================================================== AR(1) noise model and whitening


def clip_phi(phi) -> float:
    """A lag-1 coefficient usable for whitening: non-finite or negative becomes 0, the upper limit is 0.95."""
    phi = float(phi)
    return min(max(phi, 0.0), PHI_MAX) if math.isfinite(phi) else 0.0


def estimate_ar1_phi(x, axis: int = 0, valid=None) -> float:
    """Lag-1 autocorrelation along ``axis``, pooled over the other axis and clipped to ``[0, 0.95]``.

    Every line along ``axis`` is made mean-free over its usable samples; only pairs of adjacent usable samples
    count. Returns 0 when fewer than two pairs exist or the variance vanishes.
    """
    a = np.asarray(x, dtype=np.float64)
    a = a[None, :] if a.ndim == 1 else np.moveaxis(a, axis, -1)
    ok = np.isfinite(a)
    if valid is not None:
        v = np.asarray(valid, bool)
        ok &= v[None, :] if v.ndim == 1 else np.moveaxis(v, axis, -1)
    count = ok.sum(axis=-1, keepdims=True)
    mean = np.where(ok, a, 0.0).sum(axis=-1, keepdims=True) / np.maximum(count, 1)
    e = np.where(ok, a - mean, 0.0)
    pair = ok[..., 1:] & ok[..., :-1]
    n_pair, n_all = int(pair.sum()), int(ok.sum())
    if n_pair < 2 or n_all < 3:
        return 0.0
    c0 = float((e * e).sum()) / n_all
    c1 = float((e[..., 1:] * e[..., :-1] * pair).sum()) / n_pair
    return clip_phi(c1 / c0) if c0 > 0 else 0.0


def ar1_whiten(x, phi: float, axis: int = 0) -> np.ndarray:
    """Prais-Winsten transform along ``axis``: ``sqrt(1 - phi^2) x_0`` then ``x_t - phi x_{t-1}`` (lag 1).

    For a stationary AR(1) series with coefficient ``phi`` and variance ``sigma^2`` the output is white with
    variance ``(1 - phi^2) sigma^2``. A sample that is non-finite, or whose predecessor is, comes out ``NaN``.
    """
    phi = clip_phi(phi)
    a = np.moveaxis(np.asarray(x, dtype=np.float64), axis, 0)
    out = np.empty_like(a)
    if len(a):
        out[0] = math.sqrt(1.0 - phi * phi) * a[0]
        out[1:] = a[1:] - phi * a[:-1]
    return np.moveaxis(out, 0, axis)


def _side_columns(width: int, band_half: int):
    """Column index arrays of the two out-of-band sides (``|u| > band_half``)."""
    centre = (width - 1) // 2
    cols = np.arange(width)
    return cols[cols < centre - band_half], cols[cols > centre + band_half]


def _radial_row_stats(x, ok, band_half: int):
    """Per-row sums for the radial lag-1 estimate on out-of-band samples: ``(sum e^2, n, sum e e', n_pairs)``.

    ``e`` is the sample minus the mean of its own row and side, so the sums of one row depend on that row only.
    """
    n = x.shape[0]
    s0, n0, s1, n1 = (np.zeros(n) for _ in range(4))
    for cols in _side_columns(x.shape[1], band_half):
        if len(cols) < 3:
            continue
        good = ok[:, cols]
        count = good.sum(axis=1)
        mean = np.where(good, x[:, cols], 0.0).sum(axis=1) / np.maximum(count, 1)
        e = np.where(good, x[:, cols] - mean[:, None], 0.0)
        pair = good[:, 1:] & good[:, :-1]
        s0 += (e * e).sum(axis=1)
        n0 += np.maximum(count - 1, 0)                       # one mean per row and side
        s1 += (e[:, 1:] * e[:, :-1] * pair).sum(axis=1)
        n1 += pair.sum(axis=1)
    return s0, n0, s1, n1


def estimate_noise_model(ribbon, valid=None, rows=None, whitening: str = "sigma_s_x_sigma_u",
                         band_half: int = TEMPLATE_HALF) -> dict:
    """Out-of-band pixel noise of a ribbon: ``phi_u``, ``phi_s`` (each clipped to ``[0, 0.95]``), the variance and
    the innovation variance of the requested whitening arm.

    Only the columns with ``|u| > band_half`` enter, and only the ``rows`` given (an index array or a boolean mask,
    for example the rows outside ``H``). The innovation variance is measured on the whitened residuals themselves:
    about ``sigma^2`` (``none``), ``(1 - phi_u^2) sigma^2`` (``sigma_u``) or ``(1 - phi_s^2)(1 - phi_u^2) sigma^2``
    (``sigma_s_x_sigma_u``). ``ok`` is False when there are too few finite samples or the variance is zero; the
    coefficients are then 0 and the variances ``NaN``.
    """
    if whitening not in WHITENING_MODES:
        raise ValueError(f"whitening must be one of {WHITENING_MODES}")
    x, ok = _as_ribbon(ribbon, valid)
    keep = np.zeros(len(x), bool)
    keep[np.arange(len(x)) if rows is None else rows] = True
    ok = ok & keep[:, None]
    out = {"phi_u": 0.0, "phi_s": 0.0, "sigma2": math.nan, "innovation_var": math.nan, "n_samples": 0,
           "whitening": whitening, "ok": False}
    sides = [c for c in _side_columns(x.shape[1], band_half) if len(c) >= 3]
    if not sides:
        return out
    s0, n0, s1, n1 = _radial_row_stats(x, ok, band_half)
    if n0.sum() < 8 or n1.sum() < 8 or not s0.sum() > 0:
        return out
    sigma2 = float(s0.sum() / n0.sum())
    phi_u = clip_phi((s1.sum() / n1.sum()) / sigma2)
    resid, good = [], []
    for cols in sides:                                       # residual about the row-and-side mean
        g = ok[:, cols]
        mean = np.where(g, x[:, cols], 0.0).sum(axis=1) / np.maximum(g.sum(axis=1), 1)
        resid.append(np.where(g, x[:, cols] - mean[:, None], np.nan))
        good.append(g)
    phi_s = clip_phi(np.mean([estimate_ar1_phi(r, axis=0) for r in resid]))
    white = []
    for r in resid:
        w = r
        if whitening != "none":
            w = ar1_whiten(w, phi_u, axis=1)[:, 1:]
        if whitening == "sigma_s_x_sigma_u":
            w = ar1_whiten(w, phi_s, axis=0)[1:]
        white.append(w[np.isfinite(w)])
    white = np.concatenate(white)
    innovation = float(np.mean(white ** 2)) if white.size >= 8 else math.nan
    good_var = math.isfinite(innovation) and innovation > 0 and sigma2 > 0
    out.update({"phi_u": phi_u, "phi_s": phi_s, "sigma2": sigma2, "innovation_var": innovation,
                "n_samples": int(n0.sum()), "ok": bool(good_var)})
    return out


# ====================================================================== clutter rows


def rolling_nanmedian(x, half: int = CLUTTER_HALF) -> np.ndarray:
    """Centred rolling median over ``2 * half + 1`` samples that ignores ``NaN`` (``NaN`` where all are missing)."""
    x = np.asarray(x, dtype=np.float64)
    half = int(half)
    if half <= 0 or not len(x):
        return x.copy()
    padded = np.concatenate((np.full(half, np.nan), x, np.full(half, np.nan)))
    windows = sliding_window_view(padded, 2 * half + 1)
    some = np.isfinite(windows).any(axis=1)
    out = np.full(len(x), np.nan)
    if some.any():
        out[some] = np.nanmedian(windows[some], axis=1)
    return out


def dilate_rows(mask, radius: int = CLUTTER_DILATION) -> np.ndarray:
    """Binary dilation of a row mask by ``radius`` rows on each side."""
    mask = np.asarray(mask, bool)
    radius = int(radius)
    if radius <= 0 or not len(mask):
        return mask.copy()
    padded = np.concatenate((np.zeros(radius, bool), mask, np.zeros(radius, bool)))
    return sliding_window_view(padded, 2 * radius + 1).any(axis=1)


def clutter_rows(ribbon, valid=None, hold=None, *, half: int = CLUTTER_HALF, dilation: int = CLUTTER_DILATION,
                 band_half: int = TEMPLATE_HALF, z_threshold: float = 4.0,
                 min_rows: int = CLUTTER_MIN_ROWS) -> np.ndarray:
    """Rows crossed by clutter (ice contamination, carbon edge, a foreign contour): a boolean mask ``[N]``.

    The out-of-band level of a row (median over ``|u| > band_half``) is smoothed by a rolling median of half-width
    ``half``, standardised against the median and the robust spread of all rows, thresholded at ``z_threshold``
    and dilated by ``dilation`` rows. Rows of ``hold`` (the mask of ``H``) are set to ``NaN`` first: they are never
    flagged, and no pixel of ``H`` reaches the mask outside ``H`` (the reach is ``half + dilation = 8 < 24`` rows
    for the rolling and dilation steps; the standardisation uses rows outside ``H`` only). With fewer than
    ``min_rows`` usable rows outside ``H`` (four rolling windows) the robust spread cannot be estimated, and no row
    is flagged: clutter is then not assessable without reading ``H``, which is never done.
    """
    x, ok = _as_ribbon(ribbon, valid)
    left, right = _side_columns(x.shape[1], band_half)
    cols = np.concatenate((left, right))
    if not len(cols):
        return np.zeros(len(x), bool)
    side = np.where(ok[:, cols], x[:, cols], np.nan)
    some = np.isfinite(side).any(axis=1)
    level = np.full(len(x), np.nan)
    level[some] = np.nanmedian(side[some], axis=1)
    if hold is not None:
        level[np.asarray(hold, bool)] = np.nan
    smooth = rolling_nanmedian(level, half)
    finite = np.isfinite(smooth)
    if finite.sum() < max(int(min_rows), 4):
        return np.zeros(len(x), bool)
    centre = float(np.median(smooth[finite]))
    spread = 1.4826 * float(np.median(np.abs(smooth[finite] - centre)))
    if not spread > 0:
        return np.zeros(len(x), bool)
    flagged = dilate_rows(finite & (np.abs(smooth - centre) > z_threshold * spread), dilation)
    if hold is not None:
        flagged &= ~np.asarray(hold, bool)
    return flagged


def lwo_clutter_masks(ribbon, starts, lengths, valid=None, *, margin: int = MARGIN_B_V2, **kwargs) -> np.ndarray:
    """Leave-window-out clutter masks ``[C, N]``: row ``c`` is ``clutter_rows`` with ``hold = H_c``, the rows of
    ``[starts[c], starts[c] + lengths[c]) (+) margin``. Level, centre and spread of mask ``c`` come from the rows
    outside ``H_c`` only, so no pixel of ``H_c`` can change it; rows of ``H_c`` are never flagged."""
    x, ok = _as_ribbon(ribbon, valid)
    starts = np.atleast_1d(np.asarray(starts, dtype=int))
    lengths = np.broadcast_to(np.atleast_1d(np.asarray(lengths, dtype=int)), starts.shape)
    out = np.zeros((len(starts), len(x)), bool)
    for c, (a, length) in enumerate(zip(starts, lengths)):
        hold = geometry.hold_rows(len(x), (int(a), int(a) + int(length)), margin)
        out[c] = clutter_rows(x, ok, hold=hold, **kwargs)
    return out


# ====================================================================== GLRT core


def nuisance_basis(width: int, partner_offset=None, template=None, step_width: float = STEP_WIDTH_PX) -> np.ndarray:
    """Nuisance columns ``Z`` ``[width, p]``: constant, linear trend and the density step ``erf(u / w)`` at the
    membrane (no shift derivative of the step). With ``partner_offset`` (centre of the opposite membrane in px
    relative to this one) its step and its kernel ``h(u - offset)`` are added, which removes the cross-talk."""
    width = _odd_width(width)
    half = (width - 1) // 2
    u = np.arange(-half, half + 1, dtype=float)
    columns = [np.ones(width), u / half, erf(u / step_width)]
    if partner_offset is not None:
        p = float(partner_offset)
        if not math.isfinite(p) or abs(p) < 1.0:
            raise ValueError("partner_offset must be finite and at least 1 px from the centre")
        columns.append(erf((u - p) / step_width))
        if template is not None:
            shifted = np.interp(u - p, u, np.asarray(template, float), left=0.0, right=0.0)
            if float(np.linalg.norm(shifted)) > 1e-9:
                columns.append(shifted)
    return np.column_stack(columns)


def projection_weights(template, phi_u=0.0, partner_offset=None, step_width: float = STEP_WIDTH_PX):
    """``(weights [C, width], eta [C])`` for radial coefficients ``phi_u`` (scalar or ``[C]``).

    ``weights @ profile`` is the GLS amplitude of the unit-norm template in a profile with AR(1) noise of
    coefficient ``phi_u`` across ``u`` after projecting out ``nuisance_basis``: it is exactly 1 on the template and
    exactly 0 on every nuisance column. ``eta = |P h~|^2 / |h~|^2`` is the retained share of the (whitened)
    template; ``phi_u = 0`` gives the ordinary least-squares weights.
    """
    h = _unit(template)
    width = _odd_width(len(h))
    z = nuisance_basis(width, partner_offset, h, step_width)
    phi = np.clip(np.atleast_1d(np.asarray(phi_u, dtype=np.float64)), 0.0, PHI_MAX)
    lead = np.sqrt(1.0 - phi ** 2)

    def whiten(m):                                           # [width, q] -> [C, width, q]
        out = np.repeat(m[None], len(phi), axis=0)
        out[:, 1:] -= phi[:, None, None] * m[None, :-1]
        out[:, 0] *= lead[:, None]
        return out

    hw = whiten(h[:, None])[..., 0]
    zw = whiten(z)
    resid = hw - np.einsum("cwp,cp->cw", zw, np.einsum("cpw,cw->cp", np.linalg.pinv(zw), hw))
    power = np.einsum("cw,cw->c", resid, resid)
    eta = power / np.einsum("cw,cw->c", hw, hw)
    weights = resid.copy()                                   # D(phi)^T applied to the projected template
    weights[:, 0] *= lead
    weights[:, :-1] -= phi[:, None] * resid[:, 1:]
    weights = np.where(power[:, None] > 1e-12, weights / np.maximum(power, 1e-300)[:, None], 0.0)
    return weights, eta


def eta_status(eta) -> str:
    """Identifiability label of a retention ``eta``: below 0.25 abstain, below 0.50 warn, else ok."""
    eta = float(eta)
    if not eta >= ETA_ABSTAIN:
        return "MS5_UNREADABLE_SNR"
    elif not eta >= ETA_WARN:
        return "WARN"
    else:
        return "OK"


def _gls_sums(a, rows, rho):
    """Lag-1 GLS sums of a constant fitted to ``a [C, N]`` on the rows ``rows [C, N]``: ``(numerator, denominator)``.

    A row whose predecessor is also in ``rows`` enters as an innovation ``a_s - rho a_{s-1}`` with regressor
    ``1 - rho``; any other row starts a run and enters as ``sqrt(1 - rho^2) a_s`` with regressor ``sqrt(1 - rho^2)``.
    """
    rho = rho[:, None]
    chained = np.zeros_like(rows)
    chained[:, 1:] = rows[:, 1:] & rows[:, :-1]
    first = rows & ~chained
    prev = np.zeros_like(a)
    prev[:, 1:] = a[:, :-1]
    num = ((1.0 - rho) * (a - rho * prev) * chained).sum(axis=1) + ((1.0 - rho ** 2) * a * first).sum(axis=1)
    den = (1.0 - rho[:, 0]) ** 2 * chained.sum(axis=1) + (1.0 - rho[:, 0] ** 2) * first.sum(axis=1)
    return num, den


def _series_noise(series, rows):
    """Tangential noise of null amplitude series ``[K, C, N]`` on ``rows [K, C, N]`` (each series mean-free on its
    rows): ``(variance, rho_s, innovation_variance, n_samples)``, each ``[C]``.

    Removing the sample mean of a short correlated series biases both moments low, so the usual first-order
    corrections are applied with ``n`` the mean series length: ``rho + (1 + 3 rho) / n`` for the lag-1 coefficient
    and ``1 / (1 - VIF(n, rho) / n)`` for the variance. The innovation variance is measured on the whitened
    residuals ``e_s - rho e_{s-1}`` themselves.
    """
    count = rows.sum(axis=2)
    mean = (series * rows).sum(axis=2) / np.maximum(count, 1)
    e = (series - mean[..., None]) * rows
    total = count.sum(axis=0)
    used = np.maximum((count > 0).sum(axis=0), 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        n_mean = total / used
        raw = (e * e).sum(axis=(0, 2)) / total
        pair = rows[..., 1:] & rows[..., :-1]
        n_pair = pair.sum(axis=(0, 2))
        rho = (e[..., 1:] * e[..., :-1] * pair).sum(axis=(0, 2)) / n_pair / raw
        rho = rho + (1.0 + 3.0 * rho) / n_mean
        rho = np.clip(np.where(np.isfinite(rho), rho, 0.0), 0.0, PHI_MAX)
        shrink = 1.0 - vif_ar1(n_mean, rho) / n_mean
        var = np.where(shrink > 0.05, raw / shrink, np.nan)
        innov = e[..., 1:] - rho[None, :, None] * e[..., :-1]
        innovation = (innov * innov * pair).sum(axis=(0, 2)) / n_pair
    return var, rho, innovation, total


def glrt_score_segments(ribbon, starts, lengths, valid=None, template=None, whitening: str = "sigma_s_x_sigma_u",
                        polarity: int = -1, *, margin: int = MARGIN_B_V2, partner_offset=None,
                        vif_correction: bool = True, min_flank_rows: int = MIN_FLANK_ROWS, null_guard: int = None,
                        step_width: float = STEP_WIDTH_PX, row_exclude=None) -> dict:
    """Flank-minus-window GLRT of candidate gaps ``[starts[i], starts[i] + lengths[i])`` of one ribbon, vectorised.

    For every candidate the rows of ``H = W (+) margin`` are excluded from the baseline amplitude and from every
    noise estimate. ``template`` (default: the CTF-informed kernel at -5 um, 21 px, oriented by ``polarity``) must
    be odd and no wider than the ribbon. The noise of the amplitude is measured on the same projection applied
    ``null_guard`` px or more to either side of the membrane (default: template half-width + 2); when the ribbon
    is too narrow for that, or too few such samples are finite, the baseline rows of the membrane itself are used
    (``noise_in_band`` is then True). ``row_exclude`` (``[C, N]`` or ``[N]``, boolean) removes rows from the
    baseline and from every noise estimate of a candidate (for example its leave-window-out clutter rows); rows of
    the window itself are never removed by it.

    Returns arrays over the candidates: ``T`` (``NaN`` where a candidate is not scorable), ``theta_window``,
    ``theta_flank``, ``se``, ``d_prime_analytic`` (``theta_flank / se``), ``amplitude_loss``
    (``(theta_flank - theta_window) / theta_flank``, ``NaN`` unless ``theta_flank > 0``), ``rho_u``, ``rho_s``,
    ``eta``, ``n_window``, ``n_flank``, ``noise_in_band`` and ``ok``. A candidate is ``ok`` when at least 85% of
    its rows and at least ``min_flank_rows`` baseline rows are usable and the standard error is positive and finite.
    """
    if whitening not in WHITENING_MODES:
        raise ValueError(f"whitening must be one of {WHITENING_MODES}")
    x, ok = _as_ribbon(ribbon, valid)
    n, width = x.shape
    centre = (width - 1) // 2
    if template is None:
        template = _default_template(min(2 * TEMPLATE_HALF + 1, width), 1 if polarity >= 0 else -1)
    h = _unit(template)
    wt = _odd_width(len(h))
    if wt > width or not h.any():
        raise ValueError("template must be non-zero and no wider than the ribbon")
    half = (wt - 1) // 2
    starts = np.atleast_1d(np.asarray(starts, dtype=int))
    lengths = np.broadcast_to(np.atleast_1d(np.asarray(lengths, dtype=int)), starts.shape)
    if starts.ndim != 1 or (lengths <= 0).any() or (starts < 0).any() or (starts + lengths > n).any():
        raise ValueError("candidates must be 1-D windows of positive length inside the ribbon")
    n_cand = len(starts)
    row = np.arange(n)[None, :]
    in_window = (row >= starts[:, None]) & (row < (starts + lengths)[:, None])
    outside = (row < (starts - margin)[:, None]) | (row >= (starts + lengths + margin)[:, None])
    if row_exclude is not None:
        drop = np.asarray(row_exclude, bool)
        if drop.shape not in ((n,), (n_cand, n)):
            raise ValueError("row_exclude must have shape [N] or [C, N]")
        outside = outside & ~np.broadcast_to(drop, (n_cand, n))

    # radial coefficient per candidate from out-of-band samples of the rows outside H
    s0, n0, s1, n1 = _radial_row_stats(x, ok, half)
    out_f = outside.astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        rho_u = ((out_f @ s1) / (out_f @ n1)) / ((out_f @ s0) / (out_f @ n0))
    rho_u = np.clip(np.where(np.isfinite(rho_u), rho_u, 0.0), 0.0, PHI_MAX)
    weights, eta = projection_weights(h, 0.0 if whitening == "none" else rho_u, partner_offset, step_width)
    weights = np.broadcast_to(weights, (n_cand, wt))
    eta = np.broadcast_to(eta, (n_cand,)).copy()

    filled = np.where(ok, x, 0.0)
    band = slice(centre - half, centre + half + 1)
    row_ok = ok[:, band].all(axis=1)
    amp = (filled[:, band] @ weights.T).T                                    # [C, N]
    win = in_window & row_ok[None, :]
    base = outside & row_ok[None, :]
    n_window, n_flank = win.sum(axis=1), base.sum(axis=1)

    # amplitude noise: the same projection displaced away from the membrane, rows outside H only
    guard = half + 2 if null_guard is None else int(null_guard)
    offsets = [k for k in range(-(centre - half), centre - half + 1) if abs(k) >= guard]
    in_band = np.ones(n_cand, bool)
    var, rho_s, innovation = (np.full(n_cand, np.nan) for _ in range(3))
    if offsets:
        cols = centre + np.asarray(offsets)[:, None] + np.arange(-half, half + 1)[None, :]       # [K, wt]
        null = np.einsum("nkw,cw->kcn", filled[:, cols], weights)
        null_rows = ok[:, cols].all(axis=2).T[:, None, :] & outside[None, :, :]
        var, rho_s, innovation, count = _series_noise(null, null_rows)
        in_band = ~((count >= 4 * min_flank_rows) & np.isfinite(var) & (var > 0))
    if in_band.any():
        v2, r2, i2, _ = _series_noise(amp[None], base[None])
        var, rho_s, innovation = (np.where(in_band, new, old) for new, old in ((v2, var), (r2, rho_s),
                                                                                (i2, innovation)))
    rho_s = np.where(np.isfinite(rho_s), rho_s, 0.0)

    left = base & (row < starts[:, None])
    n_left = left.sum(axis=1)
    n_right = n_flank - n_left
    with np.errstate(invalid="ignore", divide="ignore"):
        if whitening == "sigma_s_x_sigma_u":
            num_w, den_w = _gls_sums(amp, win, rho_s)
            num_f, den_f = _gls_sums(amp, base, rho_s)
            theta_w, theta_f = num_w / den_w, num_f / den_f
            se2 = innovation * (1.0 / den_w + 1.0 / den_f)
        else:
            theta_w = (amp * win).sum(axis=1) / n_window
            theta_f = (amp * base).sum(axis=1) / n_flank
            rho_v = rho_s if vif_correction else np.zeros(n_cand)
            flank_term = (n_left * vif_ar1(n_left, rho_v) + n_right * vif_ar1(n_right, rho_v)) / n_flank ** 2
            se2 = var * (vif_ar1(n_window, rho_v) / n_window + flank_term)
        se = np.sqrt(se2)
        good = ((n_window >= np.ceil(MIN_VALID_FRACTION * lengths)) & (n_flank >= min_flank_rows)
                & np.isfinite(se) & (se > 0) & np.isfinite(theta_w) & np.isfinite(theta_f))
        t = np.where(good, (theta_f - theta_w) / se, np.nan)
        d_prime = np.where(good, theta_f / se, np.nan)
        loss = np.where(good & (theta_f > 0), (theta_f - theta_w) / theta_f, np.nan)
    return {"T": t, "theta_window": theta_w, "theta_flank": theta_f, "se": se, "d_prime_analytic": d_prime,
            "amplitude_loss": loss, "rho_u": rho_u, "rho_s": rho_s, "eta": eta, "n_window": n_window,
            "n_flank": n_flank, "noise_in_band": in_band, "ok": good, "starts": starts, "lengths": lengths.copy(),
            "whitening": whitening}


def scan_candidates(n_core: int, lengths=SCAN_LENGTHS_PX, flank: int = FLANK_V2):
    """``(starts, lengths)`` of the scan windows inside the core rows ``[flank, flank + n_core)``.

    Only the frozen search scales are accepted (24 / 48 / 96 / 192 rows with strides 12 / 24 / 24 / 192): the four
    together give ``15 + 7 + 5 + 1 = 28`` windows on a 192-row core. Any other length raises ``ValueError``; in
    particular 144 rows (306 nm) is a splice and ``G1a`` row count, never a search scale (score it explicitly with
    ``glrt_score_segments`` or ``analytic_d_prime``). Lengths longer than the core give no window.
    """
    starts, sizes = [], []
    for length in lengths:
        length = int(length)
        if length not in STRIDE_PX:
            raise ValueError(f"{length} rows is not a frozen detector search scale {SCAN_LENGTHS_PX}")
        if length > n_core:
            continue
        for a in range(0, n_core - length + 1, STRIDE_PX[length]):
            starts.append(flank + a)
            sizes.append(length)
    return np.asarray(starts, int), np.asarray(sizes, int)


def diagnostic_windows(n_core: int, rows=G1A_ROWS, flank: int = FLANK_V2, stride: int = G1A_STRIDE_PX):
    """``(starts, lengths)`` of the ``G1a`` diagnostic windows: every ``L`` of ``rows`` (96 / 144 / 192) slides
    over the core in steps of ``stride`` rows (5 + 3 + 1 windows on a 192-row core). These windows are scored for
    the analytic ``d'`` only; they are not scan candidates."""
    starts, sizes = [], []
    for length in rows:
        length = int(length)
        if length <= 0:
            raise ValueError("rows must be positive")
        for a in range(0, n_core - length + 1, int(stride)):
            starts.append(flank + a)
            sizes.append(length)
    return np.asarray(starts, int), np.asarray(sizes, int)


def _clutter_exclusion(x, ok, starts, sizes, margin, clutter_max):
    """Leave-window-out clutter rows per window and the windows whose clutter share outside ``H`` is too large."""
    masks = lwo_clutter_masks(x, starts, sizes, ok, margin=margin)
    row = np.arange(len(x))[None, :]
    outside = (row < (starts - margin)[:, None]) | (row >= (starts + sizes + margin)[:, None])
    share = masks.sum(axis=1) / np.maximum(outside.sum(axis=1), 1)
    return masks, share, share > clutter_max


def analytic_d_prime(ribbon, valid=None, rows=G1A_ROWS, template=None, whitening: str = "sigma_s_x_sigma_u",
                     polarity: int = -1, flank: int = FLANK_V2, *, lwo_clutter: bool = True,
                     clutter_max: float = CLUTTER_MAX_FRACTION, **kwargs) -> dict:
    """The analytic ``G1a`` score ``d'(L) = theta_flank / SE(L)`` of one intact block ribbon, ``{L: value}``.

    For every ``L`` of ``rows`` the ``diagnostic_windows`` of the core are scored with ``glrt_score_segments``;
    the block value is the median of ``theta_flank / SE`` over the scorable windows of that length (``NaN`` when
    none is scorable). Numerator and standard error come from the rows outside ``H = W (+) 24`` only, so the score
    does not read the window it describes. With ``lwo_clutter`` the leave-window-out clutter rows of each window
    are removed from its baseline, and a window with more than ``clutter_max`` clutter rows outside ``H`` is not
    scored.
    """
    x, ok = _as_ribbon(ribbon, valid)
    n_core = x.shape[0] - 2 * int(flank)
    if n_core <= 0:
        raise ValueError("ribbon must hold flank + core + flank rows")
    rows = tuple(int(r) for r in rows)
    starts, sizes = diagnostic_windows(n_core, rows, flank)
    out = {r: math.nan for r in rows}
    if not len(starts):
        return out
    margin = int(kwargs.get("margin", MARGIN_B_V2))
    exclude, bad = None, np.zeros(len(starts), bool)
    if lwo_clutter:
        exclude, _, bad = _clutter_exclusion(x, ok, starts, sizes, margin, clutter_max)
    res = glrt_score_segments(x, starts, sizes, ok, template, whitening, polarity, row_exclude=exclude, **kwargs)
    good = res["ok"] & ~bad
    for r in rows:
        pick = good & (sizes == r)
        if pick.any():
            out[r] = float(np.median(res["d_prime_analytic"][pick]))
    return out


def glrt_scan_block(ribbon, valid=None, template=None, whitening: str = "sigma_s_x_sigma_u",
                    lengths=SCAN_LENGTHS_PX, polarity: int = -1, flank: int = FLANK_V2, *,
                    lwo_clutter: bool = False, clutter_max: float = CLUTTER_MAX_FRACTION, **kwargs) -> dict:
    """Scan one block ribbon (``flank + core + flank`` rows, core = 192) for the most break-like contiguous gap.

    Candidate gaps of every ``L`` in ``lengths`` slide over the core (``scan_candidates``); each is scored by
    ``glrt_score_segments`` (extra keyword arguments are passed on) against the rows outside its own
    ``H = W (+) 24``. ``lengths`` defaults to the four frozen search scales (28 windows on a 192-row core); the
    144-row splice length is not a search scale and is refused. With ``lwo_clutter`` every window gets its own
    clutter mask from the rows outside its ``H`` (``lwo_clutter_masks``): those rows leave its baseline and noise
    estimates, and a window with more than ``clutter_max`` clutter rows outside ``H`` is not scored
    (``n_clutter_dropped``; ``clutter_fraction`` is the largest share over the windows).

    Returns ``T_scan`` (the largest statistic; ``NaN`` if nothing is scorable), ``best_start`` (row of the ribbon)
    and ``best_start_core`` (row of the core), ``best_length``, ``scores_by_length`` and
    ``d_prime_analytic_by_length`` (``{L: value}``; the latter is the median of ``theta_flank / SE`` over the
    windows of that length), the estimates of the best candidate (``theta_flank``, ``theta_window``, ``se``,
    ``amplitude_loss``, ``rho_u``, ``rho_s``, ``eta``, ``eta_status``) and the ``MF-02`` bookkeeping of the core rows
    (``nan_fraction``, ``valid_fraction``). ``mf02_valid`` is True when the core has at most 10% non-finite samples
    and at least 85% usable rows in the template band and the best candidate is scorable.
    """
    if whitening not in WHITENING_MODES:
        raise ValueError(f"whitening must be one of {WHITENING_MODES}")
    x, ok = _as_ribbon(ribbon, valid)
    flank = int(flank)
    n_core = x.shape[0] - 2 * flank
    if flank < 0 or n_core <= 0:
        raise ValueError("ribbon must hold flank + core + flank rows")
    lengths = tuple(int(v) for v in lengths)
    starts, sizes = scan_candidates(n_core, lengths, flank)
    if template is None:
        template = _default_template(min(2 * TEMPLATE_HALF + 1, x.shape[1]), 1 if polarity >= 0 else -1)
    half = (len(template) - 1) // 2
    core_ok = _centre_crop(ok, half)[flank:flank + n_core]
    nan_fraction = float(1.0 - core_ok.mean())
    valid_fraction = float(core_ok.all(axis=1).mean())
    out = {"T_scan": math.nan, "best_start": -1, "best_start_core": -1, "best_length": 0,
           "scores_by_length": {length: math.nan for length in lengths},
           "d_prime_analytic_by_length": {length: math.nan for length in lengths},
           "amplitude_loss": math.nan, "theta_flank": math.nan, "theta_window": math.nan, "se": math.nan,
           "rho_u": math.nan, "rho_s": math.nan, "eta": math.nan, "eta_status": "MS5_UNREADABLE_SNR",
           "nan_fraction": nan_fraction, "valid_fraction": valid_fraction, "n_candidates": int(len(starts)),
           "n_scorable": 0, "noise_in_band": False, "whitening": whitening, "mf02_valid": False,
           "lwo_clutter": bool(lwo_clutter), "clutter_fraction": math.nan, "n_clutter_dropped": 0}
    if not len(starts):
        return out
    exclude, bad = None, np.zeros(len(starts), bool)
    if lwo_clutter:
        exclude, share, bad = _clutter_exclusion(x, ok, starts, sizes, int(kwargs.get("margin", MARGIN_B_V2)),
                                                 clutter_max)
        out.update(clutter_fraction=float(share.max()), n_clutter_dropped=int(bad.sum()))
    res = glrt_score_segments(x, starts, sizes, ok, template, whitening, polarity, row_exclude=exclude, **kwargs)
    t, good = np.where(bad, np.nan, res["T"]), res["ok"] & ~bad
    out["n_scorable"] = int(good.sum())
    for length in lengths:
        pick = good & (sizes == length)
        if pick.any():
            out["scores_by_length"][length] = float(t[pick].max())
            out["d_prime_analytic_by_length"][length] = float(np.median(res["d_prime_analytic"][pick]))
    if not good.any():
        return out
    best = int(np.nanargmax(np.where(good, t, np.nan)))
    out.update({
        "T_scan": float(t[best]), "best_start": int(starts[best]), "best_start_core": int(starts[best] - flank),
        "best_length": int(sizes[best]), "amplitude_loss": float(res["amplitude_loss"][best]),
        "theta_flank": float(res["theta_flank"][best]), "theta_window": float(res["theta_window"][best]),
        "se": float(res["se"][best]), "rho_u": float(res["rho_u"][best]), "rho_s": float(res["rho_s"][best]),
        "eta": float(res["eta"][best]), "eta_status": eta_status(res["eta"][best]),
        "noise_in_band": bool(res["noise_in_band"][best]),
        "mf02_valid": bool(nan_fraction <= MF02_MAX_NAN and valid_fraction >= MIN_VALID_FRACTION),
    })
    return out


# ====================================================================== E0 baselines


def _row_contrast_gaussian(x, polarity: int, sigma: float = RIDGE_SIGMA_S, half: int = 8):
    """Gaussian-weighted centreline contrast of every row against the row median (``NaN`` for unusable rows)."""
    crop = _centre_crop(x, half)
    u = np.arange(crop.shape[1], dtype=float) - (crop.shape[1] - 1) / 2.0
    g = np.exp(-0.5 * (u / sigma) ** 2)
    return polarity * ((crop - np.median(crop, axis=1, keepdims=True)) @ (g / g.sum()))


def _row_contrast_legacy(x, polarity: int):
    """Legacy +/- 5 px contrast: centre (``|u| <= 1``) minus shoulders (``3 <= |u| <= 5``)."""
    crop = _centre_crop(x, LEGACY_SCALE_PX)
    u = np.abs(np.arange(crop.shape[1]) - (crop.shape[1] - 1) // 2)
    return polarity * (crop[:, u <= 1].mean(axis=1) - crop[:, u >= 3].mean(axis=1))


def _row_contrast_detrended(x, polarity: int, core_half: int = 3, shoulder=(6, 10)):
    """Integral of the profile over ``|u| <= core_half`` after removing a line fitted to the shoulders of the row."""
    crop = _centre_crop(x, shoulder[1])
    u = np.arange(crop.shape[1], dtype=float) - (crop.shape[1] - 1) / 2.0
    side = np.abs(u) >= shoulder[0]
    if side.sum() < 2:
        side = np.abs(u) > core_half
    basis = np.column_stack((np.ones(side.sum()), u[side]))
    coef = crop[:, side] @ np.linalg.pinv(basis).T                           # [N, 2]
    inner = np.abs(u) <= core_half
    trend = coef[:, :1] + coef[:, 1:] * u[inner][None, :]
    return polarity * (crop[:, inner] - trend).sum(axis=1)


def _row_contrast_peak(x, polarity: int, reach: int = LEGACY_SCALE_PX):
    """Peak of the tight crop ``|u| <= reach`` (no snapping): strongest ridge-signed excursion from the row median
    within ``|u| <= 2``."""
    crop = _centre_crop(x, reach)
    u = np.abs(np.arange(crop.shape[1]) - (crop.shape[1] - 1) // 2)
    return (polarity * (crop - np.median(crop, axis=1, keepdims=True)))[:, u <= 2].max(axis=1)


def _drop_score(contrast, core, base, window: int) -> float:
    """Largest standardised drop of the sliding ``window``-row mean of ``contrast`` inside ``core`` below the
    median of the ``base`` rows (robust spread of the base rows). ``NaN`` when it cannot be formed."""
    c = np.asarray(contrast, dtype=np.float64)
    ref = c[base][np.isfinite(c[base])]
    seg = c[core]
    window = int(min(window, len(seg)))
    if len(ref) < 4 or window < 1:
        return math.nan
    level = float(np.median(ref))
    spread = 1.4826 * float(np.median(np.abs(ref - level)))
    if not spread > 0:
        spread = float(np.std(ref))
    if not spread > 0:
        return math.nan
    good = np.isfinite(seg)
    total = np.r_[0.0, np.cumsum(np.where(good, seg, 0.0))]
    count = np.r_[0, np.cumsum(good)]
    n_w = count[window:] - count[:-window]
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = (total[window:] - total[:-window]) / n_w
        z = (level - mean) / (spread * np.sqrt(1.0 / n_w + 1.0 / len(ref)))
    z = z[n_w >= math.ceil(MIN_VALID_FRACTION * window)]
    return float(z.max()) if len(z) else math.nan


def _ncc_drop(x, core, base, polarity: int, window: int, half: int = 8) -> float:
    """Raw-NCC drop: NCC of the base mean profile with the fixed ridge template minus the lowest NCC of a sliding
    ``window``-row mean profile of the core (narrow crop ``|u| <= half``, no snapping)."""
    crop = _centre_crop(x, half)
    template = _ridge_fallback(crop.shape[1], polarity)
    rows_ok = np.isfinite(crop).all(axis=1)
    ref_rows = base & rows_ok
    seg, seg_ok = crop[core], rows_ok[core]
    window = int(min(window, len(seg)))
    if ref_rows.sum() < 4 or window < 1:
        return math.nan

    def ncc(profile):
        p = profile - profile.mean(axis=-1, keepdims=True)
        norm = np.linalg.norm(p, axis=-1)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(norm > 0, (p @ template) / norm, 0.0)

    total = np.vstack((np.zeros(crop.shape[1]), np.cumsum(np.where(seg_ok[:, None], seg, 0.0), axis=0)))
    count = np.r_[0, np.cumsum(seg_ok)]
    n_w = count[window:] - count[:-window]
    keep = n_w >= math.ceil(MIN_VALID_FRACTION * window)
    if not keep.any():
        return math.nan
    profiles = (total[window:] - total[:-window])[keep] / n_w[keep, None]
    return float(ncc(crop[ref_rows].mean(axis=0)) - ncc(profiles).min())


def _snap_rows(x, polarity: int, search: int = E0_SNAP_SEARCH_PX):
    """Independent per-row argmax of the ridge response within ``+/- search`` px, and the re-centred ribbon."""
    centre = (x.shape[1] - 1) // 2
    search = min(int(search), centre)
    response = geometry.ridge_response(x, polarity, sigma_s=RIDGE_SIGMA_S)
    offset = np.argmax(response[:, centre - search:centre + search + 1], axis=1) - search
    cols = centre + offset[:, None] + np.arange(-centre + search, centre - search + 1)[None, :]
    return np.take_along_axis(x, cols, axis=1), offset


def score_e0_baselines(ribbons, valid=None, *, separation=None, raw_ribbons=None, rectified=None,
                       flank: int = FLANK_V2, polarity: int = -1, window: int = E0_WINDOW_ROWS,
                       dp_search_half: int = E0_DP_SEARCH_PX) -> dict:
    """The seven mandatory ``E0`` baseline break scores of one block, ``{membrane: {baseline: score}}``.

    ``ribbons`` maps ``"OM"`` and / or ``"IM"`` to a prior-centred block ribbon ``[flank + core + flank, W]`` (for
    example the cores of ``geometry.lwo_crop_stack``); ``valid`` and ``raw_ribbons`` (ribbons centred on the raw,
    un-smoothed annotation polygon, used by ``S00`` only) are mappings with the same keys. ``S00`` is ``NaN`` for a
    membrane without a raw ribbon: the smoothed prior is never substituted. ``rectified`` optionally maps a
    membrane to the ribbon already rectified by the coupled cut DP (``H = core (+) 24``); ``S02`` then scans that
    ribbon instead of running its own DP, so that it shares the geometry of the GLRT.
    ``separation[s] > 0`` is the prior OM-to-IM distance; with both membranes and a separation, ``S02`` solves the
    two paths jointly. Every score is a deterministic scalar, larger for a more break-like block, and ``NaN`` when
    a baseline cannot be formed (too few usable rows):

    * ``P00_legacy_5px_snr``            sliding 5-row SNR drop of the +/- 5 px centre-minus-shoulder contrast.
    * ``P01_ridge_untuned``             Gaussian-weighted centreline contrast at the prior (``u = 0``), 48-row drop.
    * ``P02_frozen_v1_raw_ncc``         NCC drop against a fixed ridge template on the narrow un-rectified ribbon.
    * ``P03_detrended_local_contrast``  shoulder-detrended profile integral, 48-row drop.
    * ``S00_raw_open_polygon``          peak contrast inside the tight ``|u| <= 5`` crop of the raw polygon ribbon.
    * ``S01_ridge_snap``                independent per-row argmax snapping, then the centreline contrast drop.
    * ``S02_coupled_dp_b24``            ``geometry.dp_cut_ribbon`` cut across ``H = core (+) 24`` (coupled when
                                        possible), then the unwhitened GLRT scan of the rectified ribbon over the
                                        28 frozen search windows.

    The sliding baselines take the two flanks as the reference rows; ``S02`` uses the leave-window-out rows of the
    GLRT.
    """
    if not isinstance(ribbons, Mapping) or not ribbons or not set(ribbons) <= {"IM", "OM"}:
        raise TypeError("ribbons must map 'IM' and / or 'OM' to a block ribbon")
    data = {}
    for name in sorted(ribbons):
        x, ok = _as_ribbon(ribbons[name], None if valid is None else valid.get(name))
        data[name] = np.where(ok, x, np.nan)
    shapes = {x.shape for x in data.values()}
    if len(shapes) != 1:
        raise ValueError("IM and OM ribbons must share one shape")
    n = next(iter(shapes))[0]
    flank = int(flank)
    if n - 2 * flank <= 0:
        raise ValueError("ribbon must hold flank + core + flank rows")
    core = np.zeros(n, bool)
    core[flank:n - flank] = True
    base = ~core
    coupled = len(data) == 2 and separation is not None
    out = {}
    for name, x in data.items():
        raw = None
        if raw_ribbons is not None and name in raw_ribbons:
            raw_x, raw_ok = _as_ribbon(raw_ribbons[name])
            raw = np.where(raw_ok, raw_x, np.nan)
            if raw.shape[0] != n:
                raise ValueError("raw ribbon must have the rows of the block ribbon")
        scores = {
            "P00_legacy_5px_snr": _drop_score(_row_contrast_legacy(x, polarity), core, base, LEGACY_SCALE_PX),
            "P01_ridge_untuned": _drop_score(_row_contrast_gaussian(x, polarity), core, base, window),
            "P02_frozen_v1_raw_ncc": _ncc_drop(x, core, base, polarity, window),
            "P03_detrended_local_contrast": _drop_score(_row_contrast_detrended(x, polarity), core, base, window),
            "S00_raw_open_polygon": (math.nan if raw is None else
                                     _drop_score(_row_contrast_peak(raw, polarity), core, base, window)),
        }
        filled = np.where(np.isfinite(x), x, np.nanmedian(x) if np.isfinite(x).any() else 0.0)
        snapped, _ = _snap_rows(filled, polarity)
        snapped = np.where(np.isfinite(x).all(axis=1)[:, None], snapped, np.nan)
        scores["S01_ridge_snap"] = _drop_score(_row_contrast_gaussian(snapped, polarity), core, base, window)
        search = min(int(dp_search_half), (x.shape[1] - 1) // 2)
        if rectified is not None and name in rectified:
            rect_x, rect_ok = _as_ribbon(rectified[name])
            if rect_x.shape[0] != n:
                raise ValueError("rectified ribbon must have the rows of the block ribbon")
            rectified_x = np.where(rect_ok, rect_x, np.nan)
        elif coupled:
            sep = np.broadcast_to(np.asarray(separation, float), (n,))
            cut = geometry.dp_cut_ribbon(data["OM"], (flank, n - flank), partner=data["IM"], separation=sep,
                                         search_half=search, polarity=polarity)
            rectified_x = cut.ribbon if name == "OM" else cut.partner_ribbon
        else:
            rectified_x = geometry.dp_cut_ribbon(x, (flank, n - flank), search_half=search, polarity=polarity).ribbon
        scores["S02_coupled_dp_b24"] = glrt_scan_block(rectified_x, whitening="none", polarity=polarity,
                                                       flank=flank)["T_scan"]
        out[name] = {key: float(scores[key]) for key in E0_BASELINES}
    return out


# ====================================================================== synthetic breaks


def estimate_ridge_profile(ribbon, valid=None, rows=None, band_half: int = REACH_REGISTRY["ridge_gaussian_4sigma"],
                           taper: int = 2) -> dict:
    """Mean transverse profile of the ``rows`` (default: all) and its split into background and ridge.

    The background is a straight line through the mean profile outside ``|u| <= band_half`` (through the two outer
    columns on each side when the ribbon is no wider than the band); the ridge is the remainder inside the band,
    tapered to zero over the last ``taper`` px. Also returns the per-column variance about the mean profile and the
    background variance (the median over the out-of-band columns). Raises when fewer than two rows are usable.
    """
    x, ok = _as_ribbon(ribbon, valid)
    keep = np.zeros(len(x), bool)
    keep[np.arange(len(x)) if rows is None else rows] = True
    use = keep & ok.all(axis=1)
    if use.sum() < 2:
        raise ValueError("fewer than two usable rows for the ridge profile")
    width = x.shape[1]
    centre = (width - 1) // 2
    u = np.arange(width, dtype=float) - centre
    band_half = min(int(band_half), centre - 2)
    if band_half < 1:
        raise ValueError("ribbon is too narrow for a ridge profile")
    mean = x[use].mean(axis=0)
    var = x[use].var(axis=0, ddof=1)
    off = np.abs(u) > band_half
    background = np.polyval(np.polyfit(u[off], mean[off], 1), u)
    weight = np.clip((band_half + 1 - np.abs(u)) / max(int(taper), 1), 0.0, 1.0)
    return {"mean": mean, "background": background, "ridge": (mean - background) * weight, "weight": weight,
            "variance": var, "background_variance": float(np.median(var[off])), "n_rows": int(use.sum())}


def inject_synthetic_break(ribbon, start_row: int, length_rows: int, attenuation: float = 1.0, valid=None, rng=None,
                           *, margin: int = MARGIN_B_V2, band_half: int = REACH_REGISTRY["ridge_gaussian_4sigma"],
                           min_flank_rows: int = MIN_FLANK_ROWS) -> np.ndarray:
    """Copy of ``ribbon`` with the membrane ridge attenuated over the rows ``[start_row, start_row + length_rows)``.

    The ridge (mean profile minus its straight-line background, ``estimate_ridge_profile``) is calibrated on the
    intact rows outside ``H = gap (+) margin`` and nowhere else: with fewer than ``min_flank_rows`` usable rows
    outside ``H`` the function abstains with ``ValueError`` and never reads a row of ``H`` to stand in.
    ``attenuation * ridge`` is subtracted from every gap row; ``attenuation = 1`` removes the membrane, ``0``
    returns an unchanged copy. Background, trends and the noise realisation of the gap rows are kept. The noise
    variance in the band is moved towards the background variance of the intact rows in proportion to the
    attenuation: a surplus is removed by scaling the deviation from the mean profile; a deficit is filled by the
    same scaling, or with independent Gaussian noise from ``rng`` when one is given. Pixels outside the gap rows
    or outside ``|u| <= band_half`` are bit-identical to the input; non-finite samples stay non-finite.
    """
    x, ok = _as_ribbon(ribbon, valid)
    n = len(x)
    start, length = int(start_row), int(length_rows)
    if length <= 0 or start < 0 or start + length > n:
        raise ValueError("the gap must be a non-empty row range inside the ribbon")
    if not 0.0 <= float(attenuation) <= 1.0:
        raise ValueError("attenuation must lie in [0, 1]")
    out = x.copy()
    if attenuation == 0.0:
        return out
    row = np.arange(n)
    usable = ok.all(axis=1)
    intact = ((row < start - margin) | (row >= start + length + margin)) & usable
    if intact.sum() < max(int(min_flank_rows), 2):
        raise ValueError("too few usable rows outside H = gap (+) margin to calibrate the ridge: abstain")
    prof = estimate_ridge_profile(x, None, intact, band_half)
    cols = np.flatnonzero(prof["weight"] > 0)
    share = float(attenuation) * prof["weight"][cols]
    v_in = prof["variance"][cols]
    target = np.maximum(v_in + share * (prof["background_variance"] - v_in), 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        gain = np.where(v_in > 0, np.sqrt(target / v_in), 1.0)
    extra = np.zeros(len(cols))
    if rng is not None:
        extra = np.sqrt(np.clip(target - v_in, 0.0, None))
        gain = np.minimum(gain, 1.0)
    gap = slice(start, start + length)
    block = x[gap][:, cols]
    new = block - float(attenuation) * prof["ridge"][cols] + (gain - 1.0) * (block - prof["mean"][cols])
    if rng is not None and extra.any():
        new = new + extra * rng.standard_normal(new.shape)
    out[gap, cols[0]:cols[-1] + 1] = new
    return out


# ====================================================================== detectability


def compute_d_prime(scores_break, scores_intact) -> float:
    """``(mean_b - mean_i) / sqrt(0.5 * (var_b + var_i))`` over the finite scores (sample variances).

    ``NaN`` when either group has fewer than two finite scores. With zero pooled variance the result is 0 for equal
    means and ``+/- 1000`` otherwise; every result is clipped to ``[-1000, 1000]``.
    """
    b = np.asarray(scores_break, dtype=np.float64).ravel()
    i = np.asarray(scores_intact, dtype=np.float64).ravel()
    b, i = b[np.isfinite(b)], i[np.isfinite(i)]
    if len(b) < 2 or len(i) < 2:
        return math.nan
    diff = float(b.mean() - i.mean())
    pooled = 0.5 * (float(b.var(ddof=1)) + float(i.var(ddof=1)))
    if not pooled > 0:
        return 0.0 if diff == 0 else math.copysign(D_PRIME_CAP, diff)
    return float(min(max(diff / math.sqrt(pooled), -D_PRIME_CAP), D_PRIME_CAP))


def compute_auc(scores_positive, scores_negative) -> float:
    """Probability that a positive score exceeds a negative one (ties count half); ``NaN`` for an empty group."""
    p = np.asarray(scores_positive, dtype=np.float64).ravel()
    q = np.asarray(scores_negative, dtype=np.float64).ravel()
    p, q = p[np.isfinite(p)], q[np.isfinite(q)]
    if not len(p) or not len(q):
        return math.nan
    ranks = rankdata(np.concatenate((p, q)))
    return float((ranks[:len(p)].sum() - len(p) * (len(p) + 1) / 2.0) / (len(p) * len(q)))


def empirical_threshold(scores, alpha: float = INTACT_MAX) -> dict:
    """Split-conformal ``(1 - alpha)`` threshold of intact calibration scores (a call is ``score > threshold``).

    The threshold is the ``ceil((n + 1)(1 - alpha))``-th smallest finite score, which bounds the false-call rate
    of an exchangeable intact unit by ``alpha``. When ``n`` is too small for that rank (``n < 99`` at 1%) the
    largest score is returned and ``resolvable`` is False (an observed screen only).
    """
    if not 0.0 < float(alpha) < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    s = np.sort(np.asarray(scores, dtype=np.float64).ravel())
    s = s[np.isfinite(s)]
    n = len(s)
    if n == 0:
        return {"threshold": math.inf, "n_c": 0, "rank": 0, "resolvable": False, "alpha_min": 1.0}
    rank = int(math.ceil(round((n + 1) * (1.0 - float(alpha)), 9)))
    resolvable = rank <= n
    return {"threshold": float(s[min(rank, n) - 1]), "n_c": n, "rank": rank, "resolvable": bool(resolvable),
            "alpha_min": 1.0 / (n + 1)}


def compute_detectability_curve(intact_ribbons, lengths=DEFAULT_LENGTHS, alpha: float = INTACT_MAX, scorer=None,
                                sham_ribbons=None, seed: int = 119, *, flank: int = FLANK_V2,
                                attenuation: float = 1.0, calibration_fraction: float = 0.5) -> dict:
    """``S(L)``, ``d'(L)`` and the false-call rates of a block scorer on intact block ribbons.

    The intact blocks (a stack ``[K, N, W]`` or a list of block ribbons) are split once, with a generator seeded by
    ``seed``, into a calibration part (``calibration_fraction``) and an evaluation part. The threshold is the
    split-conformal ``(1 - alpha)`` quantile of the calibration scores (``empirical_threshold``). On every
    evaluation block and for every ``L`` a synthetic break of ``L`` rows is injected at a random start inside the
    core (``inject_synthetic_break``) and scored with ``scorer(ribbon) -> float`` (default: ``T_scan`` of
    ``glrt_scan_block`` with the same ``flank``; larger = more break-like).

    A gap of ``L`` rows is compared with the rows outside ``gap (+) 24``. In the standard block (``flank = 32``,
    192 core rows) a 192-row gap therefore leaves ``2 * 8`` baseline rows, and its ``d'`` is limited by that
    baseline, not by ``L``: ``S(L)`` rises with ``L`` only as long as the baseline is not the shorter side.

    Returns ``threshold``, ``conformal`` (rank bookkeeping and the ``n_c >= 99`` status), ``fpr_intact`` (share of
    evaluation intact blocks above the threshold), ``fpr_sham`` (same for ``sham_ribbons``, else ``None``) and,
    keyed by ``L``: ``S`` (detection rate), ``d_prime`` (break against evaluation intact scores),
    ``auc_vs_intact``, ``auc_vs_sham`` (``None`` without shams) and ``n_injections``. Blocks whose score is not
    finite are dropped from every rate and counted in ``n_dropped``.
    """
    if scorer is None:
        def scorer(ribbon):
            return glrt_scan_block(ribbon, flank=flank)["T_scan"]
    blocks = [np.asarray(r, dtype=np.float64) for r in intact_ribbons]
    if len(blocks) < 4:
        raise ValueError("at least four intact block ribbons are needed")
    if not 0.0 < float(calibration_fraction) < 1.0:
        raise ValueError("calibration_fraction must lie in (0, 1)")
    lengths = tuple(int(v) for v in lengths)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(blocks))
    n_cal = min(max(int(round(calibration_fraction * len(blocks))), 2), len(blocks) - 2)
    cal_ids, eval_ids = order[:n_cal], order[n_cal:]
    cal_scores = np.array([scorer(blocks[i]) for i in cal_ids], dtype=np.float64)
    eval_scores = np.array([scorer(blocks[i]) for i in eval_ids], dtype=np.float64)
    thr = empirical_threshold(cal_scores, alpha)
    threshold = thr["threshold"]
    eval_ok = np.isfinite(eval_scores)
    dropped = int((~np.isfinite(cal_scores)).sum() + (~eval_ok).sum())

    def rate(scores):
        s = np.asarray(scores, dtype=np.float64)
        s = s[np.isfinite(s)]
        return float((s > threshold).mean()) if len(s) else math.nan

    sham_scores = None
    if sham_ribbons is not None:
        sham_scores = np.array([scorer(np.asarray(r, dtype=np.float64)) for r in sham_ribbons], dtype=np.float64)
        dropped += int((~np.isfinite(sham_scores)).sum())
    out = {"lengths": lengths, "alpha": float(alpha), "seed": int(seed), "threshold": threshold,
           "conformal": dict(thr, status=S.conformal_status(thr["n_c"])["status"]),
           "n_calibration": int(thr["n_c"]), "n_eval": int(eval_ok.sum()),
           "fpr_intact": rate(eval_scores), "fpr_sham": None if sham_scores is None else rate(sham_scores),
           "n_sham": None if sham_scores is None else int(np.isfinite(sham_scores).sum()),
           "S": {}, "d_prime": {}, "auc_vs_intact": {}, "auc_vs_sham": {}, "n_injections": {}}
    for length in lengths:
        scores = []
        for i in eval_ids:
            block = blocks[i]
            room = block.shape[0] - 2 * flank - length
            if room < 0:
                continue
            start = flank + int(rng.integers(0, room + 1))
            try:
                scores.append(scorer(inject_synthetic_break(block, start, length, attenuation)))
            except ValueError:                                # no usable intact row to calibrate the ridge
                scores.append(math.nan)
        scores = np.asarray(scores, dtype=np.float64)
        dropped += int((~np.isfinite(scores)).sum())
        out["S"][length] = rate(scores)
        out["d_prime"][length] = compute_d_prime(scores, eval_scores)
        out["auc_vs_intact"][length] = compute_auc(scores, eval_scores)
        out["auc_vs_sham"][length] = None if sham_scores is None else compute_auc(scores, sham_scores)
        out["n_injections"][length] = int(np.isfinite(scores).sum())
    out["n_dropped"] = dropped
    return out


# ====================================================================== G1 / G1a triage


def _by_rows(table, rows):
    """Value of ``table`` for a row count given as an ``int`` or ``str`` key; ``None`` if absent."""
    if not isinstance(table, Mapping):
        return None
    return table.get(rows, table.get(str(rows)))


def _criterion(value, threshold, kind: str, required: bool = True) -> dict:
    number = S._num(value)
    ok = (number >= threshold) if kind == ">=" else (number <= threshold)
    return {"value": None if math.isnan(number) else number, "threshold": threshold, "rule": kind,
            "required": bool(required), "ok": bool(ok)}


REG_MEDIAN_MAX_PX, REG_P90_MAX_PX, REG_MIN_ARCS, REG_MIN_MAPS = 2.0, 5.0, 30, 4
INTEGRITY_ZERO_COUNTS = ("searchmap_leaks", "overlap_leaks", "border_chords")


def _count(value):
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def integrity_gate(integrity) -> dict:
    """Rule 1 of ``G1``: every sub-criterion must be measured and met (a missing value fails).

    ``integrity`` holds ``coordinate_roundtrip_max_px`` (``<= 0.5``), the integer counts ``searchmap_leaks``,
    ``overlap_leaks`` and ``border_chords`` (each exactly 0) and ``lwo_invariance`` with ``n_checked >= 1`` and
    ``n_failed == 0`` (the end-to-end bit-identity check). Returns ``{"ok": bool, "checks": {...}}``.
    """
    data = integrity if isinstance(integrity, Mapping) else {}
    checks = {"coordinate_roundtrip_max_px": _criterion(data.get("coordinate_roundtrip_max_px"), ROUNDTRIP_MAX_PX,
                                                        "<=")}
    for key in INTEGRITY_ZERO_COUNTS:
        value = _count(data.get(key))
        checks[key] = {"value": value, "threshold": 0, "rule": "==", "required": True, "ok": value == 0}
    lwo = data.get("lwo_invariance") if isinstance(data.get("lwo_invariance"), Mapping) else {}
    checked, failed = _count(lwo.get("n_checked")), _count(lwo.get("n_failed"))
    checks["lwo_invariance_bit_identical"] = {
        "n_checked": checked, "n_failed": failed, "required": True,
        "ok": bool(checked is not None and checked >= 1 and failed == 0)}
    return {"ok": all(c["ok"] for c in checks.values()), "checks": checks}


def registration_gate(registration) -> dict:
    """Rule 3 of ``G1``: withheld-landmark residual median ``<= 2 px`` and P90 ``<= 5 px`` on ``>= 30`` paired
    arcs over ``>= 4`` tune maps. Without measured withheld landmarks the rule is not met
    (``INCOMPLETE_NO_WITHHELD_LANDMARKS``): a registration residual against the montage prior is no substitute."""
    data = registration if isinstance(registration, Mapping) else {}
    measured = data.get("withheld_landmarks_measured") is True
    arcs, maps = _count(data.get("n_paired_arcs")), _count(data.get("n_maps"))
    checks = {"withheld_landmarks_measured": {"value": measured, "required": True, "ok": measured},
              "residual_median_px": _criterion(data.get("residual_median_px"), REG_MEDIAN_MAX_PX, "<="),
              "residual_p90_px": _criterion(data.get("residual_p90_px"), REG_P90_MAX_PX, "<="),
              "n_paired_arcs": {"value": arcs, "threshold": REG_MIN_ARCS, "rule": ">=", "required": True,
                                "ok": bool(arcs is not None and arcs >= REG_MIN_ARCS)},
              "n_maps": {"value": maps, "threshold": REG_MIN_MAPS, "rule": ">=", "required": True,
                         "ok": bool(maps is not None and maps >= REG_MIN_MAPS)}}
    ok = all(c["ok"] for c in checks.values())
    status = "PASS" if ok else ("FAILED" if measured else "INCOMPLETE_NO_WITHHELD_LANDMARKS")
    return {"ok": ok, "status": status, "checks": checks}


def evaluate_g1_g1a(d_analytic, *, integrity=None, arc_retention=None, registration=None, d_fused=None,
                    diagnostics=None, g1a_rows=G1A_ROWS) -> dict:
    """The frozen ``G1`` / ``G1a`` decision, in strict order, with nothing added and nothing collapsed.

    1. Integrity (``integrity_gate``); not met -> ``INVALID_EVALUATOR``.
    2. Geometry support: ``arc_retention[m]``, the share of the eligible annotated arc length that is retained,
       must be ``>= 0.50`` for both membranes; not met -> ``GREP``.
    3. Registration (``registration_gate``); not met -> single view only (fusion / IUT stay off), then rule 4.
    4. ``G1a`` per membrane on ``D_m(L)``, the analytic ``theta_flank / SE`` score in ``d_analytic[m][L]`` (the
       larger of it and ``d_fused[m][L]`` only when rule 3 is met): ``D_m(192) < 2.58`` -> ``RETIRED_G1A``; elif
       ``D_m(96) < 2.58`` -> ``M2_COARSE``; elif ``D_m(192) < 3.28`` -> ``M2_MARGINAL``; else ``M2_FULL``. Both
       retired -> ``SKIPP``, else ``M2_PROCEED``.

    ``decision`` is one of ``INVALID_EVALUATOR``, ``GREP``, ``SKIPP`` and ``M2_PROCEED``, exactly as routed by
    ``schema.eval_g1``. A missing or non-finite number counts as below its threshold. ``diagnostics`` (for example
    the injected ``S(L)``, the empirical ``d'``, false-call rates and ``n_c`` against 99) is copied into the result
    for the report and never enters the decision. The 144-row column of ``D_m`` is reported only. When rule 3 is
    met but no finite ``d_fused`` is supplied, ``D_m`` is the single-view score (``fused_d_prime_supplied`` is
    ``False``); ``single_view_only`` then stays ``False`` because it records the outcome of rule 3 alone.
    """
    rows = tuple(int(r) for r in g1a_rows)
    table = d_analytic if isinstance(d_analytic, Mapping) else {}
    fused_table = d_fused if isinstance(d_fused, Mapping) else {}
    rule1 = integrity_gate(integrity)
    retention = arc_retention if isinstance(arc_retention, Mapping) else {}
    rule2_checks = {name: _criterion(S._fraction(retention.get(name)), ARC_RETENTION_MIN, ">=")
                    for name in ("IM", "OM")}
    rule2_ok = all(c["ok"] for c in rule2_checks.values())
    rule3 = registration_gate(registration)
    metrics, d_m = {}, {}
    for name in ("IM", "OM"):
        single = {r: S._num(_by_rows(table.get(name), r)) for r in rows}
        fused = {r: S._num(_by_rows(fused_table.get(name), r)) for r in rows}
        metrics[name] = {f"d_{kind}_{r}": value[r] for kind, value in (("single", single), ("fused", fused))
                         for r in rows}
        d_m[name] = {r: S._d_m(metrics[name], r, not rule3["ok"]) for r in rows}
    fused_supplied = any(not math.isnan(metrics[name][f"d_fused_{r}"]) for name in ("IM", "OM") for r in rows)
    route = S.eval_g1(rule1["ok"], rule2_ok, rule3["ok"], metrics["IM"], metrics["OM"])
    decision = route["route"]
    reached = decision in ("SKIPP", "M2_PROCEED")
    rule4 = None
    if reached:
        rule4 = {}
        for name in ("IM", "OM"):
            checks = {f"D_{r}_ge_{D_PRIME_SINGLE}": _criterion(d_m[name][r], D_PRIME_SINGLE, ">=", required=r != 144)
                      for r in rows}
            checks[f"D_{max(rows)}_ge_{D_PRIME_SCAN}"] = _criterion(d_m[name][max(rows)], D_PRIME_SCAN, ">=")
            rule4[name] = {"D_m": {r: None if math.isnan(v) else v for r, v in d_m[name].items()},
                           "status": route["membranes"][name], "checks": checks}
    failed = []
    if not rule1["ok"]:
        failed += [f"rule1:{key}" for key, c in rule1["checks"].items() if not c["ok"]]
    elif not rule2_ok:
        failed += [f"rule2:{name}" for name, c in rule2_checks.items() if not c["ok"]]
    elif decision == "SKIPP":
        failed += [f"rule4:{name}:D_192" for name in ("IM", "OM")]
    return {"decision": decision, "schema_route": decision,
            "rule1_integrity": rule1,
            "rule2_arc_retention": {"ok": rule2_ok, "checks": rule2_checks, "evaluated": rule1["ok"]},
            "rule3_registration": dict(rule3, evaluated=rule1["ok"] and rule2_ok),
            "rule4_g1a": rule4, "membrane_status": route["membranes"] if reached else None,
            "membranes_open": sorted(m for m, st in route["membranes"].items() if st != "RETIRED_G1A") if reached
            else [],
            "single_view_only": route["single_view_only"], "failed": failed,
            "d_m_source": "analytic theta_flank / SE (single view" + (
                "" if not rule3["ok"] else " or fused" if fused_supplied
                else "; rule 3 met, no fused score supplied") + ")",
            "fused_d_prime_supplied": bool(fused_supplied),
            "fused_d_prime_used": bool(rule3["ok"] and fused_supplied),
            "claim_floor": "L2" if decision == "SKIPP" else None,
            "classical_floor_preserved": decision in ("SKIPP", "M2_PROCEED"),
            "glrt_retuning_allowed": decision == "M2_PROCEED",
            "diagnostics_not_gating": diagnostics if isinstance(diagnostics, Mapping) else {},
            "thresholds": {"d_prime_single": D_PRIME_SINGLE, "d_prime_scan": D_PRIME_SCAN,
                           "roundtrip_max_px": ROUNDTRIP_MAX_PX, "arc_retention_min": ARC_RETENTION_MIN,
                           "reg_median_max_px": REG_MEDIAN_MAX_PX, "reg_p90_max_px": REG_P90_MAX_PX,
                           "reg_min_arcs": REG_MIN_ARCS, "reg_min_maps": REG_MIN_MAPS, "g1a_rows": list(rows),
                           "block_px": BLOCK_PX, "conformal_min_n_c_reported_only": CONFORMAL_MIN_NC,
                           "s_min_reported_only": S_MIN}}
