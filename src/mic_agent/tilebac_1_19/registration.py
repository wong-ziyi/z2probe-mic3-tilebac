# Copyright (c) 2026 Okayama University
# SPDX-License-Identifier: MIT
"""RD19-M1 overlap registration: tune-only overlap table, sub-pixel phase correlation and ribbon-level checks.

Conventions. Images are ``image[y, x]`` in the native tile frame of ``geometry``. A translation ``(dx, dy)`` returned
by ``phase_correlate_2d(img_a, img_b)`` means ``img_b[y, x] = img_a[y - dy, x - dx]``: the content of ``img_a`` shows
up in ``img_b`` displaced by ``(+dx, +dy)``.

Two exposures of one physical arc are called ``T`` (the earlier tile) and ``F`` (the later tile). A shift
``(dy, dx)`` "from T to F" maps a point ``(x, y)`` of ``T`` to ``(x + dx, y + dy)`` in ``F``. The overlap table stores
``shift_b_to_a`` (a point of ``tile_b`` plus the shift is the same point in ``tile_a``); ``OverlapPair.shift_t_to_f_yx``
converts it.

Partition lock. ``load_tune_overlaps`` keeps a row only if its SearchMap is a tune SearchMap with ``dev_fold`` 0 or 1
and asserts that nothing else was retained. No image is opened in this module: the callers hand in arrays (or memory
maps obtained through ``geometry.TuneIndex.load_tile``).

``MF-02`` guards. A registration is accepted only if at most 10% of the compared ribbon samples are non-finite and
at least 85% of the rows are finite in both views, next to the peak and correlation checks.

Withheld landmarks (``G1`` rule 3). ``measure_withheld_landmark_residual`` splits the rows of one overlap arc into
estimation rows, buffer rows and withheld landmark rows, estimates the translation from the estimation pixels alone
and measures, with an independent local phase correlation, where each withheld landmark patch really sits. The
residual is the distance between the two. ``aggregate_withheld_residuals`` compares the arcs with the frozen rule
(median ``<= 2 px``, P90 ``<= 5 px``, ``>= 30`` arcs, ``>= 4`` maps) and changes none of these numbers.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.spatial import cKDTree

from . import geometry, isolation
from .schema import FLANK_V2, LOCKED_IDS, MARGIN_B_V2, MF02_MAX_NAN, PIXEL_NM, SEALED_IDS, TUNE_IDS

OVERLAP_FILE = geometry.INDEX_FILES["overlaps"]
MIN_VALID_FRACTION = geometry.MIN_VALID_FRACTION
MIN_CROP_PX = 32

# ====================================================================== tune-only overlap table


@dataclass(frozen=True)
class OverlapPair:
    """One row of the overlap table: two tiles of one tune SearchMap that image a common strip."""
    searchmap: str
    media: str
    dev_fold: int
    tile_a: str
    tile_b: str
    earlier_tile: str
    later_tile: str
    overlap_w_px: int
    overlap_h_px: int
    shift_b_to_a_dx: float
    shift_b_to_a_dy: float
    ncc_montage_init: float
    ncc_refined: float

    @property
    def shift_t_to_f_yx(self) -> tuple:
        """``(dy, dx)`` that maps a point of the earlier tile (``T``) into the later tile (``F``)."""
        sign = -1.0 if self.earlier_tile == self.tile_a else 1.0
        return (sign * self.shift_b_to_a_dy, sign * self.shift_b_to_a_dx)


def _number(text, default=math.nan) -> float:
    try:
        return float(text)
    except (TypeError, ValueError):
        return default


def parse_overlap_rows(rows, maps=TUNE_IDS) -> list:
    """``OverlapPair`` records of the tune rows in ``rows`` (mappings with the overlap table columns).

    Rows of other SearchMaps are dropped without being parsed further. A row of an allowed SearchMap that carries a
    ``dev_fold`` outside 0-1, and any request for a non-tune SearchMap, raises ``PermissionError``.
    """
    allowed = frozenset(maps)
    if not allowed <= TUNE_IDS or allowed & (LOCKED_IDS | SEALED_IDS):
        raise PermissionError("overlap rows are loaded for tune SearchMaps only")
    out = []
    for row in rows:
        if row.get("searchmap_id") not in allowed:
            continue
        fold = int(row["dev_fold"])
        if fold not in geometry.TUNE_DEV_FOLDS:
            raise PermissionError("a tune SearchMap overlap row carries a locked dev_fold")
        if {row["earlier_tile"], row["later_tile"]} != {row["tile_a"], row["tile_b"]}:
            raise ValueError("earlier / later tiles of an overlap row are not its two tiles")
        out.append(OverlapPair(
            searchmap=row["searchmap_id"], media=row.get("media", ""), dev_fold=fold, tile_a=row["tile_a"],
            tile_b=row["tile_b"], earlier_tile=row["earlier_tile"], later_tile=row["later_tile"],
            overlap_w_px=int(float(row["overlap_w_native_px"])), overlap_h_px=int(float(row["overlap_h_native_px"])),
            shift_b_to_a_dx=float(row["shift_b_to_a_dx_native_px"]),
            shift_b_to_a_dy=float(row["shift_b_to_a_dy_native_px"]),
            ncc_montage_init=_number(row.get("ncc_montage_init")), ncc_refined=_number(row.get("ncc_refined"))))
    assert_tune_pairs(out, allowed)
    return out


def assert_tune_pairs(pairs, maps=TUNE_IDS) -> None:
    """Raise unless every pair belongs to an allowed tune SearchMap (zero locked, zero sealed)."""
    ids = {p.searchmap for p in pairs}
    if ids & (LOCKED_IDS | SEALED_IDS) or not ids <= frozenset(maps) or not ids <= TUNE_IDS:
        raise PermissionError("overlap pairs hold a non-tune SearchMap")
    if any(p.dev_fold not in geometry.TUNE_DEV_FOLDS for p in pairs):
        raise PermissionError("an overlap pair carries a locked dev_fold")


def load_tune_overlaps(source, maps=TUNE_IDS) -> list:
    """Tune overlap pairs from a data root (``index/tile_overlaps_dev.csv`` below it), a CSV path, or a loaded
    ``geometry.TuneIndex`` (whose rows are already filtered). The shared CSV also lists other SearchMaps; they are
    filtered out on load and never returned."""
    if isinstance(source, geometry.TuneIndex):
        return parse_overlap_rows(source.overlap_rows, frozenset(maps) & source.allowed_maps)
    path = Path(source)
    if path.is_dir():
        path = path / OVERLAP_FILE
    isolation.assert_not_sealed(path)
    with open(path, "r", encoding="utf-8", newline="") as handle:
        return parse_overlap_rows(csv.DictReader(handle), maps)


def find_pair(pairs, searchmap, tile_1, tile_2):
    """The pair of two named tiles (in either order), or ``None``."""
    want = {tile_1, tile_2}
    return next((p for p in pairs if p.searchmap == searchmap and {p.tile_a, p.tile_b} == want), None)


# ====================================================================== phase correlation


class PhaseCorrelation(NamedTuple):
    dx: float
    dy: float
    peak: float
    peak_snr: float
    valid_fraction: float


def _prepare(image, mask):
    """Mean-free, Hann-windowed copy with invalid samples at zero weight, and the valid mask."""
    x = np.asarray(image, dtype=np.float64)
    ok = np.isfinite(x)
    if mask is not None:
        ok &= np.asarray(mask, bool)
    if not ok.any():
        return np.zeros(x.shape), ok
    window = np.hanning(x.shape[0] + 2)[1:-1, None] * np.hanning(x.shape[1] + 2)[None, 1:-1]
    weight = window * ok
    mean = float((np.where(ok, x, 0.0) * weight).sum() / max(weight.sum(), 1e-12))
    return np.where(ok, x - mean, 0.0) * weight, ok


def _quadratic_peak(patch) -> tuple:
    """Sub-sample offset ``(dy, dx)`` of the maximum of a square ``(2r + 1)`` patch centred on the peak sample, from
    a 2-D quadratic least-squares fit (fitted to the logarithm when every value is positive, which is exact for a
    Gaussian peak). Returns ``(0, 0)`` when the fit has no maximum inside the patch."""
    z = np.asarray(patch, dtype=np.float64)
    r = (z.shape[0] - 1) // 2
    if (z > 0).all():
        z = np.log(z)
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    xx, yy = xx.ravel().astype(float), yy.ravel().astype(float)
    design = np.column_stack([np.ones(xx.size), xx, yy, xx ** 2, yy ** 2, xx * yy])
    _, bx, by, cxx, cyy, cxy = np.linalg.lstsq(design, z.ravel(), rcond=None)[0]
    det = 4.0 * cxx * cyy - cxy ** 2
    if not (cxx < 0 and cyy < 0 and det > 0):
        return 0.0, 0.0
    dx = (cxy * by - 2.0 * cyy * bx) / det
    dy = (cxy * bx - 2.0 * cxx * by) / det
    if not (abs(dx) <= r and abs(dy) <= r):
        return 0.0, 0.0
    return float(dy), float(dx)


def phase_correlate_2d(img_a, img_b, upsample_pad: int = 2, mask_a=None, mask_b=None, *, max_shift=None,
                       lowpass_sigma_px: float = 1.5, eps: float = 5.0, fit_radius_px: float = 2.0) -> PhaseCorrelation:
    """Translation ``(dx, dy)`` with ``img_b[y, x] = img_a[y - dy, x - dx]`` from the normalised cross-power spectrum.

    Both images are made mean-free and Hann-windowed (non-finite or masked samples get zero weight). The cross-power
    spectrum ``conj(F_a) F_b`` is normalised as ``R / (|R| + eps * median|R|)``: a pure phase correlation for
    ``eps = 0``, while ``eps > 0`` damps the frequencies whose modulus is at the noise floor (their phase is noise),
    which is what keeps the sub-pixel estimate stable on low-dose images. The result is weighted by a Gaussian
    low-pass (the correlation peak becomes a Gaussian of about ``lowpass_sigma_px`` pixels) and zero-padded by
    ``upsample_pad`` (Fourier interpolation of the correlation surface). The peak is searched within ``max_shift``
    pixels (the whole surface if ``None``) and refined with a 2-D quadratic least-squares fit over
    ``+/- fit_radius_px`` pixels around the peak sample.

    ``peak_snr`` is the peak height above the surface median in robust standard deviations; ``valid_fraction`` is
    the share of samples usable in both images.
    """
    a_raw, b_raw = np.asarray(img_a), np.asarray(img_b)
    if a_raw.ndim != 2 or a_raw.shape != b_raw.shape:
        raise ValueError("phase correlation needs two 2-D images of the same shape")
    pad = int(upsample_pad)
    if pad < 1:
        raise ValueError("upsample_pad must be a positive integer")
    a, ok_a = _prepare(a_raw, mask_a)
    b, ok_b = _prepare(b_raw, mask_b)
    valid_fraction = float((ok_a & ok_b).mean())
    ny, nx = a.shape
    if min(ny, nx) < 4 or not (np.any(a) and np.any(b)):
        return PhaseCorrelation(math.nan, math.nan, math.nan, 0.0, valid_fraction)
    cross = np.conj(np.fft.fft2(a)) * np.fft.fft2(b)
    modulus = np.abs(cross)
    cross = cross / (modulus + eps * float(np.median(modulus)) + 1e-300)
    fy, fx = np.fft.fftfreq(ny)[:, None], np.fft.fftfreq(nx)[None, :]
    cross = cross * np.exp(-2.0 * (math.pi * lowpass_sigma_px) ** 2 * (fy ** 2 + fx ** 2))
    if pad > 1:
        big = np.zeros((pad * ny, pad * nx), complex)
        y0, x0 = (pad * ny - ny) // 2, (pad * nx - nx) // 2
        big[y0:y0 + ny, x0:x0 + nx] = np.fft.fftshift(cross)
        cross = np.fft.ifftshift(big)
    surface = np.fft.ifft2(cross).real * pad * pad
    my, mx = surface.shape
    sy = np.fft.fftfreq(my) * my / pad            # shift in input pixels of every surface row / column
    sx = np.fft.fftfreq(mx) * mx / pad
    search = surface
    if max_shift is not None:
        inside = (np.abs(sy)[:, None] <= max_shift) & (np.abs(sx)[None, :] <= max_shift)
        search = np.where(inside, surface, -np.inf)
    iy, ix = np.unravel_index(int(np.argmax(search)), surface.shape)
    r = max(1, int(round(fit_radius_px * pad)))
    patch = surface[np.ix_((iy + np.arange(-r, r + 1)) % my, (ix + np.arange(-r, r + 1)) % mx)]
    ddy, ddx = _quadratic_peak(patch)
    median = float(np.median(surface))
    spread = 1.4826 * float(np.median(np.abs(surface - median)))
    peak = float(surface[iy, ix])
    snr = (peak - median) / spread if spread > 0 else 0.0
    return PhaseCorrelation(float(sx[ix] + ddx / pad), float(sy[iy] + ddy / pad), peak, float(snr), valid_fraction)


# ====================================================================== ribbon-level registration of two views


class RibbonRegistration(NamedTuple):
    """Result of ``register_overlap_ribbons``. The first seven fields are the contract tuple; the shift maps a
    point of ``T`` to ``(x + dx_refined, y + dy_refined)`` in ``F``."""
    dx_refined: float
    dy_refined: float
    ncc_before: float
    ncc_after: float
    peak_snr: float
    valid_fraction: float
    accepted: bool
    nan_fraction: float = math.nan
    residual_px: float = math.nan
    reason: str = ""


def ribbon_ncc(ribbon_a, ribbon_b, bin_rows: int = 16) -> float:
    """Pearson correlation of two ribbons after averaging ``bin_rows`` consecutive rows (finite samples only) and
    removing every binned row's mean, so that the transverse profile, not the row level, is compared."""
    a, b = np.asarray(ribbon_a, float), np.asarray(ribbon_b, float)
    if a.shape != b.shape or a.ndim != 2:
        raise ValueError("ribbons must share one 2-D shape")
    both = np.isfinite(a) & np.isfinite(b)
    n = (a.shape[0] // bin_rows) * bin_rows if a.shape[0] >= bin_rows else 0
    if n == 0:
        bin_rows, n = max(1, a.shape[0]), a.shape[0]
    shape = (n // bin_rows, bin_rows, a.shape[1])
    weight = both[:n].reshape(shape).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        pa = np.where(both[:n], a[:n], 0.0).reshape(shape).sum(axis=1) / weight
        pb = np.where(both[:n], b[:n], 0.0).reshape(shape).sum(axis=1) / weight
    ok = weight > 0
    count = ok.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        pa = pa - np.where(ok, pa, 0.0).sum(axis=1, keepdims=True) / count
        pb = pb - np.where(ok, pb, 0.0).sum(axis=1, keepdims=True) / count
    ok &= np.isfinite(pa) & np.isfinite(pb)
    if ok.sum() < 8:
        return math.nan
    va, vb = pa[ok], pb[ok]
    denom = math.sqrt(float(va @ va) * float(vb @ vb))
    return float(va @ vb) / denom if denom > 0 else math.nan


def _common_window(img_t, img_f, xy, shift_xy_int, pad: int):
    """``(x0, y0, x1, y1)`` in ``T`` of the window around the curve that both tiles hold at the integer prior
    shift, or ``None`` when it is smaller than ``MIN_CROP_PX`` on a side."""
    sx, sy = shift_xy_int
    x0, y0 = int(math.floor(xy[:, 0].min())) - pad, int(math.floor(xy[:, 1].min())) - pad
    x1, y1 = int(math.ceil(xy[:, 0].max())) + pad + 1, int(math.ceil(xy[:, 1].max())) + pad + 1
    x0, y0 = max(x0, 0, -sx), max(y0, 0, -sy)
    x1 = min(x1, img_t.shape[1], img_f.shape[1] - sx)
    y1 = min(y1, img_t.shape[0], img_f.shape[0] - sy)
    if x1 - x0 < MIN_CROP_PX or y1 - y0 < MIN_CROP_PX:
        return None
    return x0, y0, x1, y1


def _common_crops(img_t, img_f, xy, shift_xy_int, pad: int):
    """Equal-size crops of ``T`` around the curve and of ``F`` at the integer prior shift (clipped to both tiles)."""
    window = _common_window(img_t, img_f, xy, shift_xy_int, pad)
    if window is None:
        return None, None
    sx, sy = shift_xy_int
    x0, y0, x1, y1 = window
    crop_t = np.array(img_t[y0:y1, x0:x1], dtype=np.float64)
    crop_f = np.array(img_f[y0 + sy:y1 + sy, x0 + sx:x1 + sx], dtype=np.float64)
    return crop_t, crop_f


def _view(image, xy, normal, half_width):
    zero = np.zeros(len(xy))
    return geometry.lwo_crop_stack(image, xy, normal, zero, half_width=half_width).core("OM")


def register_overlap_ribbons(img_t, img_f, prior_shift_yx, curve_pts, *, normal=None, closed: bool = False,
                             half_width: int = MARGIN_B_V2, pad: int = 48, max_shift: float = 8.0,
                             upsample_pad: int = 2, lowpass_sigma_px: float = 2.0, min_peak_snr: float = 5.0,
                             max_nan: float = MF02_MAX_NAN, min_valid: float = MIN_VALID_FRACTION,
                             ncc_tolerance: float = 0.02, ncc_bin_rows: int = 16) -> RibbonRegistration:
    """Refine the translation between the earlier view ``img_t`` and the later view ``img_f`` around one arc.

    ``curve_pts`` is the arc ``(x, y)`` at unit spacing in ``T`` coordinates and ``prior_shift_yx = (dy, dx)`` the
    prior shift from ``T`` to ``F`` (for example ``OverlapPair.shift_t_to_f_yx``). The residual translation is
    measured by ``phase_correlate_2d`` on equal crops around the arc (``F`` cropped at the rounded prior shift, the
    search limited to ``max_shift`` px). Both views are then resampled with ``geometry.lwo_crop_stack`` along the arc
    and its normals, with the prior and with the refined shift, to give ``ncc_before`` and ``ncc_after``.

    ``accepted`` requires all of: at most ``max_nan`` non-finite ribbon samples, at least ``min_valid`` rows finite
    in both views (``MF-02``), ``peak_snr >= min_peak_snr``, a finite ``ncc_after > 0`` and
    ``ncc_after >= ncc_before - ncc_tolerance``. ``reason`` names the first failed check.
    """
    xy = np.asarray(curve_pts, dtype=np.float64)
    if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 8:
        raise ValueError("curve_pts must be [N >= 8, 2] points (x, y)")
    normal = geometry.outward_normals(xy, closed) if normal is None else np.asarray(normal, float)
    dy0, dx0 = float(prior_shift_yx[0]), float(prior_shift_yx[1])
    sx, sy = int(round(dx0)), int(round(dy0))
    prior = np.array([dx0, dy0])

    ribbon_t = _view(img_t, xy, normal, half_width)
    before = _view(img_f, xy + prior, normal, half_width)
    ncc_before = ribbon_ncc(ribbon_t, before, ncc_bin_rows)

    def reject(reason, ribbon_f=before, dx=dx0, dy=dy0, ncc_after=math.nan, snr=0.0, residual=math.nan):
        both = np.isfinite(ribbon_t) & np.isfinite(ribbon_f)
        return RibbonRegistration(dx, dy, ncc_before, ncc_after, snr, float(both.all(axis=1).mean()), False,
                                  float(1.0 - both.mean()), residual, reason)

    crop_t, crop_f = _common_crops(img_t, img_f, xy, (sx, sy), int(pad))
    if crop_t is None:
        return reject("NO_COMMON_CROP")
    pc = phase_correlate_2d(crop_t, crop_f, upsample_pad, max_shift=max_shift, lowpass_sigma_px=lowpass_sigma_px)
    if not (math.isfinite(pc.dx) and math.isfinite(pc.dy)):
        return reject("NO_PEAK")
    dx, dy = sx + pc.dx, sy + pc.dy
    residual = float(math.hypot(dx - dx0, dy - dy0))
    after = _view(img_f, xy + np.array([dx, dy]), normal, half_width)
    ncc_after = ribbon_ncc(ribbon_t, after, ncc_bin_rows)
    both = np.isfinite(ribbon_t) & np.isfinite(after)
    nan_fraction, valid_fraction = float(1.0 - both.mean()), float(both.all(axis=1).mean())
    if not nan_fraction <= max_nan:
        reason = "MF02_NAN_FRACTION"
    elif not valid_fraction >= min_valid:
        reason = "MF02_VALID_ROWS"
    elif not pc.peak_snr >= min_peak_snr:
        reason = "LOW_PEAK_SNR"
    elif not (math.isfinite(ncc_after) and ncc_after > 0.0):
        reason = "NO_POSITIVE_NCC"
    elif math.isfinite(ncc_before) and not ncc_after >= ncc_before - ncc_tolerance:
        reason = "NCC_NOT_RETAINED"
    else:
        reason = ""
    return RibbonRegistration(float(dx), float(dy), ncc_before, ncc_after, float(pc.peak_snr), valid_fraction,
                              reason == "", nan_fraction, residual, reason)


def register_block_views(img_t, img_f, pair_or_shift_yx, xy, normal, rows=None, **kwargs) -> RibbonRegistration:
    """``register_overlap_ribbons`` for the ``rows`` (a slice or an index array, default all) of one cell contour.

    ``xy`` / ``normal`` are the contour and its normals in the coordinates of the earlier tile ``T``;
    ``pair_or_shift_yx`` is an ``OverlapPair`` (its ``T`` to ``F`` shift is used) or a ``(dy, dx)`` tuple.
    """
    shift = pair_or_shift_yx.shift_t_to_f_yx if isinstance(pair_or_shift_yx, OverlapPair) else pair_or_shift_yx
    rows = slice(None) if rows is None else rows
    return register_overlap_ribbons(img_t, img_f, shift, np.asarray(xy, float)[rows], closed=False,
                                    normal=np.asarray(normal, float)[rows], **kwargs)


# ====================================================================== withheld landmarks (G1 rule 3)

REG_MEDIAN_MAX_PX, REG_P90_MAX_PX, REG_MIN_ARCS, REG_MIN_MAPS = 2.0, 5.0, 30, 4       # frozen rule 3 (as in glrt)
LANDMARK_ROWS = FLANK_V2                   # 32 rows (68 nm) of the arc are withheld per landmark
LANDMARK_BUFFER_ROWS = MARGIN_B_V2         # 24 rows / px between every landmark and the estimation region
LANDMARK_BAND_PX = 48                      # pixels up to this distance from the arc take part (as ``pad`` above)
LANDMARK_MIN_PIXELS = MIN_CROP_PX * MIN_CROP_PX
LANDMARK_BACKGROUND_SIGMA_PX = 8.0
LANDMARK_MIN_ARC_ROWS = 96
LANDMARK_SEARCH_PAD_PX = 3                  # F is read this far beyond max_shift around a T patch
WITHHELD_RESIDUAL_DEFINITION = (
    "per overlap arc: |(dx, dy) of an independent local phase correlation on a withheld landmark patch (32 arc "
    "rows, +/- 48 px band) minus (dx_est, dy_est) estimated by phase correlation on the estimation pixels only|; "
    "estimation and withheld pixels are disjoint in both views: at least 24 px apart in view T, and their view F "
    "search regions (the T pixels grown by ceil(max_shift) + LANDMARK_SEARCH_PAD_PX = 11 px) at least 2 px apart; "
    "an arc with several landmarks reports the median over its landmarks; no landmark is dropped for a low "
    "correlation peak")


def landmark_layout(n_rows: int, landmark_rows: int = LANDMARK_ROWS, buffer_rows: int = LANDMARK_BUFFER_ROWS) -> dict:
    """Deterministic split of the ``n_rows`` rows of one arc, fixed by its length alone (no pixel is read).

    One landmark of ``landmark_rows`` rows at the far end for ``n_rows < 192``, one at each end below 288 rows,
    and both ends plus the middle from 288 rows on. ``estimation`` are the rows more than ``buffer_rows`` rows
    away from every landmark, ``buffer`` the rows in between. The three masks are pairwise disjoint and cover the
    arc. Raises ``ValueError`` below ``LANDMARK_MIN_ARC_ROWS`` rows (no estimation rows would be left)."""
    n, w, b = int(n_rows), int(landmark_rows), int(buffer_rows)
    if w < 1 or b < 1:
        raise ValueError("landmark_rows and buffer_rows must be positive")
    if n < max(LANDMARK_MIN_ARC_ROWS, w + b + 1):
        raise ValueError("the arc is too short for a withheld landmark and an estimation region")
    spans = [(n - w, n)]
    if n >= 192:
        spans.insert(0, (0, w))
    if n >= 288:
        spans.insert(1, ((n - w) // 2, (n - w) // 2 + w))
    row = np.arange(n)
    withheld = np.zeros(n, bool)
    near = np.zeros(n, bool)
    for a, e in spans:
        withheld |= (row >= a) & (row < e)
        near |= (row >= a - b) & (row < e + b)
    return {"landmarks": spans, "withheld": withheld, "buffer": near & ~withheld, "estimation": ~near}


def _masked_highpass(crop, mask, sigma: float):
    """``crop`` minus its Gaussian background inside ``mask``, zero outside. The background is the normalised
    convolution of the masked samples, so no pixel outside ``mask`` contributes to any output value."""
    weight = gaussian_filter(mask.astype(np.float64), sigma, mode="constant")
    smooth = gaussian_filter(np.where(mask, crop, 0.0), sigma, mode="constant")
    with np.errstate(invalid="ignore", divide="ignore"):
        background = smooth / weight
    return np.where(mask, crop - background, 0.0)


def _masked_shift(crop_t, crop_f, mask, *, max_shift, upsample_pad, lowpass_sigma_px, background_sigma_px):
    """Displacement of the ``T`` pixels of ``mask`` inside ``F``, by phase correlation.

    ``T`` is read on ``mask`` only and ``F`` on ``mask`` grown by ``ceil(max_shift) + LANDMARK_SEARCH_PAD_PX`` px
    (``_search_region``), so the content of the patch is still inside the ``F`` region after any admissible
    shift. An identical mask on both crops would correlate with itself at zero shift and pull the estimate
    towards the rounded prior; a wider ``F`` region does not."""
    mask = mask & np.isfinite(crop_t)
    if int(mask.sum()) < LANDMARK_MIN_PIXELS:
        return None, int(mask.sum())
    wide = _search_region(mask, max_shift) & np.isfinite(crop_f)
    a = _masked_highpass(crop_t, mask, background_sigma_px)
    b = _masked_highpass(crop_f, wide, background_sigma_px)
    pc = phase_correlate_2d(a, b, upsample_pad, mask, wide, max_shift=max_shift, lowpass_sigma_px=lowpass_sigma_px)
    return (pc if math.isfinite(pc.dx) and math.isfinite(pc.dy) else None), int(mask.sum())


def _search_region(mask, max_shift) -> np.ndarray:
    """``mask`` grown by ``ceil(max_shift) + LANDMARK_SEARCH_PAD_PX`` px (Euclidean): the ``F`` pixels one patch reads."""
    if not mask.any():
        return mask.copy()
    return distance_transform_edt(~mask) <= float(math.ceil(max_shift) + LANDMARK_SEARCH_PAD_PX)


def measure_withheld_landmark_residual(img_t, img_f, prior_shift_yx, curve_pts, *, rows=None,
                                       landmark_rows: int = LANDMARK_ROWS, buffer_rows: int = LANDMARK_BUFFER_ROWS,
                                       band_px: int = LANDMARK_BAND_PX, max_shift: float = 8.0,
                                       upsample_pad: int = 2, lowpass_sigma_px: float = 2.0,
                                       background_sigma_px: float = LANDMARK_BACKGROUND_SIGMA_PX,
                                       pixel_nm: float = PIXEL_NM) -> dict:
    """Withheld-landmark registration residual of one overlap arc seen in the earlier tile ``T`` and the later ``F``.

    ``curve_pts`` is the arc ``(x, y)`` at unit spacing in ``T`` (``rows`` selects a slice or index array of it) and
    ``prior_shift_yx = (dy, dx)`` the prior ``T`` to ``F`` shift, used only to cut equal crops at its rounded
    value. Nothing else is read from the prior.

    Leak-free split. ``landmark_layout`` fixes estimation, buffer and withheld rows from the arc length. Every
    pixel of the ``T`` crop within ``band_px`` of the arc belongs to its nearest arc row; ``withheld[j]`` are the
    pixels of landmark ``j`` and the estimation pixels are those of the estimation rows that are also at least
    ``buffer_rows`` px away from every withheld pixel in the image (a distance transform, so a tight turn cannot
    bring the two sets together). In ``F`` each set is read on its ``T`` pixels grown by
    ``g = ceil(max_shift) + LANDMARK_SEARCH_PAD_PX`` px; ``buffer_rows > 2 g`` is required, so the two sets share
    no pixel of ``T`` and no pixel of ``F`` (``regions_disjoint`` re-checks both on the actual masks).

    Estimate. ``(dx_est, dy_est)`` comes from ``phase_correlate_2d`` on the estimation pixels alone (masked
    Gaussian high-pass, zero weight elsewhere); changing any withheld pixel of ``T`` or of ``F`` leaves it
    bit-identical. Landmark. Each landmark is measured by its own phase correlation on its withheld pixels
    alone, which the estimate never read; ``(dx_residual, dy_residual)`` is that displacement minus the estimate.
    No landmark is dropped for a weak peak: a landmark without common signal returns a noise position and raises
    the residual. The both-view QC that admits an arc (``register_overlap_ribbons``) does read the whole arc; it
    selects arcs and supplies no number to the estimate or to the residual.

    Returns ``measured`` (an estimate and at least one landmark exist), ``reason``, ``dx_est`` / ``dy_est`` (the
    full ``T`` to ``F`` shift), ``est_peak_snr``, ``residual_px`` / ``residual_nm`` (median over the landmarks of
    the arc), ``n_landmarks``, ``landmarks`` (rows, residual components, magnitude, peak SNR, pixel count) and the
    bookkeeping of the split (row counts, pixel counts, ``min_separation_px``).
    """
    xy = np.asarray(curve_pts, dtype=np.float64)
    if rows is not None:
        xy = xy[rows]
    if xy.ndim != 2 or xy.shape[1] != 2:
        raise ValueError("curve_pts must be [N, 2] points (x, y)")
    if not float(buffer_rows) > 2.0 * (math.ceil(max_shift) + LANDMARK_SEARCH_PAD_PX):
        raise ValueError("buffer_rows must exceed 2 * (ceil(max_shift) + search pad): the regions would meet in F")
    layout = landmark_layout(len(xy), landmark_rows, buffer_rows)
    dy0, dx0 = float(prior_shift_yx[0]), float(prior_shift_yx[1])
    sx, sy = int(round(dx0)), int(round(dy0))
    out = {"measured": False, "reason": "", "dx_est": math.nan, "dy_est": math.nan, "est_peak_snr": math.nan,
           "residual_px": math.nan, "residual_nm": math.nan, "n_landmarks": 0, "landmarks": [],
           "n_rows": int(len(xy)), "estimation_rows": int(layout["estimation"].sum()),
           "withheld_rows": int(layout["withheld"].sum()), "buffer_rows": int(layout["buffer"].sum()),
           "estimation_pixels": 0, "min_separation_px": math.nan, "regions_disjoint": None}
    window = _common_window(img_t, img_f, xy, (sx, sy), int(band_px))
    if window is None:
        return dict(out, reason="NO_COMMON_CROP")
    x0, y0, x1, y1 = window
    crop_t = np.array(img_t[y0:y1, x0:x1], dtype=np.float64)
    crop_f = np.array(img_f[y0 + sy:y1 + sy, x0 + sx:x1 + sx], dtype=np.float64)
    gy, gx = np.mgrid[y0:y1, x0:x1]
    dist, nearest = cKDTree(xy).query(np.column_stack((gx.ravel(), gy.ravel())))
    in_band = (dist <= float(band_px)).reshape(crop_t.shape)
    nearest = nearest.reshape(crop_t.shape)
    withheld = in_band & layout["withheld"][nearest]
    away = distance_transform_edt(~withheld) if withheld.any() else np.full(crop_t.shape, np.inf)
    estimation = in_band & layout["estimation"][nearest] & (away >= float(buffer_rows))
    if estimation.any() and withheld.any():
        out["min_separation_px"] = float(away[estimation].min())
        out["regions_disjoint"] = bool(not (estimation & withheld).any() and not (
            _search_region(estimation, max_shift) & _search_region(withheld, max_shift)).any())
    kwargs = dict(max_shift=max_shift, upsample_pad=upsample_pad, lowpass_sigma_px=lowpass_sigma_px,
                  background_sigma_px=background_sigma_px)
    est, out["estimation_pixels"] = _masked_shift(crop_t, crop_f, estimation, **kwargs)
    if est is None:
        return dict(out, reason="NO_ESTIMATE")
    out.update(dx_est=float(sx + est.dx), dy_est=float(sy + est.dy), est_peak_snr=float(est.peak_snr))
    row = np.arange(len(xy))
    for a, e in layout["landmarks"]:
        patch = in_band & ((row >= a) & (row < e))[nearest]
        pc, n_px = _masked_shift(crop_t, crop_f, patch, **kwargs)
        if pc is None:
            continue
        ddx, ddy = float(pc.dx - est.dx), float(pc.dy - est.dy)
        size = float(math.hypot(ddx, ddy))
        out["landmarks"].append({"rows": [int(a), int(e)], "dx_residual": ddx, "dy_residual": ddy,
                                 "residual_px": size, "residual_nm": size * float(pixel_nm),
                                 "peak_snr": float(pc.peak_snr), "pixels": n_px})
    out["n_landmarks"] = len(out["landmarks"])
    if not out["landmarks"]:
        return dict(out, reason="NO_LANDMARK")
    size = float(np.median([m["residual_px"] for m in out["landmarks"]]))
    return dict(out, measured=True, residual_px=size, residual_nm=size * float(pixel_nm))


def aggregate_withheld_residuals(arcs, pixel_nm: float = PIXEL_NM) -> dict:
    """Rule 3 of ``G1`` on measured withheld-landmark residuals, with the frozen limits and nothing else.

    ``arcs`` are mappings with ``map``, ``passed_qc`` (both-view QC of the arc) and ``residual_px`` (``NaN`` when
    not measured). Only arcs that passed the QC and carry a finite residual count. Returns ``median_px``,
    ``p90_px`` (and nm), ``n_arcs_passing_qc``, ``n_arcs_measured``, ``n_maps``, the four checks and ``rule3_ok``;
    ``registration_gate_input`` holds the keys ``glrt.registration_gate`` reads."""
    passing = [a for a in arcs if a.get("passed_qc")]
    used = [a for a in passing if isinstance(a.get("residual_px"), (int, float)) and math.isfinite(a["residual_px"])]
    values = np.array([a["residual_px"] for a in used], dtype=np.float64)
    median = float(np.median(values)) if len(values) else math.nan
    p90 = float(np.percentile(values, 90)) if len(values) else math.nan
    n_maps = len({a["map"] for a in used})
    checks = {"median_le_2px": bool(median <= REG_MEDIAN_MAX_PX), "p90_le_5px": bool(p90 <= REG_P90_MAX_PX),
              "n_arcs_ge_30": len(used) >= REG_MIN_ARCS, "n_maps_ge_4": n_maps >= REG_MIN_MAPS}
    ok = all(checks.values())
    return {"withheld_landmarks_measured": bool(len(used)), "median_px": median, "p90_px": p90,
            "median_nm": median * float(pixel_nm), "p90_nm": p90 * float(pixel_nm),
            "n_arcs_passing_qc": len(passing), "n_arcs_measured": len(used),
            "n_arcs_not_measurable": len(passing) - len(used), "n_maps": n_maps,
            "n_arcs_le_2px": int((values <= REG_MEDIAN_MAX_PX).sum()), "checks": checks, "rule3_ok": bool(ok),
            "thresholds": {"median_max_px": REG_MEDIAN_MAX_PX, "p90_max_px": REG_P90_MAX_PX,
                           "min_arcs": REG_MIN_ARCS, "min_maps": REG_MIN_MAPS},
            "registration_gate_input": {"withheld_landmarks_measured": bool(len(used)),
                                        "residual_median_px": median, "residual_p90_px": p90,
                                        "n_paired_arcs": len(used), "n_maps": n_maps}}
