# Copyright (c) 2026 Okayama University
# SPDX-License-Identifier: MIT
"""v1.1.0 overlap registration (additive to the frozen ``registration`` module, which is imported and never changed).

Conventions (as in ``registration``). Images are ``image[y, x]``. ``T`` is the earlier tile and ``F`` the later tile
of one overlap pair. A shift ``(dy, dx)`` "from T to F" maps a point ``(x, y)`` of ``T`` to ``(x + dx, y + dy)`` in
``F``, i.e. ``F[y + dy, x + dx]`` shows what ``T[y, x]`` shows. Boxes are ``(x0, y0, x1, y1)`` in ``T`` tile pixels,
half open.

Three translation-only estimators are compared (no affine model, no iterative intensity fit):

* ``A00`` the frozen withheld-landmark estimator of ``registration`` (called unchanged);
* ``A10`` one translation per overlap strip, from the coherent sum of the cross-power spectra of clean rectangular
  tiles of the common overlap;
* ``A11`` ``A10`` plus a per-cell refinement within ``+/- 3 px`` from the tiles near that cell, kept only when it
  passes a pixel-count and peak guard.

Leak-free evaluation. Every eligible arc gets one withheld 2-D block (``>= 128 x 128 px``, placed at the highest
curvature of the arc from the ``T`` contour geometry alone: no pixel value is read to place it). ``A10`` / ``A11``
read rectangular tiles that hold no pixel of any withheld block of the pair grown by ``buffer_px`` (Chebyshev), in
``T`` and, at the rounded prior shift, in ``F``. ``A11`` reads ``F`` at the rounded ``A10`` shift and therefore also
drops every tile whose ``F`` footprint would enter that zone. The evaluator reads the ``T`` block and the ``F``
block grown by ``g_eval = ceil(max_shift_eval) + 3`` px around the rounded prior. With
``buffer_px = ceil(max_shift_est) + ceil(max_shift_eval) + 8`` the estimation and evaluation pixel sets are disjoint
in both views; ``verify_disjointness`` re-checks this on the actual masks of every pair.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.ndimage import shift as nd_shift
from scipy.stats import mannwhitneyu

from . import geometry, isolation, registration
from .registration import PhaseCorrelation
from .schema import LOCKED_IDS, PIXEL_NM, SEALED_IDS, TILE_PX, TUNE_IDS

MONTAGE_FILE = "index/tile_to_montage_alignment_dev.csv"
MIN_OVERLAP_SIDE_PX = 128
MIN_BLOCK_PX = 128
TARGET_BLOCK_PX = 192
SEARCH_PAD_PX = registration.LANDMARK_SEARCH_PAD_PX          # 3
MAX_SHIFT_EST = 16.0
MAX_SHIFT_EVAL = 12.0
MAX_SHIFT_LOCAL = 3.0
ARC_MARGIN_PX = 16
MIN_ARC_ROWS = geometry.MIN_CELL_ROWS                        # 96
CURVATURE_K = 16
SIGMA_HP = 24.0
SIGMA_LP = 2.0
EPS = 5.0
UPSAMPLE_PAD = 4
TILE_TARGET_PX = 256
TILE_SMALL_PX = 128
MIN_TILE_FINITE = 0.90
LOCAL_HALF_SPAN_PX = 384
LOCAL_MIN_PIXELS = 24_000
LOCAL_MIN_SNR = 6.0
COARSE_BIN = 4
COARSE_RANGE_PX = 128
A0_MIN_ARCS, A0_MIN_MAPS = 30, 4
A1_LIMITS = {"median_residual_px": 2.0, "p90_residual_px": 5.0, "auc_vs_180_null": 0.90,
             "known_shift_recovery_median_px": 0.5, "n_arcs_measured": 30, "n_maps": 4}
KNOWN_SHIFTS_XY = ((0.0, 0.0), (1.3, -0.7), (-2.4, 1.8), (4.2, -3.1))
UNRESOLVED = "UNRESOLVED_BY_CENSUS"


def eval_margin(max_shift_eval: float = MAX_SHIFT_EVAL) -> int:
    """``g_eval``: how far beyond a withheld block the evaluator reads ``F`` (15 px for 12 px)."""
    return int(math.ceil(max_shift_eval)) + SEARCH_PAD_PX


def buffer_px(max_shift_est: float = MAX_SHIFT_EST, max_shift_eval: float = MAX_SHIFT_EVAL) -> int:
    """Chebyshev guard between any withheld block and any estimation pixel (36 px for 16 / 12 px).

    An estimation pixel is more than ``buffer_px`` away from every block. Its ``F`` search region reaches
    ``ceil(max_shift_est) + 3`` px and the block's reaches ``ceil(max_shift_eval) + 3`` px, 6 px less than the
    guard in total, so the two never meet."""
    return int(math.ceil(max_shift_est)) + int(math.ceil(max_shift_eval)) + 8


# ====================================================================== montage prior (tune only)


def parse_montage_rows(rows, maps=TUNE_IDS) -> dict:
    """``{(searchmap, tile): (montage_x0, montage_y0, scale_tile_to_stitched)}`` of the tune rows.

    Rows of other SearchMaps are skipped unparsed. A request for a non-tune SearchMap, or an allowed SearchMap
    row with a ``dev_fold`` outside 0-1, raises ``PermissionError``."""
    allowed = frozenset(maps)
    if not allowed <= TUNE_IDS or allowed & (LOCKED_IDS | SEALED_IDS):
        raise PermissionError("montage alignment rows are loaded for tune SearchMaps only")
    out = {}
    for row in rows:
        if row.get("searchmap_id") not in allowed:
            continue
        if int(row["dev_fold"]) not in geometry.TUNE_DEV_FOLDS:
            raise PermissionError("a tune SearchMap montage row carries a locked dev_fold")
        out[(row["searchmap_id"], row["tile_stem"])] = (
            float(row["montage_x0_px"]), float(row["montage_y0_px"]), float(row["scale_tile_to_stitched"]))
    if {m for m, _ in out} & (LOCKED_IDS | SEALED_IDS) or not {m for m, _ in out} <= allowed:
        raise PermissionError("montage alignment holds a non-tune SearchMap")
    return out


def load_tune_montage_alignment(source, maps=TUNE_IDS) -> dict:
    """Tune rows of the tile-to-montage alignment table below a data root (or from the CSV path itself)."""
    path = Path(source)
    if path.is_dir():
        path = path / MONTAGE_FILE
    isolation.assert_not_sealed(path)
    with open(path, "r", encoding="utf-8", newline="") as handle:
        return parse_montage_rows(csv.DictReader(handle), maps)


def montage_prior_t_to_f_yx(montage_map, pair):
    """``(dy, dx)`` from ``T`` to ``F`` from the tile origins in the stitched montage, or ``None`` if a tile is
    missing. A tile origin is where the tile's ``(0, 0)`` sits, so a point ``p`` of ``T`` is at ``origin_T + s p``
    and in ``F`` at ``p + (origin_T - origin_F) / s``: ``F`` right of ``T`` gives ``dx < 0``."""
    t = montage_map.get((pair.searchmap, pair.earlier_tile))
    f = montage_map.get((pair.searchmap, pair.later_tile))
    if t is None or f is None:
        return None
    scale = 0.5 * (t[2] + f[2])
    if not (math.isfinite(scale) and scale > 0):
        return None
    return ((t[1] - f[1]) / scale, (t[0] - f[0]) / scale)


# ====================================================================== overlap geometry


def _round_shift(shift_yx) -> tuple:
    """``(sx, sy)`` integers of a ``(dy, dx)`` shift."""
    return int(round(float(shift_yx[1]))), int(round(float(shift_yx[0])))


def common_overlap_box(shape_t, shape_f, shift_yx, margin: int = 0, min_side: int = MIN_OVERLAP_SIDE_PX):
    """``(x0, y0, x1, y1)`` in ``T`` of the pixels both tiles hold at the rounded shift, inset by ``margin`` on
    every side (room for shift searches in ``F``). ``None`` if a side is shorter than ``min_side``."""
    sx, sy = _round_shift(shift_yx)
    m = int(margin)
    x0, y0 = max(0, -sx) + m, max(0, -sy) + m
    x1 = min(int(shape_t[1]), int(shape_f[1]) - sx) - m
    y1 = min(int(shape_t[0]), int(shape_f[0]) - sy) - m
    if x1 - x0 < min_side or y1 - y0 < min_side:
        return None
    return x0, y0, x1, y1


def overlap_finite_fraction(img_t, img_f, box, shift_yx, step: int = 4) -> float:
    """Share of the (sub-sampled) common overlap that is finite in both tiles."""
    sx, sy = _round_shift(shift_yx)
    x0, y0, x1, y1 = box
    a = np.asarray(img_t[y0:y1:step, x0:x1:step], dtype=np.float32)
    b = np.asarray(img_f[y0 + sy:y1 + sy:step, x0 + sx:x1 + sx:step], dtype=np.float32)
    return float((np.isfinite(a) & np.isfinite(b)).mean()) if a.size else 0.0


def arc_curvature(xy, k: int = CURVATURE_K) -> np.ndarray:
    """Turning angle (rad) per row between the chords ``xy[i] - xy[i - k]`` and ``xy[i + k] - xy[i]``, divided by
    ``k``; zero for the first and last ``k`` rows."""
    xy = np.asarray(xy, float)
    n = len(xy)
    out = np.zeros(n)
    if n < 2 * k + 1:
        return out
    a = xy[k:n - k] - xy[:n - 2 * k]
    b = xy[2 * k:] - xy[k:n - k]
    cross = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    dot = (a * b).sum(axis=1)
    out[k:n - k] = np.abs(np.arctan2(cross, dot)) / float(k)
    return out


def select_2d_withheld_block(xy, box, *, im_xy=None, closed: bool = False, max_shift_eval: float = MAX_SHIFT_EVAL,
                             target: int = TARGET_BLOCK_PX, min_side: int = MIN_BLOCK_PX, k: int = CURVATURE_K):
    """Withheld 2-D block of one overlap arc, from geometry alone (the ``T`` contour and the common box).

    The block is centred on the highest-curvature row of the arc (the pole or bend; midway between the outer and
    inner contour when ``im_xy`` is given), is up to ``target`` px on a side, and is slid and clipped into the common
    box inset by ``eval_margin`` so that the ``F`` search patch of the evaluator stays inside ``F``. Returns ``None``
    when less than ``min_side`` px fit on a side, else a dict with ``box``, ``pole_row``, ``pole_xy``, ``normal``,
    ``tangent`` (unit vectors ``(x, y)``) and ``curvature``. ``closed`` is accepted for interface symmetry: the arc
    handed in is already an open run of the contour."""
    xy = np.asarray(xy, float)
    x0, y0, x1, y1 = box
    m = eval_margin(max_shift_eval)
    ax0, ay0, ax1, ay1 = x0 + m, y0 + m, x1 - m, y1 - m
    bw, bh = min(int(target), ax1 - ax0), min(int(target), ay1 - ay0)
    if min(bw, bh) < int(min_side) or len(xy) < 3:
        return None
    curvature = arc_curvature(xy, k)
    row = int(np.argmax(curvature)) if curvature.max() > 0 else len(xy) // 2
    centre = xy[row].copy()
    if im_xy is not None and np.all(np.isfinite(np.asarray(im_xy, float)[row])):
        centre = 0.5 * (centre + np.asarray(im_xy, float)[row])
    bx0 = int(min(max(int(round(centre[0] - bw / 2.0)), ax0), ax1 - bw))
    by0 = int(min(max(int(round(centre[1] - bh / 2.0)), ay0), ay1 - bh))
    lo, hi = max(0, row - k), min(len(xy) - 1, row + k)
    tangent = xy[hi] - xy[lo]
    tangent = tangent / max(float(np.hypot(*tangent)), 1e-9)
    normal = np.array([tangent[1], -tangent[0]])
    return {"box": (bx0, by0, bx0 + bw, by0 + bh), "pole_row": row, "pole_xy": (float(xy[row, 0]), float(xy[row, 1])),
            "normal": (float(normal[0]), float(normal[1])), "tangent": (float(tangent[0]), float(tangent[1])),
            "curvature": float(curvature[row])}


def boxes_intersect(a, b) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def exclusion_mask(box, blocks, grow: int) -> np.ndarray:
    """Boolean ``[y1 - y0, x1 - x0]`` mask over the common box: True inside any block grown by ``grow`` px
    (Chebyshev, i.e. the grown rectangle)."""
    x0, y0, x1, y1 = box
    mask = np.zeros((y1 - y0, x1 - x0), bool)
    for bx0, by0, bx1, by1 in blocks:
        r0, r1 = max(0, by0 - grow - y0), min(y1 - y0, by1 + grow - y0)
        c0, c1 = max(0, bx0 - grow - x0), min(x1 - x0, bx1 + grow - x0)
        if r1 > r0 and c1 > c0:
            mask[r0:r1, c0:c1] = True
    return mask


def verify_disjointness(box, blocks, max_shift_est: float = MAX_SHIFT_EST,
                        max_shift_eval: float = MAX_SHIFT_EVAL) -> dict:
    """Check on the actual masks of one pair that estimation and withheld pixels are disjoint in ``T`` and that
    their ``F`` search regions (``registration._search_region``) are disjoint as well."""
    grow = buffer_px(max_shift_est, max_shift_eval)
    blk = exclusion_mask(box, blocks, 0)
    est = ~exclusion_mask(box, blocks, grow)
    out = {"buffer_px": grow, "n_blocks": len(blocks), "estimation_pixels": int(est.sum()),
           "withheld_pixels": int(blk.sum()), "t_disjoint": True, "f_search_disjoint": True,
           "min_separation_px": math.nan}
    if blk.any() and est.any():
        out["t_disjoint"] = bool(not (est & blk).any())
        out["f_search_disjoint"] = bool(not (registration._search_region(est, max_shift_est)
                                             & registration._search_region(blk, max_shift_eval)).any())
        out["min_separation_px"] = float(distance_transform_edt(~blk)[est].min())
    out["regions_disjoint"] = bool(out["t_disjoint"] and out["f_search_disjoint"])
    return out


# ====================================================================== step A0: census and withheld blocks


@dataclass
class OverlapArc:
    """One contiguous run of a cell contour inside the common overlap of a pair, in ``T`` coordinates."""
    arc_id: str
    searchmap: str
    earlier_tile: str
    later_tile: str
    cell_id: str
    source: str                      # "earlier": annotated in T; "later": annotated in F and mapped by -shift
    n_rows: int
    xy: np.ndarray
    im_xy: np.ndarray
    box: tuple
    block: dict = None
    block_disjoint_in_pair: bool = False

    def record(self) -> dict:
        blk = self.block
        return {"arc_id": self.arc_id, "map": self.searchmap, "earlier_tile": self.earlier_tile,
                "later_tile": self.later_tile, "cell_id": self.cell_id, "source": self.source,
                "n_rows": self.n_rows, "max_replicated_blocks_192": replicated_blocks(self.n_rows),
                "block_box": list(blk["box"]) if blk else None,
                "block_w": blk["box"][2] - blk["box"][0] if blk else None,
                "block_h": blk["box"][3] - blk["box"][1] if blk else None,
                "block_curvature": blk["curvature"] if blk else None,
                "block_disjoint_in_pair": bool(self.block_disjoint_in_pair)}


def replicated_blocks(n_rows: int) -> int:
    """Largest number of 192-row blocks of one arc that both exposures could replicate."""
    return int((n_rows - 64) // 192) if n_rows >= 256 else 0


def _arc_runs(inside, closed: bool, minimum: int) -> list:
    """Row index arrays of the contiguous True runs of at least ``minimum`` rows (a closed ring may wrap)."""
    n = len(inside)
    if closed and not inside.all():
        return [(start + np.arange(length)) % n for start, length in geometry.circular_runs(inside)
                if length >= minimum]
    return [np.arange(a, b) for a, b in geometry.runs(inside, minimum)]


def census_for_pair(pair, cells_t, cells_f, shape_t=(TILE_PX, TILE_PX), shape_f=(TILE_PX, TILE_PX), *,
                    t_annotated=None, f_annotated=None, arc_margin: int = ARC_MARGIN_PX,
                    min_rows: int = MIN_ARC_ROWS, max_shift_est: float = MAX_SHIFT_EST,
                    max_shift_eval: float = MAX_SHIFT_EVAL, verify: bool = True) -> dict:
    """Arcs and withheld blocks of one overlap pair from contour geometry alone (no image is read).

    ``cells_t`` / ``cells_f`` are the cells (``cell_id``, ``xy``, ``im_xy``, ``closed``) of the earlier and later
    tile. Cells of ``T`` are used when ``T`` is annotated; otherwise the cells of ``F`` are mapped into ``T`` by
    ``-shift`` (ROI placement only; ``T`` stays the earlier tile). An arc is a run of ``>= min_rows`` rows inside
    the common box inset by ``arc_margin`` and away from the tile border."""
    t_annotated = bool(cells_t) if t_annotated is None else bool(t_annotated)
    f_annotated = bool(cells_f) if f_annotated is None else bool(f_annotated)
    dy, dx = (float(v) for v in pair.shift_t_to_f_yx)
    box = common_overlap_box(shape_t, shape_f, (dy, dx))
    out = {"map": pair.searchmap, "earlier_tile": pair.earlier_tile, "later_tile": pair.later_tile,
           "prior_shift_yx": (dy, dx), "box": box, "earlier_annotated": t_annotated,
           "either_tile_annotated": t_annotated or f_annotated, "arcs": [], "disjointness": None}
    if box is None or not (t_annotated or f_annotated):
        return out
    x0, y0, x1, y1 = box
    source = "earlier" if t_annotated else "later"
    shift = np.array([dx, dy])
    for cell in (cells_t if t_annotated else cells_f):
        native = np.asarray(cell.xy, float)
        xy = native if source == "earlier" else native - shift
        im = np.asarray(cell.im_xy, float) - (0.0 if source == "earlier" else shift)
        inside = ((xy[:, 0] >= x0 + arc_margin) & (xy[:, 0] < x1 - arc_margin) & (xy[:, 1] >= y0 + arc_margin)
                  & (xy[:, 1] < y1 - arc_margin) & ~geometry.ms0_edge_mask(xy) & ~geometry.ms0_edge_mask(native))
        for number, rows in enumerate(_arc_runs(inside, bool(cell.closed), min_rows)):
            arc = OverlapArc(
                arc_id=f"{pair.searchmap}|{pair.earlier_tile}|{pair.later_tile}|{cell.cell_id}|{number}",
                searchmap=pair.searchmap, earlier_tile=pair.earlier_tile, later_tile=pair.later_tile,
                cell_id=str(cell.cell_id), source=source, n_rows=int(len(rows)), xy=xy[rows], im_xy=im[rows],
                box=box)
            arc.block = select_2d_withheld_block(arc.xy, box, im_xy=arc.im_xy, closed=bool(cell.closed),
                                                 max_shift_eval=max_shift_eval)
            out["arcs"].append(arc)
    kept = []
    for arc in sorted(out["arcs"], key=lambda a: a.arc_id):
        if arc.block is not None and not any(boxes_intersect(arc.block["box"], b) for b in kept):
            arc.block_disjoint_in_pair = True
            kept.append(arc.block["box"])
    blocks = [a.block["box"] for a in out["arcs"] if a.block is not None]
    if verify and blocks:
        out["disjointness"] = verify_disjointness(box, blocks, max_shift_est, max_shift_eval)
    return out


def summarize_census(pair_results) -> dict:
    """Counts of step A0 over ``census_for_pair`` results, for both annotation conventions, with the kill gate."""
    def tally(results):
        arcs = [a for r in results for a in r["arcs"]]
        blocks = [a for a in arcs if a.block is not None]
        disjoint = [a for a in blocks if a.block_disjoint_in_pair]
        cells = {(a.searchmap, a.earlier_tile if a.source == "earlier" else a.later_tile, a.cell_id) for a in arcs}
        block_cells = {(a.searchmap, a.earlier_tile if a.source == "earlier" else a.later_tile, a.cell_id)
                       for a in blocks}
        return {"n_pairs": len(results), "n_pairs_with_arcs": sum(1 for r in results if r["arcs"]),
                "n_physical_paired_arcs": len(arcs), "n_independent_cells": len(cells),
                "n_maps": len({a.searchmap for a in arcs}), "arc_rows_total": int(sum(a.n_rows for a in arcs)),
                "max_replicated_blocks_192": int(sum(replicated_blocks(a.n_rows) for a in arcs)),
                "n_blocks_all": len(blocks), "n_blocks_disjoint": len(disjoint),
                "n_blocks_dedup_per_cell": len(block_cells), "n_maps_with_blocks": len({a.searchmap for a in blocks}),
                "arcs_per_map": {m: sum(1 for a in arcs if a.searchmap == m)
                                 for m in sorted({a.searchmap for a in arcs})}}

    results = list(pair_results)
    valid = [r for r in results if r["box"] is not None]
    earlier = tally([r for r in valid if r["earlier_annotated"]])
    either = tally([r for r in valid if r["either_tile_annotated"]])
    checked = [r["disjointness"] for r in valid if r["disjointness"] is not None]
    gate = {"n_physical_paired_arcs_earlier_ge_30": earlier["n_physical_paired_arcs"] >= A0_MIN_ARCS,
            "n_maps_earlier_ge_4": earlier["n_maps"] >= A0_MIN_MAPS}
    a1_support = {"withheld_2d_blocks_ge_30": earlier["n_blocks_disjoint"] >= A0_MIN_ARCS,
                  "withheld_2d_block_maps_ge_4": earlier["n_maps_with_blocks"] >= A0_MIN_MAPS}
    return {"n_overlap_pairs": len(results), "n_pairs_valid_common_box": len(valid),
            "earlier_annotated": earlier, "either_tile_annotated": either,
            "disjointness": {"n_pairs_checked": len(checked),
                             "n_pairs_regions_disjoint": sum(1 for d in checked if d["regions_disjoint"]),
                             "all_regions_disjoint": all(d["regions_disjoint"] for d in checked),
                             "buffer_px": buffer_px(), "eval_margin_px": eval_margin()},
            "kill_gate_a0": {"checks": gate, "passed": all(gate.values()),
                             "status": "PASS" if all(gate.values()) else UNRESOLVED,
                             "a1_block_support": a1_support, "thresholds": {"min_arcs": A0_MIN_ARCS,
                                                                           "min_maps": A0_MIN_MAPS}}}


def compute_overlap_census_and_blocks(index, maps=None, pairs=None, verify: bool = True) -> tuple:
    """Step A0 on a loaded ``geometry.TuneIndex``: ``(summary, pair_results)`` over every tune overlap pair."""
    maps = frozenset(index.allowed_maps if maps is None else maps)
    if not maps <= TUNE_IDS:
        raise PermissionError("the census is computed on tune SearchMaps only")
    pairs = registration.load_tune_overlaps(index, maps) if pairs is None else list(pairs)
    registration.assert_tune_pairs(pairs, maps)
    cache = {}

    def cells(key):
        if key not in cache:
            cache[key] = geometry.build_cells(index, *key) if key in index.annotations else []
        return cache[key]

    def shape(key):
        meta = index.tiles.get(key)
        return (meta.ny, meta.nx) if meta is not None else (TILE_PX, TILE_PX)

    results = []
    for pair in pairs:
        kt, kf = (pair.searchmap, pair.earlier_tile), (pair.searchmap, pair.later_tile)
        results.append(census_for_pair(pair, cells(kt), cells(kf), shape(kt), shape(kf),
                                       t_annotated=kt in index.annotations, f_annotated=kf in index.annotations,
                                       verify=verify))
    return summarize_census(results), results


# ====================================================================== band-pass and coherent phase correlation


def bandpass_tile_patch(arr, mask=None, sigma_hp: float = SIGMA_HP, sigma_lp: float = SIGMA_LP):
    """``(patch, mask)``: ``arr`` minus its Gaussian background (normalised convolution over the finite, unmasked
    samples, so an invalid sample contributes nothing), zero outside the mask. ``sigma_lp > 0`` also applies a
    normalised Gaussian low-pass; pass ``0`` when the phase correlation low-passes already."""
    x = np.asarray(arr, dtype=np.float64)
    ok = np.isfinite(x)
    if mask is not None:
        ok &= np.asarray(mask, bool)
    if not ok.any():
        return np.zeros(x.shape), ok
    x = np.where(ok, x, 0.0)
    out = registration._masked_highpass(x, ok, float(sigma_hp))
    if sigma_lp and sigma_lp > 0:
        weight = gaussian_filter(ok.astype(np.float64), sigma_lp, mode="constant")
        out = np.where(ok, gaussian_filter(out, sigma_lp, mode="constant") / np.maximum(weight, 1e-12), 0.0)
    return out, ok


def _surface_peak(cross, *, max_shift, upsample_pad: int = UPSAMPLE_PAD, lowpass_sigma_px: float = SIGMA_LP,
                  eps: float = EPS, fit_radius_px: float = 2.0, valid_fraction: float = 1.0) -> PhaseCorrelation:
    """Peak of the correlation surface of a (summed) cross-power spectrum; the normalisation, low-pass, Fourier
    padding and quadratic peak fit are those of ``registration.phase_correlate_2d``."""
    ny, nx = cross.shape
    pad = int(upsample_pad)
    modulus = np.abs(cross)
    if not modulus.any():
        return PhaseCorrelation(math.nan, math.nan, math.nan, 0.0, valid_fraction)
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
    sy = np.fft.fftfreq(my) * my / pad
    sx = np.fft.fftfreq(mx) * mx / pad
    inside = (np.abs(sy)[:, None] <= max_shift) & (np.abs(sx)[None, :] <= max_shift)
    iy, ix = np.unravel_index(int(np.argmax(np.where(inside, surface, -np.inf))), surface.shape)
    r = max(1, int(round(fit_radius_px * pad)))
    patch = surface[np.ix_((iy + np.arange(-r, r + 1)) % my, (ix + np.arange(-r, r + 1)) % mx)]
    ddy, ddx = registration._quadratic_peak(patch)
    median = float(np.median(surface))
    spread = 1.4826 * float(np.median(np.abs(surface - median)))
    peak = float(surface[iy, ix])
    snr = (peak - median) / spread if spread > 0 else 0.0
    return PhaseCorrelation(float(sx[ix] + ddx / pad), float(sy[iy] + ddy / pad), peak, float(snr), valid_fraction)


def _axis_layout(length: int, target: int) -> tuple:
    """``(size, starts)`` of half-overlapping windows along one axis: the whole axis below ``2 * target``."""
    if length < 2 * target:
        return length, [0]
    starts = list(range(0, length - target + 1, target // 2))
    if starts[-1] != length - target:
        starts.append(length - target)
    return target, starts


def clean_tiles(excl, target: int = TILE_TARGET_PX) -> tuple:
    """``((tile_h, tile_w), [(r0, c0), ...])``: equal rectangular tiles of the box that hold no excluded pixel."""
    h, w = excl.shape
    th, rows = _axis_layout(h, target)
    tw, cols = _axis_layout(w, target)
    total = np.zeros((h + 1, w + 1), np.int64)
    total[1:, 1:] = excl.cumsum(axis=0).cumsum(axis=1)
    keep = [(r, c) for r in rows for c in cols
            if total[r + th, c + tw] - total[r, c + tw] - total[r + th, c] + total[r, c] == 0]
    return (th, tw), keep


def _coherent_shift(img_t, img_f, origin_t, origin_f, shape, tiles, *, max_shift, sigma_hp: float = SIGMA_HP,
                    lowpass_sigma_px: float = SIGMA_LP, eps: float = EPS, upsample_pad: int = UPSAMPLE_PAD):
    """Translation from the sum of the cross-power spectra of equal tiles. A tile at ``(r, c)`` is read from ``T``
    at ``origin_t + (r, c)`` and from ``F`` at ``origin_f + (r, c)`` (``origin = (y, x)``): nothing else is read.
    Every tile is band-passed and Hann-windowed on its own samples. Returns ``(PhaseCorrelation, n_tiles, n_px)``."""
    th, tw = shape
    total = np.zeros((th, tw), complex)
    used = pixels = 0
    for r, c in tiles:
        a = np.array(img_t[origin_t[0] + r:origin_t[0] + r + th, origin_t[1] + c:origin_t[1] + c + tw], np.float64)
        b = np.array(img_f[origin_f[0] + r:origin_f[0] + r + th, origin_f[1] + c:origin_f[1] + c + tw], np.float64)
        if a.shape != (th, tw) or b.shape != (th, tw):
            continue
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.mean() < MIN_TILE_FINITE:
            continue
        a, ok_a = bandpass_tile_patch(a, None, sigma_hp, 0.0)
        b, ok_b = bandpass_tile_patch(b, None, sigma_hp, 0.0)
        a, _ = registration._prepare(a, ok_a)
        b, _ = registration._prepare(b, ok_b)
        total += np.conj(np.fft.fft2(a)) * np.fft.fft2(b)
        used += 1
        pixels += int(ok.sum())
    if not used:
        return None, 0, 0
    pc = _surface_peak(total, max_shift=max_shift, upsample_pad=upsample_pad, lowpass_sigma_px=lowpass_sigma_px,
                       eps=eps)
    return (pc if math.isfinite(pc.dx) and math.isfinite(pc.dy) else None), used, pixels


def _block_boxes(blocks) -> list:
    return [tuple(int(v) for v in (b["box"] if isinstance(b, dict) else b)) for b in blocks]


def estimate_montage_coarse(img_t, img_f, montage_shift_yx, prior_shift_yx=None, blocks=(), *,
                            search_px: int = COARSE_RANGE_PX, bin_px: int = COARSE_BIN,
                            max_shift_est: float = MAX_SHIFT_EST, max_shift_eval: float = MAX_SHIFT_EVAL) -> dict:
    """Diagnostic only: coarse ``T`` to ``F`` shift from the montage prior, by one phase correlation of the
    ``bin_px``-binned common overlap within ``+/- search_px``. Its output feeds no evaluated estimate. When the
    overlap prior is given, the withheld blocks (grown by ``buffer_px``) get zero weight in ``T`` and, at the
    rounded overlap prior, in ``F``, so no withheld pixel contributes here either."""
    out = {"measured": False, "dx": math.nan, "dy": math.nan, "peak_snr": math.nan}
    box = common_overlap_box(img_t.shape, img_f.shape, montage_shift_yx, min_side=8 * bin_px)
    if box is None:
        return out
    sx, sy = _round_shift(montage_shift_yx)
    x0, y0, x1, y1 = box
    a = np.array(img_t[y0:y1, x0:x1], np.float64)
    b = np.array(img_f[y0 + sy:y1 + sy, x0 + sx:x1 + sx], np.float64)
    boxes = _block_boxes(blocks)
    if boxes and prior_shift_yx is not None:
        grow = buffer_px(max_shift_est, max_shift_eval)
        px, py = _round_shift(prior_shift_yx)
        a[exclusion_mask(box, boxes, grow)] = np.nan
        in_f = [(bx0 + px - sx, by0 + py - sy, bx1 + px - sx, by1 + py - sy) for bx0, by0, bx1, by1 in boxes]
        b[exclusion_mask(box, in_f, grow)] = np.nan
    h, w = (a.shape[0] // bin_px) * bin_px, (a.shape[1] // bin_px) * bin_px

    def binned(z):
        z = z[:h, :w].reshape(h // bin_px, bin_px, w // bin_px, bin_px)
        ok = np.isfinite(z)
        count = ok.sum(axis=(1, 3))
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(count > 0, np.where(ok, z, 0.0).sum(axis=(1, 3)) / count, np.nan)

    a, ok_a = bandpass_tile_patch(binned(a), None, SIGMA_HP / bin_px, 0.0)
    b, ok_b = bandpass_tile_patch(binned(b), None, SIGMA_HP / bin_px, 0.0)
    pc = registration.phase_correlate_2d(a, b, UPSAMPLE_PAD, ok_a, ok_b, max_shift=search_px / bin_px,
                                         lowpass_sigma_px=1.0, eps=EPS)
    if not (math.isfinite(pc.dx) and math.isfinite(pc.dy)):
        return out
    return {"measured": True, "dx": float(sx + bin_px * pc.dx), "dy": float(sy + bin_px * pc.dy),
            "peak_snr": float(pc.peak_snr)}


A10_PRIOR_SOURCE = "overlap_prior"
A10_PROTOCOL_NOTE = (
    "Deviation from the frozen protocol text of step A1, which names A10 as a montage-prior estimator followed by "
    "whole-common-overlap-strip phase correlation. This implementation initialises A10 from the stored overlap "
    "prior of the tile pair (prior_source = overlap_prior): the common box, the rounded read offset in F and the "
    "search window all come from that prior. The montage prior and, with from_montage_coarse=True, its 4x-binned "
    "coarse phase correlation are computed as diagnostics only and feed no evaluated estimate; A11 inherits the "
    "A10 estimate. The montage-prior variant was not run, and the kill gate A1 result is reported unchanged.")


def estimate_a10_strip_translation(img_t, img_f, prior_shift_yx, blocks=(), *, max_shift: float = MAX_SHIFT_EST,
                                   max_shift_eval: float = MAX_SHIFT_EVAL, sigma_hp: float = SIGMA_HP,
                                   montage_shift_yx=None, from_montage_coarse: bool = False) -> dict:
    """``A10``: one translation for the common overlap strip of ``T`` and ``F`` around the overlap prior.

    The common box (inset so that every tile exists in ``F``) is cut into equal half-overlapping rectangular tiles;
    only tiles without any pixel of a withheld block grown by ``buffer_px`` are read. Their cross-power spectra are
    summed and one peak is searched within ``max_shift`` px of the rounded prior. If no ``256 px`` tile is clean,
    ``128 px`` tiles are tried. ``from_montage_coarse`` adds the ``estimate_montage_coarse`` diagnostic.

    Disclosure fields: ``prior_source`` is always ``"overlap_prior"`` (the estimate is never initialised from the
    montage), ``montage_diagnostic`` says which montage diagnostics were computed (``"none"``, ``"prior_only"`` or
    ``"prior_and_coarse"``), ``montage_used_for_estimate`` is always ``False`` and ``protocol_note`` records the
    deviation from the protocol text."""
    boxes = _block_boxes(blocks)
    dy0, dx0 = float(prior_shift_yx[0]), float(prior_shift_yx[1])
    sx, sy = _round_shift(prior_shift_yx)
    grow = buffer_px(max_shift, max_shift_eval)
    out = {"measured": False, "reason": "", "dx": math.nan, "dy": math.nan, "peak_snr": math.nan, "n_tiles": 0,
           "est_pixels": 0, "tile_shape": None, "box": None, "buffer_px": grow, "montage": None,
           "prior_source": A10_PRIOR_SOURCE, "from_montage_coarse": bool(from_montage_coarse),
           "montage_diagnostic": "none", "montage_used_for_estimate": False, "protocol_note": A10_PROTOCOL_NOTE}
    if montage_shift_yx is not None:
        out["montage_diagnostic"] = "prior_and_coarse" if from_montage_coarse else "prior_only"
        out["montage"] = {"dx": float(montage_shift_yx[1]), "dy": float(montage_shift_yx[0]),
                          "delta_vs_overlap_prior_px": float(math.hypot(montage_shift_yx[1] - dx0,
                                                                        montage_shift_yx[0] - dy0))}
        if from_montage_coarse:
            coarse = estimate_montage_coarse(img_t, img_f, montage_shift_yx, prior_shift_yx, boxes,
                                             max_shift_est=max_shift, max_shift_eval=max_shift_eval)
            coarse["delta_vs_overlap_prior_px"] = float(math.hypot(coarse["dx"] - dx0, coarse["dy"] - dy0))
            out["montage"]["coarse"] = coarse
    box = common_overlap_box(img_t.shape, img_f.shape, prior_shift_yx)
    if box is None:
        return dict(out, reason="NO_COMMON_BOX")
    out["box"] = box
    x0, y0, _, _ = box
    excl = exclusion_mask(box, boxes, grow)
    for target in (TILE_TARGET_PX, TILE_SMALL_PX):
        shape, tiles = clean_tiles(excl, target)
        if tiles:
            break
    if not tiles:
        return dict(out, reason="NO_CLEAN_TILE")
    pc, used, pixels = _coherent_shift(img_t, img_f, (y0, x0), (y0 + sy, x0 + sx), shape, tiles,
                                       max_shift=max_shift, sigma_hp=sigma_hp)
    out.update(n_tiles=used, est_pixels=pixels, tile_shape=shape)
    if pc is None:
        return dict(out, reason="NO_PEAK")
    return dict(out, measured=True, dx=float(sx + pc.dx), dy=float(sy + pc.dy), peak_snr=float(pc.peak_snr))


estimate_strip_phase_corr_translation = estimate_a10_strip_translation


def _shifted_mask(mask, dx: int, dy: int) -> np.ndarray:
    """``out[r, c] = mask[r + dy, c + dx]`` (False where that falls outside)."""
    h, w = mask.shape
    out = np.zeros_like(mask)
    r0, r1, c0, c1 = max(0, -dy), min(h, h - dy), max(0, -dx), min(w, w - dx)
    if r1 > r0 and c1 > c0:
        out[r0:r1, c0:c1] = mask[r0 + dy:r1 + dy, c0 + dx:c1 + dx]
    return out


def estimate_a11_cell_translation(img_t, img_f, prior_shift_yx, a10_shift_xy, arc_xy, blocks=(), *,
                                  max_shift: float = MAX_SHIFT_LOCAL, max_shift_est: float = MAX_SHIFT_EST,
                                  max_shift_eval: float = MAX_SHIFT_EVAL, half_span: int = LOCAL_HALF_SPAN_PX,
                                  min_pixels: int = LOCAL_MIN_PIXELS, min_snr: float = LOCAL_MIN_SNR,
                                  sigma_hp: float = SIGMA_HP) -> dict:
    """``A11``: ``A10`` plus a translation refinement of at most ``max_shift`` px for one cell.

    ``F`` is read at the rounded ``A10`` shift. The window is the bounding box of the arc grown by ``half_span`` px
    and clipped to the common box; its ``128 px`` tiles are used when they hold no pixel of a withheld block grown
    by ``buffer_px``, neither in ``T`` nor at their ``F`` position (which differs from the prior frame by the
    rounded ``A10`` residual). The refinement is accepted only with ``>= min_pixels`` pixels, a peak of
    ``>= min_snr`` and a result within ``max_shift`` px of ``A10`` on both axes; otherwise ``A10`` is returned."""
    dx10, dy10 = float(a10_shift_xy[0]), float(a10_shift_xy[1])
    out = {"measured": False, "refined": False, "reason": "", "dx": dx10, "dy": dy10, "peak_snr": math.nan,
           "n_tiles": 0, "est_pixels": 0, "dx_local": math.nan, "dy_local": math.nan}
    if not (math.isfinite(dx10) and math.isfinite(dy10)):
        return dict(out, reason="NO_A10")
    out["measured"] = True
    boxes = _block_boxes(blocks)
    box0 = common_overlap_box(img_t.shape, img_f.shape, prior_shift_yx)
    box10 = common_overlap_box(img_t.shape, img_f.shape, (dy10, dx10))
    if box0 is None or box10 is None:
        return dict(out, reason="NO_COMMON_BOX")
    sx0, sy0 = _round_shift(prior_shift_yx)
    sx, sy = int(round(dx10)), int(round(dy10))
    if max(abs(sx - sx0), abs(sy - sy0)) > math.ceil(max_shift_est):
        return dict(out, reason="A10_OUTSIDE_PRIOR_RANGE")
    xy = np.asarray(arc_xy, float)
    x0 = max(box0[0], box10[0], int(math.floor(xy[:, 0].min())) - half_span)
    y0 = max(box0[1], box10[1], int(math.floor(xy[:, 1].min())) - half_span)
    x1 = min(box0[2], box10[2], int(math.ceil(xy[:, 0].max())) + half_span + 1)
    y1 = min(box0[3], box10[3], int(math.ceil(xy[:, 1].max())) + half_span + 1)
    if x1 - x0 < TILE_SMALL_PX // 2 or y1 - y0 < TILE_SMALL_PX // 2:
        return dict(out, reason="NO_LOCAL_WINDOW")
    window = (x0, y0, x1, y1)
    excl = exclusion_mask(window, boxes, buffer_px(max_shift_est, max_shift_eval))
    excl |= _shifted_mask(excl, sx - sx0, sy - sy0)        # tile W is clean in F iff W + d misses the T-frame zone
    shape, tiles = clean_tiles(excl, TILE_SMALL_PX)
    if not tiles:
        return dict(out, reason="NO_CLEAN_TILE")
    pc, used, pixels = _coherent_shift(img_t, img_f, (y0, x0), (y0 + sy, x0 + sx), shape, tiles,
                                       max_shift=max_shift + 1.0, sigma_hp=sigma_hp)
    out.update(n_tiles=used, est_pixels=pixels)
    if pc is None:
        return dict(out, reason="NO_PEAK")
    dx, dy = float(sx + pc.dx), float(sy + pc.dy)
    out.update(dx_local=dx, dy_local=dy, peak_snr=float(pc.peak_snr))
    if pixels < min_pixels:
        return dict(out, reason="FEW_LOCAL_PIXELS")
    if not pc.peak_snr >= min_snr:
        return dict(out, reason="LOW_LOCAL_PEAK")
    if max(abs(dx - dx10), abs(dy - dy10)) > max_shift:
        return dict(out, reason="OUTSIDE_LOCAL_RANGE")
    return dict(out, refined=True, dx=dx, dy=dy)


estimate_per_cell_local_translation = estimate_a11_cell_translation


# ====================================================================== withheld 2-D block evaluation


def evaluate_withheld_2d_block(img_t, img_f, prior_shift_yx, block, est_shift_xy, *, normal=None,
                               max_shift_eval: float = MAX_SHIFT_EVAL, sigma_hp: float = SIGMA_HP,
                               rotate_180: bool = False, pixel_nm: float = PIXEL_NM) -> dict:
    """Residual of a candidate shift ``(dx_est, dy_est)`` on one withheld block.

    ``T`` is read on the block and ``F`` on the block grown by ``g_eval`` px around the rounded prior: a fixed
    region that no estimator read, whatever the candidate is. The block is band-passed on its own samples, placed in
    a zero frame of the ``F`` patch size and located by ``registration.phase_correlate_2d`` within
    ``max_shift_eval`` px. No block is dropped for a weak peak. ``rotate_180`` turns the ``T`` block by 180 degrees
    first (the mismatched-partner null)."""
    box = tuple(int(v) for v in (block["box"] if isinstance(block, dict) else block))
    if normal is None and isinstance(block, dict):
        normal = block.get("normal")
    bx0, by0, bx1, by1 = box
    sx, sy = _round_shift(prior_shift_yx)
    m = eval_margin(max_shift_eval)
    out = {"measured": False, "reason": "", "residual_px": math.nan, "residual_nm": math.nan,
           "dx_residual": math.nan, "dy_residual": math.nan, "radial_px": math.nan, "tangential_px": math.nan,
           "peak_snr": math.nan, "dx_block": math.nan, "dy_block": math.nan, "block_pixels": 0}
    fy0, fy1, fx0, fx1 = by0 + sy - m, by1 + sy + m, bx0 + sx - m, bx1 + sx + m
    if (min(bx0, by0, fx0, fy0) < 0 or bx1 > img_t.shape[1] or by1 > img_t.shape[0] or fx1 > img_f.shape[1]
            or fy1 > img_f.shape[0]):
        return dict(out, reason="BLOCK_OUTSIDE_TILE")
    if not (math.isfinite(est_shift_xy[0]) and math.isfinite(est_shift_xy[1])):
        return dict(out, reason="NO_ESTIMATE")
    patch_t = np.array(img_t[by0:by1, bx0:bx1], np.float64)
    wide_f = np.array(img_f[fy0:fy1, fx0:fx1], np.float64)
    if rotate_180:
        patch_t = patch_t[::-1, ::-1]
    hp_t, ok_t = bandpass_tile_patch(patch_t, None, sigma_hp, 0.0)
    b, ok_b = bandpass_tile_patch(wide_f, None, sigma_hp, 0.0)
    out["block_pixels"] = int(ok_t.sum())
    a = np.zeros(wide_f.shape)
    mask_a = np.zeros(wide_f.shape, bool)
    a[m:-m, m:-m], mask_a[m:-m, m:-m] = hp_t, ok_t
    pc = registration.phase_correlate_2d(a, b, UPSAMPLE_PAD, mask_a, ok_b, max_shift=max_shift_eval,
                                         lowpass_sigma_px=SIGMA_LP, eps=EPS)
    if not (math.isfinite(pc.dx) and math.isfinite(pc.dy)):
        return dict(out, reason="NO_PEAK")
    dx_blk, dy_blk = sx + pc.dx, sy + pc.dy
    ddx, ddy = float(dx_blk - est_shift_xy[0]), float(dy_blk - est_shift_xy[1])
    size = float(math.hypot(ddx, ddy))
    out.update(measured=True, residual_px=size, residual_nm=size * float(pixel_nm), dx_residual=ddx, dy_residual=ddy,
               peak_snr=float(pc.peak_snr), dx_block=float(dx_blk), dy_block=float(dy_blk))
    if normal is not None:
        nx, ny = float(normal[0]), float(normal[1])
        out.update(radial_px=ddx * nx + ddy * ny, tangential_px=-ddx * ny + ddy * nx)
    return out


def evaluate_withheld_180_null(img_t, img_f, prior_shift_yx, block, est_shift_xy, **kwargs) -> dict:
    """The same matcher with the ``T`` block turned by 180 degrees (it no longer shows what ``F`` shows)."""
    return evaluate_withheld_2d_block(img_t, img_f, prior_shift_yx, block, est_shift_xy, rotate_180=True, **kwargs)


def _auc(null_values, observed_values) -> float:
    """Mann-Whitney probability that a null residual exceeds an observed one (ties count one half)."""
    null = np.asarray(null_values, float)
    obs = np.asarray(observed_values, float)
    null, obs = null[np.isfinite(null)], obs[np.isfinite(obs)]
    if not len(null) or not len(obs):
        return math.nan
    greater = (null[:, None] > obs[None, :]).sum() + 0.5 * (null[:, None] == obs[None, :]).sum()
    return float(greater) / float(len(null) * len(obs))


def null_separation(observed_residuals, null_residuals) -> dict:
    """AUC and Mann-Whitney U p-values (one-sided ``null > observed`` and two-sided) of the 180-degree null."""
    obs = np.asarray([v for v in observed_residuals if v is not None and math.isfinite(v)], float)
    null = np.asarray([v for v in null_residuals if v is not None and math.isfinite(v)], float)
    out = {"auc_vs_180_null": _auc(null, obs), "n_observed": int(len(obs)), "n_null": int(len(null)),
           "p_one_sided": math.nan, "p_two_sided": math.nan,
           "null_median_px": float(np.median(null)) if len(null) else math.nan}
    if len(obs) and len(null):
        out["p_one_sided"] = float(mannwhitneyu(null, obs, alternative="greater").pvalue)
        out["p_two_sided"] = float(mannwhitneyu(null, obs, alternative="two-sided").pvalue)
    return out


# ====================================================================== arcs: the three arms on one arc


def evaluate_arc_arms(img_t, img_f, prior_shift_yx, arc_xy, block, pair_blocks, a10=None, *,
                      montage_shift_yx=None) -> dict:
    """``A00``, ``A10`` and ``A11`` on one arc, each scored on the arc's withheld block and on its 180-degree null.

    ``pair_blocks`` are all withheld blocks of the pair (every one is excluded from estimation); ``a10`` is the
    pair's ``estimate_a10_strip_translation`` result when it was already computed. ``A00`` is the frozen estimator:
    its own withheld-landmark residual is reported unchanged, and its estimate is also scored on the 2-D block,
    but that estimate may have read pixels inside the block, so that score is not leak-free."""
    if a10 is None:
        a10 = estimate_a10_strip_translation(img_t, img_f, prior_shift_yx, pair_blocks,
                                             montage_shift_yx=montage_shift_yx)
    a11 = estimate_a11_cell_translation(img_t, img_f, prior_shift_yx, (a10["dx"], a10["dy"]), arc_xy, pair_blocks)
    try:
        frozen = registration.measure_withheld_landmark_residual(img_t, img_f, prior_shift_yx, arc_xy)
    except ValueError as exc:
        frozen = {"measured": False, "reason": str(exc), "dx_est": math.nan, "dy_est": math.nan,
                  "residual_px": math.nan, "n_landmarks": 0, "regions_disjoint": None}
    estimates = {"A00": (frozen["dx_est"], frozen["dy_est"]), "A10": (a10["dx"], a10["dy"]),
                 "A11": (a11["dx"], a11["dy"])}
    out = {"a10": {k: a10[k] for k in ("measured", "reason", "dx", "dy", "peak_snr", "n_tiles", "est_pixels")},
           "a11": {k: a11[k] for k in ("measured", "refined", "reason", "dx", "dy", "peak_snr", "n_tiles",
                                       "est_pixels")},
           "a00_frozen": {k: frozen.get(k) for k in ("measured", "reason", "dx_est", "dy_est", "residual_px",
                                                     "n_landmarks", "regions_disjoint")},
           "arms": {}}
    for arm, est in estimates.items():
        obs = evaluate_withheld_2d_block(img_t, img_f, prior_shift_yx, block, est)
        null = evaluate_withheld_180_null(img_t, img_f, prior_shift_yx, block, est)
        out["arms"][arm] = {"dx_est": est[0], "dy_est": est[1], "measured": obs["measured"], "reason": obs["reason"],
                            "residual_px": obs["residual_px"], "radial_px": obs["radial_px"],
                            "tangential_px": obs["tangential_px"], "peak_snr": obs["peak_snr"],
                            "null_residual_px": null["residual_px"], "null_peak_snr": null["peak_snr"],
                            "leak_free": arm != "A00"}
    return out


# ====================================================================== known-shift recovery


def strip_noise_std(strip) -> float:
    """Noise standard deviation of a strip from the differences of adjacent rows (robust, white-noise model)."""
    d = np.diff(np.asarray(strip, np.float64), axis=0)
    d = d[np.isfinite(d)]
    if not len(d):
        return 0.0
    return float(1.4826 * np.median(np.abs(d - np.median(d))) / math.sqrt(2.0))


def evaluate_known_shift_recovery(strips, shifts_xy=KNOWN_SHIFTS_XY, seed: int = 119, *, smooth_sigma: float = 2.0,
                                  with_block: bool = True, with_a11: bool = True) -> dict:
    """Recovery of planted sub-pixel shifts by the exact ``A10`` (and ``A11``) code on realistic texture.

    Every strip (a real ``T`` overlap crop, or any 2-D texture) is smoothed with a Gaussian of ``smooth_sigma`` px
    to give a clean signal; its noise level is estimated from adjacent-row differences; ``T'`` is the signal plus
    one white Gaussian noise realisation and ``F'`` the signal shifted by a known ``(dx, dy)`` (cubic spline) plus
    an independent realisation of the same variance. A synthetic withheld block sits in the strip centre and a
    straight synthetic arc runs through it. The error is ``|estimate - truth|`` in px."""
    rng = np.random.default_rng(seed)
    rows = []
    for number, strip in enumerate(strips):
        raw = np.asarray(strip, np.float64)
        if raw.ndim != 2 or min(raw.shape) < MIN_OVERLAP_SIDE_PX:
            continue
        fill = float(np.nanmedian(raw)) if np.isfinite(raw).any() else 0.0
        raw = np.where(np.isfinite(raw), raw, fill)
        sigma = strip_noise_std(raw)
        clean = gaussian_filter(raw, smooth_sigma, mode="reflect")
        h, w = raw.shape
        box = (0, 0, w, h)
        centre = np.column_stack((np.full(96, w / 2.0), h / 2.0 + np.arange(96) - 48.0)) if h >= w else \
            np.column_stack((w / 2.0 + np.arange(96) - 48.0, np.full(96, h / 2.0)))
        block = select_2d_withheld_block(centre, box) if with_block else None
        blocks = [block["box"]] if block else []
        for dx, dy in shifts_xy:
            img_t = clean + rng.normal(0.0, sigma, raw.shape)
            img_f = nd_shift(clean, (dy, dx), order=3, mode="reflect") + rng.normal(0.0, sigma, raw.shape)
            a10 = estimate_a10_strip_translation(img_t, img_f, (0.0, 0.0), blocks)
            row = {"strip": number, "dx_true": dx, "dy_true": dy, "noise_std": sigma,
                   "a10_error_px": float(math.hypot(a10["dx"] - dx, a10["dy"] - dy)) if a10["measured"] else math.nan,
                   "a11_error_px": math.nan, "a11_refined": False}
            if with_a11 and a10["measured"]:
                a11 = estimate_a11_cell_translation(img_t, img_f, (0.0, 0.0), (a10["dx"], a10["dy"]), centre, blocks)
                row.update(a11_error_px=float(math.hypot(a11["dx"] - dx, a11["dy"] - dy)),
                           a11_refined=bool(a11["refined"]))
            rows.append(row)
    return {"rows": rows, **summarize_known_shift(rows)}


def summarize_known_shift(rows) -> dict:
    out = {"n_strips": len({(r.get("map"), r["strip"]) for r in rows}), "n_trials": len(rows)}
    for arm in ("a10", "a11"):
        v = np.asarray([r[f"{arm}_error_px"] for r in rows], float)
        v = v[np.isfinite(v)]
        out[f"{arm}_median_px"] = float(np.median(v)) if len(v) else math.nan
        out[f"{arm}_p90_px"] = float(np.percentile(v, 90)) if len(v) else math.nan
        out[f"{arm}_n"] = int(len(v))
    return out


# ====================================================================== bit-identity under a withheld perturbation


def check_withheld_perturbation_identity(img_t, img_f, prior_shift_yx, blocks, arc_xy, *,
                                         value_t: float = 1.0e6, value_f: float = math.nan,
                                         montage_shift_yx=None, from_montage_coarse: bool = False) -> dict:
    """Overwrite every withheld block grown by ``buffer_px`` in ``T`` (``value_t``) and, at the rounded prior, in
    ``F`` (``value_f``), then re-run ``A10`` and ``A11``: both must return bit-identical shifts.

    ``montage_shift_yx`` and ``from_montage_coarse`` are passed to ``A10`` unchanged, so the check can run in the
    production configuration; the montage coarse diagnostic is then compared as well (``coarse_bit_identical``)."""
    boxes = _block_boxes(blocks)
    grow = buffer_px()
    sx, sy = _round_shift(prior_shift_yx)

    def run(t, f):
        a10 = estimate_a10_strip_translation(t, f, prior_shift_yx, boxes, montage_shift_yx=montage_shift_yx,
                                             from_montage_coarse=from_montage_coarse)
        a11 = estimate_a11_cell_translation(t, f, prior_shift_yx, (a10["dx"], a10["dy"]), arc_xy, boxes)
        coarse = ((a10["montage"] or {}).get("coarse") or {})
        return ((a10["dx"], a10["dy"]), (a11["dx"], a11["dy"]), a11["refined"],
                (coarse.get("dx"), coarse.get("dy"), coarse.get("measured")), a10["prior_source"])

    base = run(img_t, img_f)
    t2, f2 = np.array(img_t, np.float64), np.array(img_f, np.float64)
    for bx0, by0, bx1, by1 in boxes:
        t2[max(0, by0 - grow):by1 + grow, max(0, bx0 - grow):bx1 + grow] = value_t
        f2[max(0, by0 + sy - grow):max(0, by1 + sy + grow), max(0, bx0 + sx - grow):max(0, bx1 + sx + grow)] = value_f
    changed = run(t2, f2)

    def diff(p, q):
        if not all(math.isfinite(v) for v in p + q):
            return math.nan
        return float(max(abs(p[0] - q[0]), abs(p[1] - q[1])))

    d10, d11 = diff(base[0], changed[0]), diff(base[1], changed[1])
    out = {"a10_max_abs_diff": d10, "a11_max_abs_diff": d11, "a10_bit_identical": d10 == 0.0,
           "a11_bit_identical": d11 == 0.0 and base[2] == changed[2], "a11_refined": bool(base[2]),
           "n_blocks": len(boxes), "buffer_px": grow, "prior_source": base[4],
           "from_montage_coarse": bool(from_montage_coarse and montage_shift_yx is not None)}
    if out["from_montage_coarse"]:
        measured = bool(base[3][2]) and bool(changed[3][2])
        dc = diff(base[3][:2], changed[3][:2]) if measured else math.nan
        out.update(coarse_max_abs_diff=dc, coarse_measured=measured,
                   coarse_bit_identical=bool(dc == 0.0) if measured else base[3][2] == changed[3][2])
    return out


# ====================================================================== summaries and kill gate A1


def summarize_arm(records, arm: str) -> dict:
    """Residual statistics of one arm over arc records (``map`` and ``arms[arm]`` with ``residual_px`` and
    ``null_residual_px``). An arc counts when its block residual is finite."""
    used = [r for r in records if arm in r.get("arms", {}) and r["arms"][arm].get("residual_px") is not None
            and math.isfinite(r["arms"][arm]["residual_px"])]
    values = np.asarray([r["arms"][arm]["residual_px"] for r in used], float)
    null = [r["arms"][arm].get("null_residual_px") for r in used]
    out = {"arm": arm, "n_arcs_measured": len(used), "n_maps": len({r["map"] for r in used}),
           "median_residual_px": float(np.median(values)) if len(values) else math.nan,
           "p90_residual_px": float(np.percentile(values, 90)) if len(values) else math.nan,
           "n_arcs_le_2px": int((values <= 2.0).sum())}
    out.update(null_separation(values, null))
    radial = np.asarray([r["arms"][arm].get("radial_px") for r in used], float)
    tangential = np.asarray([r["arms"][arm].get("tangential_px") for r in used], float)
    out["median_abs_radial_px"] = float(np.nanmedian(np.abs(radial))) if np.isfinite(radial).any() else math.nan
    out["median_abs_tangential_px"] = (float(np.nanmedian(np.abs(tangential)))
                                       if np.isfinite(tangential).any() else math.nan)
    return out


def evaluate_kill_gate_a1(arm_summaries, known_shift, candidates=("A10", "A11")) -> dict:
    """Kill gate A1 on the five frozen criteria, for every candidate arm; ``A00`` is reported, never selected.

    ``arm_summaries`` maps an arm to ``summarize_arm`` output and ``known_shift`` is ``summarize_known_shift``
    output. The selected arm is the passing candidate with the lowest median residual (``A10`` on a tie); if none
    passes, the candidate with the lowest median is named and the gate fails."""
    def le(x, limit):
        return bool(x is not None and math.isfinite(x) and x <= limit)

    def ge(x, limit):
        return bool(x is not None and math.isfinite(x) and x >= limit)

    arms = {}
    for arm, s in arm_summaries.items():
        recovery = known_shift.get(f"{arm.lower()}_median_px", math.nan)
        checks = {"median_residual_le_2px": le(s["median_residual_px"], A1_LIMITS["median_residual_px"]),
                  "p90_residual_le_5px": le(s["p90_residual_px"], A1_LIMITS["p90_residual_px"]),
                  "auc_vs_180_null_ge_0p90": ge(s["auc_vs_180_null"], A1_LIMITS["auc_vs_180_null"]),
                  "known_shift_recovery_median_le_0p5px": le(recovery, A1_LIMITS["known_shift_recovery_median_px"]),
                  "n_arcs_ge_30_and_n_maps_ge_4": bool(s["n_arcs_measured"] >= A1_LIMITS["n_arcs_measured"]
                                                       and s["n_maps"] >= A1_LIMITS["n_maps"])}
        arms[arm] = {"checks": checks, "passed": all(checks.values()), "known_shift_recovery_median_px": recovery,
                     "selectable": arm in candidates}
    pool = [a for a in candidates if a in arms]

    def rank(arm):
        median = arm_summaries[arm]["median_residual_px"]
        return (not arms[arm]["passed"], median if math.isfinite(median) else math.inf, pool.index(arm))

    selected = min(pool, key=rank) if pool else None
    passed = bool(selected is not None and arms[selected]["passed"])
    return {"arms": arms, "selected_arm": selected, "passed": passed, "status": "PASS" if passed else "KILL",
            "thresholds": dict(A1_LIMITS)}
