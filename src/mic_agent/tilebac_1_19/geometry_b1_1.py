# Copyright (c) 2026 Okayama University
# SPDX-License-Identifier: MIT
"""B1.1: zero-retraining refinement of the autonomous two-stage envelope geometry (Protocol Amendment 3b).

The Stage-1 network of ``geometry_v11`` is reused as it is: no weight is trained here and the five Stage-1
checkpoints are pinned by SHA-256 (``FROZEN_B1_CKPT_SHA256``). Only the deterministic geometry after the network
changes. Nothing in this module reads an annotation: every function takes the native tile and the Stage-1
probability maps (``om_int``, ``om_bnd``, ``im_bnd``) and nothing else.

Three arms form an ablation ladder; ``B1.1-C`` is the primary arm declared before the run.

* ``B1.1-A`` (``snap_b1_1_a``): the Stage-2 snap of ``geometry_v11`` with evidence-gated IM emission. An IM row is
  emitted only where Stage 1 supports it (a Stage-1 IM point on the inward ray within 12 rows along the arc, or a
  Stage-1 IM probability of at least ``t_bnd`` at the snapped IM position). No default IM offset exists in this
  module: an OM contour without any Stage-1 IM evidence is snapped alone and emitted as OM only. Stage-1 lines
  that Stage 2 does not cover are added back (``union_stage1_contours``).
* ``B1.1-B`` (``snap_b1_1_b``): ``B1.1-A`` with a per-row smoothed orientation (``orient_and_split_contour``: the
  contour is split where the inward side flips and rows without a clear side are dropped) and a coupled DP whose
  search is narrowed to +/- 4 px and whose costs are anchored to the Stage-1 boundary probability
  (``dp_cut_ribbon_prob_anchored``). The IM clamp equals the IM search range.
* ``B1.1-C`` (``snap_b1_1_c``): ``B1.1-B`` on Stage-1 contours moved to the sub-pixel probability ridge
  (``refine_contours_subpixel_4x``), with an OM support filter (``filter_om_by_support``) and the extended
  boundary-threshold grid ``T_BND_GRID_B1_1``.

Every snap function returns the final ``{"OM": [...], "IM": [...]}`` polylines together with the paired,
evidence-supported OM / IM runs (``snaps``) in the layout of ``geometry_v11.snap_autonomous_contours_1x``, so the
autonomous morphometry runs on evidence-supported pairs only.

``torch`` is never imported here: the module needs NumPy and SciPy only.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from . import geometry as G
from . import geometry_v11 as V
from .schema import TILE_PX

# SHA-256 of the five Stage-1 checkpoints of the committed 5-fold run. They are reused with zero training epochs.
FROZEN_B1_CKPT_SHA256 = {
    0: "97b3d34dac5c7877afc5f9c0ff2d2b2cff10128100f9901c9c07b572ffb51ab9",
    1: "b61266d2b660347ed5aa91e8802a029c224c2523ddd862c1d9f5f63282108626",
    2: "8c75a3aa25937387408465906b5a379056e04f5c360b14bf715ef01d19190175",
    3: "9e6cf8e2293a2bc8cc7f023789348dd825427d25d183ff7fec2822cd2853953e",
    4: "9dbb0c761ab4bfbaabf500c5479300f4448936ab797e4ab485d43ff5af645ea1",
}
T_INT_GRID = (0.40, 0.50, 0.60)
T_BND_GRID_FROZEN = (0.25, 0.30, 0.35, 0.40)                       # B1.1-A and B1.1-B: the grid of the 5-fold run
T_BND_GRID_B1_1 = (0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55)       # B1.1-C: extended before the run
ARM_A, ARM_B, ARM_C = "B1.1-A", "B1.1-B", "B1.1-C"
ARMS = (ARM_A, ARM_B, ARM_C)
PRIMARY_ARM = ARM_C
T_BND_GRIDS = {ARM_A: T_BND_GRID_FROZEN, ARM_B: T_BND_GRID_FROZEN, ARM_C: T_BND_GRID_B1_1}

# Parameters fixed before the run. None is selected on data except (t_int, t_bnd), on the early_stop SearchMap.
MIN_ROWS = 32                       # an OM contour needs this many rows to enter Stage 2
MIN_OUT_ROWS = 24                   # shortest emitted run (the tracer's minimum arc)
EDGE_TRIM = 6.0                     # px kept free along the tile edge
NORMAL_SIGMA = 8.0                  # px along the arc: smoothing before the normals are taken
HALF_WIDTH, EXTRA_MARGIN = 16, 8    # ribbon geometry, as in geometry_v11
IM_SEARCH = (-26.0, -3.0)           # inward ray range in which a Stage-1 IM point is looked for
IM_PRIOR_SIGMA = 8.0                # px along the arc: smoothing of the IM prior offset
IM_SUPPORT_ROWS = 12                # a found IM row supports this many rows on each side
UNION_PX = 6.0                      # a Stage-1 IM point further than this from every Stage-2 IM row is kept
MIN_SEPARATION, SOFT_SEPARATION, REPULSION, STEP_PENALTY = 3.0, 6.0, 0.5, 1.0
SEARCH_HALF_A, IM_CLAMP_A = 8, (-22.0, -5.0)                       # B1.1-A keeps the Stage-2 search of geometry_v11
SEARCH_HALF_B, IM_CLAMP_B, COUPLING_B = 4, IM_SEARCH, 0.5          # B1.1-B / C: +/- 4 px, clamp = search, coupled
ANCHOR_WEIGHT = 4.0                 # ridge-score units (noise sigma) per unit of Stage-1 boundary probability
PROBE_PX = 4.0                      # the interior probability is compared this far on both sides of a contour
ORI_SIGMA, ORI_MIN_ROW = 8.0, 0.05  # per-row orientation: smoothing along the arc and the smallest usable margin
ORI_MIN_SUPPORT = 0.10              # B1.1-C: mean interior margin an OM contour needs without an IM partner
SUBPIXEL_MAX_SHIFT_4X, SUBPIXEL_STEP_4X, SUBPIXEL_SMOOTH_SIGMA = 0.75, 0.5, 2.0
SUBPIXEL_FLAT = 1e-4                # probability differences below this carry no direction: the vertex stays
_QUALITY_KEYS = ("path_score_per_row", "edge_hit_fraction", "max_abs_offset", "mean_abs_step", "min_separation_px")


# ====================================================================== small helpers


def _float_maps(prob_4x) -> dict:
    return {key: np.asarray(prob_4x[key], np.float32) for key in ("om_int", "om_bnd", "im_bnd")}


def _inside(points, shape, edge_trim: float) -> np.ndarray:
    """Rows of ``points`` (``(x, y)``) at least ``edge_trim`` px inside an image of ``shape`` ``(ny, nx)``."""
    ny, nx = (int(v) for v in shape)
    p = np.asarray(points, float).reshape(-1, 2)
    return ((p >= edge_trim).all(axis=1) & (p[:, 0] <= nx - 1 - edge_trim) & (p[:, 1] <= ny - 1 - edge_trim)
            & np.isfinite(p).all(axis=1))


def _tree(lines):
    pts = [np.asarray(line, float).reshape(-1, 2) for line in lines if len(line)]
    return cKDTree(np.vstack(pts)) if pts else None


def prepare_contour(points, normal_sigma: float = NORMAL_SIGMA) -> tuple:
    """``(xy, normal, closed)`` of a traced polyline: resampled at 1 px, smoothed along the arc, with unit normals
    whose sign is not yet meaningful. A polyline of at least 120 rows whose ends are within 6 px is a closed ring
    (the rule of ``geometry_v11.snap_autonomous_contours_1x``)."""
    pts = np.asarray(points, float).reshape(-1, 2)
    closed = bool(len(pts) >= 120 and float(np.hypot(*(pts[-1] - pts[0]))) <= 6.0)
    if closed:
        xy = G.resample_closed(G.smooth_curve(G.resample_closed(pts), True, sigma=normal_sigma))
    else:
        xy = G.resample_open(G.smooth_curve(G.resample_open(pts), False, sigma=normal_sigma))
    return xy, G.outward_normals(xy, closed), closed


def interior_margin(xy, normal, om_int_4x, probe_px: float = PROBE_PX) -> np.ndarray:
    """Per row ``P(xy - probe n) - P(xy + probe n)`` of the Stage-1 OM interior map: positive where ``normal``
    points out of the predicted cell."""
    return (V.sample_4x_map(om_int_4x, xy - probe_px * normal)
            - V.sample_4x_map(om_int_4x, xy + probe_px * normal)).astype(np.float64)


def im_prior_offsets(xy, normal, im_tree, im_search=IM_SEARCH) -> tuple:
    """``(offset, found)``: per row the signed distance along ``normal`` (negative is inward) to the nearest
    Stage-1 IM point on the inward ray within ``im_search``; ``NaN`` and ``found = False`` where there is none.
    No default value is ever filled in."""
    offset = np.full(len(xy), np.nan)
    if im_tree is not None and len(xy):
        nearest = np.full(len(xy), 1.5)
        for r in np.arange(float(im_search[0]), float(im_search[1]) + 0.25, 0.5):
            d, _ = im_tree.query(xy + r * normal, distance_upper_bound=1.5)
            hit = d < nearest
            offset[hit], nearest[hit] = r, d[hit]
    return offset, np.isfinite(offset)


def dilate_rows(mask, rows: int, closed: bool = False) -> np.ndarray:
    """``mask`` grown by ``rows`` rows on each side along the arc (around the seam on a closed ring)."""
    mask = np.asarray(mask, bool)
    rows = int(rows)
    if rows <= 0 or not mask.any():
        return mask.copy()
    structure = np.ones(2 * rows + 1, bool)
    if closed and len(mask) > rows:
        ext = np.r_[mask[-rows:], mask, mask[:rows]]
        return ndimage.binary_dilation(ext, structure=structure)[rows:-rows]
    return ndimage.binary_dilation(mask, structure=structure)


def sample_4x_ribbon(map_4x, xy, normal, half_width: int, center_offset=None) -> np.ndarray:
    """``[N, 2 * half_width + 1]`` bilinear samples of a 4x map at ``xy[s] + (center_offset[s] + u) normal[s]``:
    the Stage-1 probability on the grid of ``geometry.sample_ribbon``."""
    xy, normal = np.asarray(xy, float), np.asarray(normal, float)
    u = np.arange(-int(half_width), int(half_width) + 1, dtype=float)
    centre = np.zeros(len(xy)) if center_offset is None else np.asarray(center_offset, float)
    pos = xy[:, None, :] + (centre[:, None] + u[None, :])[..., None] * normal[:, None, :]
    return V.sample_4x_map(map_4x, pos.reshape(-1, 2)).reshape(len(xy), len(u)).astype(np.float64)


# ====================================================================== B1.1-B: orientation and anchored DP


def orient_and_split_contour(xy, normal, om_int_4x, closed: bool, *, probe_px: float = PROBE_PX,
                             sigma: float = ORI_SIGMA, ori_min: float = ORI_MIN_ROW,
                             min_out_rows: int = MIN_OUT_ROWS) -> list:
    """Split a contour where its inward side flips.

    ``ori(s)`` is ``interior_margin`` smoothed along the arc (``sigma`` rows; around the seam on a closed ring).
    Rows with ``|ori| < ori_min`` are dropped. The remaining rows form contiguous runs of one sign; a run of at
    least ``min_out_rows`` rows becomes a piece whose normals point outward (``normal`` where ``ori > 0``, its
    negative where ``ori < 0``). A closed ring stays closed only if every row has the same sign and none is
    dropped; every other piece is open. Returns mappings with ``xy``, ``normal``, ``closed``, ``rows`` (indices
    into the input), ``sign``, ``orientation`` (mean ``|ori|``) and ``margin`` (mean unsmoothed ``|margin|``),
    ordered by their first row."""
    xy, normal = np.asarray(xy, float), np.asarray(normal, float)
    n = len(xy)
    if n == 0:
        return []
    raw = interior_margin(xy, normal, om_int_4x, probe_px)
    ori = ndimage.gaussian_filter1d(raw, float(sigma), mode="wrap" if closed else "nearest")
    pieces = []
    for sign in (1.0, -1.0):
        mask = sign * ori >= float(ori_min)
        if closed and mask.all():
            return [{"xy": xy, "normal": sign * normal, "closed": True, "rows": np.arange(n), "sign": sign,
                     "orientation": float(np.mean(np.abs(ori))), "margin": float(np.mean(np.abs(raw)))}]
        if closed:
            spans = [(start + np.arange(length)) % n for start, length in G.circular_runs(mask)
                     if length >= min_out_rows]
        else:
            spans = [np.arange(a, b) for a, b in G.runs(mask, min_out_rows)]
        for rows in spans:
            pieces.append({"xy": xy[rows], "normal": sign * normal[rows], "closed": False, "rows": rows,
                           "sign": sign, "orientation": float(np.mean(np.abs(ori[rows]))),
                           "margin": float(np.mean(np.abs(raw[rows])))})
    pieces.sort(key=lambda piece: int(piece["rows"][0]))
    return pieces


def dp_cut_ribbon_prob_anchored(ribbon, anchor, *, partner=None, partner_anchor=None, separation=None,
                                anchor_weight: float = ANCHOR_WEIGHT, search_half: int = SEARCH_HALF_B,
                                coupling: float = COUPLING_B, min_separation: float = MIN_SEPARATION,
                                soft_separation: float = SOFT_SEPARATION, repulsion: float = REPULSION,
                                step_penalty: float = STEP_PENALTY, max_step: int = 1, closed: bool = False,
                                polarity: int = G.RIDGE_POLARITY, sigma_u: float = 1.5,
                                sigma_s: float = 2.0) -> dict:
    """Ridge path through a prior-centred native ribbon, anchored to the Stage-1 boundary probability.

    ``ribbon`` is ``[N, W]`` (odd ``W``) as cut by ``geometry.lwo_crop_stack`` and ``anchor`` the Stage-1 boundary
    probability on the same grid (``sample_4x_ribbon``). The score of a column is the frozen ridge response
    (``geometry.ridge_response``, noise units) plus ``anchor_weight * anchor``; the path is the integer column
    offset per row within ``+/- search_half`` found by the frozen Viterbi pass (``|step| <= max_step``,
    ``step_penalty`` per pixel of step).

    Coupled mode: with ``partner`` / ``partner_anchor`` (the second membrane, same shape) and ``separation[s]``
    (prior distance between the two centres, ``> 0``) both paths are solved jointly with the pair cost of
    ``geometry.dp_cut_ribbon``: the distance ``separation + offset - partner_offset`` may not fall below
    ``min_separation``, costs ``repulsion`` per pixel below ``soft_separation``, and ``coupling`` charges
    ``|offset - partner_offset|`` so that the IM follows a common shift of the OM. Without a partner the single
    membrane is solved alone. A closed ring is solved with wrap-around padding.

    Returns ``offset`` (and ``partner_offset`` in coupled mode, else ``None``) and ``quality``."""
    x, a = np.asarray(ribbon, np.float64), np.asarray(anchor, np.float64)
    if x.ndim != 2 or x.shape[1] % 2 == 0 or x.shape[0] == 0:
        raise ValueError("ribbon must be [N, W] with N > 0 and odd W")
    if a.shape != x.shape:
        raise ValueError("the probability anchor must have the shape of the ribbon")
    n, w = x.shape
    centre, search = (w - 1) // 2, int(search_half)
    if not 0 <= search <= centre:
        raise ValueError("search_half must lie within the ribbon half-width")
    coupled = partner is not None
    lo, hi = centre - search, centre + search + 1
    states = np.arange(-search, search + 1)
    pad = min(n, 64) if closed else 0
    rows = np.arange(n)
    if pad:
        rows = np.r_[rows[-pad:], rows, rows[:pad]]
    core = slice(pad, len(rows) - pad) if pad else slice(None)
    at = np.arange(len(rows))

    def scores(image, prob):
        ridge = G.ridge_response(image[rows], polarity, sigma_u, sigma_s)[:, lo:hi]
        return ridge + float(anchor_weight) * np.nan_to_num(prob[rows][:, lo:hi]), ridge

    score, ridge = scores(x, a)
    partner_offset = None
    if coupled:
        y = np.asarray(partner, np.float64)
        b = np.asarray(partner_anchor, np.float64) if partner_anchor is not None else None
        if y.shape != x.shape or b is None or b.shape != x.shape or separation is None:
            raise ValueError("coupled mode needs a partner ribbon, a partner anchor and a separation per row")
        sep = np.broadcast_to(np.asarray(separation, float), (n,))
        score_b, _ = scores(y, b)
        diff = states[:, None] - states[None, :]

        def pair_cost(r):
            dist = sep[rows[r]] + diff
            cost = repulsion * np.clip(soft_separation - dist, 0.0, None) + coupling * np.abs(diff)
            return np.where(dist < min_separation, np.inf, cost)

        pa, pb = G._viterbi_pair(score, score_b, pair_cost, max_step, step_penalty)
        partner_offset = states[pb[core]]
    else:
        pa = G._viterbi(score, max_step, step_penalty)
    offset = states[pa[core]]
    step = np.abs(np.diff(offset)) if n > 1 else np.zeros(0)
    quality = {"path_score_per_row": float(ridge[at, pa][core].mean()),
               "anchor_per_row": float(np.nan_to_num(a[rows][:, lo:hi])[at, pa][core].mean()),
               "edge_hit_fraction": float((np.abs(offset) >= search).mean()) if search > 0 else 0.0,
               "max_abs_offset": int(np.abs(offset).max()), "mean_abs_step": float(step.mean()) if len(step) else 0.0,
               "min_separation_px": None, "search_half": search, "coupled": bool(coupled)}
    if coupled:
        dist = sep + offset - partner_offset
        if not np.isfinite(dist).all() or float(dist.min()) < min_separation:
            raise ValueError("no path keeps the minimum separation")
        quality["min_separation_px"] = float(dist.min())
        quality["partner_max_abs_offset"] = int(np.abs(partner_offset).max())
    return {"offset": offset, "partner_offset": partner_offset, "quality": quality}


# ====================================================================== B1.1-C: sub-pixel ridge and support filter


def refine_contours_subpixel_4x(contours_1x, bnd_prob_4x, *, max_shift_4x: float = SUBPIXEL_MAX_SHIFT_4X,
                                smooth_sigma: float = SUBPIXEL_SMOOTH_SIGMA, step_4x: float = SUBPIXEL_STEP_4X,
                                edge_trim: float = EDGE_TRIM, min_rows: int = MIN_OUT_ROWS,
                                tile_shape=None) -> list:
    """Move traced Stage-1 polylines (native pixels) onto the sub-pixel ridge of their 4x boundary probability.

    Each vertex is mapped to 4x coordinates (``to_4x``). The probability (cubic spline of ``bnd_prob_4x``) is read
    at ``u = -step_4x, 0, +step_4x`` px (4x) along the unit normal of the lightly smoothed polyline. Where the
    three values are concave the vertex moves to the vertex of their parabola,
    ``delta = step_4x * 0.5 * (p[-1] - p[+1]) / (p[-1] - 2 p[0] + p[+1])``; elsewhere it moves ``step_4x`` toward the
    higher value, and it stays where the probability is flat (differences below ``SUBPIXEL_FLAT``). Every move is
    clamped to ``+/- max_shift_4x`` px (4x). The result is mapped back (``to_1x``),
    smoothed along the arc (``smooth_sigma`` native px, end points kept), resampled at 1 px and cut wherever it
    comes within ``edge_trim`` px of the tile edge; runs shorter than ``min_rows`` rows (the tracer's minimum arc)
    are not produced by the cut. The order of the input polylines is kept."""
    prob = np.asarray(bnd_prob_4x, np.float32)
    lines = [np.asarray(c, float).reshape(-1, 2) for c in contours_1x]
    if not any(len(line) >= 3 for line in lines):
        return [line for line in lines if len(line)]
    shape = tile_shape if tile_shape is not None else (prob.shape[0] * V.BIN_FACTOR, prob.shape[1] * V.BIN_FACTOR)
    spline = ndimage.spline_filter(prob.astype(np.float64), order=3, mode="nearest")
    reach, step = float(max_shift_4x), float(step_4x)
    out = []
    for pts in lines:
        if len(pts) < 3:
            if len(pts):
                out.append(pts)
            continue
        normal = G.outward_normals(G.smooth_curve(pts, False, sigma=smooth_sigma) if smooth_sigma > 0 else pts, False)
        p4 = V.to_4x(pts)

        def read(u, _p4=p4, _n=normal):
            q = _p4 + u * _n
            return ndimage.map_coordinates(spline, [q[:, 1], q[:, 0]], order=3, mode="nearest", prefilter=False)

        below, here, above = read(-step), read(0.0), read(step)
        denom = below - 2.0 * here + above
        concave = denom < -SUBPIXEL_FLAT
        vertex = step * 0.5 * (below - above) / np.where(concave, denom, -1.0)
        uphill = np.where(np.abs(above - below) > SUBPIXEL_FLAT, np.sign(above - below), 0.0) * min(step, reach)
        delta = np.clip(np.where(concave, vertex, uphill), -reach, reach)
        moved = V.to_1x(p4 + delta[:, None] * normal)
        if smooth_sigma > 0:
            moved = G.smooth_curve(moved, False, sigma=smooth_sigma)
        line = G.resample_open(moved)
        keep = _inside(line, shape, edge_trim)
        out += [line[a:b] for a, b in G.runs(keep, max(2, min(int(min_rows), len(line))))]
    return out


def filter_om_by_support(xy, normal, om_int_4x, im_found_fraction: float, *, ori_min: float = ORI_MIN_SUPPORT,
                         probe_px: float = PROBE_PX) -> bool:
    """Whether an OM contour is kept: its mean absolute interior margin
    ``mean(|P(xy - probe n) - P(xy + probe n)|)`` of the Stage-1 OM interior map is at least ``ori_min``, or it has
    a Stage-1 IM partner on its inward ray (``im_found_fraction > 0``)."""
    if float(im_found_fraction) > 0.0:
        return True
    if len(xy) == 0:
        return False
    return bool(float(np.mean(np.abs(interior_margin(xy, normal, om_int_4x, probe_px)))) >= float(ori_min))


def supported_om_contours(contours, im_contours, om_int_4x, *, ori_min: float = ORI_MIN_SUPPORT,
                          probe_px: float = PROBE_PX, im_search=IM_SEARCH) -> list:
    """The OM polylines that pass ``filter_om_by_support`` when taken whole: the normals are turned outward by the
    sign of the mean interior margin and the IM partner is looked for on the inward ray. Where the mean margin is
    below ``ORI_MIN_ROW`` in size no side is inward, so no IM partner is counted (the per-row rule of
    ``orient_and_split_contour``)."""
    tree, kept = _tree(im_contours), []
    for contour in contours:
        pts = np.asarray(contour, float).reshape(-1, 2)
        if len(pts) < 3:
            continue
        xy, normal, _ = prepare_contour(pts)
        side = float(np.mean(interior_margin(xy, normal, om_int_4x, probe_px)))
        fraction = 0.0
        if abs(side) >= ORI_MIN_ROW:
            normal = -normal if side < 0 else normal
            fraction = float(im_prior_offsets(xy, normal, tree, im_search)[1].mean())
        if filter_om_by_support(xy, normal, om_int_4x, fraction, ori_min=ori_min, probe_px=probe_px):
            kept.append(pts)
    return kept


# ====================================================================== Stage 2 (shared by the three arms)


def snap_stage2(tile_1x, om_contours, im_contours, prob_4x, t_bnd: float, *, per_row_orientation: bool,
                prob_anchored: bool, om_support_filter: bool, search_half: int, im_clamp, coupling: float,
                anchor_weight: float = ANCHOR_WEIGHT, min_rows: int = MIN_ROWS, min_out_rows: int = MIN_OUT_ROWS,
                half_width: int = HALF_WIDTH, extra_margin: int = EXTRA_MARGIN, edge_trim: float = EDGE_TRIM,
                im_search=IM_SEARCH, im_support_rows: int = IM_SUPPORT_ROWS, min_separation: float = MIN_SEPARATION,
                soft_separation: float = SOFT_SEPARATION, repulsion: float = REPULSION,
                step_penalty: float = STEP_PENALTY, probe_px: float = PROBE_PX) -> dict:
    """Snap the Stage-1 OM contours of at least ``min_rows`` rows onto the native tile; no annotation is read.

    Per contour: ``prepare_contour``; the normals are turned outward either by the sign of the mean interior
    margin (``per_row_orientation = False``, as in ``geometry_v11``) or per row by ``orient_and_split_contour``.
    On each piece the Stage-1 IM is looked for on the inward ray (``im_prior_offsets``).

    * With IM evidence on at least one row, the IM prior offset is interpolated between the found rows, smoothed
      and clamped to ``im_clamp``; OM and IM are solved jointly (``dp_cut_ribbon_prob_anchored`` when
      ``prob_anchored``, else ``geometry.dp_cut_ribbon``). An IM row is *supported* where a found row lies within
      ``im_support_rows`` rows along the arc or the Stage-1 IM probability at the snapped IM position is at least
      ``t_bnd``. IM is emitted only along supported runs of at least ``min_out_rows`` rows that also lie inside
      the tile and keep ``min_separation``; the same rows give the paired run for the morphometry.
    * Without any IM evidence the OM is solved alone and emitted as OM only. No IM position is invented.

    Every OM row inside the tile is emitted (runs of at least ``min_out_rows`` rows). With ``om_support_filter`` a
    piece that fails ``filter_om_by_support`` is rejected. A piece whose DP cannot be solved is emitted unchanged
    as OM, so a Stage-1 line is never lost to a numerical failure.

    Returns ``om_lines``, ``im_lines``, ``snaps`` (one mapping per paired run: ``OM``, ``IM``, ``separation_px``,
    ``closed``, ``source``, ``quality``) and ``counts``."""
    image = tile_1x
    shape = image.shape
    om_int, om_bnd, im_bnd = prob_4x["om_int"], prob_4x["om_bnd"], prob_4x["im_bnd"]
    im_tree = _tree(im_contours)
    total = int(half_width) + int(extra_margin)
    om_lines, im_lines, snaps = [], [], []
    counts = {"om_contours_in": 0, "pieces": 0, "pieces_coupled": 0, "pieces_om_only": 0, "pieces_rejected": 0,
              "pieces_dp_failed": 0, "rows_om": 0, "rows_im": 0, "rows_im_unsupported": 0}
    for source, contour in enumerate(om_contours):
        pts = np.asarray(contour, float).reshape(-1, 2)
        if len(pts) < min_rows:
            continue                                             # short lines are added back by the union
        counts["om_contours_in"] += 1
        xy, normal, closed = prepare_contour(pts)
        if per_row_orientation:
            pieces = orient_and_split_contour(xy, normal, om_int, closed, probe_px=probe_px,
                                              min_out_rows=min_out_rows)
        else:
            margin = interior_margin(xy, normal, om_int, probe_px)
            sign = -1.0 if float(np.mean(margin)) < 0 else 1.0
            pieces = [{"xy": xy, "normal": sign * normal, "closed": closed, "rows": np.arange(len(xy)), "sign": sign,
                       "orientation": float(abs(np.mean(margin))), "margin": float(np.mean(np.abs(margin)))}]
        for piece in pieces:
            pxy, pn, pclosed = piece["xy"], piece["normal"], bool(piece["closed"])
            if len(pxy) < 2:
                continue
            counts["pieces"] += 1
            offset, found = im_prior_offsets(pxy, pn, im_tree, im_search)
            if om_support_filter and not filter_om_by_support(pxy, pn, om_int, float(found.mean()),
                                                              probe_px=probe_px):
                counts["pieces_rejected"] += 1
                continue
            coupled = bool(found.any())
            try:
                if coupled:
                    at = np.arange(len(pxy))
                    offset = np.interp(at, at[found], offset[found])
                    offset = ndimage.gaussian_filter1d(offset, IM_PRIOR_SIGMA, mode="wrap" if pclosed else "nearest")
                    offset = np.clip(offset, float(im_clamp[0]), float(im_clamp[1]))
                    stack = G.lwo_crop_stack(image, pxy, pn, offset, half_width=half_width,
                                             extra_margin=extra_margin)
                    if prob_anchored:
                        dp = dp_cut_ribbon_prob_anchored(
                            stack.om, sample_4x_ribbon(om_bnd, pxy, pn, total), partner=stack.im,
                            partner_anchor=sample_4x_ribbon(im_bnd, pxy, pn, total, offset), separation=-offset,
                            anchor_weight=anchor_weight, search_half=search_half, coupling=coupling,
                            min_separation=min_separation, soft_separation=soft_separation, repulsion=repulsion,
                            step_penalty=step_penalty, closed=pclosed)
                        move, partner_move, quality = dp["offset"], dp["partner_offset"], dp["quality"]
                    else:
                        cut = G.dp_cut_ribbon(stack.om, None, search_half=search_half, out_half=half_width,
                                              partner=stack.im, separation=-offset, min_separation=min_separation,
                                              soft_separation=soft_separation, repulsion=repulsion,
                                              step_penalty=step_penalty, coupling=coupling, closed=pclosed)
                        move, partner_move, quality = cut.offset, cut.partner_offset, cut.quality
                else:
                    ribbon, _ = G.sample_ribbon(image, pxy, pn, total)
                    if prob_anchored:
                        dp = dp_cut_ribbon_prob_anchored(ribbon, sample_4x_ribbon(om_bnd, pxy, pn, total),
                                                         anchor_weight=anchor_weight, search_half=search_half,
                                                         step_penalty=step_penalty, closed=pclosed)
                        move, quality = dp["offset"], dp["quality"]
                    else:
                        cut = G.dp_cut_ribbon(ribbon, None, search_half=search_half, out_half=half_width,
                                              step_penalty=step_penalty, closed=pclosed)
                        move, quality = cut.offset, cut.quality
                    partner_move = None
            except (ValueError, FloatingPointError):
                counts["pieces_dp_failed"] += 1
                keep = _inside(pxy, shape, edge_trim)
                om_lines += [pxy[a:b] for a, b in G.runs(keep, min_out_rows)]
                continue
            om = pxy + move[:, None] * pn
            om_ok = _inside(om, shape, edge_trim)
            for a, b in G.runs(om_ok, min_out_rows):
                om_lines.append(om[a:b])
                counts["rows_om"] += b - a
            if not coupled:
                counts["pieces_om_only"] += 1
                continue
            counts["pieces_coupled"] += 1
            im = pxy + (offset + partner_move)[:, None] * pn
            separation = move - (offset + partner_move)
            supported = dilate_rows(found, im_support_rows, pclosed) | (V.sample_4x_map(im_bnd, im) >= float(t_bnd))
            im_ok = supported & om_ok & _inside(im, shape, edge_trim) & (separation >= min_separation)
            counts["rows_im_unsupported"] += int((~supported).sum())
            base = {key: quality.get(key) for key in _QUALITY_KEYS}
            base.update(orientation_score=float(piece["orientation"]), interior_margin=float(piece["margin"]),
                        im_prior_fraction=float(found.mean()), im_supported_fraction=float(supported.mean()),
                        rows=int(len(pxy)), piece_first_row=int(piece["rows"][0]), search_half=int(search_half),
                        prob_anchored=bool(prob_anchored))
            for a, b in G.runs(im_ok, min_out_rows):
                im_lines.append(im[a:b])
                counts["rows_im"] += b - a
                snaps.append({"OM": om[a:b], "IM": im[a:b], "separation_px": separation[a:b], "source": int(source),
                              "closed": bool(pclosed and a == 0 and b == len(pxy)), "quality": dict(base)})
    return {"om_lines": om_lines, "im_lines": im_lines, "snaps": snaps, "counts": counts}


def union_stage1_contours(stage1_contours, stage2_om_lines, stage2_im_lines, *, im_lines_for_morph=None,
                          min_rows: int = MIN_ROWS, min_out_rows: int = MIN_OUT_ROWS, edge_trim: float = EDGE_TRIM,
                          union_px: float = UNION_PX, tile_shape=(TILE_PX, TILE_PX)) -> dict:
    """Final ``{"OM": [...], "IM": [...]}`` of an arm: the Stage-2 lines plus the Stage-1 lines Stage 2 does not
    cover, so Stage 2 cannot lose a Stage-1 detection.

    * OM: every Stage-1 OM polyline too short for Stage 2 (``min_out_rows <= rows < min_rows``) is added, cut to
      the rows at least ``edge_trim`` px inside the tile.
    * IM: every Stage-1 IM point further than ``union_px`` px from all emitted Stage-2 IM rows (and from
      ``im_lines_for_morph``, the paired IM runs, when given) is kept; contiguous runs of at least
      ``min_out_rows`` such rows inside the tile are added.

    Stage-1 OM polylines of at least ``min_rows`` rows are represented by their Stage-2 result and not repeated."""
    om = [np.asarray(line, float).reshape(-1, 2) for line in stage2_om_lines if len(line)]
    im = [np.asarray(line, float).reshape(-1, 2) for line in stage2_im_lines if len(line)]
    for contour in stage1_contours["OM"]:
        pts = np.asarray(contour, float).reshape(-1, 2)
        if min_out_rows <= len(pts) < min_rows:
            om += [pts[a:b] for a, b in G.runs(_inside(pts, tile_shape, edge_trim), min_out_rows)]
    tree = _tree(im + [np.asarray(line, float).reshape(-1, 2) for line in (im_lines_for_morph or ())])
    for contour in stage1_contours["IM"]:
        pts = np.asarray(contour, float).reshape(-1, 2)
        if not len(pts):
            continue
        free = _inside(pts, tile_shape, edge_trim)
        if tree is not None:
            free &= tree.query(pts)[0] > float(union_px)
        im += [pts[a:b] for a, b in G.runs(free, min_out_rows)]
    return {"OM": om, "IM": im}


# ====================================================================== the three arms


def stage1_contours(prob_4x, t_int: float, t_bnd: float) -> dict:
    """The traced Stage-1 polylines (``geometry_v11.contours_from_probabilities_4x``) of one tile."""
    return V.contours_from_probabilities_4x(_float_maps(prob_4x), float(t_int), float(t_bnd))


def _arm(arm: str, tile_1x, prob, stage1: dict, t_int: float, t_bnd: float, **mode) -> dict:
    snapped = snap_stage2(tile_1x, stage1["OM"], stage1["IM"], prob, t_bnd, **mode)
    contours = union_stage1_contours(stage1, snapped["om_lines"], snapped["im_lines"],
                                     im_lines_for_morph=[s["IM"] for s in snapped["snaps"]],
                                     tile_shape=tile_1x.shape)
    counts = dict(snapped["counts"], stage1_om=len(stage1["OM"]), stage1_im=len(stage1["IM"]),
                  out_om=len(contours["OM"]), out_im=len(contours["IM"]), paired_runs=len(snapped["snaps"]))
    return {"arm": arm, "t_int": float(t_int), "t_bnd": float(t_bnd), "contours": contours,
            "snaps": snapped["snaps"], "stage1": stage1, "counts": counts}


def snap_b1_1_a(tile_1x, prob_4x, t_int: float, t_bnd: float, *, stage1: dict = None) -> dict:
    """Ablation 1, ``B1.1-A``: the Stage-2 search of ``geometry_v11`` (+/- 8 px, whole-contour orientation, plain
    ridge DP) with evidence-gated IM emission and the Stage-1 union. ``stage1`` may pass the traced Stage-1
    polylines of the same ``(t_int, t_bnd)`` to avoid tracing them again."""
    prob = _float_maps(prob_4x)
    stage1 = stage1 if stage1 is not None else stage1_contours(prob, t_int, t_bnd)
    return _arm(ARM_A, tile_1x, prob, stage1, t_int, t_bnd, per_row_orientation=False, prob_anchored=False,
                om_support_filter=False, search_half=SEARCH_HALF_A, im_clamp=IM_CLAMP_A, coupling=0.0)


def snap_b1_1_b(tile_1x, prob_4x, t_int: float, t_bnd: float, *, stage1: dict = None) -> dict:
    """Ablation 2, ``B1.1-B``: ``B1.1-A`` with the per-row orientation split and the +/- 4 px probability-anchored
    coupled DP (IM clamp equal to the IM search range)."""
    prob = _float_maps(prob_4x)
    stage1 = stage1 if stage1 is not None else stage1_contours(prob, t_int, t_bnd)
    return _arm(ARM_B, tile_1x, prob, stage1, t_int, t_bnd, per_row_orientation=True, prob_anchored=True,
                om_support_filter=False, search_half=SEARCH_HALF_B, im_clamp=IM_CLAMP_B, coupling=COUPLING_B)


def snap_b1_1_c(tile_1x, prob_4x, t_int: float, t_bnd: float, *, stage1: dict = None) -> dict:
    """Primary arm, ``B1.1-C``: ``B1.1-B`` on sub-pixel refined Stage-1 contours with the OM support filter. The
    filter applies to every OM output: the Stage-2 pieces and the short Stage-1 lines added back by the union.
    ``t_bnd`` is selected on ``T_BND_GRID_B1_1``."""
    prob = _float_maps(prob_4x)
    stage1 = stage1 if stage1 is not None else stage1_contours(prob, t_int, t_bnd)
    shape = tile_1x.shape
    refined = {"OM": refine_contours_subpixel_4x(stage1["OM"], prob["om_bnd"], tile_shape=shape),
               "IM": refine_contours_subpixel_4x(stage1["IM"], prob["im_bnd"], tile_shape=shape)}
    short = [line for line in refined["OM"] if len(line) < MIN_ROWS]
    kept_short = supported_om_contours(short, refined["IM"], prob["om_int"])
    refined["OM"] = [line for line in refined["OM"] if len(line) >= MIN_ROWS] + kept_short
    out = _arm(ARM_C, tile_1x, prob, refined, t_int, t_bnd, per_row_orientation=True, prob_anchored=True,
               om_support_filter=True, search_half=SEARCH_HALF_B, im_clamp=IM_CLAMP_B, coupling=COUPLING_B)
    out["counts"]["short_om_rejected"] = len(short) - len(kept_short)
    return out


SNAP_FUNCTIONS = {ARM_A: snap_b1_1_a, ARM_B: snap_b1_1_b, ARM_C: snap_b1_1_c}


def contours_and_snaps_b1_1(arm: str, tile_1x, prob_4x, t_int: float, t_bnd: float, *, stage1: dict = None) -> tuple:
    """``(contours, snaps)`` of one arm on one tile: the final ``{"OM": [...], "IM": [...]}`` polylines that are
    scored, and the paired evidence-supported runs the autonomous morphometry is measured on."""
    if arm not in SNAP_FUNCTIONS:
        raise ValueError(f"unknown B1.1 arm {arm!r}")
    result = SNAP_FUNCTIONS[arm](tile_1x, prob_4x, t_int, t_bnd, stage1=stage1)
    return result["contours"], result["snaps"]


def threshold_grid(arm: str) -> list:
    """The ``(t_int, t_bnd)`` pairs an arm is selected over (on the early_stop SearchMap only)."""
    return [(float(ti), float(tb)) for ti in T_INT_GRID for tb in T_BND_GRIDS[arm]]


def checkpoint_digest_problem(fold: int, digest: str):
    """Reason the SHA-256 ``digest`` of a fold's checkpoint is not the pinned one, else ``None``."""
    expected = FROZEN_B1_CKPT_SHA256.get(int(fold)) if not isinstance(fold, bool) else None
    if expected is None:
        return f"fold {fold!r} has no pinned Stage-1 checkpoint"
    if not isinstance(digest, str) or digest.lower() != expected:
        return f"fold {fold}: checkpoint SHA-256 {str(digest)[:16]} is not the pinned {expected[:16]}"
    return None

