# Copyright (c) 2026 Okayama University
# SPDX-License-Identifier: MIT
"""Track S dual-head envelope U-Net: supervision targets, model factory, tiled inference and open-contour tracing.

Original code. Target building and contour tracing use numpy and scipy only; ``build_unet`` and
``predict_tile_probabilities`` import ``torch`` lazily, so importing this module never imports ``torch``.

Supervision follows the open-contour rule: only annotated OM / IM polylines are rasterised. Artificial closure
chords along a tile border are never drawn, and pixels near them, near the tile border and (when flagged) near
un-stitched quadrant cuts are removed from the loss through ``valid_mask``. Points are ``(x, y)`` in tile pixels.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order

from .schema import QUAD_PX

CHANNELS = (24, 48, 96, 192)
SDF_CLIP_PX = 16.0
BOUNDARY_SIGMA_PX = 2.0
CROP_PX = 512
CROP_STRIDE_PX = 384
ENSEMBLE_THRESHOLDS = (0.3, 0.5, 0.7)
CORRIDOR_PX = 24
NORM_CLIP = 6.0
MAX_COMPONENT_PX = 200_000                        # a larger thresholded blob is not a membrane band: never traced
ARMS = ("S10", "S11", "S12")
_MODEL_CLASSES = {}


def _field(cell, name, default=None):
    return cell.get(name, default) if isinstance(cell, Mapping) else getattr(cell, name, default)


def _densify(points, closed: bool, step: float = 0.5) -> np.ndarray:
    """Resample polyline rows ``(x, y, ...)`` at ``step`` px spacing; a closed ring keeps its real last segment."""
    pts = np.asarray(points, float)
    if closed:
        pts = np.vstack([pts, pts[:1]])
    s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(pts[:, :2], axis=0).T))]
    if s[-1] <= 0:
        return pts[:1]
    at = np.linspace(0.0, s[-1], int(np.ceil(s[-1] / step)) + 1)
    return np.column_stack([np.interp(at, s, pts[:, k]) for k in range(pts.shape[1])])


def _pixels(dense, shape):
    r, c = np.rint(dense[:, 1]).astype(int), np.rint(dense[:, 0]).astype(int)
    keep = (r >= 0) & (r < shape[0]) & (c >= 0) & (c < shape[1])
    return r[keep], c[keep], keep


def build_tile_supervision(tile_shape, cells, *, sdf_clip_px: float = SDF_CLIP_PX,
                           boundary_sigma_px: float = BOUNDARY_SIGMA_PX, border_exclude_px: int = 4,
                           chord_exclude_px: int = 8, corridor_px: int = CORRIDOR_PX,
                           quadrant_cuts: bool = False) -> dict:
    """Per-tile training targets from open OM / IM contours.

    Each cell (a ``geometry.Cell`` or a mapping) provides ``xy`` (OM), ``im_xy`` (IM), ``closed`` and optionally
    ``normal`` (outward unit normals), ``border_chords`` (list of ``((x0, y0), (x1, y1))`` artificial closures)
    and ``quadrant_cut``. Returned arrays have shape ``tile_shape``:

    - ``skel_om`` / ``skel_im``: 1-px open centrelines (uint8); ``bnd_om`` / ``bnd_im``: ``exp(-d^2 / 2 sigma^2)``.
    - ``int_om`` / ``int_im``: nested interiors (uint8). Complete cells (closed, no chord) are filled. For an
      incomplete cell the interior is labelled only inside the ``corridor_px`` band around its arc, on the inward
      side of the normal; without normals it is left unlabelled.
    - ``sdf_om`` / ``sdf_im``: signed distance (positive inside) divided by ``sdf_clip_px``, clipped to [-1, 1].
    - ``valid_mask``: 0 within ``border_exclude_px`` of the tile border, within ``chord_exclude_px`` of a closure
      chord and (if flagged) within ``border_exclude_px`` of a quadrant cut.
    - ``int_valid``: ``valid_mask`` restricted to pixels whose interior label is known. If the tile has any
      incomplete cell, that is the filled cells plus the corridors; otherwise it equals ``valid_mask``.
    """
    h, w = (int(v) for v in tile_shape)
    skel = {"om": np.zeros((h, w), bool), "im": np.zeros((h, w), bool)}
    interior = {"om": np.zeros((h, w), bool), "im": np.zeros((h, w), bool)}
    known, chord = np.zeros((h, w), bool), np.zeros((h, w), bool)
    any_incomplete, quad = False, bool(quadrant_cuts)
    for cell in cells:
        closed = bool(_field(cell, "closed", False))
        chords = list(_field(cell, "border_chords", None) or ())
        quad |= bool(_field(cell, "quadrant_cut", False))
        for segment in chords:
            r, c, _ = _pixels(_densify(np.asarray(segment, float).reshape(2, 2), False), (h, w))
            chord[r, c] = True
        complete = closed and not chords
        any_incomplete |= not complete
        normal = _field(cell, "normal", None)
        for key in ("om", "im"):
            pts = _field(cell, "xy" if key == "om" else "im_xy", None)
            if pts is None or len(pts) < 2:
                continue
            pts = np.asarray(pts, float)[:, :2]
            dense = _densify(pts if normal is None else np.hstack([pts, np.asarray(normal, float)]), closed)
            r, c, keep = _pixels(dense, (h, w))
            if not len(r):
                continue
            dense = dense[keep]
            skel[key][r, c] = True
            pad = int(corridor_px) + 1
            r0, c0 = max(r.min() - pad, 0), max(c.min() - pad, 0)
            window = (slice(r0, min(r.max() + pad + 1, h)), slice(c0, min(c.max() + pad + 1, w)))
            local = np.zeros(known[window].shape, bool)
            local[r - r0, c - c0] = True
            if complete:
                inside = ndimage.binary_fill_holes(local)
                near = ndimage.distance_transform_edt(~local) <= corridor_px
            elif normal is not None:
                nx, ny = np.zeros(local.shape), np.zeros(local.shape)
                nx[r - r0, c - c0], ny[r - r0, c - c0] = dense[:, 2], dense[:, 3]
                ends = np.zeros(local.shape, bool)
                if not closed:
                    ends[r[[0, -1]] - r0, c[[0, -1]] - c0] = True
                dist, (ir, ic) = ndimage.distance_transform_edt(~local, return_indices=True)
                rr, cc = np.mgrid[0:local.shape[0], 0:local.shape[1]]
                side = (cc - ic) * nx[ir, ic] + (rr - ir) * ny[ir, ic]
                # Past an open end the nearest point is the end itself and the side is undefined: leave unknown.
                near = (dist <= corridor_px) & ~ends[ir, ic]
                inside = near & (side <= 0)
            else:
                continue
            interior[key][window] |= inside
            if key == "im":
                interior["om"][window] |= inside          # the IM interior lies inside the OM interior
            known[window] |= near | inside
    valid = np.ones((h, w), bool)
    if chord.any():
        chord_zone = ndimage.distance_transform_edt(~chord) <= chord_exclude_px
        valid &= ~chord_zone
        for key in skel:
            skel[key] &= ~chord_zone                       # a closure chord is never a target
    b = int(border_exclude_px) + 1
    valid[:b], valid[-b:], valid[:, :b], valid[:, -b:] = False, False, False, False
    if quad:
        for q in range(QUAD_PX, max(h, w), QUAD_PX):
            valid[max(q - b, 0):q + b] = False
            valid[:, max(q - b, 0):q + b] = False
    interior["im"] &= interior["om"]
    out = {"valid_mask": valid.astype(np.uint8),
           "int_valid": (valid & known if any_incomplete else valid).astype(np.uint8)}
    for key in ("om", "im"):
        if skel[key].any():
            dist = ndimage.distance_transform_edt(~skel[key]).astype(np.float32)
        else:
            dist = np.full((h, w), 4.0 * float(sdf_clip_px), np.float32)
        out[f"skel_{key}"] = skel[key].astype(np.uint8)
        out[f"int_{key}"] = interior[key].astype(np.uint8)
        out[f"bnd_{key}"] = np.exp(-dist ** 2 / (2.0 * float(boundary_sigma_px) ** 2)).astype(np.float32)
        out[f"sdf_{key}"] = np.clip(np.where(interior[key], dist, -dist) / float(sdf_clip_px), -1.0, 1.0
                                    ).astype(np.float32)
    return out


def robust_normalize_tile(img: np.ndarray) -> np.ndarray:
    """Per-tile ``(x - median) / (1.4826 MAD)`` as float32 clipped to [-6, 6]; statistics never cross tiles."""
    x = np.asarray(img, np.float32)
    finite = np.isfinite(x)
    if not finite.any():
        return np.zeros(x.shape, np.float32)
    med = float(np.median(x[finite]))
    scale = 1.4826 * float(np.median(np.abs(x[finite] - med)))
    if scale <= 0:
        scale = float(np.std(x[finite])) or 1.0
    out = np.where(finite, (x - med) / scale, 0.0)
    return np.clip(out, -NORM_CLIP, NORM_CLIP).astype(np.float32)


def _model_class():
    """Define the torch modules on first use (keeps ``torch`` out of module import)."""
    if _MODEL_CLASSES:
        return _MODEL_CLASSES["unet"]
    import torch
    from torch import nn
    import torch.nn.functional as F

    class ResidualBlock(nn.Module):
        def __init__(self, c_in: int, c_out: int):
            super().__init__()
            self.conv1 = nn.Conv2d(c_in, c_out, 3, padding=1, bias=False)
            self.norm1 = nn.GroupNorm(8, c_out)
            self.conv2 = nn.Conv2d(c_out, c_out, 3, padding=1, bias=False)
            self.norm2 = nn.GroupNorm(8, c_out)
            self.skip = nn.Identity() if c_in == c_out else nn.Conv2d(c_in, c_out, 1, bias=False)
            self.act = nn.SiLU()

        def forward(self, x):
            y = self.act(self.norm1(self.conv1(x)))
            y = self.norm2(self.conv2(y))
            return self.act(y + self.skip(x))

    class DualHeadEnvelopeUNet(nn.Module):
        """4-level residual U-Net with independent OM / IM interior heads and optional SDF + boundary heads."""

        def __init__(self, arm: str = "S11", in_channels: int = 1, levels=CHANNELS):
            super().__init__()
            self.arm, self.levels = arm, tuple(levels)
            self.encoders = nn.ModuleList(
                [ResidualBlock(c_in, c_out) for c_in, c_out in zip((in_channels,) + self.levels[:-1], self.levels)])
            self.decoders = nn.ModuleList(
                [ResidualBlock(self.levels[i] + self.levels[i - 1], self.levels[i - 1])
                 for i in range(len(self.levels) - 1, 0, -1)])
            self.int_head = nn.Conv2d(self.levels[0], 2, 1)
            self.dual = arm != "S10"
            if self.dual:
                self.sdf_head = nn.Conv2d(self.levels[0], 2, 1)
                self.bnd_head = nn.Conv2d(self.levels[0], 2, 1)

        def forward(self, x):
            skips = []
            for i, encoder in enumerate(self.encoders):
                x = encoder(x if i == 0 else F.max_pool2d(x, 2))
                skips.append(x)
            for decoder, skip in zip(self.decoders, reversed(skips[:-1])):
                x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
                x = decoder(torch.cat([x, skip], dim=1))
            interior = self.int_head(x)
            out = {"om_int_logits": interior[:, 0:1], "im_int_logits": interior[:, 1:2]}
            if self.dual:
                sdf, bnd = torch.tanh(self.sdf_head(x)), self.bnd_head(x)
                out.update({"om_sdf": sdf[:, 0:1], "im_sdf": sdf[:, 1:2],
                            "om_bnd_logits": bnd[:, 0:1], "im_bnd_logits": bnd[:, 1:2]})
            return out

    _MODEL_CLASSES.update({"unet": DualHeadEnvelopeUNet, "block": ResidualBlock})
    return DualHeadEnvelopeUNet


def build_unet(arm: str = "S11", in_channels: int = 1):
    """``DualHeadEnvelopeUNet`` (levels 24/48/96/192, GroupNorm(8), SiLU, bilinear upsampling).

    ``S10`` returns ``{om_int_logits, im_int_logits}``; ``S11`` / ``S12`` add ``{om_sdf, im_sdf}`` (tanh, in
    [-1, 1]) and ``{om_bnd_logits, im_bnd_logits}``. Input height and width must be multiples of 8.
    """
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {ARMS}, got {arm!r}")
    return _model_class()(arm=arm, in_channels=int(in_channels))


def _starts(n: int, crop: int, stride: int) -> list:
    starts = list(range(0, max(n - crop, 0) + 1, stride))
    return starts if starts[-1] == max(n - crop, 0) else starts + [max(n - crop, 0)]


def predict_tile_probabilities(model, tile_img, *, crop_px: int = CROP_PX, stride_px: int = CROP_STRIDE_PX,
                               device: str = "cuda", amp: bool = True, batch_size: int = 8,
                               normalize: bool = True) -> dict:
    """Sliding-window inference with 2-D Hann blending; returns float32 maps of the tile shape.

    Keys: ``om_int``, ``im_int`` (sigmoid probabilities) and, for dual-head arms, ``om_bnd``, ``im_bnd``
    (probabilities) and ``om_sdf``, ``im_sdf``. The tile is normalised with ``robust_normalize_tile`` unless
    ``normalize=False``. ``device="cuda"`` falls back to CPU when CUDA is unavailable.
    """
    import torch
    if crop_px % 8 or not 0 < stride_px <= crop_px:
        raise ValueError("crop_px must be a multiple of 8 and 0 < stride_px <= crop_px")
    img = robust_normalize_tile(tile_img) if normalize else np.asarray(tile_img, np.float32)
    h, w = img.shape
    if h < crop_px or w < crop_px:
        img = np.pad(img, ((0, max(crop_px - h, 0)), (0, max(crop_px - w, 0))), mode="reflect")
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"
    dev = torch.device(device)
    window = np.outer(np.hanning(crop_px), np.hanning(crop_px)).astype(np.float32) + 1e-3
    corners = [(r, c) for r in _starts(img.shape[0], crop_px, stride_px)
               for c in _starts(img.shape[1], crop_px, stride_px)]
    weight = np.zeros(img.shape, np.float32)
    sums = {}
    was_training = model.training
    model.eval().to(dev)
    with torch.inference_mode():
        for i in range(0, len(corners), int(batch_size)):
            chunk = corners[i:i + int(batch_size)]
            batch = np.stack([img[r:r + crop_px, c:c + crop_px] for r, c in chunk])[:, None]
            with torch.autocast(device_type=dev.type, enabled=bool(amp) and dev.type == "cuda"):
                out = model(torch.from_numpy(batch).to(dev))
            for name, value in out.items():
                is_logit = name.endswith("_logits")
                value = (torch.sigmoid(value.float()) if is_logit else value.float()).cpu().numpy()[:, 0]
                acc = sums.setdefault(name[:-7] if is_logit else name, np.zeros(img.shape, np.float32))
                for (r, c), patch in zip(chunk, value):
                    acc[r:r + crop_px, c:c + crop_px] += patch * window
            for r, c in chunk:
                weight[r:r + crop_px, c:c + crop_px] += window
    model.train(was_training)
    return {name: (acc / weight)[:h, :w] for name, acc in sums.items()}


def _thin(mask: np.ndarray) -> np.ndarray:
    """Zhang-Suen thinning of a boolean mask to an (approximately) 1-px 8-connected skeleton."""
    img = np.pad(np.asarray(mask, bool), 1)
    while True:
        removed = False
        for step in (0, 1):
            p2, p3, p4, p5 = img[:-2, 1:-1], img[:-2, 2:], img[1:-1, 2:], img[2:, 2:]
            p6, p7, p8, p9 = img[2:, 1:-1], img[2:, :-2], img[1:-1, :-2], img[:-2, :-2]
            ring = (p2, p3, p4, p5, p6, p7, p8, p9)
            count = sum(n.astype(np.uint8) for n in ring)
            transitions = sum((~ring[k] & ring[(k + 1) % 8]).astype(np.uint8) for k in range(8))
            corner = ~(p2 & p4 & p6) & ~(p4 & p6 & p8) if step == 0 else ~(p2 & p4 & p8) & ~(p2 & p6 & p8)
            kill = img[1:-1, 1:-1] & (count >= 2) & (count <= 6) & (transitions == 1) & corner
            if kill.any():
                img[1:-1, 1:-1] &= ~kill
                removed = True
        if not removed:
            return img[1:-1, 1:-1]


def _walk(predecessors, end) -> list:
    path = [int(end)]
    while predecessors[path[-1]] >= 0:
        path.append(int(predecessors[path[-1]]))
    return path


def extract_open_contours(bnd_prob, *, threshold: float = 0.35, min_points: int = 24,
                          border_strip_px: int = 6, max_component_px: int = MAX_COMPONENT_PX) -> list:
    """Trace ordered open polylines ``(N, 2)`` of ``(x, y)`` from a boundary probability map.

    A frame of ``border_strip_px`` is zeroed first, so no contour can run along the tile border (zero border
    closures by construction). The thresholded map is labelled (8-connectivity) before thinning: components of
    fewer than ``min_points`` pixels cannot yield a contour and components of more than ``max_component_px``
    pixels (a dense blob, not a membrane band) are skipped without being traced. Each remaining component is
    thinned inside its own bounding box, skeletons shorter than ``min_points`` are dropped, and each component
    yields its longest path (side branches are discarded). A ring inside the tile is returned as one open polyline
    whose two ends are adjacent; it is never closed through the border.
    """
    prob = np.asarray(bnd_prob, np.float32)
    mask = np.isfinite(prob) & (prob >= threshold)
    b = int(border_strip_px)
    if b > 0:
        mask[:b], mask[-b:], mask[:, :b], mask[:, -b:] = False, False, False, False
    if not mask.any():
        return []
    eight = np.ones((3, 3), int)
    labels, n_labels = ndimage.label(mask, structure=eight)
    sizes = np.bincount(labels.ravel(), minlength=n_labels + 1)
    skeleton, r0, c0 = np.zeros(mask.shape, bool), 0, 0
    for cid, sl in enumerate(ndimage.find_objects(labels), start=1):
        if min_points <= sizes[cid] <= max_component_px:
            # 8-separated components do not interact under Zhang-Suen thinning, so this equals a whole-map pass.
            skeleton[sl] |= _thin(labels[sl] == cid)
    labels, n_labels = ndimage.label(skeleton, structure=eight)
    sizes = np.bincount(labels.ravel(), minlength=n_labels + 1)
    skeleton &= (sizes >= min_points)[labels]
    ys, xs = np.nonzero(skeleton)
    n = len(ys)
    index = -np.ones((skeleton.shape[0] + 2, skeleton.shape[1] + 2), np.int64)
    index[ys + 1, xs + 1] = np.arange(n)
    src, dst = [], []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        other = index[ys + 1 + dy, xs + 1 + dx]
        src.append(np.nonzero(other >= 0)[0])
        dst.append(other[other >= 0])
    src, dst = np.concatenate(src), np.concatenate(dst)
    graph = coo_matrix((np.ones(len(src), np.int8), (src, dst)), shape=(n, n)).tocsr()
    graph = graph + graph.T
    seen, contours = np.zeros(n, bool), []
    for node in range(n):
        if seen[node]:
            continue
        order = breadth_first_order(graph, node, directed=False, return_predecessors=False)
        seen[order] = True
        order, predecessors = breadth_first_order(graph, order[-1], directed=False)
        path = _walk(predecessors, order[-1])
        if len(path) < 0.7 * len(order) and len(path) > 2:
            # Possible ring: look for a second route between the two ends that avoids the first one.
            keep = np.ones(n, bool)
            keep[path[1:-1]] = False
            ids = np.nonzero(keep)[0]
            sub = graph[ids][:, ids]
            a, z = int(np.searchsorted(ids, path[0])), int(np.searchsorted(ids, path[-1]))
            sub_order, sub_pred = breadth_first_order(sub, z, directed=False)
            if a in set(sub_order.tolist()):
                second = [int(ids[k]) for k in _walk(sub_pred, a)]      # runs from path[0] to path[-1]
                if len(second) > 2:
                    path = path + second[-2:0:-1]
        if len(path) < min_points:
            continue
        if path[0] > path[-1]:
            path = path[::-1]
        contours.append(np.column_stack([xs[path] + c0, ys[path] + r0]).astype(np.float64))
    contours.sort(key=lambda p: (-len(p), p[0, 1], p[0, 0]))
    return contours
