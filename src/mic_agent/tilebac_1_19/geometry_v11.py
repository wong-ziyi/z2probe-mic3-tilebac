# Copyright (c) 2026 Okayama University
# SPDX-License-Identifier: MIT
"""v1.1.0 autonomous two-stage envelope geometry on 4x-binned tiles.

Stage 1 is a compact whole-cell region / rim network (``RegionRimUNet4x``) that reads a two-channel 4x-binned view
of a tile (1024 x 1024 for a 4096 x 4096 tile) and predicts nested OM / IM interiors, open-contour boundaries and
clipped signed distances. A deterministic multi-branch tracer (``extract_multi_branch_contours_4x``) turns the
boundary maps into open polylines in native pixels. Stage 2 (``snap_autonomous_contours_1x``) refines every traced
OM contour on the native tile with the coupled ridge DP of ``geometry.dp_cut_ribbon``; its normals are oriented by
the Stage-1 interior probability and its IM prior comes from the Stage-1 IM contours, so no annotation is read.

Coordinates. A 4x pixel ``(x4, y4)`` is the mean of the native block ``{4 x4 .. 4 x4 + 3}``; its centre sits at
``x1 = 4 x4 + 1.5`` (``to_1x`` / ``to_4x``).

Supervision (``build_4x_supervision``). Boundary, skeleton and signed-distance targets come from the open cell arcs
only. Interior targets are the filled raw annotation polygons (each is closed inside its annotated quadrant), so
the interior label is known on every verified pixel, including empty background of tiles that hold cells cut by a
border. The closing chords of those polygons are masked out of the boundary targets and never become a membrane.

``torch`` is imported lazily: importing this module needs NumPy and SciPy only.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from . import geometry as G
from . import unet as U
from .schema import QUAD_PX, TILE_PX, tune_fold

BIN_FACTOR = 4
CENTER_OFFSET = (BIN_FACTOR - 1) / 2.0             # 1.5: centre of the native block {0, 1, 2, 3}
TILE_4X = TILE_PX // BIN_FACTOR                    # 1024
QUAD_4X = QUAD_PX // BIN_FACTOR                    # 512
BANDPASS_SIGMA_4X = 16.0
FEATURE_QUANTUM = 0.125                            # cached features are rounded to 1/8 noise unit (compressible)
BOUNDARY_SIGMA_4X = 0.90
SDF_CLIP_4X = 6.0
BORDER_EXCLUDE_4X = 2
CHORD_EXCLUDE_4X = 3
STRAY_PX_1X = 8.0
STRAY_CORRIDOR_4X = 6.0
CROP_4X = 512
CHANNELS_4X = (24, 48, 96, 192, 256)
HEAD_KEYS = ("om_int_logits", "im_int_logits", "om_bnd_logits", "im_bnd_logits", "om_sdf", "im_sdf")
SUP_KEYS = ("bnd_om", "bnd_im", "int_om", "int_im", "sdf_om", "sdf_im", "skel_om", "skel_im", "valid_mask",
            "int_valid")
FLOAT_SUP_KEYS = ("bnd_om", "bnd_im", "sdf_om", "sdf_im")
MOPS_MEDIA = "MOPSglu"
TRAIN_ROLES_USED = "fit+calibration (G1a retired)"
T_INT_GRID = (0.40, 0.50, 0.60)
T_BND_GRID = (0.25, 0.30, 0.35, 0.40)          # frozen before Phase 2; the 0.40 upper edge is disclosed
LOSS_WEIGHTS = {"interior": 1.0, "boundary": 1.0, "sdf": 0.5, "nested": 0.5, "rim": 0.1}
_MODEL = {}


# ====================================================================== coordinates and features


def to_1x(points_4x) -> np.ndarray:
    """Native coordinates of 4x pixel-centre coordinates: ``4 p + 1.5``."""
    return BIN_FACTOR * np.asarray(points_4x, float) + CENTER_OFFSET


def to_4x(points_1x) -> np.ndarray:
    """4x pixel-centre coordinates of native coordinates: ``(p - 1.5) / 4``."""
    return (np.asarray(points_1x, float) - CENTER_OFFSET) / BIN_FACTOR


def bin_tile_4x(tile_1x, factor: int = BIN_FACTOR) -> np.ndarray:
    """``factor x factor`` block mean (float32). Non-finite pixels are left out of their block mean; a block with
    no finite pixel takes the median of the finite block means (zero after the robust normalisation)."""
    x = np.asarray(tile_1x, np.float32)
    h, w = x.shape
    if h % factor or w % factor:
        raise ValueError("tile shape must be a multiple of the bin factor")
    blocks = x.reshape(h // factor, factor, w // factor, factor)
    finite = np.isfinite(blocks)
    if finite.all():
        return blocks.mean(axis=(1, 3), dtype=np.float64).astype(np.float32)
    count = finite.sum(axis=(1, 3))
    total = np.where(finite, blocks, 0.0).sum(axis=(1, 3), dtype=np.float64)
    out = total / np.maximum(count, 1)
    out[count == 0] = float(np.median(out[count > 0])) if (count > 0).any() else 0.0
    return out.astype(np.float32)


def build_4x_features(tile_1x, quantum: float = None) -> np.ndarray:
    """``float16[2, H / 4, W / 4]``: channel 0 is the robustly normalised 4x-binned tile, channel 1 the same after
    removing a Gaussian ramp (``sigma = 16`` px at 4x), which evens out ice gradients. Both are clipped to
    ``[-6, 6]``. ``quantum`` rounds the values to a multiple (used by the cache; ``None`` keeps them as they are)."""
    img = bin_tile_4x(tile_1x)
    flat = img - ndimage.gaussian_filter(img, BANDPASS_SIGMA_4X, mode="nearest")
    out = np.stack([U.robust_normalize_tile(img), U.robust_normalize_tile(flat)])
    if quantum:
        out = np.round(out / quantum) * quantum
    return out.astype(np.float16)


# ====================================================================== supervision


def fill_polygon(shape, xy) -> np.ndarray:
    """Even-odd fill of a closed polygon ``[N, 2]`` of ``(x, y)``: True where the pixel centre lies inside."""
    h, w = (int(v) for v in shape)
    p = np.asarray(xy, float).reshape(-1, 2)
    out = np.zeros((h, w), bool)
    if len(p) < 3:
        return out
    q = np.roll(p, -1, axis=0)
    y_lo, y_hi = np.minimum(p[:, 1], q[:, 1]), np.maximum(p[:, 1], q[:, 1])
    first = np.clip(np.ceil(y_lo), 0, h).astype(int)
    stop = np.clip(np.ceil(y_hi), 0, h).astype(int)             # rows r with y_lo <= r < y_hi
    count = np.maximum(stop - first, 0)
    if not count.sum():
        return out
    edge = np.repeat(np.arange(len(p)), count)
    rows = np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count) + first[edge]
    slope = (q[edge, 0] - p[edge, 0]) / (q[edge, 1] - p[edge, 1])
    cols = np.clip(np.ceil(p[edge, 0] + (rows - p[edge, 1]) * slope), 0, w).astype(int)
    toggle = np.zeros((h, w + 1), np.int32)
    np.add.at(toggle, (rows, cols), 1)
    return (np.cumsum(toggle, axis=1)[:, :w] % 2).astype(bool)


def _raster(points_4x, closed: bool, shape):
    dense = U._densify(np.asarray(points_4x, float), closed, step=0.25)
    r, c, _ = U._pixels(dense, shape)
    return r, c


def build_4x_supervision(cells, annotations=(), quads=None, *, shape_4x=(TILE_4X, TILE_4X),
                         boundary_sigma: float = BOUNDARY_SIGMA_4X, sdf_clip: float = SDF_CLIP_4X,
                         border_exclude: int = BORDER_EXCLUDE_4X, chord_exclude: int = CHORD_EXCLUDE_4X,
                         stray_px_1x: float = STRAY_PX_1X, stray_corridor: float = STRAY_CORRIDOR_4X) -> dict:
    """Training targets of one tile at 4x. All inputs are in native pixels.

    ``cells``: built cells (``geometry.Cell`` or mappings) with ``xy`` (OM), ``im_xy`` (IM), ``closed`` and
    optionally ``border_chords`` (``((x0, y0), (x1, y1))`` closing segments). ``annotations``: the raw annotation
    polygons, mappings with ``xy`` (closed ring), ``boundary`` (``"OM"`` / ``"IM"``) and optionally ``quad``
    ``(row, col)``. ``quads``: the annotated ``(row, col)`` quadrants (``None``: the whole tile is verified).

    - ``skel_*``, ``bnd_*`` (``exp(-d^2 / 2 sigma^2)``), ``sdf_*`` (signed distance / ``sdf_clip``, positive
      inside): from the open cell arcs only; a closing chord is never a target.
    - ``int_om`` / ``int_im``: union of the filled raw OM / IM polygons, nested (``int_im <= int_om``).
    - ``int_valid``: the verified pixels (annotated quadrants, minus the tile frame and a corridor around
      annotation points that no built cell carries). Empty background keeps ``int_valid = 1`` and ``int = 0``
      whether or not the tile holds a cell cut by a border.
    - ``valid_mask``: ``int_valid`` minus ``chord_exclude`` px around every closing chord (cell chords and the
      border runs of the raw polygons); it masks the boundary and signed-distance terms.
    """
    h, w = (int(v) for v in shape_4x)
    skel = {"om": np.zeros((h, w), bool), "im": np.zeros((h, w), bool)}
    interior = {"om": np.zeros((h, w), bool), "im": np.zeros((h, w), bool)}
    chord, stray = np.zeros((h, w), bool), np.zeros((h, w), bool)
    own = []
    for cell in cells:
        closed = bool(U._field(cell, "closed", False))
        for segment in U._field(cell, "border_chords", None) or ():
            r, c = _raster(to_4x(np.asarray(segment, float).reshape(2, 2)), False, (h, w))
            chord[r, c] = True
        for key, name in (("om", "xy"), ("im", "im_xy")):
            pts = U._field(cell, name, None)
            if pts is None or len(pts) < 2:
                continue
            pts = np.asarray(pts, float)[:, :2]
            own.append(pts)
            r, c = _raster(to_4x(pts), closed, (h, w))
            skel[key][r, c] = True
    own_tree = cKDTree(np.vstack(own)) if own else None
    for item in annotations:
        ring = np.asarray(item["xy"], float).reshape(-1, 2)
        if len(ring) < 3:
            continue
        key = "im" if str(item["boundary"]).upper() == "IM" else "om"
        interior[key] |= fill_polygon((h, w), to_4x(ring))
        dense = G.resample_closed(ring)
        cut = np.zeros(len(dense), bool)
        if item.get("quad") is not None:
            outer, inner = G.border_flags(dense, tuple(item["quad"]))
            cut = outer | inner
            r, c, _ = U._pixels(to_4x(dense[cut]), (h, w))
            chord[r, c] = True
        free = dense[~cut]
        if len(free):
            lone = free if own_tree is None else free[own_tree.query(free)[0] > stray_px_1x]
            r, c, _ = U._pixels(to_4x(lone), (h, w))
            stray[r, c] = True
    interior["im"] &= interior["om"]                          # nested: the IM interior lies inside the OM interior
    verified = np.ones((h, w), bool)
    if quads is not None:
        verified[:] = False
        qh, qw = h // 2, w // 2
        for r, c in quads:
            verified[int(r) * qh:(int(r) + 1) * qh, int(c) * qw:(int(c) + 1) * qw] = True
    b = int(border_exclude)
    if b > 0:
        verified[:b], verified[-b:], verified[:, :b], verified[:, -b:] = False, False, False, False
    if stray.any():
        verified &= ndimage.distance_transform_edt(~stray) > stray_corridor
    valid = verified.copy()
    if chord.any():
        zone = ndimage.distance_transform_edt(~chord) <= chord_exclude
        valid &= ~zone
        for key in skel:
            skel[key] &= ~zone
    out = {"valid_mask": valid.astype(np.uint8), "int_valid": verified.astype(np.uint8)}
    for key in ("om", "im"):
        if skel[key].any():
            dist = ndimage.distance_transform_edt(~skel[key]).astype(np.float32)
        else:
            dist = np.full((h, w), 4.0 * float(sdf_clip), np.float32)
        out[f"skel_{key}"] = skel[key].astype(np.uint8)
        out[f"int_{key}"] = interior[key].astype(np.uint8)
        out[f"bnd_{key}"] = np.exp(-dist ** 2 / (2.0 * float(boundary_sigma) ** 2)).astype(np.float32)
        out[f"sdf_{key}"] = np.clip(np.where(interior[key], dist, -dist) / float(sdf_clip), -1.0, 1.0
                                    ).astype(np.float32)
    return out


def fold_roles_v11(k: int) -> dict:
    """Roles of fold ``k`` for the v1.1.0 arms: ``train`` is ``fit + calibration`` (the conformal calibration role
    is unused once G1a is retired), ``early_stop`` (1 SearchMap) and ``eval`` (2 SearchMaps) stay disjoint."""
    roles = tune_fold(k)
    train = sorted(set(roles["fit"]) | set(roles["calibration"]))
    early, held = list(roles["early_stop"]), list(roles["eval"])
    if set(train) & (set(early) | set(held)) or set(early) & set(held):
        raise ValueError("fold roles overlap")
    return {"fold": int(k), "train": train, "early_stop": early, "eval": held, "train_roles_used": TRAIN_ROLES_USED}


# ====================================================================== Stage-1 network (lazy torch)


def _model_class():
    if "cls" in _MODEL:
        return _MODEL["cls"]
    import torch
    from torch import nn
    import torch.nn.functional as F

    class SqueezeExcite(nn.Module):
        def __init__(self, channels: int, reduction: int = 8):
            super().__init__()
            self.down = nn.Conv2d(channels, max(channels // reduction, 4), 1)
            self.up = nn.Conv2d(max(channels // reduction, 4), channels, 1)

        def forward(self, x):
            gate = torch.sigmoid(self.up(F.silu(self.down(x.mean(dim=(2, 3), keepdim=True)))))
            return x * gate

    class ResidualBlock(nn.Module):
        def __init__(self, c_in: int, c_out: int):
            super().__init__()
            self.conv1 = nn.Conv2d(c_in, c_out, 3, padding=1, bias=False)
            self.norm1 = nn.GroupNorm(8, c_out)
            self.conv2 = nn.Conv2d(c_out, c_out, 3, padding=1, bias=False)
            self.norm2 = nn.GroupNorm(8, c_out)
            self.attend = SqueezeExcite(c_out)
            self.skip = nn.Identity() if c_in == c_out else nn.Conv2d(c_in, c_out, 1, bias=False)

        def forward(self, x):
            y = F.silu(self.norm1(self.conv1(x)))
            y = self.attend(self.norm2(self.conv2(y)))
            return F.silu(y + self.skip(x))

    class _RegionRimUNet4x(nn.Module):
        """Five-level residual U-Net with channel attention; six 1x1 heads at the input resolution."""

        def __init__(self, in_channels: int = 2, channels=CHANNELS_4X):
            super().__init__()
            self.in_channels, self.channels = int(in_channels), tuple(int(c) for c in channels)
            widths = (self.in_channels,) + self.channels
            self.encoders = nn.ModuleList(ResidualBlock(widths[i], widths[i + 1]) for i in range(len(self.channels)))
            self.reduce = nn.ModuleList(nn.Conv2d(self.channels[i + 1], self.channels[i], 1, bias=False)
                                        for i in range(len(self.channels) - 1))
            self.decoders = nn.ModuleList(ResidualBlock(2 * self.channels[i], self.channels[i])
                                          for i in range(len(self.channels) - 1))
            self.head = nn.Conv2d(self.channels[0], len(HEAD_KEYS), 1)
            with torch.no_grad():
                self.head.bias[:4].fill_(-2.0)                  # sparse positives: start from a low probability

        def forward(self, x):
            skips = []
            for i, block in enumerate(self.encoders):
                x = block(x if i == 0 else F.max_pool2d(x, 2))
                skips.append(x)
            for i in range(len(self.decoders) - 1, -1, -1):
                up = F.interpolate(x, size=skips[i].shape[-2:], mode="bilinear", align_corners=False)
                x = self.decoders[i](torch.cat([self.reduce[i](up), skips[i]], dim=1))
            y = self.head(x)
            out = {name: y[:, i:i + 1] for i, name in enumerate(HEAD_KEYS)}
            out["om_sdf"], out["im_sdf"] = torch.tanh(out["om_sdf"]), torch.tanh(out["im_sdf"])
            return out

    _MODEL["cls"] = _RegionRimUNet4x
    return _RegionRimUNet4x


def RegionRimUNet4x(in_channels: int = 2, channels=CHANNELS_4X):
    """Build the Stage-1 network (a ``torch.nn.Module``); ``torch`` is imported here, not at module import."""
    return _model_class()(in_channels=in_channels, channels=channels)


def model_size_mb(model) -> float:
    """fp32 size of the parameters in MiB."""
    return sum(p.numel() for p in model.parameters()) * 4 / 2 ** 20


def losses_4x(outputs, batch, weights=None) -> tuple:
    """``(loss, parts)`` of one batch. Interior: BCE + Tversky (false positives weighted 0.7) over ``int_valid``,
    which covers every verified pixel including empty ice. Boundary: target-weighted BCE + soft Dice over
    ``valid_mask``. Signed distance: SmoothL1 over ``valid_mask``. Nested order: ``relu(p_IM - p_OM)``. Rim
    consistency: the inner rim of the predicted interior against the predicted boundary."""
    import torch
    import torch.nn.functional as F
    wt = dict(LOSS_WEIGHTS, **(weights or {}))
    m_int, m_bnd = batch["int_valid"].float(), batch["valid_mask"].float()
    n_int, n_bnd = m_int.sum().clamp(min=1.0), m_bnd.sum().clamp(min=1.0)
    parts = {k: 0.0 for k in wt}
    prob = {}
    for key in ("om", "im"):
        logit, target = outputs[f"{key}_int_logits"].float(), batch[f"int_{key}"].float()
        p = torch.sigmoid(logit)
        prob[key] = p
        bce = (F.binary_cross_entropy_with_logits(logit, target, reduction="none") * m_int).sum() / n_int
        tp, fp, fn = (p * target * m_int).sum(), (p * (1 - target) * m_int).sum(), ((1 - p) * target * m_int).sum()
        parts["interior"] = parts["interior"] + bce + 1.0 - (tp + 1.0) / (tp + 0.7 * fp + 0.3 * fn + 1.0)
        logit_b, target_b = outputs[f"{key}_bnd_logits"].float(), batch[f"bnd_{key}"].float()
        pb = torch.sigmoid(logit_b)
        weight = (1.0 + 4.0 * target_b) * m_bnd
        bce_b = (F.binary_cross_entropy_with_logits(logit_b, target_b, reduction="none") * weight).sum() / n_bnd
        dice = 1.0 - (2.0 * (pb * target_b * m_bnd).sum() + 1.0) / ((pb * m_bnd).sum() + (target_b * m_bnd).sum()
                                                                     + 1.0)
        parts["boundary"] = parts["boundary"] + bce_b + dice
        sdf = F.smooth_l1_loss(outputs[f"{key}_sdf"].float(), batch[f"sdf_{key}"].float(), reduction="none")
        parts["sdf"] = parts["sdf"] + (sdf * m_bnd).sum() / n_bnd
        rim = p + F.max_pool2d(-p, 3, stride=1, padding=1)       # p - eroded(p)
        parts["rim"] = parts["rim"] + ((rim - pb).abs() * m_bnd).sum() / n_bnd
    parts["nested"] = (F.relu(prob["im"] - prob["om"]) * m_int).sum() / n_int
    loss = sum(wt[k] * parts[k] for k in wt)
    return loss, {k: float(v.detach()) if hasattr(v, "detach") else float(v) for k, v in parts.items()}


# ====================================================================== dynamic crop sampling


def _dihedral(a, k: int):
    a = np.rot90(a, k % 4, axes=(-2, -1))
    return a[..., ::-1] if k >= 4 else a


class CropSet4x:
    """Dynamic 512 x 512 crops of 4x tiles. Even draws are cell-centred, odd draws are background / hard-negative
    crops taken 12..160 px (4x) from a cell inside the verified area; about ``mops_fraction`` of the draws come
    from ``MOPSglu`` SearchMaps. Every draw is a pure function of ``(seed, epoch, index)``.

    ``tiles`` is a list of mappings with ``feat`` (``[C, H, W]``), ``sup`` (the ``SUP_KEYS`` arrays ``[H, W]``)
    and ``media``. Augmentation: the 8 dihedral views, gain ``U(0.75, 1.30)``, offset ``U(-0.25, 0.25)``, white
    plus correlated Gaussian noise of ``sigma ~ U(0, 0.35)`` and a Gaussian blur of ``sigma ~ U(0, 0.7)`` px.
    """

    def __init__(self, tiles, seed: int = 0, samples_per_epoch: int = None, augment: bool = True,
                 crop: int = CROP_4X, mops_fraction: float = 0.25, min_valid_fraction: float = 0.25):
        self.tiles, self.seed, self.augment, self.epoch = list(tiles), int(seed), bool(augment), 0
        self.crop, self.mops_fraction, self.min_valid = int(crop), float(mops_fraction), float(min_valid_fraction)
        if not self.tiles:
            raise ValueError("CropSet4x needs at least one tile")
        self.cell_pts, self.bg_pts = [], []
        rng = np.random.default_rng([self.seed, 4])
        for t in self.tiles:
            sup = t["sup"]
            line = (np.asarray(sup["skel_om"]) > 0) | (np.asarray(sup["skel_im"]) > 0)
            body = line | (np.asarray(sup["int_om"]) > 0)
            ok = np.asarray(sup["int_valid"]) > 0
            dist = ndimage.distance_transform_edt(~body) if body.any() else np.full(body.shape, np.inf)
            ring = ok & (dist >= 12)
            near = ring & (dist <= 160)
            self.cell_pts.append(self._subsample(np.argwhere(line & ok), rng))
            self.bg_pts.append(self._subsample(np.argwhere(near if near.any() else ring if ring.any() else ok), rng))
        mops = [i for i, t in enumerate(self.tiles) if t.get("media") == MOPS_MEDIA]
        rest = [i for i in range(len(self.tiles)) if i not in set(mops)]
        self.groups = [g for g in (mops, rest) if g]
        self.has_mops = bool(mops) and bool(rest)
        self.n = int(samples_per_epoch) if samples_per_epoch else max(64, 6 * len(self.tiles))

    @staticmethod
    def _subsample(points, rng, limit: int = 4096):
        return points if len(points) <= limit else points[np.sort(rng.choice(len(points), limit, replace=False))]

    def __len__(self) -> int:
        return self.n

    def _pick(self, rng, want_cell: bool):
        group = self.groups[0] if (self.has_mops and rng.random() < self.mops_fraction) else self.groups[-1]
        table = self.cell_pts if want_cell else self.bg_pts
        for pool in (group, range(len(self.tiles))):
            cand = [i for i in pool if len(table[i])]
            if cand:
                return cand[int(rng.integers(len(cand)))], table
        other = self.bg_pts if want_cell else self.cell_pts
        cand = [i for i in range(len(self.tiles)) if len(other[i])]
        return (cand[int(rng.integers(len(cand)))], other) if cand else (int(rng.integers(len(self.tiles))), None)

    def __getitem__(self, i: int) -> dict:
        rng = np.random.default_rng([self.seed, self.epoch, int(i)])
        index, table = self._pick(rng, want_cell=(i % 2 == 0))
        tile, crop = self.tiles[index], self.crop
        h, w = tile["feat"].shape[-2:]
        valid = tile["sup"]["int_valid"]
        best = None
        for _ in range(8):
            if table is None:
                centre = np.array([rng.integers(h), rng.integers(w)])
            else:
                centre = table[index][int(rng.integers(len(table[index])))]
            jitter = rng.integers(-crop // 4, crop // 4 + 1, 2)
            y0 = int(np.clip(centre[0] - crop // 2 + jitter[0], 0, h - crop))
            x0 = int(np.clip(centre[1] - crop // 2 + jitter[1], 0, w - crop))
            share = float(np.asarray(valid[y0:y0 + crop, x0:x0 + crop]).mean())
            if best is None or share > best[0]:
                best = (share, y0, x0)
            if share > self.min_valid:
                break
        _, y0, x0 = best
        window = (slice(y0, y0 + crop), slice(x0, x0 + crop))
        img = np.asarray(tile["feat"][(slice(None),) + window], np.float32)
        k = int(rng.integers(8)) if self.augment else 0
        if self.augment:
            img = img * rng.uniform(0.75, 1.30) + rng.uniform(-0.25, 0.25)
            sigma = rng.uniform(0.0, 0.35)
            white = rng.standard_normal(img.shape[-2:]).astype(np.float32)
            smooth = ndimage.gaussian_filter(rng.standard_normal(img.shape[-2:]).astype(np.float32), 1.5) * 5.3
            img = img + sigma * (0.8 * white + 0.6 * smooth)[None]
            blur = rng.uniform(0.0, 0.7)
            if blur > 0.15:
                img = ndimage.gaussian_filter(img, (0, blur, blur), mode="nearest")
            img = np.clip(img, -U.NORM_CLIP, U.NORM_CLIP)
        out = {"img": np.ascontiguousarray(_dihedral(img, k), dtype=np.float32)}
        for name in SUP_KEYS:
            out[name] = np.ascontiguousarray(_dihedral(np.asarray(tile["sup"][name][window], np.float32), k))[None]
        return out


# ====================================================================== training and inference


def predict_tile_4x(model, feats, device: str = "cuda", amp: bool = True, tta: int = 4) -> dict:
    """Probability maps of one 4x tile (``feats`` ``[C, H, W]``, ``H`` and ``W`` multiples of 16), averaged over
    ``tta`` dihedral views (1, 4 or 8). Keys: ``om_int``, ``im_int``, ``om_bnd``, ``im_bnd`` (probabilities),
    ``om_sdf``, ``im_sdf``."""
    import torch
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"
    dev = torch.device(device)
    views = {1: (0,), 4: (0, 2, 4, 6), 8: tuple(range(8))}[int(tta)]
    x = torch.from_numpy(np.ascontiguousarray(np.asarray(feats, np.float32)))[None].to(dev)
    was_training = model.training
    model.eval().to(dev)
    sums = {}
    with torch.inference_mode():
        for k in views:
            v = torch.rot90(x, k % 4, dims=(-2, -1))
            v = torch.flip(v, dims=(-1,)) if k >= 4 else v
            with torch.autocast(device_type=dev.type, enabled=bool(amp) and dev.type == "cuda"):
                out = model(v)
            for name, value in out.items():
                value = torch.sigmoid(value.float()) if name.endswith("_logits") else value.float()
                value = torch.flip(value, dims=(-1,)) if k >= 4 else value
                value = torch.rot90(value, -(k % 4), dims=(-2, -1))
                key = name[:-7] if name.endswith("_logits") else name
                sums[key] = value if key not in sums else sums[key] + value
    model.train(was_training)
    return {k: (v / len(views))[0, 0].cpu().numpy().astype(np.float32) for k, v in sums.items()}


def train_b1_fold(train_set, score_fn, *, device: str = "cuda", epochs: int = 60, batch_size: int = 12,
                  lr: float = 1e-3, weight_decay: float = 1e-4, warmup_epochs: int = 3, ema_decay: float = 0.995,
                  eval_every: int = 5, eval_from: int = 15, seed: int = 0, ckpt_path=None, in_channels: int = 2,
                  channels=CHANNELS_4X, loader_threads: int = 8, deadline: float = None, log=print,
                  meta: dict = None) -> dict:
    """Train one Stage-1 model on ``train_set`` (a ``CropSet4x``).

    AdamW, linear warm-up then cosine decay, gradient clip 1.0, AMP on CUDA and an exponential moving average of
    the weights. ``score_fn(ema_model) -> float`` (higher is better; it must read the early-stop SearchMap only)
    is called every ``eval_every`` epochs from epoch ``eval_from`` and on the last epoch; the best EMA state is
    kept and, when ``ckpt_path`` is given, saved there as fp32. Returns the history and the selected epoch; the
    selected EMA model is returned under ``"model"``.
    """
    import copy
    import os
    import time
    from concurrent.futures import ThreadPoolExecutor
    import torch
    torch.manual_seed(int(seed))
    dev = torch.device(device)
    amp = dev.type == "cuda"
    model = RegionRimUNet4x(in_channels, channels).to(dev)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    steps = max(1, len(train_set) // int(batch_size))
    optimiser = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    warm = max(1, int(warmup_epochs) * steps)
    schedule = torch.optim.lr_scheduler.SequentialLR(optimiser, [
        torch.optim.lr_scheduler.LinearLR(optimiser, 0.05, 1.0, warm),
        torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, max(1, epochs * steps - warm), eta_min=lr * 0.01),
    ], milestones=[warm])
    scaler = torch.amp.GradScaler(enabled=amp)
    history, best, updates, t0 = [], None, 0, time.time()
    best_state = None
    with ThreadPoolExecutor(max(1, int(loader_threads))) as pool:
        for epoch in range(int(epochs)):
            train_set.epoch = epoch
            model.train()
            order = np.random.default_rng([int(seed), 7, epoch]).permutation(len(train_set))[:steps * batch_size]
            batches = [order[i:i + batch_size] for i in range(0, len(order), batch_size)]
            pending = [pool.submit(lambda ids: [train_set[int(j)] for j in ids], ids) for ids in batches[:2]]
            seen = []
            for step in range(len(batches)):
                if step + 2 < len(batches):
                    pending.append(pool.submit(lambda ids: [train_set[int(j)] for j in ids], batches[step + 2]))
                items = pending.pop(0).result()
                batch = {k: torch.from_numpy(np.stack([it[k] for it in items])).to(dev, non_blocking=True)
                         for k in items[0]}
                optimiser.zero_grad(set_to_none=True)
                with torch.autocast(device_type=dev.type, enabled=amp):
                    outputs = model(batch["img"])
                loss, _ = losses_4x(outputs, batch)
                scaler.scale(loss).backward()
                scaler.unscale_(optimiser)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimiser)
                scaler.update()
                schedule.step()
                updates += 1
                decay = min(float(ema_decay), (1.0 + updates) / (10.0 + updates))
                with torch.no_grad():
                    for pe, pm in zip(ema.parameters(), model.parameters()):
                        pe.mul_(decay).add_(pm.detach(), alpha=1.0 - decay)
                seen.append(float(loss.detach()))
            row = {"epoch": epoch, "train_loss": float(np.mean(seen)) if seen else math.nan,
                   "lr": float(optimiser.param_groups[0]["lr"]), "elapsed_s": round(time.time() - t0, 1)}
            out_of_time = deadline is not None and time.time() > deadline
            last = epoch == int(epochs) - 1 or out_of_time
            if last or (epoch >= int(eval_from) and (epoch - int(eval_from)) % int(eval_every) == 0):
                row["early_stop_score"] = float(score_fn(ema))
                rank = row["early_stop_score"] if math.isfinite(row["early_stop_score"]) else -math.inf
                if best is None or rank > best[0]:
                    best = (rank, epoch)
                    best_state = {k: v.detach().float().cpu().clone() for k, v in ema.state_dict().items()}
            history.append(row)
            if log is not None:
                log(f"[train-b1] epoch {epoch + 1}/{epochs} loss {row['train_loss']:.4f} "
                    f"score {row.get('early_stop_score', float('nan')):.4f} t {row['elapsed_s']:.0f}s")
            if out_of_time:
                break
    ema.load_state_dict(best_state)
    result = {"history": history, "best_epoch": best[1], "best_early_stop_score": best[0] if best[0] > -math.inf
              else math.nan, "epochs_run": len(history), "timed_out": len(history) < int(epochs),
              "batch_size": int(batch_size), "steps_per_epoch": steps, "model_size_mb": model_size_mb(ema),
              "n_parameters": sum(p.numel() for p in ema.parameters()), "model": ema}
    if ckpt_path is not None:
        ckpt_path = os.fspath(ckpt_path)
        os.makedirs(os.path.dirname(ckpt_path) or ".", exist_ok=True)
        payload = dict(meta or {}, state_dict=best_state, in_channels=int(in_channels),
                       channels=[int(c) for c in channels], epoch=int(best[1]), seed=int(seed),
                       early_stop_score=float(result["best_early_stop_score"]), arch="RegionRimUNet4x")
        torch.save(payload, ckpt_path + ".tmp")
        os.replace(ckpt_path + ".tmp", ckpt_path)
        result["checkpoint"] = ckpt_path
        result["checkpoint_bytes"] = os.path.getsize(ckpt_path)
    return result


def load_b1_checkpoint(path, device: str = "cpu"):
    """``(model, payload)`` of a checkpoint written by ``train_b1_fold`` (tensors and plain values only)."""
    import torch
    payload = torch.load(path, map_location="cpu", weights_only=True)
    model = RegionRimUNet4x(payload["in_channels"], tuple(payload["channels"]))
    model.load_state_dict(payload["state_dict"])
    return model.to(device).eval(), payload


# ====================================================================== multi-branch open-contour tracer

_NEIGHBOURS = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))


def _skeleton_graph(skeleton):
    """``(ys, xs, neighbours)`` of the skeleton pixel graph. A diagonal link is dropped when the two pixels are
    also joined through a shared orthogonal neighbour, so staircase corners do not look like junctions."""
    ys, xs = np.nonzero(skeleton)
    pad = np.pad(np.asarray(skeleton, bool), 1)
    index = -np.ones(pad.shape, np.int64)
    index[ys + 1, xs + 1] = np.arange(len(ys))
    neighbours = [[] for _ in range(len(ys))]
    for dy, dx in _NEIGHBOURS:
        other = index[ys + 1 + dy, xs + 1 + dx]
        ok = other >= 0
        if dy and dx:
            ok &= ~(pad[ys + 1 + dy, xs + 1] | pad[ys + 1, xs + 1 + dx])
        for i, j in zip(np.nonzero(ok)[0].tolist(), other[ok].tolist()):
            neighbours[i].append(j)
    return ys, xs, neighbours


def _length(path, xs, ys) -> float:
    return float(np.hypot(np.diff(xs[path]), np.diff(ys[path])).sum()) if len(path) > 1 else 0.0


def skeleton_paths(skeleton, *, spur_px: float = 4.0, link_cos: float = -0.5) -> list:
    """Decompose a 1-px skeleton into non-overlapping ordered pixel paths ``[N, 2]`` of ``(x, y)``.

    Chains run between end points (degree 1) and junctions (degree >= 3). A chain shorter than ``spur_px`` that
    hangs off a junction is dissolved. At each junction the two most collinear chains (cosine of their outgoing
    directions ``<= link_cos``) are merged into one path, the others end there, so every branch is kept. A
    junction-free loop is returned as one path whose two ends are adjacent. The output order is deterministic.
    """
    ys, xs, nb = _skeleton_graph(skeleton)
    n = len(ys)
    node = [len(v) != 2 for v in nb]
    used, segments = set(), []
    for i in range(n):
        if not node[i]:
            continue
        for j in nb[i]:
            if (min(i, j), max(i, j)) in used:
                continue
            used.add((min(i, j), max(i, j)))
            path = [i, j]
            while not node[path[-1]]:
                a, b = nb[path[-1]]
                nxt = b if a == path[-2] else a
                used.add((min(path[-1], nxt), max(path[-1], nxt)))
                path.append(nxt)
            segments.append(path)
    seen = np.zeros(n, bool)
    for seg in segments:
        seen[seg] = True
    rings = []
    for i in range(n):
        if seen[i] or len(nb[i]) != 2:
            continue
        path, prev, cur = [i], i, nb[i][0]
        seen[i] = True
        while cur != i:
            path.append(cur)
            seen[cur] = True
            a, b = nb[cur]
            prev, cur = cur, (b if a == prev else a)
        rings.append(path)
    for _ in range(3):                                           # dissolve short spurs
        ends = {}
        for seg in segments:
            ends[seg[0]] = ends.get(seg[0], 0) + 1
            ends[seg[-1]] = ends.get(seg[-1], 0) + 1
        keep = [seg for seg in segments
                if not (_length(seg, xs, ys) < spur_px and seg[0] != seg[-1]
                        and sorted((ends[seg[0]], ends[seg[-1]]))[0] == 1
                        and sorted((ends[seg[0]], ends[seg[-1]]))[1] >= 3)]
        if len(keep) == len(segments):
            break
        segments = keep
    incident = {}
    for s, seg in enumerate(segments):
        incident.setdefault(seg[0], []).append((s, 0))
        incident.setdefault(seg[-1], []).append((s, 1))
    link = {}
    for at, items in sorted(incident.items()):
        if len(items) < 2:
            continue
        if len(items) == 2:
            if items[0][0] != items[1][0]:
                link[items[0]], link[items[1]] = items[1], items[0]
            continue
        direction = []
        for s, e in items:
            seg = segments[s] if e == 0 else segments[s][::-1]
            far = seg[min(4, len(seg) - 1)]
            d = np.array([xs[far] - xs[at], ys[far] - ys[at]], float)
            direction.append(d / max(float(np.hypot(*d)), 1e-9))
        pairs = sorted((float(direction[a] @ direction[b]), a, b) for a in range(len(items))
                       for b in range(a + 1, len(items)) if items[a][0] != items[b][0])
        taken = set()
        for cos, a, b in pairs:
            if cos <= link_cos and a not in taken and b not in taken:
                taken |= {a, b}
                link[items[a]], link[items[b]] = items[b], items[a]
    visited, paths = [False] * len(segments), []

    def walk(start):
        path, cur = [], start
        while cur is not None and not visited[cur[0]]:
            s, e = cur
            visited[s] = True
            seg = segments[s] if e == 0 else segments[s][::-1]
            path += seg if not path else seg[1:]
            cur = link.get((s, 1 - e))
        return path

    for s in range(len(segments)):
        for e in (0, 1):
            if not visited[s] and (s, e) not in link:
                paths.append(walk((s, e)))
    for s in range(len(segments)):
        if not visited[s]:
            paths.append(walk((s, 0)))
    out = []
    for path in paths + rings:
        if len(path) > 2 and path[0] == path[-1]:
            path = path[:-1]
        pts = np.column_stack([xs[path], ys[path]]).astype(np.float64)
        if len(pts) >= 2 and (pts[0, 1], pts[0, 0]) > (pts[-1, 1], pts[-1, 0]):
            pts = pts[::-1]
        out.append(pts)
    out.sort(key=lambda p: (-len(p), p[0, 1], p[0, 0]))
    return out


def trace_multi_branch(bnd_prob, int_prob=None, *, scale: float, offset: float, t_bnd: float, t_int: float,
                       gate_iterations: int, border_strip: int, min_component: int, max_component: int,
                       min_arc: float, spur_px: float, smooth_sigma: float, edge_trim_1x: float,
                       tile_px=None) -> list:
    """Open polylines in native pixels (1 px spacing) from a boundary probability map sampled every ``scale``
    native pixels with its first pixel centre at ``offset``. Lengths without a suffix are in map pixels. See
    ``extract_multi_branch_contours_4x`` for the steps."""
    prob = np.asarray(bnd_prob, np.float32)
    mask = np.isfinite(prob) & (prob >= t_bnd)
    if int_prob is not None and gate_iterations > 0:
        inside = np.asarray(int_prob, np.float32) >= t_int
        mask &= ndimage.binary_dilation(inside, iterations=int(gate_iterations)) if inside.any() else False
    b = int(border_strip)
    if b > 0:
        mask[:b], mask[-b:], mask[:, :b], mask[:, -b:] = False, False, False, False
    if not mask.any():
        return []
    labels, n_labels = ndimage.label(mask, structure=np.ones((3, 3), int))
    sizes = np.bincount(labels.ravel(), minlength=n_labels + 1)
    skeleton = np.zeros(mask.shape, bool)
    for cid, sl in enumerate(ndimage.find_objects(labels), start=1):
        if min_component <= sizes[cid] <= max_component:
            skeleton[sl] |= U._thin(labels[sl] == cid)
    size_px = tile_px if tile_px is not None else (np.array(prob.shape[::-1]) * scale)
    limit = np.broadcast_to(np.asarray(size_px, float), (2,)) - 1.0 - edge_trim_1x
    out = []
    for pts in skeleton_paths(skeleton, spur_px=spur_px):
        if len(pts) < 3 or float(np.hypot(*np.diff(pts, axis=0).T).sum()) < min_arc:
            continue
        ring = len(pts) >= 8 and float(np.abs(pts[0] - pts[-1]).max()) <= 1.0
        if smooth_sigma > 0:
            pts = G.smooth_curve(pts, ring, sigma=float(smooth_sigma))
        line = G.resample_open(scale * pts + offset)
        keep = ((line >= edge_trim_1x) & (line <= limit)).all(axis=1)
        out += [line[a:b] for a, b in G.runs(keep, max(2, int(round(min_arc * scale))))]
    out.sort(key=lambda p: (-len(p), p[0, 1], p[0, 0]))
    return out


def extract_multi_branch_contours_4x(bnd_prob, int_prob=None, *, t_bnd: float = 0.30, t_int: float = 0.50,
                                     gate_iterations: int = 5, border_strip_4x: int = 2, min_component: int = 6,
                                     max_component: int = 60_000, min_arc_4x: float = 6.0, spur_px: float = 4.0,
                                     smooth_sigma: float = 1.0, edge_trim_1x: float = 6.0,
                                     tile_px: int = None) -> list:
    """Every open branch of a 4x boundary probability map, as native-pixel polylines ``[N, 2]`` of ``(x, y)``.

    1. With ``int_prob`` the boundary is kept only within ``gate_iterations`` px (4x) of the predicted interior
       ``int_prob >= t_int``; a frame of ``border_strip_4x`` px is zeroed, so nothing can run along the tile border.
    2. ``bnd_prob >= t_bnd`` is labelled; components outside ``[min_component, max_component]`` px are dropped and
       the rest thinned to a 1-px skeleton.
    3. ``skeleton_paths`` splits the skeleton into chains and loops, dissolves spurs shorter than ``spur_px`` and
       merges the most collinear pair at each junction. All paths of at least ``min_arc_4x`` px are kept.
    4. Each path is smoothed along its arc (``smooth_sigma`` px at 4x), mapped by ``x1 = 4 x4 + 1.5``, resampled
       at 1 px and cut wherever it comes within ``edge_trim_1x`` px of the tile edge. A loop stays an open
       polyline with adjacent ends.
    """
    return trace_multi_branch(bnd_prob, int_prob, scale=float(BIN_FACTOR), offset=CENTER_OFFSET, t_bnd=t_bnd,
                              t_int=t_int, gate_iterations=gate_iterations, border_strip=border_strip_4x,
                              min_component=min_component, max_component=max_component, min_arc=min_arc_4x,
                              spur_px=spur_px, smooth_sigma=smooth_sigma, edge_trim_1x=edge_trim_1x,
                              tile_px=tile_px)


def contours_from_probabilities_4x(prob: dict, t_int: float = 0.50, t_bnd: float = 0.30, **kwargs) -> dict:
    """``{"OM": [...], "IM": [...]}`` native polylines of the Stage-1 maps of ``predict_tile_4x``. Both membranes
    are gated by the OM interior (the IM lies inside it)."""
    return {mem: extract_multi_branch_contours_4x(prob[f"{mem.lower()}_bnd"], prob["om_int"], t_bnd=t_bnd,
                                                  t_int=t_int, **kwargs) for mem in ("OM", "IM")}


# ====================================================================== Stage 2: coupled DP snap on native tiles


def sample_4x_map(map_4x, points_1x) -> np.ndarray:
    """Bilinear samples of a 4x map at native ``(x, y)`` points."""
    p = to_4x(points_1x)
    return ndimage.map_coordinates(np.asarray(map_4x, np.float32), [p[:, 1], p[:, 0]], order=1, mode="nearest")


def snap_autonomous_contours_1x(tile_1x, om_contours, im_contours=(), om_int_4x=None, *, min_rows: int = 32,
                                half_width: int = 16, extra_margin: int = 8, search_half: int = 8,
                                min_separation: float = 3.0, soft_separation: float = 6.0, repulsion: float = 0.5,
                                step_penalty: float = 1.0, edge_trim: float = 6.0, normal_sigma: float = 8.0,
                                probe_px: float = 4.0, im_search=(-26.0, -3.0), im_fallback: float = -14.0,
                                im_clamp=(-22.0, -5.0), min_out_rows: int = 24) -> list:
    """Snap the Stage-1 OM contours onto the membrane fringes of the native tile; no annotation is read.

    For each OM polyline of at least ``min_rows`` rows: resample at 1 px (a polyline whose ends are within 6 px
    and that has >= 120 rows is treated as a closed ring), smooth, and take unit normals. The normals are turned
    outward with the Stage-1 OM interior map: outward is the side on which ``om_int_4x`` is lower
    (``P(xy - probe n) > P(xy + probe n)``). The IM prior offset per row is the nearest Stage-1 IM point on the
    inward ray within ``im_search`` (``im_fallback`` where there is none), smoothed and clamped to ``im_clamp``.
    ``geometry.lwo_crop_stack`` then cuts OM and IM ribbons and ``geometry.dp_cut_ribbon`` solves both paths
    jointly with ``|offset| <= search_half`` and an IM-to-OM distance of at least ``min_separation`` px.

    Returns one mapping per kept run: ``OM`` and ``IM`` (``[N, 2]``, row-aligned), ``separation_px`` (``[N]``,
    always ``>= min_separation``), ``closed``, ``source`` (index of the Stage-1 contour) and ``quality``
    (``path_score_per_row``, ``edge_hit_fraction``, ``orientation_score``, ``im_prior_fraction`` ...). Rows within
    ``edge_trim`` px of the tile edge are removed.
    """
    image = tile_1x
    ny, nx = image.shape
    im_points = [np.asarray(c, float).reshape(-1, 2) for c in im_contours if len(c)]
    im_tree = cKDTree(np.vstack(im_points)) if im_points else None
    radii = np.arange(float(im_search[0]), float(im_search[1]) + 0.25, 0.5)
    out = []
    for source, contour in enumerate(om_contours):
        pts = np.asarray(contour, float).reshape(-1, 2)
        if len(pts) < min_rows:
            continue
        closed = bool(len(pts) >= 120 and float(np.hypot(*(pts[-1] - pts[0]))) <= 6.0)
        if closed:
            xy = G.resample_closed(G.smooth_curve(G.resample_closed(pts), True, sigma=normal_sigma))
        else:
            xy = G.resample_open(G.smooth_curve(G.resample_open(pts), False, sigma=normal_sigma))
        if len(xy) < min_rows:
            continue
        normal = G.outward_normals(xy, closed)
        orientation = math.nan
        if om_int_4x is not None:
            orientation = float(np.mean(sample_4x_map(om_int_4x, xy - probe_px * normal)
                                        - sample_4x_map(om_int_4x, xy + probe_px * normal)))
            if orientation < 0:
                normal = -normal
        offset = np.full(len(xy), np.nan)
        if im_tree is not None:
            nearest = np.full(len(xy), 1.5)
            for r in radii:
                d, _ = im_tree.query(xy + r * normal, distance_upper_bound=1.5)
                hit = d < nearest
                offset[hit], nearest[hit] = r, d[hit]
        found = np.isfinite(offset)
        if found.any():
            s = np.arange(len(xy))
            offset = np.interp(s, s[found], offset[found])
        else:
            offset[:] = im_fallback
        offset = ndimage.gaussian_filter1d(offset, 8.0, mode="wrap" if closed else "nearest")
        offset = np.clip(offset, float(im_clamp[0]), float(im_clamp[1]))
        stack = G.lwo_crop_stack(image, xy, normal, offset, half_width=half_width, extra_margin=extra_margin)
        try:
            dp = G.dp_cut_ribbon(stack.om, None, search_half=search_half, out_half=half_width, partner=stack.im,
                                 separation=-offset, min_separation=min_separation,
                                 soft_separation=soft_separation, repulsion=repulsion, step_penalty=step_penalty,
                                 closed=closed)
        except (ValueError, FloatingPointError):
            continue
        om = xy + dp.offset[:, None] * normal
        im = xy + (offset + dp.partner_offset)[:, None] * normal
        separation = -(offset + dp.partner_offset) + dp.offset
        both = np.minimum(om, im), np.maximum(om, im)
        keep = ((both[0] >= edge_trim).all(axis=1) & (both[1][:, 0] <= nx - 1 - edge_trim)
                & (both[1][:, 1] <= ny - 1 - edge_trim) & (separation >= min_separation))
        quality = {k: dp.quality.get(k) for k in ("path_score_per_row", "edge_hit_fraction", "max_abs_offset",
                                                  "mean_abs_step", "min_separation_px", "fraction_beyond_ms4")}
        quality.update(orientation_score=orientation, im_prior_fraction=float(found.mean()), rows=int(len(xy)))
        for a, b in G.runs(keep, min_out_rows):
            out.append({"OM": om[a:b], "IM": im[a:b], "separation_px": separation[a:b], "source": int(source),
                        "closed": bool(closed and a == 0 and b == len(xy)), "quality": dict(quality)})
    return out


def snapped_contours(snaps, min_path_score: float = None) -> dict:
    """``{"OM": [...], "IM": [...]}`` of ``snap_autonomous_contours_1x`` results; with ``min_path_score`` the runs
    whose DP ridge score per row is lower are dropped (an image-only filter)."""
    kept = [s for s in snaps if min_path_score is None
            or (s["quality"]["path_score_per_row"] is not None
                and s["quality"]["path_score_per_row"] >= min_path_score)]
    return {"OM": [s["OM"] for s in kept], "IM": [s["IM"] for s in kept]}
