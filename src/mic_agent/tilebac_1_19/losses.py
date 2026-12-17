# Copyright (c) 2026 Okayama University
# SPDX-License-Identifier: MIT
"""Masked losses for the conditional Track S dual-envelope U-Net (original code; PyTorch is imported lazily).

Importing this module does not import ``torch``; each function imports it on first call. Tensors are
``(B, C, H, W)``. ``valid_mask`` is 1 where a pixel may enter the loss and 0 elsewhere (tile border, artificial
closure chords, unverified regions), and broadcasts over channels.

Arms (``track_s_loss``):

- ``S10``: region-only BCE + Dice on the nested OM / IM interiors.
- ``S11``: ``S10`` + SmoothL1 on the clipped signed distance + BCE + Dice on the soft boundary band
  + ``0.5 x`` nested ordering loss ``mean(relu(p_IM - p_OM))``.
- ``S12``: ``S11`` + ``0.10 x`` skeleton-recall / soft-clDice on open boundary centrelines.
"""

from __future__ import annotations

ARMS = ("S10", "S11", "S12")
ORDER_WEIGHT = 0.5
SKELETON_WEIGHT = 0.10
SKELETON_TOLERANCE_PX = 2
# Accepted target names: canonical name -> aliases produced by ``unet.build_tile_supervision``.
_TARGET_ALIASES = {"om_interior": "int_om", "im_interior": "int_im", "om_sdf": "sdf_om", "im_sdf": "sdf_im",
                   "om_bnd": "bnd_om", "im_bnd": "bnd_im", "om_skel": "skel_om", "im_skel": "skel_im"}


def _masked_mean(values, valid_mask):
    """Mean of ``values`` over pixels with ``valid_mask > 0`` (0 if no pixel is valid)."""
    mask = valid_mask.to(values.dtype).expand_as(values)
    return (values * mask).sum() / mask.sum().clamp_min(1.0)


def masked_bce_with_logits(logits, target, valid_mask):
    """Binary cross-entropy on logits, averaged over valid pixels. Soft targets in [0, 1] are allowed."""
    import torch.nn.functional as F
    loss = F.binary_cross_entropy_with_logits(logits, target.to(logits.dtype), reduction="none")
    return _masked_mean(loss, valid_mask)


def masked_soft_dice_loss(logits, target, valid_mask, eps: float = 1e-6):
    """``1 - Dice`` between ``sigmoid(logits)`` and ``target`` over valid pixels, per sample and channel."""
    import torch
    mask = valid_mask.to(logits.dtype).expand_as(logits)
    prob = torch.sigmoid(logits) * mask
    target = target.to(logits.dtype) * mask
    dims = (-2, -1)
    dice = (2.0 * (prob * target).sum(dims) + eps) / (prob.sum(dims) + target.sum(dims) + eps)
    return (1.0 - dice).mean()


def masked_smooth_l1_loss(pred, target, valid_mask, beta: float = 0.1):
    """SmoothL1 (Huber with transition ``beta``) averaged over valid pixels."""
    import torch.nn.functional as F
    loss = F.smooth_l1_loss(pred, target.to(pred.dtype), reduction="none", beta=beta)
    return _masked_mean(loss, valid_mask)


def nested_ordering_loss(om_logits, im_logits, valid_mask):
    """``mean(relu(sigmoid(im) - sigmoid(om)) * valid_mask)``: the IM interior must lie inside the OM interior."""
    import torch
    excess = torch.relu(torch.sigmoid(im_logits) - torch.sigmoid(om_logits))
    return (excess * valid_mask.to(excess.dtype)).mean()


def _soft_erode(x):
    import torch
    import torch.nn.functional as F
    vertical = -F.max_pool2d(-x, (3, 1), stride=1, padding=(1, 0))
    horizontal = -F.max_pool2d(-x, (1, 3), stride=1, padding=(0, 1))
    return torch.minimum(vertical, horizontal)


def _soft_open(x):
    import torch.nn.functional as F
    return F.max_pool2d(_soft_erode(x), 3, stride=1, padding=1)


def soft_skeletonize(prob, iterations: int = 3):
    """Differentiable morphological thinning of a probability map with min / max pooling.

    Each pass erodes the map and keeps what an opening would remove (the ridge at that scale); the ridges are
    accumulated with a soft union. ``iterations`` should be at least the half-width of the band in pixels.
    """
    import torch
    skeleton = torch.relu(prob - _soft_open(prob))
    current = prob
    for _ in range(int(iterations)):
        current = _soft_erode(current)
        ridge = torch.relu(current - _soft_open(current))
        skeleton = skeleton + torch.relu(ridge - skeleton * ridge)
    return skeleton


def skeleton_recall_cldice_loss(logits, target_skeleton, valid_mask, weight: float = SKELETON_WEIGHT,
                                iterations: int = 3, tolerance_px: int = SKELETON_TOLERANCE_PX, eps: float = 1e-6):
    """Soft clDice on open boundary centrelines; returns ``(weight * (1 - clDice), metrics)``.

    ``target_skeleton`` is the 1-px rasterised open contour (never a filled-interior medial axis). Recall is the
    fraction of target centreline covered by ``sigmoid(logits)``. Precision is the fraction of the predicted soft
    skeleton that lies within ``tolerance_px`` of a target centreline. Both are restricted to valid pixels.
    """
    import torch
    import torch.nn.functional as F
    prob = torch.sigmoid(logits.float())
    mask = valid_mask.to(prob.dtype).expand_as(prob)
    target = (target_skeleton.to(prob.dtype) > 0.5).to(prob.dtype)
    k = 2 * int(tolerance_px) + 1
    target_band = F.max_pool2d(target, k, stride=1, padding=int(tolerance_px))
    target, target_band = target * mask, target_band * mask
    pred_skeleton = soft_skeletonize(prob, iterations) * mask
    recall = ((prob * target).sum() + eps) / (target.sum() + eps)
    precision = ((pred_skeleton * target_band).sum() + eps) / (pred_skeleton.sum() + eps)
    cldice = 2.0 * precision * recall / (precision + recall + eps)
    loss = float(weight) * (1.0 - cldice)
    metrics = {"skeleton_recall": float(recall.detach()), "skeleton_precision": float(precision.detach()),
               "cldice": float(cldice.detach()), "target_skeleton_px": float(target.sum().detach())}
    return loss, metrics


def _target(targets: dict, name: str):
    if name in targets:
        return targets[name]
    alias = _TARGET_ALIASES.get(name)
    if alias in targets:
        return targets[alias]
    raise KeyError(f"track_s_loss target {name!r} (or {alias!r}) is missing")


def track_s_loss(outputs: dict, targets: dict, arm: str = "S11"):
    """Total Track S loss for one arm; returns ``(loss, metrics)`` with detached float components.

    ``outputs`` come from ``unet.build_unet(arm)``. ``targets`` hold ``om_interior``, ``im_interior``,
    ``valid_mask`` and, for ``S11`` / ``S12``, ``om_sdf``, ``im_sdf``, ``om_bnd``, ``im_bnd`` (``S12`` also
    ``om_skel``, ``im_skel``); the ``int_om``-style names of ``build_tile_supervision`` are accepted too.
    Interior and SDF terms use ``int_valid`` when present (interior known), else ``valid_mask``. Boundary,
    ordering and skeleton terms use ``valid_mask``.
    """
    import torch
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {ARMS}, got {arm!r}")
    valid = targets["valid_mask"]
    int_valid = targets.get("int_valid", valid)
    int_logits = torch.cat([outputs["om_int_logits"], outputs["im_int_logits"]], dim=1).float()
    int_target = torch.cat([_target(targets, "om_interior"), _target(targets, "im_interior")], dim=1)
    parts = {"region_bce": masked_bce_with_logits(int_logits, int_target, int_valid),
             "region_dice": masked_soft_dice_loss(int_logits, int_target, int_valid)}
    weights = {"region_bce": 1.0, "region_dice": 1.0}
    metrics = {}
    if arm in ("S11", "S12"):
        sdf = torch.cat([outputs["om_sdf"], outputs["im_sdf"]], dim=1).float()
        sdf_target = torch.cat([_target(targets, "om_sdf"), _target(targets, "im_sdf")], dim=1)
        bnd_logits = torch.cat([outputs["om_bnd_logits"], outputs["im_bnd_logits"]], dim=1).float()
        bnd_target = torch.cat([_target(targets, "om_bnd"), _target(targets, "im_bnd")], dim=1)
        parts["sdf_smooth_l1"] = masked_smooth_l1_loss(sdf, sdf_target, int_valid)
        parts["boundary_bce"] = masked_bce_with_logits(bnd_logits, bnd_target, valid)
        parts["boundary_dice"] = masked_soft_dice_loss(bnd_logits, bnd_target, valid)
        parts["L_order"] = nested_ordering_loss(outputs["om_int_logits"].float(), outputs["im_int_logits"].float(),
                                                valid)
        weights.update({"sdf_smooth_l1": 1.0, "boundary_bce": 1.0, "boundary_dice": 1.0, "L_order": ORDER_WEIGHT})
        if arm == "S12":
            skel_target = torch.cat([_target(targets, "om_skel"), _target(targets, "im_skel")], dim=1)
            # The weight is applied here once; the helper returns the unweighted ``1 - clDice``.
            parts["skeleton_cldice_loss"], metrics = skeleton_recall_cldice_loss(bnd_logits, skel_target, valid,
                                                                                 weight=1.0)
            weights["skeleton_cldice_loss"] = SKELETON_WEIGHT
    loss = sum(weights[name] * value for name, value in parts.items())
    metrics.update({name: float(value.detach()) for name, value in parts.items()})
    metrics.update({"loss": float(loss.detach()), "arm": arm})
    return loss, metrics
