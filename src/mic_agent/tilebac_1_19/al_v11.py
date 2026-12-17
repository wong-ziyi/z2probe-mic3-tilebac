# Copyright (c) 2026 Okayama University
# SPDX-License-Identifier: MIT
"""v1.1.0 closed-loop label-free active learning for the Stage-1 envelope network (``EO7``, ``Q_acquire_v11``).

The study compares two ways of choosing which tune tiles get an annotation, at the label budgets
``K = 8 -> 16 -> 24 -> 40``: uniform random sampling (the simple baseline) and a label-free structure-aware rule.
Both arms of one ``(fold, seed)`` unit start from the same 8 tiles and the same ``K = 8`` weights.

Label-free rule. Nothing in the acquisition path takes an annotation as an argument:

* ``tile_image_descriptor`` reads the two-channel 4x features and the exposure metadata (medium, defocus);
* ``tta_epistemic_uncertainty`` reads the same features and the current Stage-1 model;
* ``select_next_batch_label_free`` combines the uncertainty rank, a diversity rank (distance to the tiles already
  chosen, in z-scored descriptor space) and a stratum bonus (medium and strong-defocus shares) greedily.

The label of a tile is revealed only after the tile has been selected.

Matched compute. ``train_al_fixed_steps`` runs exactly ``FIXED_STEPS`` optimiser updates whatever the number of
labelled tiles, with no validation pass, no early stopping and no threshold search: contours are always traced at
``FIXED_T_INT`` / ``FIXED_T_BND``.

``torch`` is imported lazily: importing this module needs NumPy and SciPy only.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.stats import rankdata

from . import geometry_v11 as V
from . import morphometry as M

K_BUDGETS = (8, 16, 24, 40)
SEEDS = (119, 120, 121)
AL_FOLDS = (0, 1)
FIXED_STEPS = 1200
BATCH_SIZE = 8
FIXED_T_INT = 0.50
FIXED_T_BND = 0.40
N_PAIRS = len(SEEDS) * len(AL_FOLDS)                # 6 paired curves: 3 seeds x 2 folds
MIN_WIN_PAIRS = 5
ACQ_WEIGHTS = {"uncertainty": 0.50, "diversity": 0.35, "stratum": 0.15}
ARM_UNIFORM, ARM_ACTIVE, ARM_SHARED = "uniform", "label_free_active", "shared"
ARMS = (ARM_UNIFORM, ARM_ACTIVE)
PRIMARY_METRIC = "bf1_5px"
DELTA_BUDGETS = K_BUDGETS[1:]                       # the shared K = 8 point has a zero difference by construction
DESCRIPTOR_DIM = 14
MOPS_MEDIA = V.MOPS_MEDIA
STRONG_DEFOCUS_UM = -7.5                            # defocus_um <= -7.5 is the "defocus_m10um" stratum
TTA_VIEWS = (0, 2, 4, 6)                            # the 4-view set of geometry_v11.predict_tile_4x(tta=4)
RIM_LOW, RIM_HIGH, RIM_MIN_PX = 0.05, 0.95, 64
LEARNING_RATE, WEIGHT_DECAY, EMA_DECAY, GRAD_CLIP = 1e-3, 1e-4, 0.995, 1.0
# Stage-1 periplasmic width: an IM vertex is paired with its nearest OM vertex when their distance lies in this
# band (native px). It is the IM search range of geometry_v11.snap_autonomous_contours_1x (``im_search``).
D_PERI_BAND_PX = (3.0, 26.0)
METRIC_ORDER = ("bf1_5px", "precision_5px", "recall_5px", "strict_pointwise_bf1_5px",
                "strict_pointwise_precision_5px", "strict_pointwise_recall_5px", "d_peri_median_nm",
                "d_peri_abs_error_nm", "stage2_bf1_5px", "stage2_strict_pointwise_bf1_5px",
                "stage2_d_peri_median_nm", "stage2_d_peri_dp_median_nm")
STATUS_WIN, STATUS_CURVES = "WIN_CRITERION_MET", "MEASURED_LEARNING_CURVES_ONLY"
STATUS_INCOMPLETE, STATUS_SMOKE = "INCOMPLETE_DESIGN", "INCOMPLETE_SMOKE_TRUNCATED"


# ====================================================================== label-free acquisition (Q_acquire_v11)


def _five(x) -> list:
    q10, q50, q90 = np.quantile(x, (0.10, 0.50, 0.90))
    return [float(x.mean()), float(x.std()), float(q10), float(q50), float(q90)]


def tile_image_descriptor(feats_4x: np.ndarray, media: str, defocus_um: float) -> np.ndarray:
    """Deterministic 14-value description of one tile from its pixels and exposure metadata only.

    ``feats_4x`` is the ``[2, H, W]`` feature stack of ``geometry_v11.build_4x_features``. The values are
    ``[mean, std, q10, q50, q90]`` of channel 0, the same five of channel 1, the mean gradient magnitude and the
    variance of the Laplacian of channel 0, a ``MOPSglu`` flag and ``(defocus_um + 5) / 5``."""
    x = np.asarray(feats_4x, np.float64)
    if x.ndim != 3 or x.shape[0] != 2:
        raise ValueError("feats_4x must have shape (2, H, W)")
    gy, gx = np.gradient(x[0])
    out = _five(x[0]) + _five(x[1]) + [float(np.hypot(gy, gx).mean()), float(ndimage.laplace(x[0]).var())]
    out += [1.0 if media == MOPS_MEDIA else 0.0, (float(defocus_um) + 5.0) / 5.0]
    return np.asarray(out, np.float64)


def tta_epistemic_uncertainty(model, feats_4x: np.ndarray, device: str = "cpu") -> dict:
    """Disagreement of the Stage-1 model with itself across the four test-time views of one tile.

    The views are those of ``geometry_v11.predict_tile_4x(tta=4)``: identity, 180 degree rotation, horizontal flip
    and vertical flip (``k = 0, 2, 4, 6``). Each view is mapped back and gives probability maps of ``om_bnd``,
    ``im_bnd``, ``om_int`` and ``im_int``. The per-pixel variance over the views is combined as
    ``var(om_bnd) + var(im_bnd) + 0.5 (var(om_int) + var(im_int))`` and averaged over the predicted rim mask
    ``(mean om_bnd > 0.05) | (0.05 < mean om_int < 0.95)``; a mask smaller than 64 px falls back to the whole
    tile. Only the model and the image features are read."""
    import torch
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"
    dev = torch.device(device)
    x = torch.from_numpy(np.ascontiguousarray(np.asarray(feats_4x, np.float32)))[None].to(dev)
    was_training = model.training
    model.eval().to(dev)
    names = ("om_bnd", "im_bnd", "om_int", "im_int")
    total = {n: 0.0 for n in names}
    square = {n: 0.0 for n in names}
    with torch.inference_mode():
        for k in TTA_VIEWS:
            v = torch.rot90(x, k % 4, dims=(-2, -1))
            v = torch.flip(v, dims=(-1,)) if k >= 4 else v
            with torch.autocast(device_type=dev.type, enabled=dev.type == "cuda"):
                out = model(v)
            for n in names:
                p = torch.sigmoid(out[f"{n}_logits"].float())
                p = torch.flip(p, dims=(-1,)) if k >= 4 else p
                p = torch.rot90(p, -(k % 4), dims=(-2, -1))[0, 0].double()
                total[n] = total[n] + p
                square[n] = square[n] + p * p
        count = float(len(TTA_VIEWS))
        mean = {n: total[n] / count for n in names}
        var = {n: (square[n] / count - mean[n] ** 2).clamp(min=0.0) for n in names}
        var_map = var["om_bnd"] + var["im_bnd"] + 0.5 * (var["om_int"] + var["im_int"])
        mask = (mean["om_bnd"] > RIM_LOW) | ((mean["om_int"] > RIM_LOW) & (mean["om_int"] < RIM_HIGH))
        n_mask = int(mask.sum())
        whole = n_mask < RIM_MIN_PX
        value = float(var_map.mean() if whole else var_map[mask].mean())
        tile_mean = float(var_map.mean())
    model.train(was_training)
    return {"uncertainty": value, "n_mask_px": n_mask, "whole_tile_fallback": bool(whole),
            "whole_tile_mean": tile_mean, "views": len(TTA_VIEWS)}


def stratum_flags(stratum) -> tuple:
    """``(is_mops, is_strong_defocus)`` of a ``(media, defocus_um)`` pair."""
    media, defocus = stratum[0], stratum[1]
    strong = defocus is not None and math.isfinite(float(defocus)) and float(defocus) <= STRONG_DEFOCUS_UM
    return bool(media == MOPS_MEDIA), bool(strong)


def _rank01(values) -> np.ndarray:
    """Average ranks divided by the count (``rankdata / n``); non-finite values rank lowest."""
    v = np.asarray(values, np.float64)
    v = np.where(np.isfinite(v), v, -np.inf)
    return rankdata(v, method="average") / len(v) if len(v) else v


def select_next_batch_label_free(unc_by_id: Mapping, desc_by_id: Mapping, strata_by_id: Mapping,
                                 selected_ids: list, k_add: int) -> tuple:
    """Greedy label-free choice of ``k_add`` tiles: ``(picked ids, trace rows)``.

    ``desc_by_id`` holds the ``tile_image_descriptor`` of every tile of the candidate pool (selected or not),
    ``strata_by_id`` its ``(media, defocus_um)`` and ``unc_by_id`` the ``tta_epistemic_uncertainty`` value of at
    least every unselected tile. No argument carries an annotation.

    The descriptors are z-scored over the pool (a constant column becomes 0). At each of the ``k_add`` steps, over
    the tiles not yet chosen: ``rank_unc`` is the rank of the uncertainty divided by the count, ``rank_div`` the
    same for the smallest Euclidean distance to a chosen tile, and ``stratum_bonus`` is
    ``0.5 deficit_mops [tile is MOPSglu] + 0.5 deficit_m10um [tile has defocus <= -7.5 um]``, where a deficit is
    ``max(0, pool share - chosen share) / pool share`` recomputed from the chosen set. The tile with the largest
    ``0.50 rank_unc + 0.35 rank_div + 0.15 stratum_bonus`` is appended; ties go to the smallest id."""
    pool = sorted(desc_by_id)
    chosen = list(selected_ids)
    if len(set(chosen)) != len(chosen) or not set(chosen) <= set(pool):
        raise ValueError("selected_ids must be distinct members of the candidate pool")
    remaining = [i for i in pool if i not in set(chosen)]
    if not 0 <= int(k_add) <= len(remaining):
        raise ValueError("k_add exceeds the number of unselected candidates")
    missing = [i for i in remaining if i not in unc_by_id] + [i for i in pool if i not in strata_by_id]
    if missing:
        raise ValueError(f"uncertainty or stratum missing for {missing[:3]}")
    x = np.stack([np.asarray(desc_by_id[i], np.float64).reshape(-1) for i in pool])
    sd = x.std(axis=0)
    z = np.where(sd > 0, (x - x.mean(axis=0)) / np.where(sd > 0, sd, 1.0), 0.0)
    row = {i: j for j, i in enumerate(pool)}
    flags = np.array([stratum_flags(strata_by_id[i]) for i in pool], bool).reshape(len(pool), 2)
    pool_share = flags.mean(axis=0)
    min_dist = np.full(len(pool), np.inf)
    for i in chosen:
        min_dist = np.minimum(min_dist, np.sqrt(((z - z[row[i]]) ** 2).sum(axis=1)))
    picked, trace = [], []
    for step in range(int(k_add)):
        idx = np.array([row[i] for i in remaining])
        rank_unc = _rank01([float(unc_by_id[i]) for i in remaining])
        dist = min_dist[idx] if chosen else np.zeros(len(idx))
        rank_div = _rank01(dist)
        if chosen:
            chosen_share = flags[[row[i] for i in chosen]].mean(axis=0)
        else:
            chosen_share = np.zeros(2)
        deficit = np.where(pool_share > 0, np.maximum(pool_share - chosen_share, 0.0)
                           / np.where(pool_share > 0, pool_share, 1.0), 0.0)
        bonus = 0.5 * deficit[0] * flags[idx, 0] + 0.5 * deficit[1] * flags[idx, 1]
        score = (ACQ_WEIGHTS["uncertainty"] * rank_unc + ACQ_WEIGHTS["diversity"] * rank_div
                 + ACQ_WEIGHTS["stratum"] * bonus)
        best = int(np.argmax(score))                            # ``remaining`` is sorted: the first maximum wins
        winner = remaining[best]
        trace.append({"step": step, "tile_id": winner, "score": float(score[best]),
                      "rank_unc": float(rank_unc[best]), "rank_div": float(rank_div[best]),
                      "stratum_bonus": float(bonus[best]), "uncertainty": float(unc_by_id[winner]),
                      "min_dist": float(dist[best]) if chosen else None, "n_candidates": len(remaining),
                      "deficit_mops": float(deficit[0]), "deficit_m10um": float(deficit[1])})
        picked.append(winner)
        chosen.append(winner)
        remaining.pop(best)
        min_dist = np.minimum(min_dist, np.sqrt(((z - z[row[winner]]) ** 2).sum(axis=1)))
    return picked, trace


def select_next_batch_uniform(pool_ids: list, selected_ids: list, k_add: int, rng: np.random.Generator) -> list:
    """``k_add`` unselected tiles drawn uniformly without replacement (the simple baseline). The candidates are
    sorted first, so the draw depends on the generator state and the id sets only."""
    remaining = sorted(set(pool_ids) - set(selected_ids))
    if not 0 <= int(k_add) <= len(remaining):
        raise ValueError("k_add exceeds the number of unselected candidates")
    return [remaining[int(j)] for j in rng.choice(len(remaining), int(k_add), replace=False)]


# ====================================================================== constant-step trainer


def train_al_fixed_steps(train_tiles: list, *, fixed_steps: int = FIXED_STEPS, batch_size: int = BATCH_SIZE,
                         seed: int = 119, device: str = "cpu", log_fn=None, loader_threads: int = 4,
                         log_every_s: float = 30.0) -> dict:
    """Train one Stage-1 network on the labelled tiles for exactly ``fixed_steps`` optimiser updates.

    ``geometry_v11.CropSet4x(train_tiles, seed=seed, samples_per_epoch=max(8 batch_size, 64), augment=True)``
    feeds ``RegionRimUNet4x``; AdamW (``lr = 1e-3``, ``weight_decay = 1e-4``), cosine decay over ``fixed_steps``,
    gradient clip 1.0, AMP on CUDA and an exponential moving average of the weights (0.995). The update count
    does not depend on ``len(train_tiles)``. No validation data is read, nothing is selected and no threshold is
    tuned: the weights after the last update are the result.

    An update is counted only when the optimiser really stepped (a post-step hook on the optimiser counts the
    executed calls). The AMP scaler skips the step of a batch whose gradients are not finite, and on the CPU such a
    batch is skipped here; a skipped attempt moves neither the schedule nor the EMA and another batch is drawn in
    its place, up to ``max(4 fixed_steps, fixed_steps + 64)`` attempts. Fewer than ``fixed_steps`` executed
    updates within that bound raise ``RuntimeError``.

    Returns ``model`` (the EMA network, in eval mode), ``state_dict`` (its weights as fp16 CPU tensors),
    ``steps_run`` (executed updates), ``attempted_steps``, ``skipped_steps`` and a loss summary. Every crop is a
    pure function of ``(seed, epoch, index)``."""
    import copy
    import time
    from concurrent.futures import ThreadPoolExecutor
    import torch
    fixed_steps, batch_size = int(fixed_steps), int(batch_size)
    if fixed_steps < 1 or batch_size < 1:
        raise ValueError("fixed_steps and batch_size must be positive")
    torch.manual_seed(int(seed))
    dev = torch.device(device)
    amp = dev.type == "cuda"
    train_set = V.CropSet4x(train_tiles, seed=int(seed), samples_per_epoch=max(batch_size * 8, 64), augment=True)
    model = V.RegionRimUNet4x().to(dev)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    optimiser = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=fixed_steps)
    scaler = torch.amp.GradScaler(enabled=amp)
    opt_steps = [0]                                              # executed optimiser steps, counted by the hook

    def count_step(*_args, **_kwargs) -> None:
        opt_steps[0] += 1

    hook = optimiser.register_step_post_hook(count_step)
    per_epoch = max(1, len(train_set) // batch_size)
    losses, updates, epoch, t0, last_log = [], 0, 0, time.time(), time.time()
    attempts, skipped_steps, max_attempts = 0, 0, max(fixed_steps * 4, fixed_steps + 64)
    model.train()
    with ThreadPoolExecutor(max(1, int(loader_threads))) as pool:
        while updates < fixed_steps and attempts < max_attempts:
            train_set.epoch = epoch                              # crops of one epoch are drawn before the next starts
            order = np.random.default_rng([int(seed), 7, epoch]).permutation(len(train_set))
            batches = [order[i * batch_size:(i + 1) * batch_size] for i in range(per_epoch)]
            # Never more batches than updates still owed: no crop is prefetched that could go unused.
            batches = batches[:min(fixed_steps - updates, max_attempts - attempts)]

            def submit(ids):
                return [pool.submit(train_set.__getitem__, int(j)) for j in ids]

            pending = [submit(ids) for ids in batches[:2]]
            for step in range(len(batches)):
                if step + 2 < len(batches):
                    pending.append(submit(batches[step + 2]))
                items = [f.result() for f in pending.pop(0)]
                batch = {k: torch.from_numpy(np.stack([it[k] for it in items])).to(dev, non_blocking=True)
                         for k in items[0]}
                attempts += 1
                before = opt_steps[0]
                optimiser.zero_grad(set_to_none=True)
                with torch.autocast(device_type=dev.type, enabled=amp):
                    outputs = model(batch["img"])
                loss, _ = V.losses_4x(outputs, batch)
                scaler.scale(loss).backward()
                scaler.unscale_(optimiser)
                total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                if not amp and (not torch.isfinite(loss) or not math.isfinite(float(total_norm))):
                    optimiser.zero_grad(set_to_none=True)        # CPU: a non-finite batch is skipped, as AMP does
                else:
                    scaler.step(optimiser)                       # AMP: skips optimiser.step on non-finite gradients
                    scaler.update()
                step_ran = opt_steps[0] > before
                if step_ran:                                     # the schedule and the EMA follow executed steps only
                    schedule.step()
                    updates += 1
                    decay = min(EMA_DECAY, (1.0 + updates) / (10.0 + updates))
                    with torch.no_grad():
                        for pe, pm in zip(ema.parameters(), model.parameters()):
                            pe.mul_(decay).add_(pm.detach(), alpha=1.0 - decay)
                else:
                    skipped_steps += 1
                losses.append(float(loss.detach()))
                if log_fn is not None and (time.time() - last_log >= log_every_s
                                           or (step_ran and updates == fixed_steps)):
                    last_log = time.time()
                    log_fn(f"step {updates}/{fixed_steps} loss {np.mean(losses[-50:]):.4f} "
                           f"t {time.time() - t0:.0f}s" + (f" skipped {skipped_steps}" if skipped_steps else ""))
            epoch += 1
    hook.remove()
    if updates != fixed_steps:
        raise RuntimeError(f"the trainer completed {updates}/{fixed_steps} optimiser updates after {attempts} "
                           f"attempts ({skipped_steps} skipped)")
    finite = [v for v in losses if math.isfinite(v)]
    return {"model": ema, "state_dict": {k: v.half().cpu() for k, v in ema.state_dict().items()},
            "steps_run": updates, "attempted_steps": attempts, "skipped_steps": skipped_steps,
            "fixed_steps": fixed_steps, "batch_size": batch_size, "seed": int(seed),
            "n_train_tiles": len(train_tiles), "epochs_started": epoch, "crop_draws": attempts * batch_size,
            "loss_first": float(np.mean(finite[:20])) if finite else math.nan,
            "loss_final": float(np.mean(finite[-50:])) if finite else math.nan,
            "n_nonfinite_losses": len(losses) - len(finite), "wall_s": round(time.time() - t0, 1),
            "early_stop_used": False, "validation_passes": 0}


def model_from_state_dict(state_dict):
    """A ``RegionRimUNet4x`` in eval mode carrying ``state_dict`` (fp16 or fp32 tensors), on the CPU."""
    model = V.RegionRimUNet4x()
    model.load_state_dict({k: v.float() for k, v in state_dict.items()})
    return model.eval()


# ====================================================================== Stage-1 periplasmic width


def _band_distances(om_lines, im_lines, band_px) -> np.ndarray:
    om = [np.asarray(c, np.float64).reshape(-1, 2) for c in om_lines if len(c)]
    im = [np.asarray(c, np.float64).reshape(-1, 2) for c in im_lines if len(c)]
    if not om or not im:
        return np.zeros(0)
    om_xy, im_xy = np.vstack(om), np.vstack(im)
    om_xy, im_xy = om_xy[np.isfinite(om_xy).all(axis=1)], im_xy[np.isfinite(im_xy).all(axis=1)]
    if not len(om_xy) or not len(im_xy):
        return np.zeros(0)
    d = cKDTree(om_xy).query(im_xy)[0]
    return d[(d >= band_px[0]) & (d <= band_px[1])]


def _width_stats(values_nm) -> dict:
    v = np.asarray(values_nm, np.float64)
    if not len(v):
        return {"d_peri_median_nm": math.nan, "d_peri_q25_nm": math.nan, "d_peri_q75_nm": math.nan,
                "d_peri_iqr_nm": math.nan, "n_points": 0}
    q25, q50, q75 = np.quantile(v, (0.25, 0.50, 0.75))
    return {"d_peri_median_nm": float(q50), "d_peri_q25_nm": float(q25), "d_peri_q75_nm": float(q75),
            "d_peri_iqr_nm": float(q75 - q25), "n_points": int(len(v))}


def stage1_d_peri_summary(contours_by_tile: Mapping, refs_by_tile: Mapping = None,
                          pixel_nm: float = M.PIXEL_NM) -> dict:
    """Periplasmic width of the Stage-1 contours, pooled over the tiles: median, quartiles and point count.

    ``contours_by_tile[tile]`` is ``{"OM": [...], "IM": [...]}`` of native-pixel polylines (1 px spacing). Each IM
    vertex is paired with the nearest OM vertex of the same tile; the pair counts when its distance lies in
    ``D_PERI_BAND_PX``. Distances are converted with ``pixel_nm`` (``morphometry.PIXEL_NM``).

    With ``refs_by_tile`` (``refs_by_tile[tile]["cells"]`` with row-aligned ``OM`` / ``IM``) the same estimator is
    applied to the reference curves and ``d_peri_error_nm`` (predicted minus reference median) is reported, with
    the row-wise reference separation beside it. The reference is read for this report only."""
    widths, with_points = [], 0
    for tile in sorted(contours_by_tile):
        d = _band_distances(contours_by_tile[tile].get("OM", ()), contours_by_tile[tile].get("IM", ()),
                            D_PERI_BAND_PX)
        with_points += bool(len(d))
        widths.append(d)
    values = np.concatenate(widths) * float(pixel_nm) if widths else np.zeros(0)
    out = dict(_width_stats(values), n_tiles=len(contours_by_tile), n_tiles_with_points=int(with_points),
               band_px=list(D_PERI_BAND_PX), pixel_nm=float(pixel_nm),
               estimator="nearest OM vertex of each IM vertex, within the band")
    if refs_by_tile is not None:
        same, rowwise = [], []
        for tile in sorted(refs_by_tile):
            for cell in refs_by_tile[tile].get("cells", ()):
                om = np.asarray(cell["OM"], np.float64).reshape(-1, 2)
                im = np.asarray(cell["IM"], np.float64).reshape(-1, 2)
                same.append(_band_distances([om], [im], D_PERI_BAND_PX))
                if len(om) == len(im) and len(om):
                    gap = np.hypot(*(om - im).T)
                    rowwise.append(gap[np.isfinite(gap)])
        ref = _width_stats(np.concatenate(same) * float(pixel_nm) if same else np.zeros(0))
        rows = np.concatenate(rowwise) * float(pixel_nm) if rowwise else np.zeros(0)
        error = out["d_peri_median_nm"] - ref["d_peri_median_nm"]
        out.update(reference_median_nm=ref["d_peri_median_nm"], reference_iqr_nm=ref["d_peri_iqr_nm"],
                   n_reference_points=ref["n_points"],
                   reference_rowwise_median_nm=float(np.median(rows)) if len(rows) else math.nan,
                   d_peri_error_nm=float(error), d_peri_abs_error_nm=float(abs(error)))
    return out


# ====================================================================== paired learning curves


def _number(value) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return math.nan
    return float(value)


def _row(curves: Mapping, arm: str, k: int) -> Mapping:
    rows = curves.get(arm) or {}
    row = rows.get(str(k), rows.get(k))
    return row if isinstance(row, Mapping) else {}


def _mean_sd(values) -> dict:
    v = np.asarray([x for x in values if math.isfinite(x)], np.float64)
    return {"mean": float(v.mean()) if len(v) else math.nan,
            "sd": float(v.std(ddof=1)) if len(v) > 1 else math.nan, "n": int(len(v))}


def summarize_al_curves(fold_results: list) -> dict:
    """Paired learning curves of ``label_free_active`` against ``uniform`` over ``K = 8, 16, 24, 40``.

    Each fold result holds ``fold`` and ``units``; a unit holds ``seed`` and ``curves[arm][K]``, a mapping of
    metric values (``bf1_5px``, ``strict_pointwise_bf1_5px``, ``d_peri_median_nm`` ...). A ``(fold, seed)`` pair
    may appear once. Per arm and budget the mean and SD over the units are reported for every metric found; per
    unit the difference ``active - uniform`` at each budget and its mean over ``K = 16, 24, 40`` (the shared
    ``K = 8`` point differs by 0 by construction).

    ``wins_positive_mean_delta`` counts the units whose mean ``bf1_5px`` difference is ``> 0`` (a unit with a
    missing value is not a win). ``win_criterion_met`` needs at least ``MIN_WIN_PAIRS`` wins, the complete
    3 seeds x 2 folds design and no fold marked as a smoke run."""
    units = {}
    for result in fold_results:
        for unit in result.get("units", ()):
            key = (int(unit.get("fold", result.get("fold"))), int(unit["seed"]))
            if key in units:
                raise ValueError(f"the (fold, seed) unit {key} appears twice")
            units[key] = unit["curves"]
    found = {name for curves in units.values() for arm in ARMS for k in K_BUDGETS
             for name, value in _row(curves, arm, k).items() if math.isfinite(_number(value))}
    metrics = [m for m in METRIC_ORDER if m in found] + sorted(found - set(METRIC_ORDER))
    per_k = {arm: {str(k): {m: _mean_sd([_number(_row(c, arm, k).get(m)) for c in units.values()])
                            for m in metrics} for k in K_BUDGETS} for arm in ARMS}

    def delta(curves, metric, k) -> float:
        return _number(_row(curves, ARM_ACTIVE, k).get(metric)) - _number(_row(curves, ARM_UNIFORM, k).get(metric))

    def mean_delta(curves, metric) -> float:
        d = [delta(curves, metric, k) for k in DELTA_BUDGETS]
        return float(np.mean(d)) if all(math.isfinite(x) for x in d) else math.nan

    paired = {m: {"per_k": {str(k): _mean_sd([delta(c, m, k) for c in units.values()]) for k in K_BUDGETS},
                  "mean_over_k_16_24_40": _mean_sd([mean_delta(c, m) for c in units.values()])} for m in metrics}
    per_unit = []
    for (fold, seed), curves in sorted(units.items()):
        value = mean_delta(curves, PRIMARY_METRIC)
        row = {"fold": fold, "seed": seed, "mean_delta_bf1_5px": value,
               "win": bool(math.isfinite(value) and value > 0.0),
               "delta_bf1_5px": {str(k): delta(curves, PRIMARY_METRIC, k) for k in K_BUDGETS},
               "shared_k8_identical": dict(_row(curves, ARM_ACTIVE, K_BUDGETS[0]))
               == dict(_row(curves, ARM_UNIFORM, K_BUDGETS[0]))}
        for m in metrics:
            if m != PRIMARY_METRIC:
                row[f"mean_delta_{m}"] = mean_delta(curves, m)
        per_unit.append(row)
    wins = sum(r["win"] for r in per_unit)
    expected = {(f, s) for f in AL_FOLDS for s in SEEDS}
    complete = set(units) == expected
    smoke = any(bool(r.get("smoke")) for r in fold_results)
    met = bool(wins >= MIN_WIN_PAIRS and complete and not smoke)
    status = STATUS_SMOKE if smoke else STATUS_INCOMPLETE if not complete else STATUS_WIN if met else STATUS_CURVES
    return {"k_budgets": list(K_BUDGETS), "delta_budgets": list(DELTA_BUDGETS), "arms": list(ARMS),
            "primary_metric": PRIMARY_METRIC, "metrics": metrics, "per_k": per_k, "paired_delta": paired,
            "per_unit": per_unit, "n_units": len(units), "n_units_expected": N_PAIRS,
            "units_missing": sorted([f, s] for f, s in expected - set(units)), "complete_design": complete,
            "smoke": smoke, "wins_positive_mean_delta": int(wins), "min_win_pairs": MIN_WIN_PAIRS,
            "win_criterion": f"mean paired delta of {PRIMARY_METRIC} over K = 16, 24, 40 is > 0 in at least "
                             f"{MIN_WIN_PAIRS} of {N_PAIRS} (seed, fold) units",
            "win_criterion_met": met, "status": status,
            "mean_paired_delta_bf1_5px": paired.get(PRIMARY_METRIC, {}).get(
                "mean_over_k_16_24_40", {}).get("mean", math.nan),
            "shared_k8_note": "both arms share the K = 8 tiles and weights, so the K = 8 difference is 0 by "
                              "construction and is left out of the mean difference"}
