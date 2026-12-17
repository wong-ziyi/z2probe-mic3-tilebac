# Copyright (c) 2026 Okayama University
# SPDX-License-Identifier: MIT
"""RD19-M3 step 2b: conditional Track S (dual-envelope U-Net arms S10 / S11 / S12) on the tune SearchMaps.

Three actions, each under the ``TUNE_ONLY`` firewall (installed and locked before numpy, scipy or torch load):

* ``--build-cache`` reads the ten tune SearchMaps once and writes, per SearchMap, a pack of 512 x 512 training crops
  (cell-centred plus background, with the open-contour supervision of ``unet.build_tile_supervision``), the
  normalised tiles as a float16 memory-mappable stack, and the reference curves and overlap arcs of the evaluation.
* ``--profile`` times a training batch, a micro-epoch, the sliding-window forward pass and the contour trace of a
  sparse synthetic membrane map, records peak GPU memory and checks ``scheduler.time_aware_admission`` for both rungs.
* ``--train-eval`` trains one arm per fold on the ``fit`` maps, keeps the checkpoint with the best crop-level
  boundary BF1@5px on the ``early_stop`` crops, and scores it on the full ``eval`` tiles with
  ``morphometry.compute_s0_boundary_metrics`` (the metric code of the classical ``S0``), a paired-exposure
  repeatability check, the ``G3`` admission and the R1 pruning rule.

Training and evaluation read the local cache only. Every number is tagged ``selection_biased_tune_oof``. No prior
contour is read at inference and contours stay open. Shared CLI helpers come from ``tb_1_19_morphometry``.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_name] = "1"
os.environ["NUMBA_CACHE_DIR"] = "/tmp/numba_cache_1_19_rd"

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]

from mic_agent.tilebac_1_19 import isolation  # noqa: E402

isolation.install_audit_hook("TUNE_ONLY", repo_root=REPO)
isolation.lock_firewall_permanently()

import argparse  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import multiprocessing as mp  # noqa: E402
import shlex  # noqa: E402
import time  # noqa: E402
from collections import Counter  # noqa: E402
from datetime import datetime, timezone  # noqa: E402

import numpy as np  # noqa: E402
from scipy import ndimage  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

import tb_1_19_morphometry as base  # noqa: E402  (same firewall mode; shared JSON, hash, lint and refusal helpers)
from mic_agent.tilebac_1_19 import geometry as G  # noqa: E402
from mic_agent.tilebac_1_19 import morphometry as M  # noqa: E402
from mic_agent.tilebac_1_19 import schema as S  # noqa: E402
from mic_agent.tilebac_1_19 import unet as U  # noqa: E402
from mic_agent.tilebac_1_19 import losses, registration, scheduler  # noqa: E402

MAX_WORKERS = base.MAX_WORKERS                    # CPU cap (24)
TAG, SPLIT_TAG = base.TAG, base.SPLIT_TAG
MEMBRANES = ("OM", "IM")
STRATA = (("pooled", MEMBRANES), ("OM", ("OM",)), ("IM", ("IM",)))
RUNGS = {"R1": {"folds": (0, 1), "epochs": 12}, "R2": {"folds": (0, 1, 2, 3, 4), "epochs": 30}}
BUDGET_GPU_H = {"S10": 2.0, "S11": 4.0, "S12": 1.5}          # roadmap ceilings: the default t90 estimate of a run
PACK_KEYS = ("bnd_om", "bnd_im", "int_om", "int_im", "sdf_om", "sdf_im", "skel_om", "skel_im", "valid_mask",
             "int_valid")
CROP, TILE, QUAD = U.CROP_PX, S.TILE_PX, S.QUAD_PX
CROP_EVERY_PX, JITTER_PX = 256, 96                # one cell-centred crop per 256 px of OM contour, jittered
STRAY_PX, CORRIDOR_PX = 8.0, float(U.CORRIDOR_PX)
BORDER_STRIP_PX = 6                               # frame removed before tracing: no contour along the tile border
CONTOUR_THRESHOLD, VAL_TOLERANCE_PX = 0.35, 5     # boundary probability cut; tolerance of the crop-level BF1
MATCH_PX, PAIR_SLACK_PX = 8.0, 8.0                # S0 search half-width; extra reach on the second exposure
LR, WEIGHT_DECAY, T90_MARGIN, PROFILE_STEPS = 3e-4, 1e-4, 1.25, 3
NOMINAL_CROPS_PER_MAP, NOMINAL_TILES_PER_MAP = 200, 18       # used by --profile when no cache manifest exists
PROVENANCE_FILES = ("scripts/tb_1_19_track_s.py", "scripts/tb_1_19_morphometry.py") + tuple(
    f"src/mic_agent/tilebac_1_19/{name}.py" for name in ("unet", "losses", "scheduler", "morphometry", "geometry",
                                                          "registration", "schema", "isolation"))
REPEATABILITY_DEFINITION = (
    "repeatability_deg = max(0, 1 - paired BF1@5px); the paired BF1 compares the contours traced in the later "
    "exposure (mapped back by the overlap-table shift) with those traced in the earlier exposure inside the corridor "
    "of each annotated overlap arc. The reference is a perfect repeat, so the value is an upper bound of the "
    "degradation against classical S0; it is NaN (refused) when no arc has a contour in both exposures.")
REGRESSION_DEFINITION = "max over OM and IM of max(0, BF1_5px(S0) - BF1_5px(S1)); S0 is pooled over the ten tune maps"
INDEX, CACHE, LIMIT, SEED = None, None, None, 119


class Refusal(Exception):
    """A request that is refused before anything is written (exit code 2)."""


def repo_path(text) -> Path:
    return Path(text) if Path(text).is_absolute() else REPO / text


def forbidden_maps(names) -> list:
    """Locked or sealed SearchMap ids named anywhere in ``names`` (must stay empty)."""
    return sorted(i for i in S.LOCKED_IDS | S.SEALED_IDS if any(i in str(n) for n in names))


def wall_remaining_h(backstop_iso: str) -> float:
    return max(0.0, (datetime.fromisoformat(backstop_iso) - datetime.now(timezone.utc)).total_seconds() / 3600.0)


# ====================================================================== --build-cache (forkserver workers)


def init_worker(data_root, maps, cache, limit, seed):
    global INDEX, CACHE, LIMIT, SEED
    assert isolation.current_mode() == "TUNE_ONLY" and isolation.is_locked()
    INDEX, CACHE, LIMIT, SEED = G.TuneIndex(data_root, maps=maps), Path(cache), limit, seed


def verified_mask(key, cells, points) -> np.ndarray:
    """Pixels whose labels are verified: the annotated 2048-px quadrants, minus a corridor around annotated points
    that no built cell carries (short or unpaired chains)."""
    mask = np.zeros((TILE, TILE), bool)
    for r, c in INDEX.quads[key]:
        mask[r * QUAD:(r + 1) * QUAD, c * QUAD:(c + 1) * QUAD] = True
    own = np.vstack([np.vstack([c.xy, c.im_xy]) for c in cells]) if cells else np.zeros((0, 2))
    stray = points if not len(own) or not len(points) else points[cKDTree(own).query(points)[0] > STRAY_PX]
    if len(stray):
        hit = np.zeros_like(mask)
        ij = np.clip(np.rint(stray).astype(int), 0, TILE - 1)
        hit[ij[:, 1], ij[:, 0]] = True
        mask &= ndimage.distance_transform_edt(~hit) > CORRIDOR_PX
    return mask


def crop_corners(cells, quads, rng):
    """``(y0, x0)`` corners of the cell-centred crops (one per ``CROP_EVERY_PX`` of OM contour, jittered) followed
    by background crops (one per three cell crops, at least one) drawn in the annotated quadrants away from cells."""
    centres = [c.xy[i] + rng.uniform(-JITTER_PX, JITTER_PX, 2) for c in cells
               for i in range(int(rng.integers(CROP_EVERY_PX)), len(c), CROP_EVERY_PX)]
    n_cell = len(centres)
    tree = cKDTree(np.vstack([c.xy for c in cells])) if cells else None
    for _ in range(max(1, n_cell // 3)):
        for _attempt in range(20):
            r, c = quads[int(rng.integers(len(quads)))]
            point = np.array([c, r], float) * QUAD + rng.uniform(CROP / 2, QUAD - CROP / 2, 2)
            if tree is None or tree.query(point)[0] > CROP:
                break
        centres.append(point)
    return np.clip(np.rint(np.asarray(centres) - CROP / 2), 0, TILE - CROP).astype(int)[:, ::-1], n_cell


def overlap_arcs(m, annotated, cells_of) -> list:
    """OM / IM prior arcs (>= 96 rows) of annotated earlier exposures inside the overlap with a later exposure:
    the arcs of the Track M paired census, with the overlap-table shift ``(dx, dy)`` into the later tile."""
    out = []
    for pair in registration.load_tune_overlaps(INDEX, maps=[m]):
        earlier, later = pair.earlier_tile, pair.later_tile
        seam = next((s for s in INDEX.seams.get(m, {}).get(earlier, []) if s["neighbor_tile"] == later), None)
        if seam is None or earlier not in annotated:
            continue
        dy, dx = pair.shift_t_to_f_yx
        for c in cells_of(earlier):
            for a, b in G.runs(G.in_overlap(c.xy, seam) & ~G.ms0_edge_mask(c.xy), 96):
                out.append({"earlier": earlier, "later": later, "cell": c.cell_id, "rows": [a, b],
                            "shift_xy": [dx, dy], "OM": np.round(c.xy[a:b], 2), "IM": np.round(c.im_xy[a:b], 2)})
    return out


def cache_map_task(m) -> dict:
    """Write ``crops_<m>.npz``, ``tiles_<m>.npy`` and ``refs_<m>.json`` for one tune SearchMap."""
    annotated = sorted(t for mm, t in INDEX.annotations if mm == m)[:LIMIT]
    built = {}

    def cells_of(tile):
        if tile not in built:
            built[tile] = G.build_cells(INDEX, m, tile)
        return built[tile]

    arcs = overlap_arcs(m, annotated, cells_of)
    names = annotated + sorted({a["later"] for a in arcs} - set(annotated))
    stack = np.lib.format.open_memmap(CACHE / f"tiles_{m}.npy", "w+", np.float16, (len(names), TILE, TILE))
    pack = {k: [] for k in ("img", "tile_index") + PACK_KEYS}
    refs, counts = {}, Counter()
    for i, tile in enumerate(names):
        image = U.robust_normalize_tile(np.asarray(INDEX.load_tile(m, tile)[1], dtype=np.float32)).astype(np.float16)
        stack[i] = image
        if tile not in annotated:
            continue
        cells, quads = cells_of(tile), sorted(INDEX.quads[(m, tile)])
        points, owner = G.annotated_points(INDEX, m, tile)
        sup = U.build_tile_supervision(image.shape, cells)
        known = verified_mask((m, tile), cells, points)
        sup["valid_mask"], sup["int_valid"] = sup["valid_mask"] * known, sup["int_valid"] * known
        corners, n_cell = crop_corners(cells, quads, np.random.default_rng([SEED, int(m[-6:]), i]))
        for y, x in corners:
            pack["img"].append(image[y:y + CROP, x:x + CROP])
            pack["tile_index"].append(i)
            for k in PACK_KEYS:
                pack[k].append(sup[k][y:y + CROP, x:x + CROP].astype(np.float16 if k[:3] in ("bnd", "sdf")
                                                                     else np.uint8))
        cell_refs = []
        for c in cells:
            eligible = G.row_partition(INDEX, c, points, owner)["REST"] & ~G.duplicate_rows(INDEX, c)
            cell_refs.append({"cell": c.cell_id, "OM": np.round(c.xy[eligible], 2),
                              "IM": np.round(c.im_xy[eligible], 2), "normal": np.round(c.normal[eligible], 4)})
            counts["eligible_rows"] += int(eligible.sum())
        every = [points] + [np.vstack([c.xy[::4], c.im_xy[::4]]) for c in cells]
        refs[tile] = {"cells": cell_refs, "quads": quads, "annotated_xy": np.round(np.vstack(every), 1)}
        counts.update(cells=len(cells), crops=len(corners), cell_crops=n_cell)
    stack.flush()
    np.savez_compressed(CACHE / f"crops_{m}.npz", **{k: np.asarray(v) for k, v in pack.items()})
    base.write_json(CACHE / f"refs_{m}.json", {"map": m, "tiles": names, "annotated": annotated, "refs": refs,
                                               "arcs": arcs})
    return dict(counts, map=m, tiles_cached=len(names), tiles_annotated=len(annotated), arcs=len(arcs))


def build_cache(args, cache: Path, data_root: Path, record: dict) -> dict:
    maps = sorted(S.TUNE_IDS)
    G.TuneIndex(data_root, maps=maps).assert_tune_only()
    cache.mkdir(parents=True, exist_ok=True)
    initargs = (str(data_root), maps, str(cache), args.max_tiles_per_map, args.seed)
    with mp.get_context("forkserver").Pool(min(args.workers, len(maps)), init_worker, initargs) as pool:
        per_map = sorted(pool.imap_unordered(cache_map_task, maps, chunksize=1), key=lambda r: r["map"])
    files = sorted(p for p in cache.iterdir() if p.is_file())
    manifest = dict(record, schema="tb_1_19_track_s_cache_v1", label=TAG, maps=maps, per_map=per_map, crop_px=CROP,
                    pack_keys=list(PACK_KEYS), max_tiles_per_map=args.max_tiles_per_map,
                    eligible_rows_total=sum(r["eligible_rows"] for r in per_map),
                    crops_total=sum(r["crops"] for r in per_map),
                    locked_or_sealed_maps=forbidden_maps(maps + [p.name for p in files]),
                    files_sha256={p.name: base.sha256_file(p) for p in files if p.suffix == ".json"},
                    files_bytes={p.name: p.stat().st_size for p in files})
    base.write_json(cache / "cache_manifest.json", manifest)
    return manifest


# ====================================================================== training


class CropSet:
    """Map-style dataset over an in-memory crop pack. The augmentation (flip and quarter turns) is a pure function
    of ``(seed, epoch, index)``."""

    def __init__(self, pack: dict, seed: int, augment: bool):
        self.pack, self.seed, self.augment, self.epoch = pack, int(seed), augment, 0

    def __len__(self) -> int:
        return len(self.pack["img"])

    def __getitem__(self, i: int) -> dict:
        k = int(np.random.default_rng([self.seed, self.epoch, i]).integers(8)) if self.augment else 0
        out = {}
        for name in ("img",) + PACK_KEYS:
            a = np.rot90(self.pack[name][i], k % 4)
            out[name] = np.ascontiguousarray(a[:, ::-1] if k >= 4 else a, dtype=np.float32)[None]
        return out


def load_pack(cache: Path, maps, limit=None) -> dict:
    """Concatenated crop packs of ``maps`` (crops of the first ``limit`` tiles of each map when ``limit`` is set)."""
    parts = []
    for m in maps:
        with np.load(cache / f"crops_{m}.npz") as data:
            keep = data["tile_index"] < (limit if limit is not None else np.inf)
            parts.append({k: data[k][keep] for k in ("img",) + PACK_KEYS})
    return {k: np.concatenate([p[k] for p in parts]) for k in ("img",) + PACK_KEYS}


def synthetic_pack(n: int, seed: int) -> dict:
    """``n`` noise crops that share the supervision of one synthetic closed envelope (profiling and tests only)."""
    t = np.linspace(0.0, 2.0 * np.pi, 720, endpoint=False)
    unit = np.column_stack((np.cos(t), np.sin(t)))
    sup = U.build_tile_supervision((CROP, CROP), [{"xy": 256 + 150 * unit, "im_xy": 256 + 138 * unit,
                                                   "closed": True}])
    pack = {k: np.repeat(sup[k][None], n, axis=0) for k in PACK_KEYS}
    pack["img"] = np.random.default_rng(seed).standard_normal((n, CROP, CROP)).astype(np.float16)
    return pack


def forward_loss(model, batch, arm, device, amp) -> tuple:
    """``(loss, outputs, batch on the device)`` of one batch."""
    import torch
    batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
    with torch.autocast(device_type=device, enabled=amp):
        outputs = model(batch["img"])
    return losses.track_s_loss(outputs, batch, arm)[0], outputs, batch


def batch_loss(model, batch, arm, device, amp):
    return forward_loss(model, batch, arm, device, amp)[0]


def crop_bf1_counts(outputs, batch, tolerance_px: int = VAL_TOLERANCE_PX) -> np.ndarray:
    """Crop-level boundary counts ``[precision hits, predicted px, recall hits, reference px]`` summed over OM and
    IM. The prediction is the thresholded boundary head (or, for a region-only arm, the 2-px inner rim of the
    thresholded interior); the reference is the 1-px annotated centreline. A pixel is a hit when the other set has
    a pixel within ``tolerance_px`` (square dilation by max-pooling). Only ``valid_mask`` pixels are counted."""
    import torch
    import torch.nn.functional as F
    k = 2 * int(tolerance_px) + 1

    def dilate(x):
        return F.max_pool2d(x.float(), kernel_size=k, stride=1, padding=int(tolerance_px)) > 0.5

    valid = batch["valid_mask"] > 0.5
    counts = np.zeros(4)
    for key in ("om", "im"):
        if f"{key}_bnd_logits" in outputs:
            pred = torch.sigmoid(outputs[f"{key}_bnd_logits"].float()) >= CONTOUR_THRESHOLD
        else:
            inside = (outputs[f"{key}_int_logits"].float() >= 0).float()
            pred = (inside + F.max_pool2d(-inside, kernel_size=5, stride=1, padding=2)) > 0.5
        ref = batch[f"skel_{key}"] > 0.5
        hit_p, hit_r = pred & valid & dilate(ref), ref & valid & dilate(pred)
        counts += [float(hit_p.sum()), float((pred & valid).sum()), float(hit_r.sum()), float((ref & valid).sum())]
    return counts


def bf1_from_counts(counts) -> float:
    """Boundary F1 of ``crop_bf1_counts`` totals; 0.0 when nothing is predicted or the reference is empty."""
    hit_p, n_pred, hit_r, n_ref = (float(v) for v in counts)
    if min(n_pred, n_ref) <= 0 or hit_p + hit_r <= 0:
        return 0.0
    precision, recall = hit_p / n_pred, hit_r / n_ref
    return 2.0 * precision * recall / (precision + recall)


def loader(dataset, batch_size, shuffle, seed=0):
    """In-process loader (``num_workers=0``): the crops are in memory, and no worker is forked after CUDA start-up
    or under the locked audit hook."""
    import torch
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0,
                                       drop_last=shuffle and len(dataset) > batch_size,
                                       pin_memory=torch.cuda.is_available(),
                                       generator=torch.Generator().manual_seed(seed))


def train_fold(args, k, fold, cache, device, batch_size, ckpt: Path, deadline: float) -> dict:
    """Train on the ``fit`` maps only; after each epoch score the ``early_stop`` crops (masked loss and crop-level
    boundary BF1@5px, see ``crop_bf1_counts``) and keep the best state (higher BF1, then lower loss) in ``ckpt``.
    No full tile is traced here. Stops after ``deadline``."""
    import torch
    torch.manual_seed(args.seed + k)
    arm, amp = args.arm, device == "cuda"
    model = U.build_unet(arm).to(device)
    train = CropSet(load_pack(cache, fold["fit"], args.max_tiles_per_map), args.seed + k, True)
    val = CropSet(load_pack(cache, fold["early_stop"], args.max_tiles_per_map), args.seed, False)
    optimiser = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, max(1, len(train) // batch_size) * args.epochs)
    scaler = torch.amp.GradScaler(enabled=amp)
    history, best = [], None
    for epoch in range(args.epochs):
        train.epoch = epoch
        model.train()
        seen = []
        for batch in loader(train, batch_size, True, args.seed + 1000 * k + epoch):
            optimiser.zero_grad(set_to_none=True)
            loss = batch_loss(model, batch, arm, device, amp)
            scaler.scale(loss).backward()
            scaler.step(optimiser)
            scaler.update()
            schedule.step()
            seen.append(float(loss.detach()))
        model.eval()
        val_loss, counts = [], np.zeros(4)
        with torch.no_grad():
            for b in loader(val, batch_size, False):
                loss, outputs, b = forward_loss(model, b, arm, device, amp)
                val_loss.append(float(loss))
                counts += crop_bf1_counts(outputs, b)
        row = {"epoch": epoch, "train_loss": float(np.mean(seen)) if seen else math.nan,
               "val_loss": float(np.mean(val_loss)) if val_loss else math.nan,
               "val_bf1_5px": bf1_from_counts(counts)}
        history.append(row)
        rank = (row["val_bf1_5px"], -row["val_loss"] if math.isfinite(row["val_loss"]) else -math.inf)
        if best is None or rank > best[0]:
            best = (rank, epoch)
            ckpt.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": model.state_dict(), "arm": arm, "fold": k, "epoch": epoch, "seed": args.seed,
                        "val_bf1_5px": row["val_bf1_5px"], "val_loss": row["val_loss"], "fit": list(fold["fit"]),
                        "early_stop": list(fold["early_stop"]), "batch_size": batch_size}, ckpt.with_suffix(".tmp"))
            os.replace(ckpt.with_suffix(".tmp"), ckpt)
        if time.time() > deadline:
            break
    return {"fold": k, "fit": fold["fit"], "early_stop": fold["early_stop"], "eval": fold["eval"],
            "n_fit_crops": len(train), "n_early_stop_crops": len(val), "history": history, "best_epoch": best[1],
            "best_val_bf1_5px": best[0][0], "val_bf1_kind": "crop_level_early_stop",
            "timed_out": len(history) < args.epochs, "batch_size": batch_size,
            "checkpoint": str(ckpt), "checkpoint_sha256": base.sha256_file(ckpt)}


def with_oom_retry(run, batch_size: int, ledger, config_id: str):
    """``run(batch_size)`` with at most one batch-halving retry after a CUDA out-of-memory error (ledger-wide)."""
    import torch
    while True:
        try:
            return run(batch_size), batch_size
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            event = ledger.record_oom(config_id, batch_size)
            if event["action"] != "RETRY_HALVED_BATCH":
                raise
            batch_size = event["batch_size"]


# ====================================================================== out-of-fold evaluation


def predict_contours(model, tile, device, batch_size) -> dict:
    """Open OM / IM polylines of one cached (already normalised) tile; the image is the only input. A region-only
    arm has no boundary head, so its boundary is the 2-px inner rim of the thresholded interior."""
    prob = U.predict_tile_probabilities(model, np.asarray(tile, np.float32), device=device, batch_size=batch_size,
                                        normalize=False)
    out = {}
    for mem in MEMBRANES:
        key = mem.lower()
        if f"{key}_bnd" in prob:
            band = prob[f"{key}_bnd"]
        else:
            inside = prob[f"{key}_int"] >= 0.5
            band = (inside & ~ndimage.binary_erosion(inside, iterations=2)).astype(np.float32)
        out[mem] = U.extract_open_contours(band, threshold=CONTOUR_THRESHOLD, border_strip_px=BORDER_STRIP_PX)
    return out


def near(lines, curve, radius) -> np.ndarray:
    """Points of the polylines ``lines`` within ``radius`` px of the curve ``curve``."""
    points = np.vstack(lines) if len(lines) else np.zeros((0, 2))
    if not len(points) or not len(curve):
        return np.zeros((0, 2))
    return points[np.isfinite(cKDTree(curve).query(points, distance_upper_bound=radius)[0])]


def tile_curves(ref, contours, bag, m) -> None:
    """Append the ``compute_s0_boundary_metrics`` curves of one tile to ``bag``: per cell and membrane one row per
    eligible reference row (the nearest traced point within ``MATCH_PX``, else NaN), the traced points that lie in
    an annotated quadrant further than the corridor from every annotation (false positives, empty reference) and
    the traced polylines themselves (border-closure count)."""
    points = {mem: np.vstack(contours[mem]) if contours[mem] else np.zeros((0, 2)) for mem in MEMBRANES}
    trees = {mem: cKDTree(points[mem]) if len(points[mem]) else None for mem in MEMBRANES}
    for cell in ref["cells"]:
        rows = {mem: np.asarray(cell[mem], float).reshape(-1, 2) for mem in MEMBRANES}
        matched = {mem: np.full(rows[mem].shape, np.nan) for mem in MEMBRANES}
        for mem in MEMBRANES:
            if trees[mem] is not None and len(rows[mem]):
                d, j = trees[mem].query(rows[mem], distance_upper_bound=MATCH_PX)
                matched[mem][np.isfinite(d)] = points[mem][j[np.isfinite(d)]]
        sep = ((matched["OM"] - matched["IM"]) * np.asarray(cell["normal"], float).reshape(-1, 2)).sum(axis=1)
        bag["curves"] += [{"pred_xy": matched[mem], "ref_xy": rows[mem], "separation_px": sep, "membrane": mem,
                           "map": m} for mem in MEMBRANES]
    annotation = np.asarray(ref["annotated_xy"], float).reshape(-1, 2)
    quads = [r * 2 + c for r, c in ref["quads"]]
    for mem in MEMBRANES:
        p = points[mem]
        if len(p):
            stray = np.isin((p[:, 1] // QUAD).astype(int) * 2 + (p[:, 0] // QUAD).astype(int), quads)
            if len(annotation):
                stray &= cKDTree(annotation).query(p)[0] > CORRIDOR_PX
            if stray.any():
                bag["false_pos"].append({"pred_xy": p[stray], "ref_xy": np.zeros((0, 2)), "membrane": mem, "map": m})
        bag["raw"] += [{"pred_xy": line, "ref_xy": np.zeros((0, 2)), "membrane": mem, "map": m}
                       for line in contours[mem]]


def collect_curves(model, cache: Path, maps, device, batch_size, limit=None, pairs=True, deadline=None) -> dict:
    """Trace the cached tiles of ``maps`` and collect boundary curves, paired overlap curves and one example.
    ``deadline`` (epoch seconds; the one deadline shared with ``train_fold``) stops the tracing when no time
    remains: ``timed_out`` then counts the stop and ``tiles_skipped`` the tiles that were not traced."""
    bag = {"curves": [], "false_pos": [], "raw": [], "paired": [], "n_arcs": 0, "tiles": 0, "example": None,
           "timed_out": 0, "tiles_skipped": 0}
    for m in maps:
        refs = json.loads((cache / f"refs_{m}.json").read_text())
        stack = np.load(cache / f"tiles_{m}.npy", mmap_mode="r")
        wanted = refs["annotated"][:limit]
        arcs = [a for a in refs["arcs"] if a["earlier"] in wanted] if pairs else []
        queue = wanted + sorted({a["later"] for a in arcs} - set(wanted))
        traced = {}
        for tile in queue:
            remaining = math.inf if deadline is None else max(0.0, deadline - time.time())
            if remaining <= 0.0:
                bag["timed_out"] = 1
                break
            traced[tile] = predict_contours(model, stack[refs["tiles"].index(tile)], device, batch_size)
        bag["tiles_skipped"] += len(queue) - len(traced)
        wanted = [tile for tile in wanted if tile in traced]
        arcs = [a for a in arcs if a["earlier"] in traced and a["later"] in traced]
        for tile in wanted:
            tile_curves(refs["refs"][tile], traced[tile], bag, m)
            if bag["example"] is None and refs["refs"][tile]["cells"]:
                bag["example"] = {"map": m, "tile": tile, "predicted": {
                    mem: [np.round(line[::4], 1) for line in traced[tile][mem]] for mem in MEMBRANES},
                    "reference": {mem: [np.asarray(c[mem])[::4] for c in refs["refs"][tile]["cells"]]
                                  for mem in MEMBRANES}}
        for arc in arcs:
            shift = np.asarray(arc["shift_xy"], float)
            for mem in MEMBRANES:
                rows = np.asarray(arc[mem], float)
                first = near(traced[arc["earlier"]][mem], rows, MATCH_PX)
                second = near(traced[arc["later"]][mem], rows + shift, MATCH_PX + PAIR_SLACK_PX) - shift
                if len(first) or len(second):
                    bag["paired"].append({"pred_xy": second, "ref_xy": first, "membrane": mem, "map": m})
        bag["n_arcs"] += len(arcs)
        bag["tiles"] += len(traced)
    return bag


def merge_bags(bag, part) -> dict:
    """Sum of two ``collect_curves`` bags (lists and counters added; ``timed_out`` is 0 / 1; first example kept)."""
    if bag is None:
        return part
    out = {key: bag[key] + part[key] for key in bag if key not in ("example", "timed_out")}
    out["example"] = bag["example"] if bag["example"] is not None else part["example"]
    out["timed_out"] = max(bag["timed_out"], part["timed_out"])
    return out


def s0_matched_eval_maps(s0: dict, maps) -> dict:
    """Classical ``S0`` on exactly the eval SearchMaps of a Track S run, read from the ``S0`` record of the
    morphometry summary (no measurement is made here). ``exact`` is True when the summary holds metrics pooled
    over exactly ``maps`` (``matched_eval_subsets``, or the ten-map pooled record when ``maps`` are all of its
    maps). Otherwise the per-map metrics are returned without a pooled value, or ``available`` is False."""
    maps = sorted(maps)
    per_map = s0.get("per_map") if isinstance(s0.get("per_map"), dict) else {}
    out = {"maps": maps, "available": False, "exact": False, "strata": None, "source": None,
           "per_map": {m: per_map[m] for m in maps if m in per_map} or None}
    for name, entry in (s0.get("matched_eval_subsets") or {}).items():
        if isinstance(entry, dict) and sorted(entry.get("maps") or []) == maps and maps:
            return dict(out, available=True, exact=True, source=f"matched_eval_subsets.{name}",
                        strata={n: entry[n]["metrics"] for n, _ in STRATA})
    if maps and per_map and sorted(per_map) == maps:
        return dict(out, available=True, exact=True, source="pooled (the run covers every map of the S0 record)",
                    strata={n: s0[n]["metrics"] for n, _ in STRATA})
    if out["per_map"] and len(out["per_map"]) == len(maps):
        return dict(out, available=True, source="per_map only (no pooled value for this map set)")
    return dict(out, reason="the S0 summary holds no record for these maps (per_map / matched_eval_subsets "
                            "are written by tb_1_19_morphometry.py from the v2 run on)")


def pooled_metrics(bag, only_map=None) -> dict:
    """``compute_s0_boundary_metrics`` per stratum. Coverage, displacement and ordering come from the matched rows;
    ``BF1_5px`` / ``precision_5px`` also count the false-positive points; ``border_closures`` is counted on the
    traced polylines; ``loc_error_px`` is the median displacement."""
    out = {}
    for name, members in STRATA:
        rows, extra, raw = ([c for c in bag[key] if c["membrane"] in members and only_map in (None, c["map"])]
                            for key in ("curves", "false_pos", "raw"))
        met = M.compute_s0_boundary_metrics(rows, reference_kind="prior_contour_eligible_rows")
        full = M.compute_s0_boundary_metrics(rows + extra)
        met.update(matched_only={"BF1_5px": met["BF1_5px"], "precision_5px": met["precision_5px"]},
                   BF1_5px=full["BF1_5px"], precision_5px=full["precision_5px"], loc_error_px=met["median_disp_px"],
                   n_false_positive_points=sum(len(c["pred_xy"]) for c in extra), n_polylines=len(raw),
                   border_closures=int(M.compute_s0_boundary_metrics(raw)["border_closures"]))
        out[name] = met
    return out


def preflight(args, device) -> dict:
    """Checks of ``--train-eval`` that must hold before anything is written: cache, fold roles, budget and caps."""
    cache = repo_path(args.cache_dir)
    if not (cache / "cache_manifest.json").is_file():
        raise Refusal(f"--cache-dir {cache} holds no cache_manifest.json; run --build-cache first")
    manifest = json.loads((cache / "cache_manifest.json").read_text())
    folds = json.loads(repo_path(args.split).read_text())["folds"]
    chosen = [int(x) for x in args.folds.split(",")] if args.folds else list(RUNGS[args.rung]["folds"])
    for k in chosen:
        if not 0 <= k < len(folds):
            raise Refusal(f"fold {k} is not in the split")
        roles = [set(folds[k][r]) for r in ("fit", "early_stop", "calibration", "eval")]
        used = set().union(*roles)
        if sum(map(len, roles)) != len(used) or not used <= S.TUNE_IDS or not used <= set(manifest["maps"]):
            raise Refusal(f"fold {k}: roles overlap or name a SearchMap outside the cached tune set")
    if manifest["locked_or_sealed_maps"] or forbidden_maps(p.name for p in cache.iterdir()):
        raise Refusal("the cache names a locked or sealed SearchMap")
    estimate = BUDGET_GPU_H[args.arm] if args.estimate_gpu_h is None else args.estimate_gpu_h
    full = args.rung == "R2" and sorted(chosen) == list(RUNGS["R2"]["folds"])
    on_gpu = device == "cuda"
    try:
        ledger = scheduler.SchedulerLedger.load(repo_path(args.ledger)) if on_gpu else scheduler.SchedulerLedger()
        admission = scheduler.time_aware_admission(estimate, ledger.spent_gpu_h, wall_remaining_h(args.backstop),
                                                   args.gpu_share)
        if on_gpu:                                  # the caps (K_S, full 5-fold arms, reserve) on a scratch copy
            scheduler.SchedulerLedger(state=ledger.state).record_run(args.arm, estimate, full_5fold=full)
    except ValueError as exc:
        raise Refusal(f"scheduler: {exc}") from exc
    if on_gpu and not admission["admitted"]:
        raise Refusal(f"time-aware admission denied: {admission['reasons']}")
    s0 = json.loads(repo_path(args.s0_summary).read_text())["s0"]
    trig = s0_launch_trigger(s0)
    return {"cache": cache, "folds": folds, "chosen": chosen, "estimate": estimate, "full": full, "ledger": ledger,
            "admission": admission, "s0": s0, "s0_trigger": trig}


def s0_launch_trigger(s0: dict) -> dict:
    """The frozen ``G3`` launch rule, recomputed here from the pooled classical ``S0`` metrics (the flag stored in
    the summary is not trusted). Raises ``Refusal`` unless ``frozen_gate_launch`` is exactly ``True``: no learned
    arm is trained when classical ``S0`` does not trigger Track S."""
    pooled = s0.get("pooled") if isinstance(s0, dict) else None
    s0_pooled = pooled.get("metrics") if isinstance(pooled, dict) else None
    trig = M.evaluate_s0_trigger(s0_pooled)
    if trig["frozen_gate_launch"] is not True:
        raise Refusal(f"classical S0 does not satisfy the frozen G3 launch rule (valid {trig['valid']}, reasons "
                      f"{trig['reasons']}); Track S is not launched")
    return trig


def run_train_eval(args, device, plan) -> tuple:
    """Train and score every chosen fold; returns ``(summary, example)``. Whatever happens after the start (an
    error, an interrupt, a timeout), the GPU-h really elapsed are booked: if ``_train_eval`` did not record the
    run itself, ``record_actual_spend`` persists the elapsed time before the exception continues."""
    t0, booked = time.time(), {"spend": False}
    try:
        return _train_eval(args, device, plan, t0, booked)
    finally:
        if device == "cuda" and not booked["spend"]:
            gpu_h = (time.time() - t0) / 3600.0
            late = time.time() >= t0 + 3600.0 * plan["estimate"]
            try:
                plan["ledger"].record_actual_spend(
                    args.arm, gpu_h, status="TIMEOUT" if late else "FAILED", full_5fold=plan["full"],
                    note=f"rung {args.rung}, folds {plan['chosen']}: run ended without a summary")
            except Exception as exc:                # the original error must stay visible
                print(f"LEDGER: could not book {gpu_h:.6f} GPU-h of arm {args.arm}: {exc}", file=sys.stderr)


def _train_eval(args, device, plan, t0: float, booked: dict) -> tuple:
    import torch
    cache, folds, ledger, s0 = plan["cache"], plan["folds"], plan["ledger"], plan["s0"]
    deadline = t0 + 3600.0 * plan["estimate"]       # ONE deadline for training and tracing of every fold
    batch, details, bag, skipped = args.batch_size, [], None, []
    for k in plan["chosen"]:
        if details and max(0.0, deadline - time.time()) <= 0.0:
            skipped.append(k)                       # no time remains: later folds are not started
            continue
        ckpt = repo_path(args.checkpoint_dir) / args.arm / f"fold_{k}.pt"
        info, batch = with_oom_retry(lambda b: train_fold(args, k, folds[k], cache, device, b, ckpt, deadline),
                                     batch, ledger, args.arm)
        model = U.build_unet(args.arm)
        model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True)["state_dict"])
        part = collect_curves(model, cache, folds[k]["eval"], device, batch, args.max_tiles_per_map,
                              deadline=deadline)
        details.append(dict(info, eval_tiles=part["tiles"], eval_tiles_skipped=part["tiles_skipped"],
                            eval_timed_out=bool(part["timed_out"])))
        bag = merge_bags(bag, part)
    gpu_h = (time.time() - t0) / 3600.0 if device == "cuda" else 0
    s1 = pooled_metrics(bag)
    s0_metrics = {name: s0[name]["metrics"] for name, _ in STRATA}
    paired = M.compute_s0_boundary_metrics(bag["paired"], tile_px=None)
    deg = max(0.0, 1.0 - paired["BF1_5px"]) if math.isfinite(paired["BF1_5px"]) else math.nan
    drops = [s0_metrics[mem]["BF1_5px"] - s1[mem]["BF1_5px"] for mem in MEMBRANES]
    regression = max(0.0, *drops) if all(map(math.isfinite, drops)) else math.nan
    s0_ref = dict(s0_metrics["pooled"], loc_error_px=s0_metrics["pooled"]["median_disp_px"])
    g3 = M.evaluate_s1_admission(s0_ref, dict(s1["pooled"], repeatability_deg=deg, max_metric_regression=regression))
    shared = min(len(d["history"]) for d in details)
    val_history = [float(np.mean([d["history"][e]["val_bf1_5px"] for d in details])) for e in range(shared)]
    prune = (scheduler.check_r1_heuristic_prune(s1["pooled"]["BF1_5px"], s0_ref["BF1_5px"], val_history)
             if args.rung == "R1" else {"pruned": False, "label": None, "reasons": [], "note": "R1 rule only"})
    timed_out = bool(skipped or bag["timed_out"] or any(d["timed_out"] for d in details))
    status = ("TIMEOUT" if timed_out else scheduler.HEURISTIC_PRUNED if prune["pruned"]
              else "PASSED" if args.rung == "R1" or g3["admitted"] else "FAILED")
    ledger_error = None
    if device == "cuda":
        note = f"rung {args.rung}, folds {plan['chosen']}"
        try:
            ledger.record_run(args.arm, gpu_h, status=status, full_5fold=plan["full"], note=note)
        except ValueError as exc:                   # a cap refused the run: the spend is real and is still booked
            ledger_error = str(exc)
            ledger.record_actual_spend(args.arm, gpu_h, status=status, full_5fold=plan["full"],
                                       note=f"{note}; forced after: {exc}")
        booked["spend"] = True
    matched = s0_matched_eval_maps(s0, {c["map"] for c in bag["curves"]})
    smoke = (device != "cuda" or args.max_tiles_per_map is not None or bool(args.folds)
             or args.epochs != RUNGS[args.rung]["epochs"])
    maps = sorted({c["map"] for c in bag["curves"]})
    summary = {
        "schema": "tb_1_19_track_s_summary_v1", "label": TAG, "split_tag": SPLIT_TAG, "stage": "m3_step2b",
        "arm": args.arm, "rung": args.rung, "folds": plan["chosen"], "epochs": args.epochs, "batch_size": batch,
        "seed": args.seed, "device": device, "gpu_h": gpu_h, "smoke": smoke, "maps_eval": maps,
        "max_tiles_per_map": args.max_tiles_per_map, "folds_detail": details, "s1": s1, "s0_ref": s0_metrics,
        "s0_ref_scope": "pooled over the ten tune maps (the reference of the frozen admission rule)",
        "s0_matched_eval_maps": dict(matched, bf1_5px_s1_minus_s0={
            n: s1[n]["BF1_5px"] - matched["strata"][n]["BF1_5px"] for n, _ in STRATA} if matched["strata"] else None,
            role="descriptive: S0 on the eval maps of this run; the admission decision uses s0_ref"),
        "s0_trigger": plan["s0_trigger"], "folds_skipped_at_deadline": skipped,
        "deadline": {"shared_by": ["train_fold", "collect_curves"], "budget_gpu_h": plan["estimate"],
                     "timed_out": timed_out, "eval_tiles_skipped": bag["tiles_skipped"]},
        "per_map": {m: {k: pooled_metrics(bag, m)["pooled"][k] for k in ("BF1_5px", "coverage", "median_disp_px")}
                    for m in maps},
        "repeatability": {"definition": REPEATABILITY_DEFINITION, "paired_bf1_5px": paired["BF1_5px"],
                          "repeatability_deg": deg, "n_arcs": bag["n_arcs"], "n_paired_curves": len(bag["paired"])},
        "max_metric_regression": {"definition": REGRESSION_DEFINITION, "value": regression},
        "matching": {"match_px": MATCH_PX, "false_positive_corridor_px": CORRIDOR_PX,
                     "border_strip_px": BORDER_STRIP_PX, "contour_threshold": CONTOUR_THRESHOLD,
                     "loc_error_px": "median_disp_px",
                     "early_stop_bf1": "crop-level BF1@5px on the early_stop crops (max-pool dilation, valid_mask)"},
        "g3_admission": g3, "r1_prune": dict(prune, val_bf1_history=val_history), "run_status": status,
        "time_aware_admission": dict(plan["admission"], estimated_gpu_h_90=plan["estimate"],
                                     enforced=device == "cuda"),
        "ledger": {"path": str(args.ledger) if device == "cuda" else None, "error": ledger_error,
                   "oom_batch_halving_retries": ledger.state["oom_batch_halving_retries"]},
        "caveats": ["the reference is the annotated prior contour: BF1 and displacement measure agreement with the "
                    "annotation, not accuracy", "the S0 reference is pooled over all ten tune maps; this run covers "
                    "the eval maps of its folds", "a smoke run is a wiring check and supports no decision"]}
    return summary, bag["example"]


def write_figures(out: Path, s: dict, example) -> None:
    head = {"split_tag": SPLIT_TAG, "label": TAG, "arm": s["arm"], "rung": s["rung"], "smoke": s["smoke"]}
    keys = ("BF1_5px", "coverage", "median_disp_px", "precision_5px", "recall_5px")
    (out / "figures_data").mkdir()
    base.write_json(out / "figures_data" / "track_s_bf1_ssd.json", dict(
        head, pixel_nm=S.PIXEL_NM, distance="median distance (px) of matched traced points to the reference contour",
        strata=[dict({f"s0_{k}": s["s0_ref"][n][k] for k in keys}, **{f"s1_{k}": s["s1"][n][k] for k in keys},
                     stratum=n) for n, _ in STRATA],
        per_map=s["per_map"], thresholds={"BF1_5px_min": 0.75, "coverage_min": 0.70, "median_disp_px_max": 5.0}))
    base.write_json(out / "figures_data" / "track_s_open_contours.json", dict(
        head, pixel_nm=S.PIXEL_NM, border_strip_px=BORDER_STRIP_PX,
        border_closures=s["s1"]["pooled"]["border_closures"], **(example or {})))


def matched_line(s: dict) -> str:
    """``NOTES.md`` line for ``S0`` on the eval maps of the run, beside the ten-map pooled reference."""
    f, mt = base.fmt, s["s0_matched_eval_maps"]
    head = (f"- `S0` on the `{len(mt['maps'])}` eval maps of this run (the table uses the pooled ten-map `S0`, "
            "the reference of the admission rule): ")
    if mt["strata"]:
        return head + "; ".join(
            f"`{n}` BF1@5px `{f(mt['strata'][n]['BF1_5px'])}`, coverage `{f(mt['strata'][n]['coverage'])}`, "
            f"S1 minus S0 `{f(mt['bf1_5px_s1_minus_s0'][n])}`" for n, _ in STRATA) + f" (source `{mt['source']}`)."
    if mt["available"]:
        return head + "per-map values only, " + "; ".join(
            f"`{m}` BF1@5px `{f(v['pooled']['BF1_5px'])}`" for m, v in mt["per_map"].items()) + "."
    return head + f"not available ({mt.get('reason')})."


def render_notes(s: dict, record: dict) -> str:
    f, rep, g3 = base.fmt, s["repeatability"], s["g3_admission"]
    rows = [f"| `{n}` | {f(s['s0_ref'][n]['BF1_5px'])} | {f(s['s1'][n]['BF1_5px'])} | {f(s['s0_ref'][n]['coverage'])} "
            f"| {f(s['s1'][n]['coverage'])} | {f(s['s0_ref'][n]['median_disp_px'], 2)} "
            f"| {f(s['s1'][n]['median_disp_px'], 2)} | {s['s1'][n]['border_closures']} |" for n, _ in STRATA]
    return "\n".join([
        f"# M3 step 2b, Track S arm `{s['arm']}`, rung `{s['rung']}`: tune out-of-fold"
        + (" (SMOKE RUN)" if s["smoke"] else ""), "",
        f"**Every number below is `{s['label']}` (split tag `{s['split_tag']}`; locked and sealed SearchMaps never "
        "opened).** Rendered from `track_s_summary.json` and `run_record.json`.", "",
        f"- Command: `{record['command']}`",
        f"- Device `{s['device']}`, **`{f(s['gpu_h'], 4)} GPU-h`**, folds `{s['folds']}`, `{s['epochs']}` epochs, "
        f"batch `{s['batch_size']}`, seed `{s['seed']}`, firewall `{record['firewall_selftest']['mode']}`.", "",
        "| stratum | BF1@5px S0 | BF1@5px S1 | coverage S0 | coverage S1 | disp S0 (px) | disp S1 (px) | closures S1 |",
        "|---|---|---|---|---|---|---|---|", *rows, "",
        f"- Paired exposures: BF1@5px `{f(rep['paired_bf1_5px'])}` over `{rep['n_arcs']}` arcs, "
        f"`repeatability_deg = {f(rep['repeatability_deg'])}`; `max_metric_regression = "
        f"{f(s['max_metric_regression']['value'])}`.",
        matched_line(s),
        f"- Launch rule: classical `S0` satisfies the frozen launch rule `{f(s['s0_trigger']['frozen_gate_launch'])}` "
        f"(reasons: {', '.join(s['s0_trigger']['reasons']) or 'none'}). One deadline of "
        f"`{f(s['deadline']['budget_gpu_h'], 2)}` GPU-h covers training and tracing: timed out "
        f"`{f(s['deadline']['timed_out'])}`, eval tiles skipped `{s['deadline']['eval_tiles_skipped']}`, folds "
        f"skipped `{s['folds_skipped_at_deadline']}`.",
        f"- Admission: `{f(g3['admitted'])}` (reasons: {', '.join(g3['reasons']) or 'none'}); R1 pruning: "
        f"`{f(s['r1_prune']['pruned'])}` ({', '.join(s['r1_prune']['reasons']) or 'none'}; a resource heuristic); "
        f"run status `{s['run_status']}`.", "", "## Limits", "",
        *[f"- {c[0].upper()}{c[1:]}." for c in s["caveats"]], f"- {rep['definition']}", ""])


# ====================================================================== --profile


def synthetic_membrane_maps(px: int) -> dict:
    """Sparse OM / IM boundary probability maps of ``px`` x ``px``: one closed double envelope per 512-px cell of a
    grid (the target bands of ``build_tile_supervision``), used to time the contour trace of a realistic map."""
    t = np.linspace(0.0, 2.0 * np.pi, 1440, endpoint=False)
    unit = np.column_stack((np.cos(t), np.sin(t)))
    centres = [(x, y) for y in range(CROP // 2, px, CROP) for x in range(CROP // 2, px, CROP)]
    sup = U.build_tile_supervision((px, px), [{"xy": np.array(c) + 200 * unit, "im_xy": np.array(c) + 188 * unit,
                                               "closed": True} for c in centres])
    return {"OM": sup["bnd_om"], "IM": sup["bnd_im"]}


def run_profile(args, device) -> dict:
    """Time ``1 + PROFILE_STEPS`` training batches, one sliding-window forward pass (noise tile) and the contour
    trace of a sparse synthetic membrane map; estimate both rungs."""
    import torch
    cache = repo_path(args.cache_dir)
    manifest = (json.loads((cache / "cache_manifest.json").read_text())
                if (cache / "cache_manifest.json").is_file() else None)
    pack = load_pack(cache, manifest["maps"][:1]) if manifest else synthetic_pack(2 * args.batch_size, args.seed)
    torch.manual_seed(args.seed)
    model = U.build_unet(args.arm).to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    batch = next(iter(loader(CropSet(pack, args.seed, True), args.batch_size, True)))

    def timed(run) -> float:
        start = time.perf_counter()
        run()
        if device == "cuda":
            torch.cuda.synchronize()
        return time.perf_counter() - start

    def step():
        optimiser.zero_grad(set_to_none=True)
        batch_loss(model, batch, args.arm, device, device == "cuda").backward()
        optimiser.step()

    steps = [timed(step) for _ in range(1 + PROFILE_STEPS)]
    px = args.profile_tile_px or (TILE if device == "cuda" else 2 * CROP)
    tile = np.random.default_rng(args.seed).standard_normal((px, px)).astype(np.float32)
    infer_s = timed(lambda: U.predict_tile_probabilities(model, tile, device=device, batch_size=args.batch_size,
                                                         normalize=False))
    bands, traced = synthetic_membrane_maps(px), {}
    trace_s = timed(lambda: traced.update({mem: U.extract_open_contours(
        bands[mem], threshold=CONTOUR_THRESHOLD, border_strip_px=BORDER_STRIP_PX) for mem in MEMBRANES}))
    windows = len(U._starts(px, CROP, U.CROP_STRIDE_PX)) ** 2
    forward_tile_s = infer_s / windows * len(U._starts(TILE, CROP, U.CROP_STRIDE_PX)) ** 2
    trace_tile_s = trace_s * (TILE / px) ** 2
    tile_s = forward_tile_s + trace_tile_s
    n_maps = len(manifest["maps"]) if manifest else 1
    crops = manifest["crops_total"] / n_maps if manifest else NOMINAL_CROPS_PER_MAP
    tiles = sum(r["tiles_cached"] for r in manifest["per_map"]) / n_maps if manifest else NOMINAL_TILES_PER_MAP
    spent = scheduler.SchedulerLedger.load(repo_path(args.ledger)).spent_gpu_h
    rungs = {}
    val_crops = crops                                # one early-stop map, scored on its crops (no tile is traced)
    for rung, spec in RUNGS.items():                 # per fold: 5 fit maps + 1 early-stop map per epoch, 2 eval maps
        fold_s = (spec["epochs"] * ((5 * crops + val_crops) / args.batch_size * float(np.median(steps[1:])))
                  + 2 * tiles * tile_s)
        t90 = T90_MARGIN * len(spec["folds"]) * fold_s / 3600.0
        rungs[rung] = {"t90_gpu_h": t90, "admission": scheduler.time_aware_admission(
            t90, spent, wall_remaining_h(args.backstop), args.gpu_share)}
    return {"schema": "tb_1_19_track_s_profile_v1", "label": TAG, "arm": args.arm, "device": device,
            "crops": "cache" if manifest else "synthetic", "batch_size": args.batch_size,
            "first_batch_s": steps[0], "micro_epoch_s": float(np.sum(steps[1:])), "micro_epoch_batches": PROFILE_STEPS,
            "inference_tile_px": px, "inference_windows": windows, "inference_s": infer_s,
            "contour_trace_s": trace_s, "contour_trace_polylines": {m: len(traced[m]) for m in MEMBRANES},
            "contour_trace_input": "synthetic sparse double envelopes (one per 512-px cell), not a model output",
            "forward_s_per_4096_tile": forward_tile_s, "contour_trace_s_per_4096_tile": trace_tile_s,
            "inference_s_per_4096_tile": tile_s,
            "fold_s_formula": "epochs * (5 * crops + val_crops) / batch * step_s + 2 * tiles * tile_s",
            "peak_vram_mb": torch.cuda.max_memory_allocated() / 2 ** 20 if device == "cuda" else 0.0,
            "spent_gpu_h": spent, "rungs": rungs, "estimates_valid_for_budget": device == "cuda"}


# ====================================================================== CLI


def book_profile(args, gpu_h: float, passed: bool) -> dict:
    """Book the elapsed GPU-h of a CUDA ``--profile`` run in the scheduler ledger as ``kind="profile"`` (pre-replay
    spend; not a configuration). If a cap refuses the entry the spend is forced with ``record_actual_spend``."""
    ledger = scheduler.SchedulerLedger.load(repo_path(args.ledger))
    error = None
    try:
        if not passed:
            raise ValueError("the profile run failed")
        ledger.record_run(args.arm, gpu_h, kind="profile", status="PASSED", full_5fold=False, note="cuda profile")
    except ValueError as exc:
        error = str(exc)
        ledger.record_actual_spend(args.arm, gpu_h, kind="profile", status="PASSED" if passed else "FAILED",
                                   full_5fold=False, note=f"cuda profile; forced after: {exc}")
    return {"path": str(args.ledger), "kind": "profile", "config_id": args.arm, "gpu_h": gpu_h, "error": error,
            "profiling_gpu_h_total": ledger.profiling_gpu_h, "spent_gpu_h": ledger.spent_gpu_h}


def resolve_device(allow_cpu: bool) -> tuple:
    if importlib.util.find_spec("torch") is None:
        return None, "TORCH_UNAVAILABLE"
    import torch
    if torch.cuda.is_available():
        return "cuda", "CUDA"
    return ("cpu", "CPU_FALLBACK") if allow_cpu else (None, "CUDA_UNAVAILABLE (pass --allow-cpu for a smoke run)")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = ap.add_mutually_exclusive_group(required=True)
    for flag in ("--build-cache", "--profile", "--train-eval"):
        mode.add_argument(flag, action="store_true")
    ap.add_argument("--data-root", default="data/challenges_2026/1.19")
    ap.add_argument("--cache-dir", default="/tmp/tb_1_19_track_s_cache")
    ap.add_argument("--out", help="a new (or empty) results folder (--profile, --train-eval)")
    ap.add_argument("--workers", type=int,
                    help="--build-cache worker processes (default 8); training loads its crops in-process")
    ap.add_argument("--seed", type=int, default=119)
    ap.add_argument("--arm", choices=U.ARMS, default="S11")
    ap.add_argument("--rung", choices=sorted(RUNGS), default="R1")
    ap.add_argument("--folds", help="comma-separated folds (default: 0,1 for R1; 0..4 for R2)")
    ap.add_argument("--epochs", type=int, help="default 12 for R1, 30 for R2")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-tiles-per-map", type=int, help="smoke runs: first N annotated tiles of each SearchMap")
    ap.add_argument("--allow-cpu", action="store_true", help="smoke runs without CUDA (0 GPU-h, ledger untouched)")
    ap.add_argument("--checkpoint-dir", default="runs/1_19_rd/checkpoints")
    ap.add_argument("--ledger", default="runs/1_19_rd/gpu_budget_ledger.json")
    ap.add_argument("--s0-summary", default="bench/results/2026-12-16-1-19-rd-m3-morph/m3_morph_summary.json")
    ap.add_argument("--split", default="bench/results/2026-12-16-1-19-rd-m0/split_1_19_v2.json")
    ap.add_argument("--gpu-share", type=float, default=1.0)
    ap.add_argument("--backstop", default=scheduler.DEFAULT_BACKSTOP_ISO)
    ap.add_argument("--estimate-gpu-h", type=float, help="t90 GPU-h of this run (default: roadmap ceiling of the arm)")
    ap.add_argument("--profile-tile-px", type=int, help="default 4096 on CUDA, 1024 on CPU")
    args = ap.parse_args(argv)
    args.workers = args.workers if args.workers is not None else (8 if args.build_cache else 4)
    args.epochs = args.epochs if args.epochs is not None else RUNGS[args.rung]["epochs"]
    if not 1 <= args.workers <= MAX_WORKERS:
        print(f"REFUSED: --workers must be within 1..{MAX_WORKERS} (CPU cap)", file=sys.stderr)
        return 2
    target = repo_path(args.cache_dir if args.build_cache else args.out or "")
    reason = "--out is required" if not (args.build_cache or args.out) else base.out_dir_refusal(target)
    if reason is None and min(args.epochs, args.batch_size, args.max_tiles_per_map or 1) < 1:
        reason = "--epochs, --batch-size and --max-tiles-per-map must be positive"
    if reason:
        print(f"REFUSED: {target} cannot be used, {reason}; pass a new folder", file=sys.stderr)
        return 2
    t0 = time.time()
    data_root = repo_path(args.data_root).resolve()
    selftest = base.firewall_selftest(data_root)
    if not selftest["all_denied"]:
        print(f"REFUSED: firewall self-test failed: {selftest['probes']}", file=sys.stderr)
        return 2
    argv_used = list(sys.argv[1:] if argv is None else argv)
    record = {"argv": argv_used, "command": "python scripts/tb_1_19_track_s.py " + shlex.join(argv_used),
              "git_head": base.git("rev-parse", "HEAD"), "seed": args.seed, "workers": args.workers,
              "threads_per_worker": 1, "firewall_selftest": selftest, "stage": "m3_step2b", "label": TAG,
              "code_sha256": {name: base.sha256_file(REPO / name) for name in PROVENANCE_FILES}}
    if args.build_cache:
        manifest = build_cache(args, target, data_root, record)
        print(json.dumps({k: manifest[k] for k in ("eligible_rows_total", "crops_total", "locked_or_sealed_maps")}))
        return 1 if manifest["locked_or_sealed_maps"] else 0
    device, status = resolve_device(args.allow_cpu)
    try:
        if device is None:
            raise Refusal(f"STATUS: {status}")
        plan = preflight(args, device) if args.train_eval else None
    except Refusal as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    target.mkdir(parents=True, exist_ok=True)
    if args.profile:
        on_gpu = device == "cuda"                   # --allow-cpu only matters without CUDA; a CUDA run is booked
        try:
            result = run_profile(args, device)
        finally:                                    # a CUDA profile is real pre-replay spend, also when it fails
            gpu_h = (time.time() - t0) / 3600.0 if on_gpu else 0
            booking = book_profile(args, gpu_h, sys.exc_info()[0] is None) if on_gpu else None
        result.update(gpu_h=gpu_h, ledger=booking)
        base.write_json(target / "profile.json", result)
        headline = {"device": device, "rungs": result["rungs"], "peak_vram_mb": result["peak_vram_mb"]}
    else:
        result, example = run_train_eval(args, device, plan)
        base.write_json(target / "track_s_summary.json", result)
        write_figures(target, result, example)
        headline = {k: result[k] for k in ("arm", "rung", "run_status", "g3_admission", "gpu_h", "smoke")}
        headline["bf1_5px"] = {n: result["s1"][n]["BF1_5px"] for n, _ in STRATA}
    record.update(device=device, device_status=status, wall_s=round(time.time() - t0, 1),
                  gpu_h=result.get("gpu_h", (time.time() - t0) / 3600.0 if device == "cuda" else 0),
                  code_git_status=(base.git("status", "--porcelain", "--", *PROVENANCE_FILES) or "").splitlines())
    if args.train_eval:
        (target / "NOTES.md").write_text(render_notes(json.loads((target / "track_s_summary.json").read_text()),
                                                      base.clean(record)), encoding="utf-8")
        record["notes_lint"] = base.lint_notes(target / "NOTES.md")
    produced = sorted(p for p in target.rglob("*") if p.is_file())
    record["banned_term_hits"] = base.banned_hits(p for p in produced if p.suffix in (".json", ".md"))
    record["outputs_sha256"] = {str(p.relative_to(target)): base.sha256_file(p) for p in produced}
    base.write_json(target / "run_record.json", record)
    print(json.dumps(base.clean(dict(headline, banned_term_hits=record["banned_term_hits"]))))
    failed = record["banned_term_hits"] or record.get("notes_lint", {}).get("claim_or_export_findings")
    if failed:
        print("FAILED: banned wording or claim-lint findings in the outputs", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
