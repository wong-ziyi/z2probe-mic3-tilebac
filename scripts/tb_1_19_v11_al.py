# Copyright (c) 2026 Okayama University
# SPDX-License-Identifier: MIT
"""v1.1.0 closed-loop label-free active learning of the Stage-1 envelope network on the tune SearchMaps.

Two steps, each under the ``TUNE_ONLY`` firewall (installed and locked before numpy, scipy or torch load):

* ``--step run-fold --fold {0,1}`` runs the paired study of one fold on the verified 4x tune cache. The candidate
  pool is the annotated tiles of the fold's ``train`` SearchMaps only; the ``early_stop`` SearchMap is never
  loaded or hashed and the ``eval`` SearchMaps are used for scoring only. The pool is built from the tile names
  of ``cache_manifest.json`` and the ``feats_4x`` arrays alone: no supervision or reference file of a ``train``
  SearchMap is hashed or opened before a tile of it was selected. Per seed, 8 tiles are drawn uniformly and one
  network is trained on them; this ``K = 8`` point (tiles and weights) is shared by both arms. The ``uniform``
  arm then adds uniformly drawn tiles and the ``label_free_active`` arm adds the tiles chosen by
  ``al_v11.select_next_batch_label_free`` from image descriptors, exposure metadata and the test-time-view
  disagreement of its current model, up to ``K = 16, 24, 40``. A label leaves the vault only after its tile was
  selected. Every network is trained from scratch for the same fixed number of optimiser updates, with no
  validation pass and fixed thresholds (``t_int = 0.50``, ``t_bnd = 0.40``): 7 trainings per seed, 21 per fold.
  Results go to ``al_fold_<k>.json`` in ``--out``; fp16 weights go to ``--checkpoint-dir`` (never the results
  folder).
* ``--step merge --in-dirs DIR0,DIR1`` merges the fold files into ``al_summary.json``, ``NOTES.md`` and
  ``run_record.json``. When the checkpoints and the local native tiles are present it also runs the Stage-2
  coupled DP and the annotation-free ``M23`` morphometry on the returned checkpoints (``--stage2-k``, default
  ``K = 40``), on the CPU unless ``--stage2-device cuda`` is given.

Every number is tagged ``selection_biased_tune_oof``; the official boundary metric is
``morphometry.compute_s0_boundary_metrics`` and the strict point-wise values are reported beside it.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]

from mic_agent.tilebac_1_19 import isolation  # noqa: E402

isolation.install_audit_hook("TUNE_ONLY", repo_root=REPO)
isolation.lock_firewall_permanently()

import argparse  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
import zipfile  # noqa: E402
from collections import Counter  # noqa: E402

import numpy as np  # noqa: E402

import tb_1_19_v11_geometry as GEO  # noqa: E402  (same firewall mode; cache checks, readers and official scoring)
from mic_agent.tilebac_1_19 import al_v11 as AL  # noqa: E402
from mic_agent.tilebac_1_19 import geometry_v11 as V  # noqa: E402

TS, base = GEO.TS, GEO.base
TAG = GEO.TAG
STEPS = ("run-fold", "merge")
FOLD_SCHEMA, SUMMARY_SCHEMA = "tb_1_19_v11_al_fold_v1", "tb_1_19_v11_al_summary_v1"
FILE_LIMIT_BYTES = 10 * 2 ** 20
RESULTS_ROOT = REPO / "bench" / "results"
PROVENANCE_FILES = ("scripts/tb_1_19_v11_al.py", "src/mic_agent/tilebac_1_19/al_v11.py") + tuple(GEO.PROVENANCE_FILES)
PROTOCOL_KEYS = ("k_budgets", "fixed_steps", "batch_size", "t_int", "t_bnd", "tta", "max_tiles_per_map")
STAGE2_KEYS = ("stage2_bf1_5px", "stage2_precision_5px", "stage2_recall_5px", "stage2_strict_pointwise_bf1_5px",
               "stage2_d_peri_median_nm", "stage2_d_peri_iqr_nm", "stage2_d_peri_dp_median_nm",
               "stage2_n_segments", "stage2_n_runs", "stage2_n_runs_measured")
_BEAT = {"stage": "starting", "t0": time.time()}


def say(message: str) -> None:
    print(f"[v11-al {time.strftime('%H:%M:%S')}] {message}", flush=True)


def stage(message: str) -> None:
    _BEAT["stage"] = message
    say(message)


def heartbeat(stop: threading.Event) -> None:
    """A line every 30 s, so a remote runner never sees a silent process."""
    while not stop.wait(30.0):
        say(f"heartbeat: {_BEAT['stage']} ({time.time() - _BEAT['t0']:.0f} s elapsed)")


def tile_id(m: str, tile: str) -> str:
    return f"{m}/{tile}"


def checkpoint_name(fold: int, arm: str, seed: int, k_budget: int) -> str:
    return f"al_f{int(fold)}_{arm}_s{int(seed)}_k{int(k_budget)}.pt"


def parse_seeds(text) -> list:
    seeds = [int(s) for s in str(text).split(",") if s.strip()]
    if not seeds or len(set(seeds)) != len(seeds):
        raise TS.Refusal("--seeds must be a comma-separated list of distinct integers")
    return seeds


def checkpoint_dir_refusal(ckpt_dir: Path, out: Path, fold: int):
    """Reason ``--checkpoint-dir`` cannot be used, else ``None``: weights never go into a results folder and an
    existing checkpoint of this fold is never overwritten."""
    if os.path.lexists(ckpt_dir) and (ckpt_dir.is_symlink() or not ckpt_dir.is_dir()):
        return "--checkpoint-dir exists and is not a folder"
    resolved = ckpt_dir.resolve()
    for parent, label in ((out.resolve(), "--out"), (RESULTS_ROOT.resolve(), "bench/results")):
        if resolved == parent or parent in resolved.parents:
            return f"--checkpoint-dir lies inside {label}; weights are kept out of results folders"
    taken = sorted(p.name for p in ckpt_dir.glob(f"al_f{int(fold)}_*.pt")) if ckpt_dir.is_dir() else []
    return f"--checkpoint-dir already holds {taken[:3]}; pass a new folder" if taken else None


# ====================================================================== --step run-fold


class LabelVault:
    """Lazy supervision of the candidate pool. It holds locators only (cache folder, SearchMap, row of the tile in
    ``sup_4x_<map>.npz``) and no label until ``reveal`` is called for a selected tile. The acquisition code never
    receives this object. Each time ``reveal`` opens ``sup_4x_<map>.npz`` from disk for newly selected tiles it
    reads the file once, verifies those raw bytes against the SHA-256 of ``allowlist_manifest.json`` and decodes
    from the same bytes in memory. Only the per-tile ZIP members (``tile_<idx>__<key>.npy``) of the newly
    selected tiles are decompressed and decoded; the members of unselected tiles are never decompressed or
    materialized into memory. Nothing is recorded unless every file of the call was read cleanly. The order of
    first reveal is kept in ``revealed``."""

    def __init__(self):
        self._loc, self._revealed_sup, self.revealed = {}, {}, []

    def put_lazy(self, key: str, cache: Path, map_id: str, sup_idx: int) -> None:
        self._loc[key] = (Path(cache), str(map_id), int(sup_idx))

    def reveal(self, ids, inputs: dict) -> list:
        needed = {}
        for key in ids:
            if key not in self._revealed_sup:
                cache, map_id, sup_idx = self._loc[key]
                needed.setdefault((cache, map_id), {})[key] = sup_idx
        pending = {}                                             # committed only when every map decoded cleanly
        for (cache, map_id), rows in needed.items():
            raw = GEO.read_verified_payload_bytes(cache, map_id, "sup_4x")       # verified on every disk open
            try:
                with zipfile.ZipFile(io.BytesIO(raw), "r") as zf:
                    available = set(zf.namelist())
                    found = {key: {} for key in rows}
                    for key, idx in rows.items():
                        for k in V.SUP_KEYS:
                            member = f"{GEO.sup_member_name(idx, k)}.npy"
                            if member not in available:
                                raise TS.Refusal(f"sup_4x_{map_id}.npz lacks per-tile member {member}; rebuild "
                                                 "cache with --step build-cache")
                            with zf.open(member, "r") as stream:
                                arr = np.lib.format.read_array(stream, allow_pickle=False)
                            found[key][k] = np.array(arr, copy=True)
            except (zipfile.BadZipFile, ValueError, EOFError) as exc:
                raise TS.Refusal(f"sup_4x_{map_id}.npz could not be decoded for the selected tiles; rebuild "
                                 "cache with --step build-cache") from exc
            pending.update(found)
            del raw
        self._revealed_sup.update(pending)
        tiles = []
        for key in ids:
            if key not in self.revealed:
                self.revealed.append(key)
            item = inputs[key]
            tiles.append({"map": item["map"], "tile": item["tile"], "media": item["media"], "feat": item["feat"],
                          "sup": self._revealed_sup[key]})
        return tiles


def build_pool(cache: Path, local: Path, train_maps, limit, media: dict, opened: list,
               manifest: dict | None = None) -> tuple:
    """``(inputs, vault)`` of the annotated tiles of the ``train`` SearchMaps. ``inputs[id]`` holds what the
    label-free acquisition may read: the 4x features, the medium and the defocus. The vault gets a locator per
    tile, not its label.

    Only ``cache_manifest.json`` (tile names, medium, defocus) and the verified ``feats_4x_<m>.npy`` are read
    here. The reference file and the supervision file of a SearchMap stay closed and unhashed."""
    if manifest is None:
        manifest = GEO.load_manifest(cache, verify_hashes=False)
    if manifest.get("sup_layout") != GEO.SUP_LAYOUT:             # refused before any payload of a map is touched
        raise TS.Refusal(f"cache_manifest.json sup_layout must be {GEO.SUP_LAYOUT}; rebuild cache with "
                         "--step build-cache")
    per_map_by_id = {r["map"]: r for r in (manifest.get("per_map") or []) if isinstance(r, dict) and "map" in r}
    inputs, vault = {}, LabelVault()
    for m in train_maps:
        pm = per_map_by_id.get(m)
        if pm is None or not isinstance(pm.get("tiles"), list) or not isinstance(pm.get("annotated"), list):
            raise TS.Refusal(f"cache_manifest.json per_map for {m} lacks tiles/annotated metadata; rebuild cache "
                             "to keep references closed during acquisition")
        medium = pm.get("media") or media.get(m)
        defocus = pm.get("defocus_um")
        if defocus is None or not math.isfinite(float(defocus)):
            raise TS.Refusal(f"SearchMap {m} carries no defocus metadata; the descriptor cannot be built")
        GEO.verify_map_payload_hashes(cache, m, kinds=("feats_4x",))
        feats = np.load(cache / f"feats_4x_{m}.npy", mmap_mode="r")
        opened.append(m)                                         # feats_4x_<m> only: candidate pool features
        for sup_idx, tile in enumerate(pm["annotated"][:limit]):
            if tile not in pm["tiles"]:
                raise TS.Refusal(f"cache_manifest.json per_map for {m} lists annotated tile {tile} without a "
                                 "feature row")
            key = tile_id(m, tile)
            inputs[key] = {"map": m, "tile": tile, "feat": np.array(feats[pm["tiles"].index(tile)]),
                           "media": medium, "defocus_um": float(defocus)}
            vault.put_lazy(key, cache, m, sup_idx)
        del feats
        GEO.tick(f"pool: {len(inputs)} tiles after {m}")
    return inputs, vault


def evaluate_stage1(model, eval_data, device, tta: int, limit, media: dict) -> dict:
    """Stage-1 metrics of one model on the ``eval`` SearchMaps at the fixed thresholds: the official
    false-positive-penalised BF1@5px, the strict point-wise values and the Stage-1 periplasmic width."""
    bag, contours, refs = GEO.new_bag(), {}, {}
    for data in eval_data:
        probs = GEO.predict_map(model, data, device, tta, limit, True)
        traced = GEO.stage1_contours(probs, AL.FIXED_T_INT, AL.FIXED_T_BND)
        GEO.add_to_bag(bag, data, traced, limit, True)
        for tile in data.queue(limit, True)[0]:
            if tile in traced:
                contours[tile_id(data.map, tile)] = traced[tile]
                refs[tile_id(data.map, tile)] = data.refs["refs"][tile]
    scored = GEO.score_autonomous_arm(bag, media)
    pooled = scored["pooled"]
    width = AL.stage1_d_peri_summary(contours, refs)
    out = {"bf1_5px": pooled["BF1_5px"], "precision_5px": pooled["precision_5px"],
           "recall_5px": pooled["recall_5px"],
           "strict_pointwise_bf1_5px": pooled["strict_pointwise_bf1_5px"],
           "strict_pointwise_precision_5px": pooled["strict_pointwise_precision_5px"],
           "strict_pointwise_recall_5px": pooled["strict_pointwise_recall_5px"],
           "d_peri_median_nm": width["d_peri_median_nm"], "d_peri_iqr_nm": width["d_peri_iqr_nm"],
           "d_peri_abs_error_nm": width.get("d_peri_abs_error_nm"), "d_peri_error_nm": width.get("d_peri_error_nm"),
           "d_peri_reference_median_nm": width.get("reference_median_nm"), "d_peri_n_points": width["n_points"],
           "coverage": pooled["coverage"], "median_disp_px": pooled["median_disp_px"],
           "ordering_error": pooled["ordering_error"], "border_closures": pooled["border_closures"],
           "n_polylines": pooled["n_polylines"], "n_false_positive_points": pooled["n_false_positive_points"],
           "n_eval_tiles": scored["n_tiles"],
           "per_map_bf1_5px": {m: v["BF1_5px"] for m, v in scored["per_map"].items()}}
    return base.clean(out)


def save_checkpoint(path: Path, meta: dict, state_dict: dict) -> dict:
    import torch
    path.parent.mkdir(parents=True, exist_ok=True)
    if os.path.lexists(path):
        raise TS.Refusal(f"{path.name} already exists; a checkpoint is never overwritten")
    payload = dict(meta, state_dict=state_dict, arch="RegionRimUNet4x", in_channels=2,
                   channels=[int(c) for c in V.CHANNELS_4X], dtype="fp16")
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)
    return {"checkpoint": GEO.public_path(path), "checkpoint_file": path.name,
            "checkpoint_bytes": path.stat().st_size, "checkpoint_sha256": base.sha256_file(path)}


def protocol_deviations(args, seeds, manifest: dict) -> list:
    """Reasons a run is not the frozen protocol (any one makes it a smoke run that can never meet the criterion)."""
    return [text for flag, text in (
        (args.max_tiles_per_map is not None, "--max-tiles-per-map limits the pool and the evaluated tiles"),
        (args.steps != AL.FIXED_STEPS, f"--steps differs from {AL.FIXED_STEPS}"),
        (args.batch_size != AL.BATCH_SIZE, f"--batch-size differs from {AL.BATCH_SIZE}"),
        (args.tta != 4, "--tta differs from 4"),
        (tuple(seeds) != AL.SEEDS, f"--seeds differ from {list(AL.SEEDS)}"),
        (manifest.get("max_tiles_per_map") is not None, "the cache was built with a tile limit")) if flag]


def run_fold(args, root: Path, out: Path, device: str) -> dict:
    cache, local = root / GEO.CACHE_SUBDIR, root / GEO.LOCAL_SUBDIR
    stage("verifying the cache (tune allowlist, frozen split, manifest digest; payload SHA-256 per role)")
    manifest = GEO.load_manifest(cache, verify_hashes=True, verify_maps=[])
    receipts = GEO.cache_receipts(cache, manifest["maps"])
    k, limit, seeds = int(args.fold), args.max_tiles_per_map, parse_seeds(args.seeds)
    if k not in AL.AL_FOLDS:
        raise TS.Refusal(f"--fold must be one of {list(AL.AL_FOLDS)}")
    ckpt_dir = TS.repo_path(args.checkpoint_dir)
    reason = checkpoint_dir_refusal(ckpt_dir, out, k)
    if reason:
        raise TS.Refusal(reason)
    roles = V.fold_roles_v11(k)
    if not set(roles["train"] + roles["eval"]) <= set(manifest["maps"]):
        raise TS.Refusal(f"fold {k} names a SearchMap that is not cached")
    media = manifest.get("media") or {}
    deviations = protocol_deviations(args, seeds, manifest)
    opened, t0 = [], time.time()
    stage(f"fold {k}: loading the candidate pool of {len(roles['train'])} train SearchMaps")
    inputs, vault = build_pool(cache, local, roles["train"], limit, media, opened, manifest=manifest)
    pool_ids = sorted(inputs)
    if len(pool_ids) < AL.K_BUDGETS[-1]:
        raise TS.Refusal(f"the candidate pool holds {len(pool_ids)} tiles, fewer than K = {AL.K_BUDGETS[-1]}")
    # Label-free inputs of the acquisition rule: descriptors and strata come from pixels and exposure metadata.
    desc = {i: AL.tile_image_descriptor(inputs[i]["feat"], inputs[i]["media"], inputs[i]["defocus_um"])
            for i in pool_ids}
    strata = {i: (inputs[i]["media"], inputs[i]["defocus_um"]) for i in pool_ids}
    eval_data = []

    def get_eval_data() -> list:
        """The eval SearchMaps, hashed and opened on the first scoring call (after the first selection)."""
        if not eval_data:
            for m in roles["eval"]:
                GEO.verify_map_payload_hashes(cache, m, kinds=("feats_4x", "refs_1x"))
                eval_data.append(GEO.MapData(cache, local, m))
                opened.append(m)
        return eval_data

    if set(opened) & set(roles["early_stop"]):
        raise RuntimeError("the early_stop SearchMap was opened inside the active-learning study")
    progress = out / f"al_fold_{k}.partial.json"
    units, n_runs, total_runs = [], 0, len(seeds) * (1 + 2 * (len(AL.K_BUDGETS) - 1))

    def run_once(arm: str, seed: int, k_budget: int, ids: list) -> tuple:
        nonlocal n_runs
        n_runs += 1
        label = f"fold {k} seed {seed} {arm} K={k_budget} (training {n_runs}/{total_runs})"
        stage(f"{label}: revealing {len(ids)} labels, training {args.steps} steps")
        tiles = vault.reveal(ids, inputs)
        fit = AL.train_al_fixed_steps(tiles, fixed_steps=args.steps, batch_size=args.batch_size, seed=seed,
                                      device=device, log_fn=lambda line: say(f"{label}: {line}"),
                                      loader_threads=args.loader_threads)
        model, state = fit.pop("model"), fit.pop("state_dict")
        if fit["steps_run"] != args.steps:
            raise RuntimeError("the optimiser update count differs from --steps")
        saved = save_checkpoint(ckpt_dir / checkpoint_name(k, arm, seed, k_budget), {
            "fold": k, "arm": arm, "seed": int(seed), "k_budget": int(k_budget), "train_tile_ids": list(ids),
            "train_maps": list(roles["train"]), "eval_maps": list(roles["eval"]), "t_int": AL.FIXED_T_INT,
            "t_bnd": AL.FIXED_T_BND, "fixed_steps": int(args.steps), "batch_size": int(args.batch_size)}, state)
        stage(f"{label}: scoring on the eval SearchMaps")
        metrics = evaluate_stage1(model, get_eval_data(), device, args.tta, limit, media)
        say(f"{label}: BF1@5px {GEO.fmt(metrics['bf1_5px'])} strict {GEO.fmt(metrics['strict_pointwise_bf1_5px'])} "
            f"d_peri {GEO.fmt(metrics['d_peri_median_nm'], 1)} nm loss {fit['loss_final']:.4f}")
        row = dict(saved, fold=k, arm=arm, seed=int(seed), k_budget=int(k_budget), train_tile_ids=list(ids),
                   train_media=dict(Counter(str(inputs[i]["media"]) for i in ids)),
                   train_maps_used=sorted({inputs[i]["map"] for i in ids}), fit=fit, metrics=metrics)
        return model, row

    for seed in seeds:
        first = AL.K_BUDGETS[0]
        init = AL.select_next_batch_uniform(pool_ids, [], first, np.random.default_rng([int(seed), k, 0]))
        model_first, row_first = run_once(AL.ARM_SHARED, seed, first, list(init))
        runs = [row_first]
        curves = {arm: {str(first): row_first["metrics"]} for arm in AL.ARMS}
        # label_free_active: the next tiles are chosen from pixels, metadata and the current model only.
        chosen, model = list(init), model_first
        for k_budget in AL.K_BUDGETS[1:]:
            stage(f"fold {k} seed {seed} {AL.ARM_ACTIVE}: uncertainty of {len(pool_ids) - len(chosen)} "
                  f"unlabelled tiles before K={k_budget}")
            unc, fallback = {}, 0
            for i in pool_ids:
                if i not in chosen:
                    found = AL.tta_epistemic_uncertainty(model, inputs[i]["feat"], device)
                    unc[i], fallback = found["uncertainty"], fallback + bool(found["whole_tile_fallback"])
                    GEO.tick(f"uncertainty: {len(unc)} tiles")
            picked, trace = AL.select_next_batch_label_free(unc, desc, strata, chosen, k_budget - len(chosen))
            chosen += picked
            model, row = run_once(AL.ARM_ACTIVE, seed, k_budget, list(chosen))
            finite = [v for v in unc.values() if math.isfinite(v)]
            row["acquisition"] = {"rule": "Q_acquire_v11", "picked": picked, "trace": trace,
                                  "n_candidates": len(unc), "n_whole_tile_fallback": fallback,
                                  "uncertainty_median": float(np.median(finite)) if finite else None,
                                  "uncertainty_max": float(np.max(finite)) if finite else None,
                                  "model_used": checkpoint_name(
                                      k, AL.ARM_SHARED if len(chosen) - len(picked) == first else AL.ARM_ACTIVE,
                                      seed, len(chosen) - len(picked))}
            runs.append(row)
            curves[AL.ARM_ACTIVE][str(k_budget)] = row["metrics"]
        del model, model_first
        # uniform: the simple baseline, the same budgets from the same first 8 tiles.
        chosen, rng = list(init), np.random.default_rng([int(seed), k, 1])
        for k_budget in AL.K_BUDGETS[1:]:
            picked = AL.select_next_batch_uniform(pool_ids, chosen, k_budget - len(chosen), rng)
            chosen += picked
            _, row = run_once(AL.ARM_UNIFORM, seed, k_budget, list(chosen))
            row["acquisition"] = {"rule": "uniform", "picked": picked}
            runs.append(row)
            curves[AL.ARM_UNIFORM][str(k_budget)] = row["metrics"]
        units.append({"fold": k, "seed": int(seed), "initial_tile_ids": list(init), "curves": curves, "runs": runs})
        base.write_json(progress, {"schema": FOLD_SCHEMA + "_partial", "fold": k, "units": units,
                                   "smoke": bool(deviations), "protocol_deviations": deviations})
    if set(opened) & set(roles["early_stop"]):
        raise RuntimeError("the early_stop SearchMap was opened inside the active-learning study")
    progress.unlink(missing_ok=True)
    flags = np.array([AL.stratum_flags(strata[i]) for i in pool_ids], bool)
    return {"schema": FOLD_SCHEMA, "label": TAG, "fold": k,
            "split": "tune SearchMaps: pool from the fold's train role, scores on its eval role (out-of-fold)",
            "roles": {"train": roles["train"], "eval": roles["eval"],
                      "early_stop_never_loaded": roles["early_stop"]},
            "maps_opened": opened, "early_stop_maps_opened": sorted(set(opened) & set(roles["early_stop"])),
            "pool": {"n_tiles": len(pool_ids), "tile_ids": pool_ids,
                     "per_map": dict(Counter(inputs[i]["map"] for i in pool_ids)),
                     "n_mops": int(flags[:, 0].sum()), "n_defocus_m10um": int(flags[:, 1].sum()),
                     "definition": "annotated tiles of the train SearchMaps (a label can be revealed for each)"},
            "protocol": {"k_budgets": list(AL.K_BUDGETS), "fixed_steps": int(args.steps),
                         "batch_size": int(args.batch_size), "t_int": AL.FIXED_T_INT, "t_bnd": AL.FIXED_T_BND,
                         "tta": int(args.tta), "max_tiles_per_map": limit, "seeds": [int(s) for s in seeds],
                         "acquisition_weights": dict(AL.ACQ_WEIGHTS), "arms": list(AL.ARMS),
                         "early_stop_used": False, "threshold_search": False,
                         "shared_k8": "both arms use the same first 8 tiles and the same K = 8 weights",
                         "trainings": n_runs},
            "label_free_note": "the acquisition functions receive image features, medium, defocus and the "
                               "current model; the label of a tile is read from the cache only after the tile "
                               "was selected: LabelVault.reveal verifies the raw bytes of sup_4x_<map>.npz "
                               "against allowlist_manifest.json on each disk open and decompresses and decodes "
                               "only the per-tile ZIP members (tile_<idx>__<key>.npy) of newly selected tiles; "
                               "the members of unselected tiles are never decompressed or materialized into "
                               "memory",
            "n_labels_revealed": len(vault.revealed), "units": units,
            "smoke": bool(deviations), "protocol_deviations": deviations,
            "cache_max_tiles_per_map": manifest.get("max_tiles_per_map"), **receipts,
            "checkpoint_dir": GEO.public_path(ckpt_dir), "wall_s": round(time.time() - t0, 1)}


# ====================================================================== --step merge


def load_fold_results(dirs) -> list:
    """The ``al_fold_<k>.json`` of every input folder (exactly one each), checked for schema, fold and a common
    protocol and cache."""
    results = []
    for d in dirs:
        files = sorted(p for p in d.glob("al_fold_*.json") if not p.name.endswith(".partial.json")) \
            if d.is_dir() else []
        if len(files) != 1:
            raise TS.Refusal(f"{GEO.public_path(d)} must hold exactly one al_fold_<k>.json (found {len(files)})")
        data = json.loads(files[0].read_text(encoding="utf-8"))
        if data.get("schema") != FOLD_SCHEMA or data.get("fold") not in AL.AL_FOLDS:
            raise TS.Refusal(f"{files[0].name} is not a fold result of this study")
        if files[0].name != f"al_fold_{data['fold']}.json":
            raise TS.Refusal(f"{files[0].name} records fold {data['fold']}")
        results.append((files[0], data))
    folds = [d["fold"] for _, d in results]
    if len(set(folds)) != len(folds):
        raise TS.Refusal(f"a fold appears twice among the inputs: {folds}")
    first = results[0][1]
    for _, data in results[1:]:
        if any(data["protocol"].get(key) != first["protocol"].get(key) for key in PROTOCOL_KEYS):
            raise TS.Refusal("the fold results were run with different protocol settings")
        if any(data.get(key) != first.get(key) for key in GEO.RECEIPT_KEYS[1:]):
            raise TS.Refusal("the fold results were run on different caches or split files")
    return results                                              # in the order of --in-dirs


def stage2_run(path: Path, row: dict, roles: dict, eval_data, device: str, tta: int, limit, media: dict) -> dict:
    """Stage-2 coupled DP and autonomous ``M23`` morphometry of one returned checkpoint on the eval SearchMaps.
    The file must match the digest and the metadata recorded by the run that wrote it."""
    import torch
    if base.sha256_file(path) != row["checkpoint_sha256"]:
        raise TS.Refusal(f"{path.name}: the SHA-256 differs from the one recorded in the fold result")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    expected = {"fold": row["fold"], "arm": row["arm"], "seed": row["seed"], "k_budget": row["k_budget"],
                "train_tile_ids": row["train_tile_ids"], "eval_maps": roles["eval"], "train_maps": roles["train"],
                "t_int": AL.FIXED_T_INT, "t_bnd": AL.FIXED_T_BND}
    wrong = [key for key, value in expected.items() if payload.get(key) != value]
    if wrong:
        raise TS.Refusal(f"{path.name}: checkpoint metadata disagrees with the fold result ({wrong})")
    model = AL.model_from_state_dict(payload["state_dict"]).to(device)
    bag, width, width_dp, n_runs, n_measured = GEO.new_bag(), [], [], 0, 0
    for data in eval_data:
        probs = GEO.predict_map(model, data, device, tta, limit, True)
        first = GEO.stage1_contours(probs, AL.FIXED_T_INT, AL.FIXED_T_BND)
        kept = {t: GEO.kept_snaps(v, None) for t, v in GEO.stage2_snaps(data, probs, first).items()}
        GEO.add_to_bag(bag, data, {t: V.snapped_contours(v) for t, v in kept.items()}, limit, True)
        for tile, snaps in kept.items():
            for rec in (GEO.autonomous_morphometry_tile(data.native[data.index(tile)], snaps) if snaps else []):
                n_runs += 1
                n_measured += rec["status"] == "MEASURED"
                width += [seg["d_peri_nm"] for seg in rec["segments"]]
                width_dp += [seg["d_peri_dp_nm"] for seg in rec["segments"]]
            GEO.tick(f"stage 2 morphometry on {data.map} ({tile})")
    pooled = GEO.score_autonomous_arm(bag, media)["pooled"]
    w = np.asarray([v for v in width if v is not None and math.isfinite(v)], float)
    w_dp = np.asarray([v for v in width_dp if v is not None and math.isfinite(v)], float)
    return base.clean({
        "stage2_bf1_5px": pooled["BF1_5px"], "stage2_precision_5px": pooled["precision_5px"],
        "stage2_recall_5px": pooled["recall_5px"],
        "stage2_strict_pointwise_bf1_5px": pooled["strict_pointwise_bf1_5px"],
        "stage2_d_peri_median_nm": float(np.median(w)) if len(w) else math.nan,
        "stage2_d_peri_iqr_nm": float(np.subtract(*np.quantile(w, (0.75, 0.25)))) if len(w) else math.nan,
        "stage2_d_peri_dp_median_nm": float(np.median(w_dp)) if len(w_dp) else math.nan,
        "stage2_n_segments": int(len(w)), "stage2_n_runs": int(n_runs), "stage2_n_runs_measured": int(n_measured)})


def stage2_plan(args, root: Path, results, dirs) -> dict:
    """Whether Stage 2 can run and with which files: ``{"status", "reason", "jobs", ...}``. It needs the verified
    local cache with the fold results' digests, the native tile stack of every eval SearchMap, ``torch`` and
    every wanted checkpoint. With ``--stage2-dp`` a missing piece refuses the merge; by default it is skipped."""
    import importlib.util
    wanted = list(AL.K_BUDGETS) if args.stage2_k == "all" else [int(v) for v in str(args.stage2_k).split(",")]
    if not set(wanted) <= set(AL.K_BUDGETS):
        raise TS.Refusal(f"--stage2-k must be 'all' or budgets among {list(AL.K_BUDGETS)}")

    def skip(reason):
        if args.stage2_dp:
            raise TS.Refusal(f"--stage2-dp was requested but {reason}")
        return {"status": "NOT_RUN", "reason": reason, "k_budgets": wanted, "jobs": []}

    if args.stage2_dp is False:
        return skip("it was switched off (--no-stage2-dp)")
    cache, local = root / GEO.CACHE_SUBDIR, root / GEO.LOCAL_SUBDIR
    if not (cache / "cache_manifest.json").is_file():
        return skip("no local cache was found under --cache-dir")
    eval_maps = sorted({m for _, d in results for m in d["roles"]["eval"]})
    if not GEO.native_available(local, eval_maps):
        return skip("the native tile stack (tiles_1x_local) of the eval SearchMaps is not present")
    if importlib.util.find_spec("torch") is None:
        return skip("torch is not installed")
    if args.checkpoint_dirs:
        ckpt_dirs = [TS.repo_path(d) for d in args.checkpoint_dirs.split(",")]
        if len(ckpt_dirs) != len(dirs):
            raise TS.Refusal("--checkpoint-dirs must name one folder per --in-dirs entry")
    else:
        ckpt_dirs = [folder.parent / f"checkpoints_fold_{d['fold']}" for folder, (_, d) in zip(dirs, results)]
    jobs, missing = [], []
    for ckpt_dir, (_, data) in zip(ckpt_dirs, results):
        for unit in data["units"]:
            for row in unit["runs"]:
                if row["k_budget"] in wanted:
                    path = ckpt_dir / row["checkpoint_file"]
                    (jobs if path.is_file() else missing).append((path, row))
    if missing:
        return skip(f"{len(missing)} checkpoints are missing (first: {missing[0][0].name})")
    return {"status": "PLANNED", "reason": None, "k_budgets": wanted, "jobs": jobs, "cache": cache, "local": local}


def run_stage2(args, plan: dict, results) -> dict:
    """Run the planned Stage-2 jobs and write their values into the ``curves`` of the fold results (in memory)."""
    cache, local = plan["cache"], plan["local"]
    stage("stage 2: verifying the local cache")
    manifest = GEO.load_manifest(cache, verify_hashes=True, verify_maps=[])
    receipts = GEO.cache_receipts(cache, manifest["maps"])
    first = results[0][1]
    if any(receipts[key] != first.get(key) for key in GEO.RECEIPT_KEYS[1:]):
        raise TS.Refusal("the local cache or split file differs from the one the fold results were run on")
    device = args.stage2_device
    if device == "cuda":
        device, status = TS.resolve_device(False)
        if device is None:
            raise TS.Refusal(f"--stage2-device cuda: {status}")
    else:
        import torch
        torch.set_num_threads(int(args.workers))
    media, rows, by_fold = manifest.get("media") or {}, [], {d["fold"]: d for _, d in results}
    eval_cache = {}
    for n, (path, row) in enumerate(plan["jobs"]):
        data = by_fold[row["fold"]]
        roles = V.fold_roles_v11(row["fold"])
        if roles["eval"] != data["roles"]["eval"] or roles["train"] != data["roles"]["train"]:
            raise TS.Refusal(f"fold {row['fold']}: the recorded roles differ from the frozen fold roles")
        if row["fold"] not in eval_cache:
            eval_cache[row["fold"]] = []
            for m in roles["eval"]:
                GEO.verify_map_payload_hashes(cache, m, kinds=("feats_4x", "refs_1x"))
                opened = GEO.MapData(cache, local, m)      # authenticates tiles_1x_<m>.npy before mapping it
                if opened.native is None:
                    raise TS.Refusal(f"the native tile stack of {m} is not present; Stage 2 cannot run")
                if not getattr(opened, "native_verified", False):
                    GEO.verify_native_stack(local, cache, m, expected_tiles=opened.refs["tiles"])
                eval_cache[row["fold"]].append(opened)
        stage(f"stage 2 ({n + 1}/{len(plan['jobs'])}): {path.name}")
        values = stage2_run(path, row, roles, eval_cache[row["fold"]], device, data["protocol"]["tta"],
                            data["protocol"]["max_tiles_per_map"], media)
        rows.append(dict(values, fold=row["fold"], seed=row["seed"], arm=row["arm"], k_budget=row["k_budget"],
                         checkpoint_file=row["checkpoint_file"], checkpoint_sha256=row["checkpoint_sha256"]))
        unit = next(u for u in data["units"] if u["seed"] == row["seed"])
        arms = AL.ARMS if row["arm"] == AL.ARM_SHARED else (row["arm"],)
        for arm in arms:
            unit["curves"][arm][str(row["k_budget"])] = dict(unit["curves"][arm][str(row["k_budget"])], **values)
    return {"status": "RAN", "reason": None, "k_budgets": plan["k_budgets"], "device": device,
            "n_checkpoints": len(rows), "runs": rows,
            "method": "Stage-1 contours at the fixed thresholds, geometry_v11.snap_autonomous_contours_1x "
                      "(min_path_score = None) and the annotation-free M23 morphometry of the geometry step; "
                      "the width is the median over 96-row segments"}


def merge(args, root: Path, out: Path) -> dict:
    dirs = [TS.repo_path(d) for d in str(args.in_dirs or "").split(",") if d.strip()]
    if not dirs:
        raise TS.Refusal("--in-dirs is required for --step merge")
    results = load_fold_results(dirs)
    stage1_only = AL.summarize_al_curves([d for _, d in results])
    plan = stage2_plan(args, root, results, dirs)
    stage2 = run_stage2(args, plan, results) if plan["status"] == "PLANNED" else {
        k: plan[k] for k in ("status", "reason", "k_budgets")}
    curves = AL.summarize_al_curves([d for _, d in results]) if stage2["status"] == "RAN" else stage1_only
    out.mkdir(parents=True, exist_ok=True)
    fold_files = {}
    for path, data in results:                                  # the fold files are kept byte for byte
        (out / path.name).write_bytes(path.read_bytes())
        fold_files[path.name] = {"sha256": base.sha256_file(out / path.name), "fold": data["fold"],
                                 "smoke": data["smoke"], "wall_s": data.get("wall_s"),
                                 "device": data.get("device"), "gpu_h": data.get("gpu_h"),
                                 "git_head": (data.get("run_record") or {}).get("git_head")}
    first = results[0][1]
    deviations = sorted({text for _, d in results for text in d.get("protocol_deviations", [])})
    return {"schema": SUMMARY_SCHEMA, "label": TAG,
            "split": "tune SearchMaps, out-of-fold: pool from each fold's train role, scores on its eval role",
            "folds": [d["fold"] for _, d in results], "fold_files": fold_files,
            "protocol": {key: first["protocol"].get(key) for key in (
                "k_budgets", "fixed_steps", "batch_size", "t_int", "t_bnd", "tta", "max_tiles_per_map",
                "acquisition_weights", "arms", "early_stop_used", "threshold_search", "shared_k8")},
            "seeds_per_fold": {str(d["fold"]): d["protocol"]["seeds"] for _, d in results},
            "pool_per_fold": {str(d["fold"]): {key: d["pool"][key] for key in (
                "n_tiles", "per_map", "n_mops", "n_defocus_m10um", "definition")} for _, d in results},
            "roles_per_fold": {str(d["fold"]): d["roles"] for _, d in results},
            "early_stop_maps_opened": sorted({m for _, d in results for m in d["early_stop_maps_opened"]}),
            "baseline": {"arm": AL.ARM_UNIFORM, "note": "uniform random sampling from the same pool, the same "
                                                        "first 8 tiles, budgets and optimiser updates"},
            "primary_metric": "Stage-1 official false-positive-penalised BF1@5px at the fixed thresholds",
            "curves": curves, "stage2": stage2,
            **{key: first.get(key) for key in GEO.RECEIPT_KEYS},
            "smoke": curves["smoke"], "protocol_deviations": deviations,
            "gpu_h_folds": sum(float(d.get("gpu_h") or 0.0) for _, d in results)}


# ====================================================================== notes


def _pm(cell: dict, digits: int = 3) -> str:
    return f"{GEO.fmt(cell.get('mean'), digits)} ± {GEO.fmt(cell.get('sd'), digits)} (n={cell.get('n')})"


def curve_note_lines(curves: dict) -> list:
    lines = [f"- Units: {curves['n_units']} of {curves['n_units_expected']} (seed, fold) pairs. Status: "
             f"`{curves['status']}`.",
             f"- Criterion (fixed before the run): {curves['win_criterion']}. Units with a positive mean "
             f"difference: **{curves['wins_positive_mean_delta']} / {curves['n_units']}**; criterion met: "
             f"**{curves['win_criterion_met']}**.",
             f"- Mean paired difference of BF1@5px over K = 16, 24, 40: "
             f"{GEO.fmt(curves['mean_paired_delta_bf1_5px'], 4)}. {curves['shared_k8_note']}.", ""]
    for metric in curves["metrics"]:
        if metric not in AL.METRIC_ORDER:
            continue
        digits = 2 if "nm" in metric else 3
        lines += [f"### `{metric}` (mean ± SD over the units)", "",
                  "| K | uniform (baseline) | label_free_active | active - uniform |", "|---|---|---|---|"]
        for k in curves["k_budgets"]:
            cells = [curves["per_k"][arm][str(k)][metric] for arm in AL.ARMS]
            lines.append(f"| {k} | {_pm(cells[0], digits)} | {_pm(cells[1], digits)} | "
                         f"{_pm(curves['paired_delta'][metric]['per_k'][str(k)], digits)} |")
        lines.append("")
    lines += ["### Per unit (BF1@5px, active - uniform)", "",
              "| fold | seed | K=16 | K=24 | K=40 | mean over K | positive |", "|---|---|---|---|---|---|---|"]
    for row in curves["per_unit"]:
        d = row["delta_bf1_5px"]
        lines.append(f"| {row['fold']} | {row['seed']} | {GEO.fmt(d['16'], 4)} | {GEO.fmt(d['24'], 4)} | "
                     f"{GEO.fmt(d['40'], 4)} | {GEO.fmt(row['mean_delta_bf1_5px'], 4)} | {row['win']} |")
    return lines + [""]


def render_notes(step: str, summary: dict, record: dict) -> str:
    lines = [f"# 1.19 v1.1.0 label-free active learning: `{step}`", "",
             f"- Label: `{TAG}`. Split: {summary['split']}.", f"- Command: `{record['command']}`",
             f"- Smoke run: {summary['smoke']}."
             + (f" Deviations from the frozen protocol: {'; '.join(summary['protocol_deviations'])}."
                if summary["protocol_deviations"] else ""), ""]
    if step == "merge":
        p, s2 = summary["protocol"], summary["stage2"]
        lines += ["## Protocol", "",
                  f"- Budgets K = {p['k_budgets']}; every network is trained from scratch for {p['fixed_steps']} "
                  f"optimiser updates (batch {p['batch_size']}), with no validation pass, no early stopping and "
                  f"fixed thresholds t_int = {p['t_int']}, t_bnd = {p['t_bnd']}.",
                  f"- Baseline: `{summary['baseline']['arm']}`, {summary['baseline']['note']}.",
                  "- `label_free_active` chooses tiles from image descriptors, medium, defocus and the "
                  "test-time-view disagreement of its current model; a label is read from the cache only after "
                  "its tile was selected. `LabelVault.reveal` verifies the raw bytes of `sup_4x_<map>.npz` "
                  "against `allowlist_manifest.json` on each disk open and decompresses and decodes only the "
                  "per-tile ZIP members (`tile_<idx>__<key>.npy`) of newly selected tiles; the members of "
                  "unselected tiles are never decompressed or materialized into memory.",
                  f"- early_stop SearchMaps opened during the study: {summary['early_stop_maps_opened'] or 'none'}.",
                  f"- Primary metric: {summary['primary_metric']}.", "", "## Learning curves", ""]
        lines += curve_note_lines(summary["curves"])
        lines += ["## Stage 2 (coupled DP and autonomous morphometry on the returned checkpoints)", "",
                  f"- Status: `{s2['status']}`" + (f" ({s2['reason']})." if s2.get("reason") else
                                                 f", K = {s2['k_budgets']}, {s2.get('n_checkpoints')} checkpoints, "
                                                 f"device {s2.get('device')}."), ""]
    else:
        lines += [f"- Fold {summary['fold']}: pool of {summary['pool']['n_tiles']} tiles, "
                  f"{summary['protocol']['trainings']} trainings, {summary['n_labels_revealed']} labels revealed.",
                  ""]
    lines += ["## Limits", "",
              "- Tune SearchMaps only; no locked or sealed SearchMap is read. Values are selection-biased.",
              "- The candidate pool is the annotated tiles of the train SearchMaps, so the study measures the "
              "order in which existing labels are used, not annotation of new tiles.",
              "- The reference is the annotated prior contour on eligible rows, so the scores measure agreement "
              "with the annotation. Six paired curves give a sign count, not an interval estimate.", ""]
    return "\n".join(lines)


# ====================================================================== CLI


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--step", choices=STEPS, required=True)
    ap.add_argument("--fold", type=int, choices=AL.AL_FOLDS, help="run-fold: the fold")
    ap.add_argument("--data-root", default="data/challenges_2026/1.19", help="used by the firewall self-test only")
    ap.add_argument("--cache-dir", default="/tmp/tb_1_19_v11_cache",
                    help="holds cache_4x_v11/ and, locally, tiles_1x_local/")
    ap.add_argument("--out", help="a new (or empty) results folder")
    ap.add_argument("--checkpoint-dir", default="runs/1_19_v11/al_checkpoints",
                    help="run-fold writes the fp16 weights here (never inside a results folder)")
    ap.add_argument("--steps", type=int, default=AL.FIXED_STEPS, help="optimiser updates of every training")
    ap.add_argument("--batch-size", type=int, default=AL.BATCH_SIZE)
    ap.add_argument("--tta", type=int, choices=(1, 4, 8), default=4, help="test-time views of the evaluation")
    ap.add_argument("--seeds", default=",".join(str(s) for s in AL.SEEDS))
    ap.add_argument("--max-tiles-per-map", type=int, help="smoke runs: first N annotated tiles of each SearchMap")
    ap.add_argument("--allow-cpu", action="store_true", help="smoke runs without CUDA")
    ap.add_argument("--workers", type=int, default=8, help="CPU threads of torch when it runs on the CPU")
    ap.add_argument("--loader-threads", type=int, default=4, help="threads that draw the training crops")
    ap.add_argument("--in-dirs", help="merge: comma-separated folders, each with one al_fold_<k>.json")
    ap.add_argument("--checkpoint-dirs", help="merge: comma-separated checkpoint folders, one per --in-dirs entry "
                                              "(default: checkpoints_fold_<k> beside each input folder)")
    ap.add_argument("--stage2-dp", action=argparse.BooleanOptionalAction, default=None,
                    help="merge: run Stage 2 on the returned checkpoints (default: when the local native tiles "
                         "and every checkpoint are present)")
    ap.add_argument("--stage2-k", default=str(AL.K_BUDGETS[-1]), help="merge: budgets for Stage 2, or 'all'")
    ap.add_argument("--stage2-device", choices=("cpu", "cuda"), default="cpu")
    args = ap.parse_args(argv)
    running = args.step == "run-fold"
    reason = None
    if not args.out:
        reason = "--out is required"
    elif running and args.fold is None:
        reason = "--fold is required for --step run-fold"
    elif not 1 <= args.workers <= TS.MAX_WORKERS or not 1 <= args.loader_threads <= TS.MAX_WORKERS:
        reason = f"--workers and --loader-threads must be within 1..{TS.MAX_WORKERS} (CPU cap)"
    elif min(args.steps, args.batch_size, args.max_tiles_per_map or 1) < 1:
        reason = "--steps, --batch-size and --max-tiles-per-map must be positive"
    target = TS.repo_path(args.out or "")
    reason = reason or base.out_dir_refusal(target)
    if reason:
        print(f"REFUSED: {target} cannot be used, {reason}; pass a new folder", file=sys.stderr)
        return 2
    t0 = _BEAT["t0"] = time.time()
    root = TS.repo_path(args.cache_dir)
    selftest = base.firewall_selftest(TS.repo_path(args.data_root).resolve())
    if not selftest["all_denied"]:
        print(f"REFUSED: firewall self-test failed: {selftest['probes']}", file=sys.stderr)
        return 2
    argv_used = GEO.public_argv(list(sys.argv[1:] if argv is None else argv))
    record = {"argv": argv_used, "command": "python scripts/tb_1_19_v11_al.py " + " ".join(argv_used),
              "git_head": base.git("rev-parse", "HEAD"), "firewall_selftest": selftest,
              "stage": f"v11_al:{args.step}", "label": TAG,
              "code_sha256": {n: base.sha256_file(REPO / n) for n in PROVENANCE_FILES if (REPO / n).is_file()}}
    stop = threading.Event()
    threading.Thread(target=heartbeat, args=(stop,), daemon=True).start()
    device, status = "cpu", "CPU_ONLY_STEP"
    try:
        if running:
            device, status = TS.resolve_device(args.allow_cpu)
            if device is None:
                raise TS.Refusal(f"STATUS: {status}")
            if device == "cpu":
                import torch
                torch.set_num_threads(int(args.workers))
            reason = checkpoint_dir_refusal(TS.repo_path(args.checkpoint_dir), target, args.fold)
            if reason:
                raise TS.Refusal(reason)
            GEO.load_manifest(root / GEO.CACHE_SUBDIR, verify_hashes=False)     # cheap early refusal
            target.mkdir(parents=True, exist_ok=True)
            summary, name = run_fold(args, root, target, device), f"al_fold_{args.fold}.json"
            head = {"fold": summary["fold"], "smoke": summary["smoke"], "pool": summary["pool"]["n_tiles"],
                    "trainings": summary["protocol"]["trainings"],
                    "bf1_5px": {f"s{u['seed']}": {arm: {k: row["bf1_5px"] for k, row in rows.items()}
                                                  for arm, rows in u["curves"].items()} for u in summary["units"]}}
        else:
            summary, name = merge(args, root, target), "al_summary.json"
            device = summary["stage2"].get("device") or "cpu"
            c = summary["curves"]
            head = {"status": c["status"], "wins_positive_mean_delta": c["wins_positive_mean_delta"],
                    "n_units": c["n_units"], "win_criterion_met": c["win_criterion_met"],
                    "mean_paired_delta_bf1_5px": c["mean_paired_delta_bf1_5px"],
                    "stage2": summary["stage2"]["status"], "smoke": summary["smoke"]}
    except TS.Refusal as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    finally:
        stop.set()
    summary["gpu_h"] = (time.time() - t0) / 3600.0 if device == "cuda" else 0
    summary["device"] = device
    record.update(device=device, device_status=status, wall_s=round(time.time() - t0, 1), gpu_h=summary["gpu_h"],
                  gpu_ledger="not written by this script; book gpu_h separately",
                  code_git_status=(base.git("status", "--porcelain", "--", *PROVENANCE_FILES) or "").splitlines(),
                  **{k: summary[k] for k in GEO.RECEIPT_KEYS if k in summary})
    if running:
        record["checkpoints_sha256"] = {row["checkpoint_file"]: row["checkpoint_sha256"]
                                        for unit in summary["units"] for row in unit["runs"]}
        summary["run_record"] = {k: record[k] for k in ("command", "git_head", "code_sha256", "device",
                                                        "device_status", "code_git_status")}
    base.write_json(target / name, summary)
    (target / "NOTES.md").write_text(render_notes(args.step, base.clean(summary), record), encoding="utf-8")
    produced = sorted(p for p in target.rglob("*") if p.is_file())
    text_files = [p for p in produced if p.suffix in (".json", ".md")]
    record["banned_term_hits"] = base.banned_hits(text_files)
    record["outputs_sha256"] = {str(p.relative_to(target)): base.sha256_file(p) for p in produced}
    base.write_json(target / "run_record.json", record)
    record["internal_token_hits"] = GEO.internal_token_hits(text_files + [target / "run_record.json"])
    produced = sorted(p for p in target.rglob("*") if p.is_file())
    weights = [str(p.relative_to(target)) for p in produced if p.suffix in (".pt", ".pth", ".ckpt")]
    oversize = [str(p.relative_to(target)) for p in produced if p.stat().st_size >= FILE_LIMIT_BYTES]
    record.update(weight_files_in_out=weights, files_over_10mib=oversize)
    base.write_json(target / "run_record.json", record)
    print(json.dumps(base.clean(dict(head, banned_term_hits=record["banned_term_hits"],
                                     internal_token_hits=record["internal_token_hits"],
                                     weight_files_in_out=weights, files_over_10mib=oversize))))
    failed = record["banned_term_hits"] or record["internal_token_hits"] or weights or oversize
    if failed:
        print("FAILED: banned wording, internal identifiers, weight files or oversize files in the outputs",
              file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
