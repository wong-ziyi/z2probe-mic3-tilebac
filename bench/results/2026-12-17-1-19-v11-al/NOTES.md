# 1.19 v1.1.0 label-free active learning: `merge`

- Label: `selection_biased_tune_oof`. Split: tune SearchMaps, out-of-fold: pool from each fold's train role, scores on its eval role.
- Command: `python scripts/tb_1_19_v11_al.py --step merge --in-dirs runs/1_19_v11/al_local/al_fold_0,runs/1_19_v11/al_local/al_fold_1 --checkpoint-dirs runs/1_19_v11/al_local/checkpoints_fold_0,runs/1_19_v11/al_local/checkpoints_fold_1 --cache-dir <external>/v11_1_19_cache --out bench/results/2026-12-17-1-19-v11-al --stage2-dp --stage2-k all --stage2-device cuda`
- Smoke run: False.

## Protocol

- Budgets K = [8, 16, 24, 40]; every network is trained from scratch for 1200 optimiser updates (batch 8), with no validation pass, no early stopping and fixed thresholds t_int = 0.5, t_bnd = 0.4.
- Baseline: `uniform`, uniform random sampling from the same pool, the same first 8 tiles, budgets and optimiser updates.
- `label_free_active` chooses tiles from image descriptors, medium, defocus and the test-time-view disagreement of its current model; a label is revealed only after selection.
- early_stop SearchMaps opened during the study: none.
- Primary metric: Stage-1 official false-positive-penalised BF1@5px at the fixed thresholds.

## Learning curves

- Units: 6 of 6 (seed, fold) pairs. Status: `MEASURED_LEARNING_CURVES_ONLY`.
- Criterion (fixed before the run): mean paired delta of bf1_5px over K = 16, 24, 40 is > 0 in at least 5 of 6 (seed, fold) units. Units with a positive mean difference: **3 / 6**; criterion met: **False**.
- Mean paired difference of BF1@5px over K = 16, 24, 40: -0.0030. both arms share the K = 8 tiles and weights, so the K = 8 difference is 0 by construction and is left out of the mean difference.

### `bf1_5px` (mean ± SD over the units)

| K | uniform (baseline) | label_free_active | active - uniform |
|---|---|---|---|
| 8 | 0.402 ± 0.039 (n=6) | 0.402 ± 0.039 (n=6) | 0.000 ± 0.000 (n=6) |
| 16 | 0.464 ± 0.039 (n=6) | 0.445 ± 0.093 (n=6) | -0.019 ± 0.100 (n=6) |
| 24 | 0.496 ± 0.043 (n=6) | 0.509 ± 0.028 (n=6) | 0.013 ± 0.050 (n=6) |
| 40 | 0.548 ± 0.031 (n=6) | 0.545 ± 0.034 (n=6) | -0.003 ± 0.052 (n=6) |

### `precision_5px` (mean ± SD over the units)

| K | uniform (baseline) | label_free_active | active - uniform |
|---|---|---|---|
| 8 | 0.478 ± 0.068 (n=6) | 0.478 ± 0.068 (n=6) | 0.000 ± 0.000 (n=6) |
| 16 | 0.600 ± 0.065 (n=6) | 0.574 ± 0.090 (n=6) | -0.026 ± 0.097 (n=6) |
| 24 | 0.651 ± 0.076 (n=6) | 0.639 ± 0.039 (n=6) | -0.012 ± 0.077 (n=6) |
| 40 | 0.684 ± 0.035 (n=6) | 0.670 ± 0.036 (n=6) | -0.013 ± 0.045 (n=6) |

### `recall_5px` (mean ± SD over the units)

| K | uniform (baseline) | label_free_active | active - uniform |
|---|---|---|---|
| 8 | 0.350 ± 0.043 (n=6) | 0.350 ± 0.043 (n=6) | 0.000 ± 0.000 (n=6) |
| 16 | 0.382 ± 0.049 (n=6) | 0.366 ± 0.093 (n=6) | -0.016 ± 0.099 (n=6) |
| 24 | 0.403 ± 0.038 (n=6) | 0.424 ± 0.029 (n=6) | 0.021 ± 0.042 (n=6) |
| 40 | 0.458 ± 0.036 (n=6) | 0.460 ± 0.040 (n=6) | 0.002 ± 0.058 (n=6) |

### `strict_pointwise_bf1_5px` (mean ± SD over the units)

| K | uniform (baseline) | label_free_active | active - uniform |
|---|---|---|---|
| 8 | 0.328 ± 0.036 (n=6) | 0.328 ± 0.036 (n=6) | 0.000 ± 0.000 (n=6) |
| 16 | 0.379 ± 0.033 (n=6) | 0.364 ± 0.090 (n=6) | -0.016 ± 0.090 (n=6) |
| 24 | 0.415 ± 0.036 (n=6) | 0.420 ± 0.033 (n=6) | 0.005 ± 0.050 (n=6) |
| 40 | 0.457 ± 0.024 (n=6) | 0.459 ± 0.041 (n=6) | 0.002 ± 0.045 (n=6) |

### `strict_pointwise_precision_5px` (mean ± SD over the units)

| K | uniform (baseline) | label_free_active | active - uniform |
|---|---|---|---|
| 8 | 0.309 ± 0.039 (n=6) | 0.309 ± 0.039 (n=6) | 0.000 ± 0.000 (n=6) |
| 16 | 0.378 ± 0.021 (n=6) | 0.362 ± 0.090 (n=6) | -0.016 ± 0.085 (n=6) |
| 24 | 0.429 ± 0.046 (n=6) | 0.416 ± 0.037 (n=6) | -0.013 ± 0.068 (n=6) |
| 40 | 0.458 ± 0.024 (n=6) | 0.459 ± 0.043 (n=6) | 0.001 ± 0.036 (n=6) |

### `strict_pointwise_recall_5px` (mean ± SD over the units)

| K | uniform (baseline) | label_free_active | active - uniform |
|---|---|---|---|
| 8 | 0.350 ± 0.043 (n=6) | 0.350 ± 0.043 (n=6) | 0.000 ± 0.000 (n=6) |
| 16 | 0.382 ± 0.049 (n=6) | 0.366 ± 0.093 (n=6) | -0.016 ± 0.099 (n=6) |
| 24 | 0.403 ± 0.038 (n=6) | 0.424 ± 0.029 (n=6) | 0.021 ± 0.042 (n=6) |
| 40 | 0.458 ± 0.036 (n=6) | 0.460 ± 0.040 (n=6) | 0.002 ± 0.058 (n=6) |

### `d_peri_median_nm` (mean ± SD over the units)

| K | uniform (baseline) | label_free_active | active - uniform |
|---|---|---|---|
| 8 | 32.03 ± 3.36 (n=6) | 32.03 ± 3.36 (n=6) | 0.00 ± 0.00 (n=6) |
| 16 | 32.79 ± 2.15 (n=6) | 32.28 ± 1.31 (n=6) | -0.50 ± 1.34 (n=6) |
| 24 | 33.15 ± 2.54 (n=6) | 31.49 ± 1.69 (n=6) | -1.67 ± 2.58 (n=6) |
| 40 | 32.60 ± 1.95 (n=6) | 31.61 ± 0.74 (n=6) | -0.99 ± 1.74 (n=6) |

### `d_peri_abs_error_nm` (mean ± SD over the units)

| K | uniform (baseline) | label_free_active | active - uniform |
|---|---|---|---|
| 8 | 3.95 ± 2.71 (n=6) | 3.95 ± 2.71 (n=6) | 0.00 ± 0.00 (n=6) |
| 16 | 3.19 ± 1.78 (n=6) | 2.77 ± 1.10 (n=6) | -0.42 ± 1.37 (n=6) |
| 24 | 4.00 ± 1.55 (n=6) | 2.67 ± 1.92 (n=6) | -1.33 ± 2.77 (n=6) |
| 40 | 3.62 ± 0.97 (n=6) | 2.27 ± 1.25 (n=6) | -1.35 ± 1.42 (n=6) |

### `stage2_bf1_5px` (mean ± SD over the units)

| K | uniform (baseline) | label_free_active | active - uniform |
|---|---|---|---|
| 8 | 0.469 ± 0.041 (n=6) | 0.469 ± 0.041 (n=6) | 0.000 ± 0.000 (n=6) |
| 16 | 0.528 ± 0.042 (n=6) | 0.515 ± 0.085 (n=6) | -0.013 ± 0.110 (n=6) |
| 24 | 0.560 ± 0.053 (n=6) | 0.582 ± 0.031 (n=6) | 0.022 ± 0.052 (n=6) |
| 40 | 0.610 ± 0.041 (n=6) | 0.607 ± 0.025 (n=6) | -0.002 ± 0.060 (n=6) |

### `stage2_strict_pointwise_bf1_5px` (mean ± SD over the units)

| K | uniform (baseline) | label_free_active | active - uniform |
|---|---|---|---|
| 8 | 0.374 ± 0.034 (n=6) | 0.374 ± 0.034 (n=6) | 0.000 ± 0.000 (n=6) |
| 16 | 0.423 ± 0.029 (n=6) | 0.414 ± 0.081 (n=6) | -0.010 ± 0.097 (n=6) |
| 24 | 0.460 ± 0.040 (n=6) | 0.469 ± 0.027 (n=6) | 0.009 ± 0.050 (n=6) |
| 40 | 0.500 ± 0.024 (n=6) | 0.501 ± 0.029 (n=6) | 0.002 ± 0.048 (n=6) |

### `stage2_d_peri_median_nm` (mean ± SD over the units)

| K | uniform (baseline) | label_free_active | active - uniform |
|---|---|---|---|
| 8 | 32.57 ± 1.64 (n=6) | 32.57 ± 1.64 (n=6) | 0.00 ± 0.00 (n=6) |
| 16 | 32.33 ± 0.76 (n=6) | 31.82 ± 0.66 (n=6) | -0.51 ± 0.71 (n=6) |
| 24 | 32.29 ± 0.64 (n=6) | 31.72 ± 0.45 (n=6) | -0.57 ± 0.39 (n=6) |
| 40 | 32.18 ± 0.58 (n=6) | 31.84 ± 0.36 (n=6) | -0.34 ± 0.69 (n=6) |

### `stage2_d_peri_dp_median_nm` (mean ± SD over the units)

| K | uniform (baseline) | label_free_active | active - uniform |
|---|---|---|---|
| 8 | 32.23 ± 1.92 (n=6) | 32.23 ± 1.92 (n=6) | 0.00 ± 0.00 (n=6) |
| 16 | 32.08 ± 1.05 (n=6) | 31.44 ± 0.75 (n=6) | -0.64 ± 0.67 (n=6) |
| 24 | 31.97 ± 0.79 (n=6) | 31.30 ± 0.56 (n=6) | -0.67 ± 0.86 (n=6) |
| 40 | 31.82 ± 0.71 (n=6) | 31.32 ± 0.42 (n=6) | -0.51 ± 0.90 (n=6) |

### Per unit (BF1@5px, active - uniform)

| fold | seed | K=16 | K=24 | K=40 | mean over K | positive |
|---|---|---|---|---|---|---|
| 0 | 119 | 0.0775 | 0.0444 | 0.0165 | 0.0461 | True |
| 0 | 120 | -0.0379 | -0.0225 | -0.0000 | -0.0201 | False |
| 0 | 121 | 0.0743 | 0.0863 | 0.0780 | 0.0795 | True |
| 1 | 119 | -0.1933 | -0.0574 | -0.0540 | -0.1016 | False |
| 1 | 120 | -0.0470 | 0.0164 | -0.0657 | -0.0321 | False |
| 1 | 121 | 0.0105 | 0.0119 | 0.0082 | 0.0102 | True |

## Stage 2 (coupled DP and autonomous morphometry on the returned checkpoints)

- Status: `RAN`, K = [8, 16, 24, 40], 42 checkpoints, device cuda.

## Limits

- Tune SearchMaps only; no locked or sealed SearchMap is read. Values are selection-biased.
- The candidate pool is the annotated tiles of the train SearchMaps, so the study measures the order in which existing labels are used, not annotation of new tiles.
- The reference is the annotated prior contour on eligible rows, so the scores measure agreement with the annotation. Six paired curves give a sign count, not an interval estimate.

## Hardware & Compute Note

- Colab allocation attempts prior to local fallback: two `L4` attempts (`--session mic-u2-v11-al-f0`) and one `A100` attempt returned `HTTP 503` at runtime allocation; one `T4` attempt allocated at `1.32 CU/hr`, uploaded the `64 MiB` code bundle, and failed uploading the `259 MiB` `4x` tune cache archive (`TimeoutError` inside unchunked single-PUT JSON transfer), leaving `0` active Colab sessions and a settled Colab balance delta of `0.99 CU` (`6838.77 -> 6837.78 CU`, `6837.78 CU` intact above the `2500 CU` floor).
- Both AL folds (`fold 0` and `fold 1`) and the Stage-2 DP merge ran locally on `NVIDIA GeForce RTX 3090` (`0` extra CU; `3.2627 GPU-h` fold 0 + `1.5833 GPU-h` fold 1 + `0.2715 GPU-h` Stage-2 merge = `5.1175 GPU-h` total) under the exact unchanged protocol (`FIXED_STEPS=1200`, `batch_size=8`, `FIXED_T_INT=0.50`, `FIXED_T_BND=0.40`, `SEEDS=(119,120,121)`).

## 2026-12-17 Audit Disclosure Addendum

This section was appended after the run. No number above and no committed numeric output was changed.

1. **AMP optimiser update count.** The 42 committed CUDA AMP trainings each recorded `steps_run = 1200`. That value counted attempted AMP steps: the trainer of that run incremented it once per batch, before executed-step counting was added to `al_v11.py`. Whether the gradient scaler skipped an optimiser update on non-finite gradients in any of those trainings was not logged and remains unverified. The trainer now counts an update only when the optimiser really stepped (`steps_run`), reports `attempted_steps` and `skipped_steps`, and moves the schedule and the EMA on executed steps only. The committed numeric outputs are preserved unmodified.
2. **Cache integrity verification, role access and lazy supervision.** In the committed run, `load_manifest(verify_hashes=True)` hashed all 30 cache payload files as raw bytes before any role-specific processing, the `early_stop` and `eval` files included; no `early_stop` SearchMap was decoded into `MapData`. `build_pool` opened each `train` SearchMap through `MapData`, which parsed its reference JSON, and loaded the `train` supervision tensors into `LabelVault` before the first selection. None of these was passed to an acquisition function. The code after this run defers SHA-256 verification by role (`early_stop` bytes are never hashed in the active-learning study, `eval` files are hashed at the first scoring call), builds the pool from the tile names of `cache_manifest.json` and the `feats_4x` arrays only, and reads `sup_4x` inside `LabelVault.reveal` only. The cache writer now stores the supervision as per-tile ZIP members (`tile_<idx>__<key>.npy`, `sup_layout = "per_tile_v2"` in `cache_manifest.json`). Each time `LabelVault.reveal` opens `sup_4x_<map>.npz` from disk for newly selected tiles, it reads the file once, verifies those raw archive bytes against the SHA-256 recorded in `allowlist_manifest.json` and decodes from the same bytes in memory; it decompresses and decodes strictly the per-tile members of the newly selected tiles, so the arrays of unselected tiles are never decompressed or materialized into memory. A reveal that fails verification or decoding records nothing. A legacy cache (stacked supervision arrays, no `sup_layout`, or no tile names in `cache_manifest.json`) is refused by the new `build_pool` and by `LabelVault.reveal` until it is rebuilt.
3. **NOTES digest provenance.** `run_record.json` is preserved unmodified and records `outputs_sha256["NOTES.md"] = "762ca692268040d229e7431f339ca3c33003c8014a4b9f27e82606ddd9352c19"`, which covers lines 1-148, before the appended hardware note (lines 150-153; digest of the file with that note `1e625fbe1ad48d946fcf10b86a4ae58ccfcd5a91257a6f98c6708037ffd8b9fc`) and before this addendum. The supplementary digest of the final `NOTES.md` is recorded in `notes_addendum_sha256.json`.

### 2026-12-17 Pre-Locked-Gate Disclosure Addendum

This subsection was appended before any locked-dev re-read was authorized. No line above and no committed numeric output was changed.

1. **Attempted-step caveat (historical run).** Every committed training records `n_nonfinite_losses = 0`. A finite forward loss does NOT guarantee zero skipped CUDA AMP optimizer updates: `GradScaler` skips the update when a gradient is non-finite, and the committed run did not log executed updates. The `steps_run = 1200` values of the committed run remain attempted steps, as stated in item 1 of the addendum above.
2. **Stacked `.npz` decompression (historical run).** The committed run predated the lazy `LabelVault`. Its cache stored the supervision as stacked whole-map arrays in a compressed `.npz` archive, where `npz[k]` transiently decompresses the whole-map array before a row is taken. Physical row-level isolation is therefore NOT claimed for the historical run; what is claimed is that no unrevealed supervision was passed to an acquisition function. The code after `44083df` stores `per_tile_v2` per-tile ZIP members and verifies the archive bytes at each open, with no gap between verification and decoding.
3. **Exploratory `d_peri_abs_error_nm`.** The Stage-1 `d_peri_abs_error_nm` difference (label-free active minus uniform) has a mean paired delta of `-1.034 nm` over `K = 16, 24, 40`, with a lower error for the label-free active arm in `5/6` (seed, fold) units. This metric was not the pre-declared criterion. It is strictly exploratory and does not change the `3/6` `MEASURED_LEARNING_CURVES_ONLY` verdict on BF1@5px.

The digest of the notes before this subsection (lines 1-161) is `9c19f89b50277c32aec0066e4fa461498ba39cd735ee254e9ae87e22af295ea7`; it is kept as `prior_r3_addendum_notes_sha256` in `notes_addendum_sha256.json`, next to the digest of the final file.
