# 1.19 v1.1.0 geometry: `b0-decomp`

- Label: `selection_biased_tune_oof`. Split: tune eval SearchMaps, out-of-fold.
- Command: `python scripts/tb_1_19_v11_geometry.py --step b0-decomp --cache-dir <external>/v11_1_19_cache --s11-ckpt-dir <external>/S11 --out bench/results/2026-12-17-1-19-v11-b0-decomp --batch-size 8 --seed 119`
- Smoke run: False. Wall time: 231.7 s.

| quantity | value |
|---|---|
| `crop_val_bf1_5px` | 0.660 |
| `full_tile_matched_only_bf1` | 0.598 |
| `full_tile_official_bf1` | 0.491 |
| `n_false_positive_points` | 59111 |
| `mopsglu_bf1` | 0.314 |
| `r2a_bf1` | 0.614 |

| tracer | BF1@5px | precision@5px | recall@5px | false-positive points | polylines |
|---|---|---|---|---|---|
| `single_path` | 0.491 | 0.537 | 0.452 | 59111 | 3870 |
| `multi_branch` | 0.477 | 0.511 | 0.448 | 64725 | 4112 |
| `multi_branch_interior_gated` | 0.486 | 0.532 | 0.448 | 58418 | 3635 |

- all tracers read the same S11 probability maps; crop_val_bf1_5px is the crop-level early-stop value stored in the checkpoint (mean over folds in the pooled row).

## Limits

- Tune SearchMaps only; no locked or sealed SearchMap is read. Values are selection-biased.
- The reference is the annotated prior contour on eligible rows, so the scores measure agreement with the annotation.

## R2 Addendum (2026-12-17): the decomposition is descriptive, not on identical predictions (audit finding M3)

Disclosure only. Nothing above this heading was changed (SHA-256 of this file before the addendum: `2b44da9a7135d36da2844b6f3c5e4b6624f65bafac78f6b1b7eea5b36b607d99`, the value recorded in `run_record.json`), no number was re-computed and no file of this folder other than this one was touched.

- **Status: `INCOMPLETE_non_identical_predictions`.** The frozen protocol asked for an exact `S11` scorer decomposition that verifies identical predictions under crop-band and tile-level scoring. This run does not do that.
- **What the two sides are.** `crop_val_bf1_5px` (0.660 pooled; 0.665 for fold 0 and 0.655 for fold 1) is the crop-level value stored in each `S11` checkpoint when it was trained, computed on validation crops of that fold's `early_stop` SearchMap. `full_tile_matched_only_bf1` (0.598) and `full_tile_official_bf1` (0.491) were computed in this run from predictions newly inferred on whole tiles of the fold's two `eval` SearchMaps. No stored historical prediction was re-scored.
- **Consequence.** The two sides differ in SearchMaps, in the pixels predicted and in the inference run, as well as in the scorer. The 0.660 versus 0.491 difference therefore cannot be attributed to the scorer alone, and no part of it is assigned to any single cause here. How much each factor contributes was not measured.
- **What still holds.** The table above stays as a descriptive comparison. Within the full-tile side, `full_tile_matched_only_bf1` (0.598) and `full_tile_official_bf1` (0.491) are computed on the same predictions, as are the three tracer rows, so those comparisons are on identical inputs.
- **Code after this addendum.** `--step b0-decomp` now writes `decomposition_status`, `decomposition_disclaimer` and `non_identical_predictions_note` into its summary and notes, and refuses a checkpoint that does not record non-empty `fit` and `early_stop` SearchMap lists. `b0_decomp_summary.json` in this folder predates these fields and was not rewritten.
