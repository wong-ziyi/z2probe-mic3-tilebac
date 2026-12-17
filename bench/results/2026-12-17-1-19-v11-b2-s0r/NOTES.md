# 1.19 v1.1.0 geometry: `b2-s0r`

- Label: `selection_biased_tune_oof`. Split: tune SearchMaps (all ten, and the fold 0-1 eval subset).
- Command: `python scripts/tb_1_19_v11_geometry.py --step b2-s0r --data-root <external>/1.19 --out bench/results/2026-12-17-1-19-v11-b2-s0r --workers 16 --seed 119`
- Smoke run: False. Wall time: 47.1 s.

- Arm type: `annotation_conditioned_refiner_NOT_autonomous`. S0-R starts from the annotated prior contour and moves it by at most the DP search range. It is never directly comparable with annotation-free autonomous detection.
- the reference is the annotated prior contour, so BF1 and displacement measure agreement with the annotation and are bounded by the DP search range.

| variant | scope | BF1@5px | coverage | median disp (px) | ordering error |
|---|---|---|---|---|---|
| `full_run` | all_tune_maps | 0.856 | 0.998 | 2.00 | 0.0000 |
| `full_run` | fold_0_1_eval_maps | 0.861 | 0.998 | 2.00 | 0.0000 |
| `offset_le_6` | all_tune_maps | 0.889 | 0.925 | 2.00 | 0.0000 |
| `offset_le_6` | fold_0_1_eval_maps | 0.893 | 0.928 | 2.00 | 0.0000 |
| `S0` (baseline, packed blocks) | all_tune_maps | 0.705 | 0.558 | 2.00 | 0.0000 |
| `S0` (baseline, packed blocks) | fold_0_1_eval_maps | 0.713 | 0.563 | 2.00 | 0.0000 |

The `S0` rows are read from the stored summary of the full ten-map run; a smoke run of this step covers fewer tiles, so compare only full runs.

## Limits

- Tune SearchMaps only; no locked or sealed SearchMap is read. Values are selection-biased.
- The reference is the annotated prior contour on eligible rows, so the scores measure agreement with the annotation.
