# 1.19 v1.1.0 geometry: `train-b1`

- Label: `selection_biased_tune_oof`. Split: tune eval SearchMaps, out-of-fold.
- Command: `python scripts/tb_1_19_v11_geometry.py --step train-b1 --folds 0,1 --epochs 60 --batch-size 8 --cache-dir <external>/v11_1_19_cache --out bench/results/2026-12-17-1-19-v11-b1-r1 --workers 8 --seed 119`
- Smoke run: False. Wall time: 1951.5 s.

- Training roles: `train_roles_used = "fit+calibration (G1a retired)"`. The conformal calibration role is unused once G1a is retired, so its two SearchMaps join the fit SearchMaps. The `early_stop` SearchMap and the two `eval` SearchMaps of a fold are never trained on.
- Selection: epoch, (t_int, t_bnd) and the DP score filter are selected on the early_stop SearchMap of each fold with the false-positive-penalised BF1@5px; eval SearchMaps are read once, after selection.
- Metric: morphometry.compute_s0_boundary_metrics on tb_1_19_track_s.tile_curves curves; reference kind `autonomous_vs_prior_contour`.

| arm | BF1@5px | precision@5px | recall@5px | matched-only BF1 | coverage | median disp (px) | ordering error | border closures | paired BF1 | B-R1 |
|---|---|---|---|---|---|---|---|---|---|---|
| `B1_stage1_only` | 0.758 | 0.826 | 0.701 | 0.779 | 0.802 | 1.96 | 0.0000 | 0 | 0.659 | pass |
| `B1_two_stage_dp` | 0.754 | 0.844 | 0.681 | 0.776 | 0.782 | 1.56 | 0.0000 | 0 | 0.641 | pass |
| `S0` (annotation-conditioned baseline) | 0.713 | 0.976 | 0.561 | | 0.563 | 2.00 | 0.0000 | 0 | | |

Kill gate B-R1: BF1@5px >= 0.69, precision@5px >= 0.80, zero border closures, ordering error <= 0.02 (all on the pooled stratum, false positives counted).

## Limits

- Tune SearchMaps only; no locked or sealed SearchMap is read. Values are selection-biased.
- The reference is the annotated prior contour on eligible rows, so the scores measure agreement with the annotation.
