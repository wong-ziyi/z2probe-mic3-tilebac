# 1.19 v1.1.0 geometry: `train-b1`

- Label: `selection_biased_tune_oof`. Split: tune eval SearchMaps, out-of-fold.
- Command: `python scripts/tb_1_19_v11_geometry.py --step train-b1 --folds 0,1,2,3,4 --reuse-checkpoints bench/results/2026-12-17-1-19-v11-b1-r1/checkpoints --checkpoint-dir runs/1_19_v11/checkpoints/b1_5fold --cache-dir <external>/v11_1_19_cache --out bench/results/2026-12-17-1-19-v11-b1-5fold --epochs 60 --batch-size 8 --workers 8 --seed 119`
- Smoke run: False. Wall time: 3051.1 s.

- Training roles: `train_roles_used = "fit+calibration (G1a retired)"`. The conformal calibration role is unused once G1a is retired, so its two SearchMaps join the fit SearchMaps. The `early_stop` SearchMap and the two `eval` SearchMaps of a fold are never trained on.
- Caveat: every fold trains on 7 tune SearchMaps (fit + calibration): the conformal calibration role is spent, and a comparison with a 5-map model mixes data volume with the architecture and sampling changes; the early_stop SearchMap is r2a in all five folds.
- Selection: the epoch (kept as recorded for a reused checkpoint) and (t_int, t_bnd) are selected on the early_stop SearchMap of each fold with the false-positive-penalised BF1@5px; the DP score filter is fixed to min_path_score = None; eval SearchMaps are read once, after selection (native-tile availability is a path check that opens no eval file).
- Grid (frozen before Phase 2): `t_int` [0.4, 0.5, 0.6], `t_bnd` [0.25, 0.3, 0.35, 0.4] (0.40 is its upper edge), `min_path_score` fixed to `None`.
- Metric: morphometry.compute_s0_boundary_metrics on tb_1_19_track_s.tile_curves curves; reference kind `autonomous_vs_prior_contour`.
- Strict point-wise metric: supplementary: every traced point in a verified quadrant is a hit only within 5 px of the same-membrane eligible reference rows (precision); reference rows within 5 px of any traced point (recall); it enters no gate and is a conservative lower bound on precision.
- Receipts: frozen split `bench/results/2026-12-16-1-19-rd-m0/split_1_19_v2.json` SHA-256 `2ac3df8011af5f270d69c98579a8187d6467cad8aec251d33a3e16a8b79916a9`; cache allowlist manifest SHA-256 `0d6fe081fd0d982825e650b3147a8ed5a80be764747522186aa1dd821a7c1ae3`.
- Folds reused without training: [0, 1]. Folds trained in this run: [2, 3, 4].

## Folds

| fold | eval SearchMaps | weights | epoch | early-stop BF1 | t_int | t_bnd | checkpoint SHA-256 |
|---|---|---|---|---|---|---|---|
| 0 | 20250630_200447, 20250629_005322 | reused, 0 epochs | 40 | 0.847 | 0.60 | 0.40 | `97b3d34dac5c7877` |
| 1 | 20250630_202817, 20250630_043322 | reused, 0 epochs | 59 | 0.808 | 0.40 | 0.40 | `b61266d2b660347e` |
| 2 | 20250630_025955, 20250630_020821 | trained | 40 | 0.758 | 0.50 | 0.35 | `8c75a3aa25937387` |
| 3 | 20250630_031607, 20250630_014853 | trained | 55 | 0.839 | 0.50 | 0.40 | `9e6cf8e2293a2bc8` |
| 4 | 20250629_135741, 20250630_040556 | trained | 40 | 0.849 | 0.60 | 0.35 | `9dbb0c761ab4bfba` |

## Official scorer (pooled out-of-fold)

| arm | BF1@5px | precision@5px | recall@5px | matched-only BF1 | coverage | median disp (px) | ordering error | border closures | paired BF1 | B-R1 |
|---|---|---|---|---|---|---|---|---|---|---|
| `B1_stage1_only` (ablation) | 0.741 | 0.816 | 0.679 | 0.763 | 0.783 | 2.04 | 0.0000 | 0 | 0.652 | pass |
| `B1_two_stage_dp` (primary) | 0.734 | 0.833 | 0.656 | 0.757 | 0.764 | 1.62 | 0.0000 | 0 | 0.604 | pass |
| `S0` (annotation-conditioned baseline) | 0.705 | 0.972 | 0.553 | | 0.558 | 2.00 | 0.0000 | 0 | | |

Kill gate B-R1: BF1@5px >= 0.69, precision@5px >= 0.80, zero border closures, ordering error <= 0.02 (all on the pooled stratum, false positives counted).

## Supplementary strict point-wise scorer (pooled out-of-fold, enters no gate)

| arm | stratum | strict precision@5px | strict recall@5px | strict BF1@5px | hit_p / n_pred_ver | hit_r / n_ref | official BF1@5px | official precision@5px |
|---|---|---|---|---|---|---|---|---|
| `B1_stage1_only` | pooled | 0.614 | 0.679 | 0.645 | 299460 / 487641 | 305057 / 449534 | 0.741 | 0.816 |
| `B1_stage1_only` | OM | 0.637 | 0.701 | 0.668 | 158739 / 249047 | 157569 / 224767 | 0.759 | 0.827 |
| `B1_stage1_only` | IM | 0.590 | 0.656 | 0.621 | 140721 / 238594 | 147488 / 224767 | 0.723 | 0.804 |
| `B1_two_stage_dp` | pooled | 0.571 | 0.656 | 0.611 | 282413 / 494543 | 295035 / 449534 | 0.734 | 0.833 |
| `B1_two_stage_dp` | OM | 0.616 | 0.699 | 0.655 | 152063 / 247017 | 157073 / 224767 | 0.768 | 0.853 |
| `B1_two_stage_dp` | IM | 0.527 | 0.614 | 0.567 | 130350 / 247526 | 137962 / 224767 | 0.699 | 0.812 |

## Per SearchMap and per medium

| arm | SearchMap or medium | official BF1@5px | coverage | strict precision@5px | strict BF1@5px |
|---|---|---|---|---|---|
| `B1_stage1_only` | 20250629_005322 | 0.846 | 0.901 | 0.772 | 0.796 |
| `B1_stage1_only` | 20250629_135741 | 0.757 | 0.797 | 0.594 | 0.650 |
| `B1_stage1_only` | 20250630_014853 | 0.807 | 0.846 | 0.745 | 0.747 |
| `B1_stage1_only` | 20250630_020821 | 0.844 | 0.909 | 0.696 | 0.763 |
| `B1_stage1_only` | 20250630_025955 | 0.661 | 0.685 | 0.566 | 0.567 |
| `B1_stage1_only` | 20250630_031607 | 0.718 | 0.766 | 0.589 | 0.616 |
| `B1_stage1_only` | 20250630_040556 | 0.706 | 0.756 | 0.594 | 0.617 |
| `B1_stage1_only` | 20250630_043322 | 0.866 | 0.913 | 0.695 | 0.759 |
| `B1_stage1_only` | 20250630_200447 | 0.596 | 0.621 | 0.471 | 0.493 |
| `B1_stage1_only` | 20250630_202817 | 0.648 | 0.721 | 0.478 | 0.517 |
| `B1_stage1_only` | MOPSglu | 0.622 | 0.670 | 0.475 | 0.505 |
| `B1_stage1_only` | r2a | 0.763 | 0.805 | 0.643 | 0.673 |
| `B1_two_stage_dp` | 20250629_005322 | 0.810 | 0.873 | 0.688 | 0.723 |
| `B1_two_stage_dp` | 20250629_135741 | 0.741 | 0.781 | 0.552 | 0.611 |
| `B1_two_stage_dp` | 20250630_014853 | 0.815 | 0.836 | 0.705 | 0.724 |
| `B1_two_stage_dp` | 20250630_020821 | 0.843 | 0.907 | 0.675 | 0.747 |
| `B1_two_stage_dp` | 20250630_025955 | 0.639 | 0.665 | 0.499 | 0.516 |
| `B1_two_stage_dp` | 20250630_031607 | 0.713 | 0.738 | 0.540 | 0.579 |
| `B1_two_stage_dp` | 20250630_040556 | 0.702 | 0.744 | 0.553 | 0.585 |
| `B1_two_stage_dp` | 20250630_043322 | 0.825 | 0.866 | 0.624 | 0.691 |
| `B1_two_stage_dp` | 20250630_200447 | 0.610 | 0.608 | 0.459 | 0.487 |
| `B1_two_stage_dp` | 20250630_202817 | 0.722 | 0.736 | 0.513 | 0.563 |
| `B1_two_stage_dp` | MOPSglu | 0.666 | 0.671 | 0.486 | 0.525 |
| `B1_two_stage_dp` | r2a | 0.747 | 0.782 | 0.588 | 0.628 |

## 5-fold promotion gate (`B1_two_stage_dp`, official scorer)

- Status: `FAIL`; passed: False; complete 5-fold design: True.

| check | value | `B1_two_stage_dp` | `B1_stage1_only` (ablation) |
|---|---|---|---|
| `official_bf1_5px>=0.75` | 0.7344 | not met | not met |
| `coverage>=0.70` | 0.7639 | met | met |
| `median_disp_px<=5.0` | 1.6206 | met | met |
| `ordering_error<=0.02` | 0.0000 | met | met |
| `border_closures==0` | 0 | met | met |
| `bf1_minus_matched_S0>=0.03` | 0.0297 | not met | met |
| `min_per_map_bf1_5px>=0.60` | 0.6102 | met | not met |

Matched `S0` BF1@5px: 0.705 (matched_eval_subsets.R2). On fewer than five folds the checks are provisional and nothing is promoted.

## Per-tile contours and autonomous morphometry

- `autonomous_contours.npz`: written True, 4487144 bytes (limit 10485760), 146 tiles, coordinates rounded to 0.125 px; index `autonomous_contours_index.json`.
- `autonomous_morphometry.json`: status `RAN`. The measurement reads the native tile and the Stage-2 contours only (frozen `M23` fringe-centre method); no annotation enters it.
- Denominators: 146 tiles, 410 Stage-2 runs (379 measured), 275667 valid of 276930 rows, 2886 valid of 2886 segments. Abstention: tiles 0.007, runs 0.076, rows 0.005, segments 0.000.

| quantity (per 96-row segment) | median | IQR | P10 | P90 | segments | SearchMaps |
|---|---|---|---|---|---|---|
| `d_peri_nm` | 31.17 | 9.01 | 23.02 | 42.16 | 2886 | 10 |
| `d_peri_dp_nm` | 30.69 | 8.20 | 23.07 | 40.57 | 2886 | 10 |
| `H_d` | 0.228 | 0.164 | 0.116 | 0.436 | 2886 | 10 |
| `kappa_102` | 0.00165 | 0.00171 | -0.00024 | 0.00343 | 2886 | 10 |
| `kappa_204` | 0.00165 | 0.00132 | 0.00024 | 0.00296 | 2823 | 10 |
| `kappa_408` | 0.00169 | 0.00102 | 0.00055 | 0.00260 | 2443 | 10 |
| `kappa_abs_102` | 0.00360 | 0.00246 | 0.00178 | 0.00644 | 2886 | 10 |
| `kappa_abs_204` | 0.00180 | 0.00115 | 0.00085 | 0.00325 | 2823 | 10 |
| `kappa_abs_408` | 0.00170 | 0.00102 | 0.00069 | 0.00266 | 2443 | 10 |

| quantity (median over runs / cells) | autonomous | `S0` `M23` | difference |
|---|---|---|---|
| `d_peri_median_nm` | 30.99278 | 30.25624 | 0.73654 |
| `H_d_median` | 0.31167 | 0.25450 | 0.05717 |
| `kappa_abs_102_median_per_nm` | 0.00383 | 0.00315 | 0.00068 |
| `kappa_abs_204_median_per_nm` | 0.00183 | 0.00179 | 0.00005 |
| `kappa_abs_408_median_per_nm` | 0.00167 | n/a | n/a |

descriptive only: S0 M23 is centred on the annotated prior contour of annotated cells over the ten tune SearchMaps (medians over cells); the autonomous values are centred on image-only Stage-2 runs of the evaluated tiles (medians over runs). The supports differ, so the differences are not an accuracy estimate.

## Limits

- Tune SearchMaps only; no locked or sealed SearchMap is read. Values are selection-biased.
- The reference is the annotated prior contour on eligible rows, so the scores measure agreement with the annotation.
