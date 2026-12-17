# 1.19 v1.1.0 geometry: `B1.1` zero-retraining refinement

- Label: `selection_biased_tune_oof`. Split: tune eval SearchMaps, out-of-fold. Protocol Amendment 3b (zero-retraining B1.1 refinement, criteria frozen before the run).
- Command: `python scripts/tb_1_19_v11_b1_1.py --cache-dir <external>/v11_1_19_cache --ckpt-dirs bench/results/2026-12-17-1-19-v11-b1-r1/checkpoints runs/1_19_v11/checkpoints/b1_5fold --out bench/results/2026-12-17-1-19-v11-b1-1 --tta 4 --workers 8`
- Smoke run: False. Wall time: 345.0 s. Training epochs: 0.
- Checkpoints: the five Stage-1 checkpoints of the committed 5-fold run, matched against pinned SHA-256 digests before any inference, verified against their fold roles, loaded read-only and never trained.
- Selection: each arm selects (t_int, t_bnd) on the early_stop SearchMap of each fold with the false-positive-penalised BF1@5px of its own final contours; Stage 1 runs once per tile; eval SearchMaps are opened once, after the selection of all arms (native-tile availability is a path check that opens no eval file).
- Grids: `t_int` [0.4, 0.5, 0.6]; `t_bnd` `B1.1-A` [0.25, 0.3, 0.35, 0.4]; `B1.1-B` [0.25, 0.3, 0.35, 0.4]; `B1.1-C` [0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55].
- Metric: morphometry.compute_s0_boundary_metrics on tb_1_19_track_s.tile_curves curves; reference kind `autonomous_vs_prior_contour`.
- Strict point-wise metric: supplementary: every traced point in a verified quadrant is a hit only within 5 px of the same-membrane eligible reference rows (precision); reference rows within 5 px of any traced point (recall); it enters no gate.
- Receipts: frozen split SHA-256 `2ac3df8011af5f270d69c98579a8187d6467cad8aec251d33a3e16a8b79916a9`; cache allowlist manifest SHA-256 `0d6fe081fd0d982825e650b3147a8ed5a80be764747522186aa1dd821a7c1ae3`; committed `B1` summary `bench/results/2026-12-17-1-19-v11-b1-5fold/b1_summary.json` SHA-256 `d945c94532cec671895f3dfd60c8c58b8017b4a61092d7fe715e5c8e69003a0f`.

## Arms

- `B1.1-A`: Stage-2 search of the committed run (+/- 8 px) with evidence-gated IM emission (no default IM offset; OM-only where Stage 1 shows no IM) and the union with uncovered Stage-1 lines.
- `B1.1-B`: B1.1-A with a per-row orientation split and a +/- 4 px probability-anchored coupled DP (IM clamp equal to the IM search range).
- `B1.1-C`: B1.1-B on sub-pixel refined Stage-1 contours with the OM support filter and the extended t_bnd grid.

## Folds

| fold | eval SearchMaps | epochs trained | checkpoint SHA-256 | `B1.1-A` (t_int, t_bnd) | `B1.1-B` (t_int, t_bnd) | `B1.1-C` (t_int, t_bnd) |
|---|---|---|---|---|---|---|
| 0 | 20250630_200447, 20250629_005322 | 0 | `97b3d34dac5c7877` | 0.60, 0.25 | 0.60, 0.40 | 0.50, 0.50 |
| 1 | 20250630_202817, 20250630_043322 | 0 | `b61266d2b660347e` | 0.40, 0.30 | 0.50, 0.30 | 0.50, 0.55 |
| 2 | 20250630_025955, 20250630_020821 | 0 | `8c75a3aa25937387` | 0.60, 0.40 | 0.50, 0.35 | 0.50, 0.35 |
| 3 | 20250630_031607, 20250630_014853 | 0 | `9e6cf8e2293a2bc8` | 0.60, 0.40 | 0.60, 0.40 | 0.50, 0.30 |
| 4 | 20250629_135741, 20250630_040556 | 0 | `9dbb0c761ab4bfba` | 0.60, 0.25 | 0.60, 0.30 | 0.60, 0.35 |

## Side by side: official scorer (pooled out-of-fold)

| arm | BF1@5px | precision@5px | recall@5px | coverage | median disp (px) | ordering error | border closures |
|---|---|---|---|---|---|---|---|
| `S0` (annotation-conditioned classical baseline) | 0.7047 | 0.9716 | 0.5528 | 0.5578 | 2.00 | 0.0000 | 0 |
| `B1_stage1_only` (committed 5-fold run, not re-run) | 0.7410 | 0.8161 | 0.6786 | 0.7826 | 2.04 | 0.0000 | 0 |
| `B1_two_stage_dp` (committed 5-fold run, not re-run) | 0.7344 | 0.8335 | 0.6563 | 0.7639 | 1.62 | 0.0000 | 0 |
| `B1.1-A` (ablation 1) | 0.7398 | 0.8323 | 0.6658 | 0.7726 | 1.61 | 0.0000 | 0 |
| `B1.1-B` (ablation 2) | 0.7607 | 0.8446 | 0.6919 | 0.7879 | 1.51 | 0.0000 | 0 |
| `B1.1-C` (primary arm, declared before the run) | 0.7548 | 0.8444 | 0.6823 | 0.7798 | 1.53 | 0.0000 | 0 |

## Side by side: strict point-wise, media, SearchMap range and promotion gate

| arm | strict precision@5px | strict recall@5px | strict BF1@5px | BF1 MOPSglu | BF1 r2a | per-map BF1 min | per-map BF1 max | gate checks met | gate status |
|---|---|---|---|---|---|---|---|---|---|
| `S0` | n/a | n/a | n/a | n/a | n/a | 0.6694 | 0.7943 | n/a | n/a |
| `B1_stage1_only` | 0.6141 | 0.6786 | 0.6447 | 0.6217 | 0.7632 | 0.5956 | 0.8661 | 5/7 | FAIL |
| `B1_two_stage_dp` | 0.5711 | 0.6563 | 0.6107 | 0.6658 | 0.7473 | 0.6102 | 0.8434 | 5/7 | FAIL |
| `B1.1-A` | 0.5663 | 0.6658 | 0.6121 | 0.6719 | 0.7528 | 0.6151 | 0.8508 | 6/7 | FAIL |
| `B1.1-B` | 0.6060 | 0.6919 | 0.6461 | 0.6580 | 0.7800 | 0.6156 | 0.8861 | 7/7 | PASS |
| `B1.1-C` | 0.6040 | 0.6823 | 0.6408 | 0.6466 | 0.7747 | 0.6071 | 0.8752 | 7/7 | PASS |

`S0` snaps the annotated prior contour and is shown as the simple baseline, not as a like-for-like competitor of an annotation-free arm. The `B1` rows are read from the committed 5-fold summary. The strict point-wise values are supplementary and enter no gate.

## Strict point-wise per membrane

| arm | membrane | strict precision@5px | strict recall@5px | strict BF1@5px | official BF1@5px |
|---|---|---|---|---|---|
| `B1_stage1_only` | OM | 0.6374 | 0.7010 | 0.6677 | 0.7589 |
| `B1_stage1_only` | IM | 0.5898 | 0.6562 | 0.6212 | 0.7228 |
| `B1_two_stage_dp` | OM | 0.6156 | 0.6988 | 0.6546 | 0.7684 |
| `B1_two_stage_dp` | IM | 0.5266 | 0.6138 | 0.5669 | 0.6992 |
| `B1.1-A` | OM | 0.6123 | 0.7008 | 0.6536 | 0.7682 |
| `B1.1-A` | IM | 0.5218 | 0.6308 | 0.5712 | 0.7108 |
| `B1.1-B` | OM | 0.6326 | 0.7126 | 0.6702 | 0.7765 |
| `B1.1-B` | IM | 0.5796 | 0.6712 | 0.6220 | 0.7445 |
| `B1.1-C` | OM | 0.6300 | 0.7029 | 0.6645 | 0.7711 |
| `B1.1-C` | IM | 0.5782 | 0.6617 | 0.6171 | 0.7382 |

## 5-fold promotion gate (`B1.1-C`, official scorer, thresholds unchanged)

- Status: `PASS`; passed: True; complete 5-fold design: True.

| check | `B1.1-A` value | `B1.1-A` | `B1.1-B` value | `B1.1-B` | `B1.1-C` value | `B1.1-C` |
|---|---|---|---|---|---|---|
| `official_bf1_5px>=0.75` | 0.7398 | not met | 0.7607 | met | 0.7548 | met |
| `coverage>=0.70` | 0.7726 | met | 0.7879 | met | 0.7798 | met |
| `median_disp_px<=5.0` | 1.6130 | met | 1.5127 | met | 1.5258 | met |
| `ordering_error<=0.02` | 0.0000 | met | 0.0000 | met | 0.0000 | met |
| `border_closures==0` | 0 | met | 0 | met | 0 | met |
| `bf1_minus_matched_S0>=0.03` | 0.0352 | met | 0.0560 | met | 0.0501 | met |
| `min_per_map_bf1_5px>=0.60` | 0.6151 | met | 0.6156 | met | 0.6071 | met |

Matched `S0` BF1@5px: 0.7047 (matched_eval_subsets.R2). On fewer than five folds, or on a tile-limited run, the checks are provisional and nothing is promoted.

## Per SearchMap (official BF1@5px)

| SearchMap | `S0` | `B1_stage1_only` | `B1_two_stage_dp` | `B1.1-A` | `B1.1-B` | `B1.1-C` |
|---|---|---|---|---|---|---|
| 20250629_005322 | 0.7191 | 0.8461 | 0.8103 | 0.8153 | 0.8580 | 0.8437 |
| 20250629_135741 | 0.7229 | 0.7566 | 0.7405 | 0.7403 | 0.7638 | 0.7636 |
| 20250630_014853 | 0.7067 | 0.8068 | 0.8152 | 0.8199 | 0.8316 | 0.8254 |
| 20250630_020821 | 0.7943 | 0.8436 | 0.8434 | 0.8484 | 0.8559 | 0.8530 |
| 20250630_025955 | 0.6763 | 0.6606 | 0.6389 | 0.6424 | 0.6698 | 0.6743 |
| 20250630_031607 | 0.6888 | 0.7183 | 0.7134 | 0.7188 | 0.7414 | 0.7354 |
| 20250630_040556 | 0.6694 | 0.7058 | 0.7020 | 0.6961 | 0.7303 | 0.7269 |
| 20250630_043322 | 0.7197 | 0.8661 | 0.8251 | 0.8508 | 0.8861 | 0.8752 |
| 20250630_200447 | 0.7107 | 0.5956 | 0.6102 | 0.6151 | 0.6156 | 0.6071 |
| 20250630_202817 | 0.6971 | 0.6483 | 0.7218 | 0.7297 | 0.7006 | 0.6871 |

## Per-tile contours and autonomous morphometry (`B1.1-C`)

- `autonomous_contours.npz`: written True, 4520826 bytes (limit 10485760), 146 tiles, coordinates rounded to 0.125 px; index `autonomous_contours_index.json`.
- `autonomous_morphometry.json`: status `RAN`. The measurement reads the native tile and the evidence-supported paired runs only (frozen `M23` fringe-centre method); no annotation enters it.
- Denominators: 146 tiles, 400 paired runs (371 measured), 269762 valid of 270879 rows, 2829 valid of 2829 segments. Abstention: tiles 0.007, runs 0.073, rows 0.004, segments 0.000.

| quantity (per 96-row segment) | median | IQR | P10 | P90 | segments | SearchMaps |
|---|---|---|---|---|---|---|
| `d_peri_nm` | 30.70 | 7.58 | 22.92 | 39.58 | 2829 | 10 |
| `d_peri_dp_nm` | 31.05 | 4.32 | 26.53 | 35.75 | 2829 | 10 |
| `H_d` | 0.220 | 0.152 | 0.112 | 0.393 | 2829 | 10 |
| `kappa_102` | 0.00164 | 0.00162 | -0.00007 | 0.00329 | 2827 | 10 |
| `kappa_204` | 0.00165 | 0.00121 | 0.00039 | 0.00289 | 2763 | 10 |
| `kappa_408` | 0.00170 | 0.00097 | 0.00066 | 0.00260 | 2362 | 10 |
| `kappa_abs_102` | 0.00369 | 0.00262 | 0.00177 | 0.00676 | 2827 | 10 |
| `kappa_abs_204` | 0.00181 | 0.00113 | 0.00087 | 0.00314 | 2763 | 10 |
| `kappa_abs_408` | 0.00171 | 0.00097 | 0.00072 | 0.00267 | 2362 | 10 |

| quantity (median over runs / cells) | autonomous | `S0` `M23` | difference |
|---|---|---|---|
| `d_peri_median_nm` | 30.64921 | 30.25624 | 0.39297 |
| `H_d_median` | 0.29234 | 0.25450 | 0.03783 |
| `kappa_abs_102_median_per_nm` | 0.00381 | 0.00315 | 0.00066 |
| `kappa_abs_204_median_per_nm` | 0.00181 | 0.00179 | 0.00002 |
| `kappa_abs_408_median_per_nm` | 0.00168 | n/a | n/a |

descriptive only: S0 M23 is centred on the annotated prior contour of annotated cells over the ten tune SearchMaps (medians over cells); the autonomous values are centred on image-only Stage-2 runs of the evaluated tiles (medians over runs). The supports differ, so the differences are not an accuracy estimate.

## Limits

- Tune SearchMaps only; no locked or sealed SearchMap is read. Values are selection-biased.
- The reference is the annotated prior contour on eligible rows, so the scores measure agreement with the annotation.
- The Stage-1 weights were trained and early-stopped in the committed 5-fold run; the same early_stop SearchMaps select the thresholds here.

## 2026-12-17 Audit Disclosure Addendum

This section was appended after the run. No number above and no committed numeric output was changed.

1. **Cache integrity verification and role access.** In the committed `B1.1` run, `load_manifest(verify_hashes=True)` hashed all 30 cache payload files as raw bytes before the threshold selection of the first fold, the `eval` files included. The `eval` arrays and reference JSONs were decoded (`MapData`) only after the `early_stop` threshold selection of their fold. The code after this run defers SHA-256 verification per role, so an `eval` payload is hashed only after the threshold selection of its fold.
2. **Inherited frozen-bundle manifest note.** All 23 frozen v0.1.0 files remain byte-identical to the v0.1.0 release commit (`517c191`). In the inherited frozen manifest `bench/results/2026-12-16-1-19-rd-m3-freeze-v4/frozen_bundle.json` (retained unmodified), `src/mic_agent/tilebac_1_19/__init__.py` records `e99ed17637f81374e4e1faade20f830467ea639555ee87235c4304738f66d65d` from the earlier v0.1.0 evaluation freeze, whereas the v0.1.0 release tree carries `65cbc3c89cf6ee5e988961735eb613d552d4de688d2aa28de6341ec8763d2652` from the post-evaluation PEP 562 lazy-export refactor (zero algorithmic change).
3. **NOTES digest provenance.** `run_record.json` is preserved unmodified and records `outputs_sha256["NOTES.md"] = "17cfaf962b9a73a2abc01fe439bc85cadcb42992e3e03feff55b7fdfeeac08be"`, which covers lines 1-131, before this addendum. The supplementary digest of the final `NOTES.md` is recorded in `notes_addendum_sha256.json`.

### 2026-12-17 Pre-Locked-Gate Disclosure Addendum

This subsection was appended before any locked-dev re-read was authorized. No line above and no committed numeric output was changed.

1. **Runtime tree state.** `run_record.json` records `git_head = 032da84` and `code_git_status = ["?? scripts/tb_1_19_v11_b1_1.py", "?? src/mic_agent/tilebac_1_19/geometry_b1_1.py"]`: both files were untracked at execution time and were first committed after the run (`cc36056`); their SHA-256 at run time is in `run_record.json["code_sha256"]`. The fixed geometry and filtering constants recorded in `b1_1_summary.json["fixed_parameters"]` (`anchor_weight`, `coupling`, `edge_trim_px`, `im_clamp_px`, `im_search_px`, `im_support_rows`, `min_out_rows`, `min_rows`, `min_separation_px`, `om_support_min_margin`, `orientation_min_row`, `orientation_sigma_rows`, `probe_px`, `search_half_px`, `subpixel_max_shift_4x`, `subpixel_smooth_sigma_px`, `subpixel_step_4x`, `union_px`) lived in code rather than in the prose of Protocol Amendment 3b. Their freeze before the run therefore rests on the recorded code digests, not on a committed text.
2. **Non-confirmatory scope.** `B1.1` is a second-pass `selection_biased_tune_oof` result on SearchMaps that the first 5-fold pass had already scored. Its margins over the 5-fold gates are thin: `+0.0048` on the pooled official BF1@5px (`0.7548` against `0.75`) and `+0.0071` on `min_per_map` (`0.6071` against `0.60`). It is not a confirmatory estimate.
3. **Primary arm, ablation and grid edge.** The primary arm declared before the run, `B1.1-C` (`0.7548`), is retained. The ablation `B1.1-B` scored higher (`0.7607`); no post-hoc arm switch was made. Fold 1 of `B1.1-C` selected `t_bnd = 0.55`, the upper edge of its threshold grid, so the optimum of that fold may lie outside the grid.
4. **Official and strict point-wise values.** For `B1.1-C` the pooled official BF1@5px is `0.7548` (precision `0.8444`), and the supplementary strict point-wise BF1@5px is `0.6408` (precision `0.6040`). The official scorer neither matches nor penalises a traced point 8 to 24 px from the annotation; the strict value counts it as a miss.
5. **Short-scale curvature and `d_peri`.** Against the `S0 M23` reference the autonomous runs show `+21%` higher short-scale curvature roughness (`|kappa|@102nm`: `0.00381` against `0.00315` per nm, `+0.00066/nm`), alongside a `d_peri` agreement within `+0.39 nm` (`30.65` against `30.26 nm`). Both are medians over evidence-supported paired rows on differing supports (`comparable = false` in `autonomous_morphometry.json`), so neither difference is a measured bias.

The digest of the notes before this subsection (lines 1-139) is `c43b74b4a0a66b33bc1dcc996ba4f37a37141ae9cd07bb4bb5c9cfed2e004a85`; it is kept as `prior_r2_addendum_notes_sha256` in `notes_addendum_sha256.json`, next to the digest of the final file.
