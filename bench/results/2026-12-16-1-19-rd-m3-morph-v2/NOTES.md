# M3 step 1, Track M morphometry: tune `dev_fold 0-1`, 10 SearchMap(s)

**Every number below is `selection_biased_tune_oof` (split tag `tune_oof (selection-biased)`; locked and sealed SearchMaps never opened).** This file is rendered by `render_notes` from `m3_morph_summary.json` and `run_record.json`.

## Run

- Command: `python scripts/tb_1_19_morphometry.py --out bench/results/2026-12-16-1-19-rd-m3-morph-v2 --workers 16 --seed 119`
- `git_head = 882904e03bb566ae656c9c3b11dd5b690bc0eb49`, `wall_s = 93.8`, `workers = 16` (`forkserver`, 1 thread per worker), seed `119`, **`0 GPU-h`**.
- Firewall `TUNE_ONLY`, locked `true`, 5/5 probes `DENIED`.
- Read: `141` annotated tiles, `187` cells, `1017` packed blocks; `147` cells measured; complete cells: `84` closed without `MS0`/`MS1` rows, `74` also without `MS2` rows. Only the latter cells have a pole frame, in the cohort, in the paired arcs and in the figure cell.
- This run supersedes `bench/results/2026-12-16-1-19-rd-m3-morph` under `B-10`; the earlier folder is kept unedited for audit and is not an input of any later step.

## Headline

- `g3_track_s_triggered = true` (reasons: `bf1_5px<0.75, coverage<0.70`). This run spent `0` GPU-h either way.
- `E2` selection: **`M20`** (normal_intersection, sub-pixel off), chosen on the tune pairs it is then scored on.
- Paired census `all_both_view_qc` (arc units): `43` arcs over `10` maps, floor met `true`, `g3_morphometry_pass = false` -> `L1` if this tier governs.
- Paired census `relaxed_le_5px` (arc units): `18` arcs over `8` maps, floor met `false`, `g3_morphometry_pass = false` -> `L1` if this tier governs.
- Paired census `strict_le_2px` (arc units): `9` arcs over `6` maps, floor met `false`, `g3_morphometry_pass = false` -> `L1` if this tier governs.
- Governing tier: not chosen by this run. M1 registration rule 3: FAILED (withheld-landmark median above 2 px).
- `d_peri` paired repeatability: **`UNRESOLVED (descriptive only under frozen Rule 3; L1-as-frozen)`**. The per-tier lines above and the `d_peri` column of section 2 show the computed comparison with the frozen bounds; no tier of this run raises the level above `L1`.

## 1. `E2` candidates `M20..M23`

Support: rows of packed 192-row blocks whose OM and IM both pass the classical S0 status. Selection tier `all_both_view_qc`, unit `arc`; rule: smallest sum of ranks; ties to the lower paired MAE, then the lower id.

| config | paired MAE (nm) | rank correlation | jitter 2 px response, median (nm) | jitter 2 px response, P90 (nm) | rank sum | cells | median `d_peri` (nm) | median `H_d` |
|---|---|---|---|---|---|---|---|---|
| `M20` (selected) | 3.058 | 0.707 | 0.000 | 21.28 | 3 | 147 | 30.63 | 0.429 |
| `M21` | 3.305 | 0.671 | 0.000 | 20.63 | 8 | 147 | 30.69 | 0.430 |
| `M22` | 4.225 | 0.318 | 0.000 | 10.64 | 7 | 147 | 30.19 | 0.257 |
| `M23` | 4.477 | 0.275 | 0.000 | 10.46 | 9 | 147 | 30.26 | 0.255 |

### Cohort with `M20`

- IM-OM fringe-centre separation d_peri (nm): median of cell medians `30.63` (cell IQR `28.97` to `32.85`), `147` cells, `10` maps, `79694` rows.
- `H_d` (relative heterogeneity of d_peri, 1.4826 MAD / median): median `0.429`.
- apparent fringe width (CTF-dominated): OM `6.09` nm, IM `6.01` nm. It describes the imaged fringe and is not a measurement of the membrane.
- Median `abs(kappa)` (1/nm): `0.00416` at 102 nm, `0.00181` at 204 nm, `0.01684` at 51 nm; rank correlation of cell medians with the 102 nm value: `0.363` (204 nm), `0.493` (51 nm) (51 / 204 nm are sensitivity checks only).
- Anomaly segments (d_peri > cell median + 3 MAD over >= 24 rows (51 nm)): `0` segments in `0` cells; median length `NA` nm.
- Contour jitter of 2 px: median response `0.000` nm, **P90 `21.28` nm**, share of jitters keeping the median within 25% `1.000`. The centre search is on whole pixels, so the median is 0 whenever more than half of the rows return to the same centre; the P90 is the size of the response on the rows that do not, and the two are read together.

### Polar against lateral (polar iff t <= 0.20 or t >= 0.80; complete cells without MS0..MS2 rows only)

Units: 96-row segments (204 nm), summarised per SearchMap first; by region `{"None": 345, "lateral": 210, "polar": 300}`.

| biomarker | polar minus lateral | map SE | min detectable (2 SE) | maps | 95% interval (map bootstrap) | beyond 2 SE |
|---|---|---|---|---|---|---|
| `H_d` | -0.00368 | 0.02039 | 0.04077 | 10 | -0.04224 to 0.03077 | false |
| `d_peri_nm` | 0.01538 | 0.79454 | 1.58908 | 10 | -1.53110 to 1.36341 | false |
| `kappa_abs_102` | 0.00003 | 0.00033 | 0.00065 | 10 | -0.00049 to 0.00069 | false |

The map SE (`se_map`) is a SearchMap-clustered standard error across maps with >= 3 polar and >= 3 lateral units. The 2-SE rule (`not_evaluable_null_primary if |effect| <= 2 * se_map`) is a dated conservative reporting convention (2026-12-16; not an originally frozen roadmap section 259-265 criterion).

`kappa@102nm` polar-vs-lateral contrast: effect `0.00003` against `2 * se_map` = `0.00065` (beyond 2 SE `false`). Rod poles physically have higher curvature than lateral walls; a null kappa@102nm polar-vs-lateral contrast is reported as a measurement/support sanity limit.

- IM-OM break co-localization: `NA_NO_EXECUTED_DETECTOR`.
- Geometry-exclusion overlap (descriptive): median Jaccard `0.200` against a shift-null mean of `0.195` over `160` cells; `16` of `160` tested cells have a diagnostic-only shift-null p `<= 0.05` (diagnostic_mode of morphometry.im_om_colocalization: no detector is qualified, so the p-values are diagnostic only and support no inference); both paths come from one coupled DP per block, so this overlap describes the exclusion rule and carries no biological reading.
- Support-bounded continuity `[C_lo, C_hi]`: `null` for every cell (OM reasons `{"no_executed_detector": 187}`); `L_min unresolved`, break count not reported.

## 2. Paired-unit repeatability census

Frozen floor and bounds: `>= 30` paired units over `>= 4` maps; `d_peri` MAE `<= 6.4` nm and P90 `<= 15.0` nm; `H_d` and `kappa@102 nm` Pearson `r >= 0.6`; polar / lateral agreement `>= 0.9`.

Registration: each arc is registered by (dx_est, dy_est) of registration.measure_withheld_landmark_residual (estimation pixels of that arc). Design: both exposures are sampled along the annotated contour of the earlier exposure and snapped independently; rows whose snapped OM positions differ by more than 2 px are not paired, and the polar / lateral label of both exposures comes from one contour, so that agreement is not an independent check.

Arcs: `76` tested, `43` pass the both-view QC. Config `M20`; `arc` is the primary unit, `cell` merges the arcs of one cell, and `block_192`, `segment_48` split arcs into pieces that are not independent (descriptive only).

| tier | unit | units | maps | MAE (nm) | P90 (nm) | `d_peri` | r `H_d` | `H_d` | r `kappa` | `kappa` | polar/lateral | status | all four pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `all_both_view_qc` | arc | 40 | 10 | 3.06 | 5.97 | `PASS` | 0.170 | `FAIL` | 0.240 | `FAIL` | 1.000 (n=1) | `UNRESOLVED_FLOOR` | false |
| `all_both_view_qc` | block_192 | 42 | 10 | 3.15 | 7.46 | `PASS` | 0.154 | `FAIL` | 0.250 | `FAIL` | 1.000 (n=1) | `UNRESOLVED_FLOOR` | false |
| `all_both_view_qc` | cell | 28 | 10 | 2.82 | 4.82 | `UNRESOLVED_FLOOR` | 0.453 | `UNRESOLVED_FLOOR` | 0.423 | `UNRESOLVED_FLOOR` | 1.000 (n=1) | `UNRESOLVED_FLOOR` | false |
| `all_both_view_qc` | segment_48 | 71 | 10 | 4.31 | 8.40 | `PASS` | 0.469 | `FAIL` | 0.325 | `FAIL` | 1.000 (n=1) | `UNRESOLVED_FLOOR` | false |
| `relaxed_le_5px` | arc | 17 | 8 | 2.82 | 4.96 | `UNRESOLVED_FLOOR` | 0.304 | `UNRESOLVED_FLOOR` | 0.489 | `UNRESOLVED_FLOOR` | 1.000 (n=1) | `UNRESOLVED_FLOOR` | false |
| `relaxed_le_5px` | block_192 | 18 | 8 | 3.14 | 6.34 | `UNRESOLVED_FLOOR` | 0.217 | `UNRESOLVED_FLOOR` | 0.467 | `UNRESOLVED_FLOOR` | 1.000 (n=1) | `UNRESOLVED_FLOOR` | false |
| `relaxed_le_5px` | cell | 15 | 8 | 2.95 | 5.23 | `UNRESOLVED_FLOOR` | 0.289 | `UNRESOLVED_FLOOR` | 0.455 | `UNRESOLVED_FLOOR` | 1.000 (n=1) | `UNRESOLVED_FLOOR` | false |
| `relaxed_le_5px` | segment_48 | 31 | 8 | 4.22 | 8.40 | `PASS` | 0.328 | `FAIL` | 0.304 | `FAIL` | 1.000 (n=1) | `UNRESOLVED_FLOOR` | false |
| `strict_le_2px` | arc | 8 | 6 | 2.89 | 6.34 | `UNRESOLVED_FLOOR` | 0.834 | `UNRESOLVED_FLOOR` | 0.490 | `UNRESOLVED_FLOOR` | NA (n=0) | `UNRESOLVED_FLOOR` | false |
| `strict_le_2px` | block_192 | 8 | 6 | 2.89 | 6.34 | `UNRESOLVED_FLOOR` | 0.834 | `UNRESOLVED_FLOOR` | 0.490 | `UNRESOLVED_FLOOR` | NA (n=0) | `UNRESOLVED_FLOOR` | false |
| `strict_le_2px` | cell | 8 | 6 | 2.89 | 6.34 | `UNRESOLVED_FLOOR` | 0.834 | `UNRESOLVED_FLOOR` | 0.490 | `UNRESOLVED_FLOOR` | NA (n=0) | `UNRESOLVED_FLOOR` | false |
| `strict_le_2px` | segment_48 | 12 | 6 | 4.40 | 6.86 | `UNRESOLVED_FLOOR` | 0.242 | `UNRESOLVED_FLOOR` | 0.351 | `UNRESOLVED_FLOOR` | NA (n=0) | `UNRESOLVED_FLOOR` | false |

Arc units of every config, tier `all_both_view_qc`:

| config | units | maps | rows paired / rows valid in both | MAE (nm) | P90 (nm) | bias F-T (nm) | r `H_d` | r `kappa` | all four pass |
|---|---|---|---|---|---|---|---|---|---|
| `M20` | 40 | 10 | 4136 / 9711 | 3.06 | 5.97 | 0.27 | 0.170 | 0.240 | false |
| `M21` | 39 | 10 | 4045 / 9743 | 3.31 | 6.47 | 0.48 | 0.097 | 0.257 | false |
| `M22` | 40 | 10 | 5344 / 10696 | 4.23 | 8.74 | -0.54 | 0.366 | 0.041 | false |
| `M23` | 40 | 10 | 5413 / 10696 | 4.48 | 10.80 | -0.47 | 0.321 | 0.081 | false |

## 3. Classical `S0` and the `G3` trigger

coupled cut DP (b = 24, search +/- 8 px) on the packed 192-row blocks; a row is covered when its block passes the M1 first-match status; reference = annotated prior contour. against the prior contour the displacement is bounded by the DP search range, so BF1 and displacement measure agreement with the annotation, not accuracy.

| record | BF1@5px | coverage | median displacement (px) | ordering error | border closures | valid | frozen launch rule | reasons |
|---|---|---|---|---|---|---|---|---|
| pooled | 0.7047 | 0.5578 | 2.000 | 0.0000 | 0 | true | true | `bf1_5px<0.75, coverage<0.70` |
| OM | 0.7304 | 0.5868 | 1.000 | 0.0000 | 0 | true | true | `bf1_5px<0.75, coverage<0.70` |
| IM | 0.6780 | 0.5288 | 2.000 | 0.0000 | 0 | true | true | `bf1_5px<0.75, coverage<0.70` |

**`g3_track_s_triggered = true`** (pooled over both membranes (frozen four-criterion launch rule)). The trigger only permits a later learned-geometry run; nothing was trained here.

### `MS4` decomposition (CPU)

Descriptive ranking of associations with abs(dp_offset) > 6 px; it does not identify a cause. The cut DP reads only the rows outside H = core (+) 24 (2 x 8 rows per block) and crosses H on a straight line, so one off-prior end segment moves the whole block.

- OM: `330` of `1017` blocks beyond 6 px (rate `0.324`); status counts `{"MS4_DP_OFFSET": 330, "OK": 687}`; equal to the M1 v3 counts: `true`; largest offset histogram `{"0": 3, "1": 70, "2": 124, "3": 119, "4": 119, "5": 126, "6": 126, "7": 128, "8": 202}`.
- IM: `398` of `1017` blocks beyond 6 px (rate `0.391`); status counts `{"MS4_DP_OFFSET": 398, "OK": 619}`; equal to the M1 v3 counts: `true`; largest offset histogram `{"0": 4, "1": 33, "2": 76, "3": 124, "4": 128, "5": 109, "6": 145, "7": 152, "8": 246}`.
- OM x IM: `{"OM_ms4__IM_ms4": 142, "OM_ms4__IM_other": 188, "OM_other__IM_ms4": 256, "OM_other__IM_other": 431}`.
- By media: MOPSglu `125/338` (`0.370`), r2a `603/1696` (`0.356`).
- By membrane: IM `398/1017` (`0.391`), OM `330/1017` (`0.324`).
- By stratum: -10um `114/298` (`0.383`), -5um `614/1736` (`0.354`).

| covariate | n | median in `MS4` | median elsewhere | AUC for `MS4` | rate by quartile (low to high) |
|---|---|---|---|---|---|
| `edge_hit_fraction` | 2034 | 0.0156 | 0.0000 | 0.808 | NA, NA, NA, 0.36 |
| `mean_abs_step` | 2034 | 0.0353 | 0.0196 | 0.759 | 0.13, 0.20, 0.32, 0.64 |
| `eta` | 2034 | 0.9998 | 0.9997 | 0.574 | 0.29, 0.33, 0.36, 0.45 |
| `flank_amplitude` | 2034 | 21.1817 | 22.3038 | 0.449 | 0.42, 0.35, 0.36, 0.30 |
| `kappa_abs` | 2034 | 0.0015 | 0.0016 | 0.469 | 0.38, 0.37, 0.36, 0.32 |
| `ms3_dist_px` | 706 | 408.2273 | 528.5512 | 0.473 | 0.42, 0.42, 0.30, 0.40 |

Covariates are ordered by `abs(AUC - 0.5)`. `edge_hit_fraction` and `mean_abs_step` are properties of the DP path itself, so their association with the exclusion is partly by construction.

## 4. Falsifiers `F1..F6` and artefact classes `A1..A5`

`855` units, `147` cells, `10` maps, `45` map pairs; `40` paired arcs for `F6`.

| check | status | reasons |
|---|---|---|
| `F1_defocus` | `not_evaluable_null_primary` | `d_peri_nm:primary_effect_within_2_map_se_of_zero`, `H_d:primary_effect_within_2_map_se_of_zero` |
| `F2_dose_snr` | `not_evaluable_null_primary` | `d_peri_nm:primary_effect_within_2_map_se_of_zero`, `H_d:primary_effect_within_2_map_se_of_zero` |
| `F3_seam_proximity` | `not_evaluable_null_primary` | `d_peri_nm:primary_effect_within_2_map_se_of_zero`, `H_d:primary_effect_within_2_map_se_of_zero` |
| `F4_polygon_offset_jitter` | `not_evaluable_null_primary` | `d_peri_nm:primary_effect_within_2_map_se_of_zero`, `H_d:primary_effect_within_2_map_se_of_zero` |
| `F5_border_proximity` | `not_evaluable_null_primary` | `d_peri_nm:primary_effect_within_2_map_se_of_zero`, `H_d:primary_effect_within_2_map_se_of_zero` |
| `F6_media_clustering` | `pass` | none |

Checks with a status other than `pass`: `F1_defocus`, `F2_dose_snr`, `F3_seam_proximity`, `F4_polygon_offset_jitter`, `F5_border_proximity`. `not_evaluable_null_primary` means that the primary effect is within 2 map-level SE of zero (the SearchMap-clustered `se_map`; a dated conservative reporting convention of 2026-12-16, not an originally frozen roadmap section 259-265 criterion), so there is nothing for the check to confirm; `unresolved` means that the evidence is missing or below the frozen floor. Neither is a `pass`.

- `F2` covariate: flank amplitude over its GLRT standard error per packed block; per row the smaller of OM and IM; per unit the median over its rows; finite on `855` of `855` units (`510` units on cells with a pole frame).
- `F4` input (`M20`, 5 jitters of 2 px; per jitter: both prior contours shifted by the morphometry.jitter_fields field, the envelope re-snapped with the selected config, then the SearchMap-level polar minus lateral effect on the 96-row units of closed cells without MS0 / MS1 / MS2 rows): `H_d` -0.01885, -0.00445, 0.00590, 0.00199, 0.00613; `d_peri_nm` -0.10747, 0.59379, -0.28127, 0.21576, -0.14078.

### Extra diagnostics (secondary; none is one of `F1..F6`)

- `acquisition_order`: `{"below_floor": false, "biomarkers": {"d_peri": {"flagged": false, "mean_drift": 1.361, "min_p": 0.002, "n_maps": 10, "n_pairs": 40, "p_value": 0.0703, "per_map_median_drift": {"20250629_005322": 1.9857, "20250629_135741": 1.4197, "20250630_014853": 3.4987, "20250630_020821": 2.0882, "20250630_025955": -2.3856, "20250630_031607": -0.0426, "20250630_040556": 3.0579, "20250630_043322": -0.8104, "20250630_200447": 0.5742, "20250630_202817": 4.224}, "positive_fraction": 0.575, "sign_p_value": 0.3368, "testable": true}}, "diagnostic_only": true, "label": "selection_biased_tune_oof", "n_maps": 10, "n_pairs": 40}`
- `curvature_coupling`: `{"biomarkers": {"H_d": {"flagged": false, "mean_r": 0.1436, "n_maps": 10, "n_units": 855, "p_value": 0.0312, "per_map_r": {"20250629_005322": 0.2484, "20250629_135741": 0.3271, "20250630_014853": 0.2451, "20250630_020821": 0.0493, "20250630_025955": -0.0245, "20250630_031607": 0.0641, "20250630_040556": -0.1094, "20250630_043322": 0.3962, "20250630_200447": 0.2399, "20250630_202817": -0.0404}, "x": "kappa_abs_102", "y": "H_d"}, "d_peri_nm": {"flagged": false, "mean_r": 0.1586, "n_maps": 10, "n_units": 855, "p_value": 0.0015, "per_map_r": {"20250629_005322": 0.1259, "20250629_135741": -0.0854, "20250630_014853": 0.0326, "20250630_020821": 0.2769, "20250630_025955": 0.2089, "20250630_031607": 0.1881, "20250630_040556": 0.1813, "20250630_043322": 0.2381, "20250630_200447": 0.2523, "20250630_202817": 0.1544}, "x": "kappa_abs_102", "y": "d_peri_nm"}}, "covariate_present": true, "diagnostic_only": true}`
- `defocus_group_shift`: `{"biomarkers": {"H_d": {"n_minority_maps": 1, "n_reference_maps": 9, "p_value": 0.1227, "reference_sd": 0.0394, "shift": 0.0717}, "d_peri_nm": {"n_minority_maps": 1, "n_reference_maps": 9, "p_value": 0.3969, "reference_sd": 2.9417, "shift": -2.7752}}, "diagnostic_only": true, "factor": "stratum", "minority": "-10um", "minority_maps": ["20250630_025955"]}`
- `medium_group_shift`: `{"biomarkers": {"H_d": {"n_minority_maps": 2, "n_reference_maps": 8, "p_value": 0.1644, "permutation": {"difference": -0.0458, "min_p": 0.0222, "n_labellings": 45, "n_maps": 10, "n_minority": 2, "p_value": 0.2}, "reference_sd": 0.0373, "shift": -0.0458}, "d_peri_nm": {"n_minority_maps": 2, "n_reference_maps": 8, "p_value": 0.0044, "permutation": {"difference": 5.0377, "min_p": 0.0222, "n_labellings": 45, "n_maps": 10, "n_minority": 2, "p_value": 0.0444}, "reference_sd": 1.5426, "shift": 5.0377}}, "diagnostic_only": true, "factor": "media", "minority": "MOPSglu", "minority_maps": ["20250630_200447", "20250630_202817"]}`
- `polar_lateral_adjusted`: `{"biomarkers": {"H_d": {"adjusted": {"effect": 0.0024, "n_maps": 10, "n_units": 510, "se": 0.0172}, "adjustment_rule": {"evaluable": false, "n_maps_primary": 10, "n_maps_restricted": 10, "ok": null, "primary": 0.005, "rel_change": null, "restricted": 0.0024, "same_sign": null}, "raw": {"effect": 0.005, "evaluable": false, "n_maps": 10, "n_units": 510, "se": 0.0176}}, "d_peri_nm": {"adjusted": {"effect": 0.304, "n_maps": 10, "n_units": 510, "se": 0.5068}, "adjustment_rule": {"evaluable": false, "n_maps_primary": 10, "n_maps_restricted": 10, "ok": null, "primary": -0.0217, "rel_change": null, "restricted": 0.304, "same_sign": null}, "raw": {"effect": -0.0217, "evaluable": false, "n_maps": 10, "n_units": 510, "se": 0.5123}}}, "covariates": ["kappa_abs_102", "d_seam_px", "d_edge_px", "d_quadrant_px"], "diagnostic_only": true}`
- `seam_border_distance_associations`: `{"biomarkers": {"H_d": {"d_edge_px": {"flagged": false, "mean_r": 0.0335, "n_maps": 10, "n_units": 855, "p_value": 0.3958, "per_map_r": "<10 keys>", "x": "d_edge_px", "y": "H_d"}, "d_quadrant_px": {"flagged": false, "mean_r": -0.0834, "n_maps": 10, "n_units": 855, "p_value": 0.0479, "per_map_r": "<10 keys>", "x": "d_quadrant_px", "y": "H_d"}, "d_seam_px": {"flagged": false, "mean_r": -0.0189, "n_maps": 10, "n_units": 855, "p_value": 0.6494, "per_map_r": "<10 keys>", "x": "d_seam_px", "y": "H_d"}}, "d_peri_nm": {"d_edge_px": {"flagged": false, "mean_r": -0.0437, "n_maps": 10, "n_units": 855, "p_value": 0.4138, "per_map_r": "<10 keys>", "x": "d_edge_px", "y": "d_peri_nm"}, "d_quadrant_px": {"flagged": false, "mean_r": 0.1162, "n_maps": 10, "n_units": 855, "p_value": 0.0114, "per_map_r": "<10 keys>", "x": "d_quadrant_px", "y": "d_peri_nm"}, "d_seam_px": {"flagged": false, "mean_r": -0.0516, "n_maps": 10, "n_units": 855, "p_value": 0.2546, "per_map_r": "<10 keys>", "x": "d_seam_px", "y": "d_peri_nm"}}}, "diagnostic_only": true, "distances": ["d_seam_px", "d_edge_px", "d_quadrant_px"]}`

Artefact classes (geometry-only: no detector was executed (both membranes retired at G1a in M1), so only A1, A2 and A5 can be populated): `4198` records, `547022` membrane rows, exhaustive `true`.

| class | records | rows | row share | colour | marker | exemplar |
|---|---|---|---|---|---|---|
| `A1_tiling_border` | 1028 | 76272 | 0.139 | `#E69F00` | square | `20250629_005322:Tile_29481199_2_c207_0|IM|1347` |
| `A2_segmentation` | 913 | 160992 | 0.294 | `#CC79A7` | diamond | `20250629_005322:Tile_29481199_2_c207_0|IM|801` |
| `A3_unconfirmed_single_view` | 0 | 0 | 0.000 | `#56B4E9` | triangle_up | none |
| `A4_replicated_candidate` | 0 | 0 | 0.000 | `#009E73` | circle | none |
| `A5_unresolved` | 2257 | 309758 | 0.566 | `#999999` | x | `20250629_005322:Tile_29481199_2_c207_0|IM|225` |

## Outputs

- `m3_morph_summary.json`, `run_record.json`, `NOTES.md`, `figures_data/fig3b_dperi_track.json`, `figures_data/fig3c_curvature_polar.json` (figure cell `20250630_014853:Tile_30522562_41_c89_0`, split tag `tune_oof (selection-biased)`).

## Limits of these numbers

- Tune maps only, and the `E2` method was selected on the same pairs: every value is selection-biased.
- Paired repeatability uses one annotated contour for both exposures; it measures how the fringe-centre search repeats between exposures, not how an independent annotation would.
- The `S0` reference is the annotated prior contour, so `BF1` and displacement are agreement measures.
- No detector was executed: break counts, `L_min` and the continuity bounds stay unresolved.
- The falsifier statuses are checks for confounds; a `pass` does not establish a biological effect.
