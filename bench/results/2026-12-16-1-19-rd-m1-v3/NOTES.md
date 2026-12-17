# M1 exploration, third run (`v3`): tune `dev_fold 0-1`, 10 SearchMaps

**Every number below is `selection_biased_tune_oof` (split: tune, `dev_fold 0-1`; locked and sealed SearchMaps never opened).**
Source: `m1_summary.json` (schema `tb_1_19_m1_summary_v2`) in this folder unless another file is named. Numbers are
copied from the run output by a script; ratios are exact counts.

## Headline

`G1` reaches Rule 4 and routes **`SKIPP`**: Rule 1 `PASS`, Rule 2 `PASS`, Rule 3 **`FAILED`**
on measured withheld landmarks (single view only from there on), `G1a` retires both membranes
(`D_OM(192) = 1.949`, `D_IM(192) = 1.842`, limit `2.58`).
`claim_floor = "L2"`, `classical_floor_preserved = true`,
`glrt_retuning_allowed = false`. No frozen threshold was changed and the GLRT was not retuned.

## Run

- Command (repo root; `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
  NUMBA_CACHE_DIR=/tmp/numba_cache_1_19_rd`):
  `python scripts/tb_1_19_explore.py --stage m1 --data-root data/challenges_2026/1.19 --out bench/results/2026-12-16-1-19-rd-m1-v3 --workers 16 --seed 119`
- `git_head` at run time: `01e10c35434de68fe29e3744eef8c27968d55584`. Working tree state of the pinned code
  (`run_record.json: code_git_status`): `M src/mic_agent/tilebac_1_19/geometry.py`, `M src/mic_agent/tilebac_1_19/glrt.py`, `M src/mic_agent/tilebac_1_19/registration.py`, `?? scripts/tb_1_19_explore.py`. The exact bytes
  are pinned by `run_record.json: code_sha256` (7 files).
- `wall_s = 179.0`, `workers = 16` (`forkserver`, 1 thread per worker), seed `119`,
  **`0 GPU-h`**. Exit code `0`. The folder did not exist before the run.
- Read: `141` annotated tiles, `187` cells built (M0 census: `187` cells,
  `169` with a block, `1017` packed blocks, `224767` eligible rows).
- Outputs: `m1_summary.json`, `run_record.json`, `exploration_ledger.jsonl`, `exploration_ledger_export.jsonl`
  (15 rows), `figures_data/` (5 files). All 8 `outputs_sha256` entries re-hash to the files on
  disk. **`0` `.lock` files** in this folder.
- `TUNE_ONLY` self-test (`run_record.json: firewall_selftest`): mode `TUNE_ONLY`, `locked = true`,
  **5/5 probes `DENIED`** (`downgrade_mode`, `listdir_sealed_partition`, `open_locked_searchmap`, `open_sealed_searchmap`, `stat_sealed_partition`).

### Earlier M1 folders (kept untouched, `B-10`)

- `bench/results/2026-12-16-1-19-rd-m1/`: superseded, `INVALID_EVALUATOR` (leave-window-out clutter leak before the fix).
- `bench/results/2026-12-16-1-19-rd-m1-r2/`: stopped at Rule 1, coordinate round trip `0.528 px` against `<= 0.5 px`.

Both folders (20 files) were hashed before and after this work and are byte-identical. Nothing of them is reused
here.

## Ordered `G1` Rules 1-4 (`m1_summary.json: ordered_rules`, verdicts from `glrt.evaluate_g1_g1a`)

**Rule 1.** "Integrity: coordinate round-trip <= 0.5 px, 0 SearchMap/overlap leaks, 0 border chords, LWO invariance bit-identical; else INVALID_EVALUATOR"
- Measured: `coordinate_roundtrip_max_px = 4.547e-13` (limit `<= 0.50 px`; 1306 surviving
  blocks, every row), `searchmap_leaks = 0`, `overlap_leaks = 0`, `border_chords = 0`,
  LWO invariance `5224` checks, `0` not bit-identical (6530 DP re-runs on injected pixels,
  0 differing).
- Verdict: **`PASS`**

**Rule 2.** "Geometry retention: >= 50% of eligible annotated arc length retained (both membranes); else GREP"
- Measured: OM `58.68%` (131904/224767 rows), IM `52.88%`
  (118848/224767 rows); limit `>= 50%`.
- Verdict: **`PASS`** (IM clears the limit by 2.88 percentage points).

**Rule 3.** "Registration: withheld-landmark residual median <= 2 px (P90 <= 5 px), >= 30 paired arcs over >= 4 tune maps; on failure continue single-view only (fusion/IUT disabled)"
- Measured (withheld landmarks, `43` arcs over `10` tune maps, 81 landmarks): median
  `6.06 px` (`12.9 nm`; limit `<= 2 px`), P90 `14.34 px` (`30.5 nm`; limit `<= 5 px`).
- Checks: `median_le_2px = False`, `p90_le_5px = False`, `n_arcs_ge_30 = True`, `n_maps_ge_4 = True`.
- Verdict: **`FAILED: SINGLE_VIEW_DIAGNOSTIC`** (gate status `FAILED`). Fusion and IUT stay off; `D_m` is single view.

**Rule 4.** "G1a per membrane on D_m(L) = max(d'_single, d'_fused) (single only if rule 3 failed): D_m(192) < 2.58 -> RETIRED_G1A; elif D_m(96) < 2.58 -> M2_COARSE; elif D_m(192) < 3.28 -> M2_MARGINAL; else M2_FULL; both retired -> SKIPP, else M2_PROCEED"
- Measured (`analytic theta_flank / SE (single view)`):

| membrane | `D_m(96)` | `D_m(144)` (reported only) | `D_m(192)` | status |
|---|---|---|---|---|
| OM | 0.818 | 1.162 | 1.949 | `RETIRED_G1A` |
| IM | 0.628 | 0.918 | 1.842 | `RETIRED_G1A` |

- Verdict: **`SKIPP`** (`failed = ["rule4:IM:D_192", "rule4:OM:D_192"]`).
- Analytic against Monte-Carlo synthetic sanity (`+/- 10%`, reported only, `gating = false`):
  `within_10pct_by_g1a_rows = {"144": true, "192": true, "96": true}`.

| synthetic case | baseline rows outside H | analytic `d'` (median) | empirical `d'` | analytic / empirical - 1 | within 10% |
|---|---|---|---|---|---|
| 96 | 112 | 3.002 | 2.985 | +0.6% | True |
| 144 | 64 | 2.778 | 2.778 | -0.0% | True |
| 192 | 16 | 1.670 | 1.635 | +2.2% | True |
| 192_long_baseline | 208 | 4.170 | 4.117 | +1.3% | True |

Synthetic blocks: stationary noise (`rho_s = 0.5`, `rho_u = 0.55`), CTF kernel at one amplitude, complete break,
2000 blocks per arm, seed `[119, 1904]`. The analytic score is a **model-dependent diagnostic limit**: it is
accurate when its noise model holds (table above) and is not an observed detection rate.

## Survival and `n_c`

| membrane | packed blocks (M0) | surviving | dropped `MS4_DP_OFFSET` | `n_c` cells | `n_c` vs 99 | retention of 169 | maps |
|---|---|---|---|---|---|---|---|
| OM | 1017 | 687 | 330 | 161 | >= 99 | 161/169 = 95.27% | 10 |
| IM | 1017 | 619 | 398 | 160 | >= 99 | 160/169 = 94.67% | 10 |

The only block-level attrition reason that occurred is `MS4_DP_OFFSET`. Clutter acts per window: OM
178 windows on 51 blocks, IM 135 windows on 49 blocks; all surviving blocks keep `28` scan
candidates.

## Medium x defocus (cells / blocks / maps)

| stratum | OM | IM |
|---|---|---|
| MOPSglu x -10um | 0 / 0 / 0 | 0 / 0 / 0 |
| MOPSglu x -5um | 28 / 118 / 2 | 27 / 95 / 2 |
| r2a x -10um | 23 / 100 / 1 | 23 / 84 / 1 |
| r2a x -5um | 110 / 469 / 7 | 110 / 440 / 7 |

`MOPSglu x -10um` is empty and `r2a x -10um` rests on one map: medium and defocus cannot be separated on this split.

## Registration QC on withheld landmarks (`fig4b`)

Definition (`registration.WITHHELD_RESIDUAL_DEFINITION`): per overlap arc: |(dx, dy) of an independent local phase correlation on a withheld landmark patch (32 arc rows, +/- 48 px band) minus (dx_est, dy_est) estimated by phase correlation on the estimation pixels only|; estimation and withheld pixels are disjoint in both views and at least 24 px apart; an arc with several landmarks reports the median over its landmarks; no landmark is dropped for a low correlation peak.

| quantity | value |
|---|---|
| overlap pairs (tune) | 1560 |
| arcs `>= 96` rows tested | 76 |
| arcs passing the both-view QC | 43 |
| QC reject reasons | `LOW_PEAK_SNR` 1, `MF02_NAN_FRACTION` 20, `MF02_VALID_ROWS` 2, `NCC_NOT_RETAINED` 10 |
| arcs measured / not measurable | 43 / 0 |
| landmarks measured | 81 (estimation and withheld regions disjoint on every arc: True) |
| maps with a measured arc | 10 |
| residual P05 / P25 / median / P75 / P95 (px) | 1.17 / 2.77 / 6.06 / 10.15 / 14.99 |
| median / P90 (px) | 6.06 / 14.34 |
| median / P90 (nm) | 12.9 / 30.5 |
| arcs with residual `<= 2 px` | 9/43 (on 6 maps) |
| of these, `>= 256` rows | 0 |
| replicated packed blocks / cells on those arcs | 0 / 0 (floors 100 / 99) |
| Rule 3 | `FAILED` |

- `figures_data/fig4b_reg_qc.json`: `status = "MEASURED_WITHHELD_LANDMARKS"`, `withheld_landmarks_measured = true`,
  `paired_exposure_images_included = false`, one row per tested arc with its landmarks and residual components.
- The refined-minus-prior translation of the same 43 arcs (median `2.70 px`) is reported as
  `prior_delta_px_not_rule3` and plays no part in Rule 3.
- Not diagnosed: whether the large residuals are local misregistration of the two exposures or the precision limit
  of a 32-row landmark patch at this signal level. Each landmark is located within `+/- 8 px`, so a patch without
  common signal lands at a noise position and raises the residual by design. Rule 3 is `FAILED` as measured in
  either case.
- Consequence: paired morphometry is not eligible (`paired_morphometry_eligible = false`), no fused `d'` was computed
  (`fused_d_prime_supplied = false`), replicated break blocks remain `UNRESOLVED`.

## Frozen `N_final` (single view only)

`n_final.primary_mode_for_m2 = "single_view"`, `single_view.status = "FROZEN_AT_M1"`. `fused_T_F` and `IUT`:
`frozen = false`, `status = "UNRESOLVED"`, `N_sham = null`, `N_inj = null`.

| scope | OM `n_c` / `N_intact` = `N_sham` = `N_inj(L)` | IM `n_c` / `N_intact` = `N_sham` = `N_inj(L)` | maps |
|---|---|---|---|
| pooled | 161 / 687 | 160 / 619 | 10 |
| `G[0]` | 34 / 136 | 33 / 130 | 2 |
| `G[1]` | 29 / 129 | 29 / 100 | 2 |
| `G[2]` | 33 / 148 | 33 / 128 | 2 |
| `G[3]` | 37 / 164 | 35 / 144 | 2 |
| `G[4]` | 28 / 110 | 30 / 117 | 2 |

`N_inj(L)` is the same count for every `L` in `24 / 48 / 96 / 144 / 192` rows (no injection was dropped).

## GLRT, `G[k+1]` 2-map out-of-fold CV

Fold `k` evaluates `G[k]` against a threshold calibrated on the two maps of `G[(k+1) % 5]` only, one seeded block
per calibration cell. Every fold has `n_c < 99` calibration cells, so the 1% rank does not exist there: the
threshold is the largest calibration score and every fold is `observed_screen_only`.

| fold | eval maps | calibration `n_c` (OM / IM) | `alpha_min = 1/(n_c+1)` (OM / IM) | threshold (OM / IM) | eval blocks (OM / IM) |
|---|---|---|---|---|---|
| 0 | 20250629_005322, 20250630_200447 | 29 / 29 | 0.033 / 0.033 | 5.572 / 5.021 | 136 / 130 |
| 1 | 20250630_043322, 20250630_202817 | 33 / 33 | 0.029 / 0.029 | 4.467 / 4.025 | 129 / 100 |
| 2 | 20250630_020821, 20250630_025955 | 37 / 35 | 0.026 / 0.028 | 4.997 / 4.103 | 148 / 128 |
| 3 | 20250630_014853, 20250630_031607 | 28 / 30 | 0.034 / 0.032 | 5.248 / 4.965 | 164 / 144 |
| 4 | 20250629_135741, 20250630_040556 | 34 / 33 | 0.029 / 0.029 | 4.372 / 4.443 | 110 / 117 |

Out-of-fold totals (exact counts; `S(L)` = spliced blocks above the fold threshold):

| quantity | OM | IM |
|---|---|---|
| presumed-intact alert rate (observed, cell-clustered) | 9/687 | 10/619 |
| splice-control (row-reversed 96-row window) alert rate | 11/687 | 8/619 |
| `S(24)`; AUC; empirical `d'` | 10/687; 0.530; 0.095 | 13/619; 0.526; 0.088 |
| `S(48)`; AUC; empirical `d'` | 16/687; 0.564; 0.213 | 13/619; 0.547; 0.160 |
| `S(96)`; AUC; empirical `d'` | 36/687; 0.607; 0.392 | 21/619; 0.583; 0.291 |
| `S(144)`; AUC; empirical `d'` | 57/687; 0.662; 0.595 | 42/619; 0.647; 0.540 |
| `S(192)`; AUC; empirical `d'` | 194/687; 0.838; 1.325 | 210/619; 0.855; 1.416 |
| sensitivity reading, threshold on all calibration blocks: presumed-intact alerts; `S(192)` | 3/687; 0.156 | 4/619; 0.234 |

### 10-map pooled cross-check (not out-of-fold: the same cells calibrate and evaluate)

| quantity | OM | IM |
|---|---|---|
| `n_c`; rank of the 1% threshold | 161; 161 | 160; 160 |
| threshold | 8.075 | 5.021 |
| evaluated blocks | 526 | 459 |
| presumed-intact alert rate | 0.0000 | 0.0022 |
| `S(96)` / `S(144)` / `S(192)` | 0.002 / 0.000 / 0.017 | 0.009 / 0.026 / 0.231 |

With `99 <= n_c <= 198` the rank `ceil((n_c + 1) * 0.99)` equals `n_c`: the pooled 1% threshold is the single
largest calibration score (a rank below the maximum needs `n_c >= 199`). One extreme OM block sets `8.075` and
`S_OM(192)` drops to `0.017`; this is a property of the rank, not of the detector.

### Un-injected behaviour

| quantity | OM | IM |
|---|---|---|
| scan `T` median (P05 .. P95) | 2.327 (1.227 .. 4.025) | 2.214 (1.266 .. 3.647) |
| share of blocks with scan `T > 2.326` (nominal one-sided 1% point of one window) | 0.501 | 0.431 |
| `rho_s` / `rho_u` lag-1 medians | 0.503 / 0.555 | 0.517 / 0.571 |
| scan maximum won by 24 / 48 / 96 / 192 rows | 236 / 87 / 104 / 260 | 196 / 58 / 66 / 299 |

The maximum over 28 windows is not a unit normal: a fixed nominal cut cannot be used as an alert threshold, which
is why thresholds come from calibration cells only.

## Matched `E0` baselines (one trial set per membrane and `L`)

`trial_parity = true` for both membranes: start row, injected pixels, cut-DP path and calibration cells are
identical for the GLRT and the seven baselines (OM 687 blocks, IM 619; no block or trial dropped). Each
method is read at its own `G[k+1]` threshold, so `S` must be read together with that method's presumed-intact
alert count.

**OM**

| method | AUC 96 | AUC 144 | AUC 192 | `d'` 192 | `S(192)` | presumed-intact alerts |
|---|---|---|---|---|---|---|
| `GLRT` | 0.607 | 0.662 | 0.838 | 1.325 | 194/687 | 9/687 |
| `P00_legacy_5px_snr` | 0.554 | 0.568 | 0.658 | 0.586 | 73/687 | 10/687 |
| `P01_ridge_untuned` | 0.630 | 0.654 | 0.744 | 0.937 | 253/687 | 38/687 |
| `P02_frozen_v1_raw_ncc` | 0.608 | 0.623 | 0.694 | 0.648 | 97/687 | 9/687 |
| `P03_detrended_local_contrast` | 0.613 | 0.628 | 0.685 | 0.647 | 190/687 | 30/687 |
| `S00_raw_open_polygon` | 0.585 | 0.589 | 0.561 | 0.121 | 56/687 | 14/687 |
| `S01_ridge_snap` | 0.552 | 0.564 | 0.573 | 0.234 | 38/687 | 13/687 |
| `S02_coupled_dp_b24` | 0.649 | 0.716 | 0.897 | 1.680 | 339/687 | 27/687 |

**IM**

| method | AUC 96 | AUC 144 | AUC 192 | `d'` 192 | `S(192)` | presumed-intact alerts |
|---|---|---|---|---|---|---|
| `GLRT` | 0.583 | 0.647 | 0.855 | 1.416 | 210/619 | 10/619 |
| `P00_legacy_5px_snr` | 0.526 | 0.539 | 0.634 | 0.491 | 81/619 | 27/619 |
| `P01_ridge_untuned` | 0.573 | 0.591 | 0.706 | 0.750 | 160/619 | 21/619 |
| `P02_frozen_v1_raw_ncc` | 0.541 | 0.541 | 0.581 | 0.231 | 57/619 | 17/619 |
| `P03_detrended_local_contrast` | 0.574 | 0.583 | 0.655 | 0.539 | 93/619 | 12/619 |
| `S00_raw_open_polygon` | 0.517 | 0.496 | 0.447 | -0.207 | 67/619 | 33/619 |
| `S01_ridge_snap` | 0.547 | 0.556 | 0.559 | 0.161 | 57/619 | 19/619 |
| `S02_coupled_dp_b24` | 0.612 | 0.688 | 0.908 | 1.740 | 294/619 | 27/619 |

`S02_coupled_dp_b24` has the highest AUC at 192 rows on both membranes and the GLRT is second; `S02` also alerts
on more presumed-intact blocks at its own threshold (table). At 96 rows no method exceeds AUC 0.65.

### Paired within-block comparison at 192 rows (`physics_diagnostics.*.s02_vs_glrt.variants`)

`ratio` = blocks whose spliced score exceeds the un-spliced score of the same block; paired AUC = `(k + ties/2)/n`.

| variant (whitening; partner projected; LWO clutter rows; kernel) | OM AUC scan / fixed | OM paired scan / fixed | IM AUC scan / fixed | IM paired scan / fixed |
|---|---|---|---|---|
| `glrt` (sigma_s_x_sigma_u; True; True; CTF) | 0.838 / 0.821 | 664/687 / 683/687 | 0.855 / 0.826 | 597/619 / 616/619 |
| `glrt_empirical_kernel` (sigma_s_x_sigma_u; True; True; empirical LOO) | 0.695 / 0.684 | 564/678 / 586/678 | 0.599 / 0.575 | 416/610 / 417/610 |
| `s02_as_run` (none; False; False; CTF) | 0.897 / 0.889 | 680/687 / 687/687 | 0.908 / 0.885 | 618/619 / 619/619 |
| `s02_empirical_kernel` (none; False; False; empirical LOO) | 0.683 / 0.695 | 565/678 / 601/678 | 0.587 / 0.581 | 405/610 / 413/610 |
| `unwhitened_no_partner` (none; False; True; CTF) | 0.897 / 0.889 | 680/687 / 687/687 | 0.908 / 0.885 | 619/619 / 619/619 |
| `unwhitened_partner` (none; True; True; CTF) | 0.897 / 0.890 | 680/687 / 687/687 | 0.911 / 0.889 | 618/619 / 619/619 |
| `whitened_no_partner` (sigma_s_x_sigma_u; False; True; CTF) | 0.838 / 0.821 | 665/687 / 683/687 | 0.855 / 0.826 | 597/619 / 616/619 |

Consistency: the `glrt` variant reproduces the scan `T` and `s02_as_run` reproduces the `E0` score exactly (max
absolute difference `0.0` on both membranes).

## `physics_diagnostics` (reported only: `gating = false`, `glrt_retuned = false`)

### `MF-02` density-step retention `|v - 1|` (shared by the GLRT and `S02_coupled_dp_b24`)

`v` = density-step coefficient of the mean profile of the splice rows after the splice / before it; limit
`|v - 1| <= 0.15`, NaN `<= 10%`. Both methods score the same spliced pixels of the same rectified ribbon, so one `v`
describes both.

| splice rows | OM median `v` | OM `|v - 1|` | OM status | IM median `v` | IM `|v - 1|` | IM status |
|---|---|---|---|---|---|---|
| 96 | 0.304 | 0.696 | `UNRESOLVED` | 0.863 | 0.137 | `PASS` |
| 144 | 0.396 | 0.604 | `UNRESOLVED` | 0.816 | 0.184 | `UNRESOLVED` |
| 192 | 0.431 | 0.569 | `UNRESOLVED` | 0.759 | 0.241 | `UNRESOLVED` |
| pooled | 0.361 | 0.639 | `UNRESOLVED` | 0.819 | 0.181 | `UNRESOLVED` |

NaN fraction `0` everywhere (2061 OM and 1857 IM splices). Pooled status: OM `UNRESOLVED`, IM `UNRESOLVED`.
The splice removes most of the OM density step and part of the IM step along with the fringe, so the synthetic
splice is easier to detect than a loss of the fringe alone would be. Every `S(L)`, AUC and `d'` above for the GLRT
and for `S02` is therefore an optimistic reading of the splice, not a sensitivity to real discontinuities.

### Why `D_m` jumps from 96 to 192 rows

| quantity | OM | IM |
|---|---|---|
| `D_m(192) / D_m(96)` (ratio of medians; `sqrt(2) = 1.414`) | 2.381 | 2.932 |
| median of per-block ratios | 2.156 | 2.808 |
| baseline rows outside H, 96 / 144 / 192 | 112 / 64 / 16 | 112 / 64 / 16 |
| `theta_flank` median, 96 / 144 / 192 | 5.70 / 8.60 / 22.62 | 4.63 / 7.39 / 21.97 |
| SE median, 96 / 144 / 192 | 7.02 / 7.53 / 11.42 | 7.28 / 7.75 / 11.44 |
| SE(192) / SE(96): measured; expected from row counts at equal noise | 1.628; 1.871 | 1.572; 1.871 |
| un-injected fixed-window `T` mean, 24 / 48 / 96 / 144 / 192 | 0.31 / 0.33 / 0.56 / 0.89 / 1.84 | 0.22 / 0.29 / 0.45 / 0.87 / 1.90 |

- The jump is in the numerator. `theta_flank` at 192 rows is 3.97x (OM) and 4.75x (IM) its 96-row value, while the
  SE grows by 1.63x and 1.57x. A stationary membrane gives the same `theta_flank` at every `L`, and the clean
  synthetic check gives a *smaller* analytic `d'` at 192 rows than at 96 (1.67 against 3.00) because only 16
  baseline rows remain.
- At 192 rows the baseline is the 2 x 8 rows at the two ends of the block, and the un-injected fixed-window `T`
  mean rises with `L` to 1.84 (OM) and 1.90 (IM) instead of staying near `0`. The fringe amplitude
  estimated on rows outside H is therefore systematically larger than the amplitude inside the window on intact
  membrane. This matches a ridge-following path that is free outside H and held inside it, but that cause was not
  isolated by an experiment here.
- So `D_m(192)` is the less trustworthy of the two gate columns, and it is the one that comes closest to `2.58`. It
  still fails the limit on both membranes; the retirement does not depend on this caveat.

### Why analytic and empirical `d'` diverge on real blocks

| `L` | OM analytic `D_m` | OM empirical `d'` (fixed window) | OM analytic / empirical - 1 | IM analytic `D_m` | IM empirical `d'` (fixed window) | IM analytic / empirical - 1 |
|---|---|---|---|---|---|---|
| 96 | 0.818 | 0.531 | +54% | 0.628 | 0.452 | +39% |
| 144 | 1.162 | 0.707 | +64% | 0.918 | 0.681 | +35% |
| 192 | 1.949 | 1.269 | +54% | 1.842 | 1.313 | +40% |

- On clean synthetic blocks the two agree within `+/- 10%` at every `G1a` row count (largest deviation 2.2%), so the
  formula and its implementation are consistent with each other.
- On real blocks the analytic score is 35% to 64% above the empirical one. Measured departures from the model:
  the un-injected `T` is not centred at `0` (table above), its variance is not `1` (OM 1.36 / 1.28 / 1.05, IM
  0.84 / 0.86 / 0.90 at 96 / 144 / 192 rows), and the splice is not a complete break of the fitted profile (`MF-02`).
  Block-to-block spread of the analytic score is wide (IQR at 192 rows: OM 1.19, IM 1.15).
- The scan `d'` out of fold at 192 rows (OM 1.325, IM 1.416) is lower than the analytic value too. The analytic `D_m` is
  an upper, model-dependent diagnostic limit on these data; the empirical values are lower and do not rescue `G1a`.

### `S02_coupled_dp_b24` against the GLRT at 192 rows

- Matched AUC: OM `S02` 0.897 against GLRT 0.838; IM 0.908 against 0.855.
- The whitening switch carries the whole difference. Both un-whitened variants reproduce the `S02` AUC
  (OM 0.897 / 0.897, IM 0.911 / 0.908); the whitened variant without partner projection reproduces the
  GLRT (OM 0.838, IM 0.855). Projecting the partner columns and the leave-window-out clutter rows change the AUC
  by at most 0.002.
- Paired, the two are close: GLRT 683/687 (OM) and 616/619 (IM) with the fixed window, `S02` 687/687 and
  619/619. Nearly every block scores higher after the splice with either method; the unpaired AUC is limited
  by block-to-block spread of the un-injected score, which whitening widens here (un-injected fixed-window variance
  OM 1.05 against 0.94, IM 0.90 against 0.77).
- Replacing the CTF kernel by an empirical leave-one-block-out kernel lowers both methods (OM AUC 0.695 / 0.683,
  IM 0.599 / 0.587; 678 and 610 blocks), so the CTF kernel is not what holds the GLRT back.
- The GLRT is not changed in response (`glrt_retuning_allowed = false`). `S02` is a baseline with a higher
  presumed-intact alert count at its own threshold (OM 27/687 against 9/687; IM 27/619 against 10/619), and both
  share the unresolved `MF-02` splice.

## Power ceilings

- **`G1a`**: `D_m(192)` is 1.949 (OM) and 1.842 (IM) against `2.58`; 25.6% (OM) and 22.1% (IM) of blocks
  reach `2.58` at 192 rows, 1.7% and 0.2% at 96 rows. Single-view detection of discontinuities up to
  192 rows (408 nm) is not supported on this split; `L_min` is unresolved, and nothing is claimed below the `L2`
  floor.
- **Alert-rate resolution**: out of fold, calibration has 28 to 37 cells per fold, so the smallest resolvable
  level is `alpha_min` = 0.026 to 0.034; a 1% level is not resolvable in any fold. The observed
  presumed-intact alert rates (9/687 OM, 10/619 IM) are cell-clustered counts, not calibrated rates.
- **Pooled**: `n_c` = 161 / 160 clears 99, but the 1% threshold is then the largest of the calibration scores
  and one block decides it.
- **Best observed splice reading**: out of fold at 192 rows the GLRT flags 194/687 (OM) and 210/619 (IM) splices,
  `S02` 339/687 and 294/619; at 96 rows the GLRT flags 36/687 and 21/619. These are optimistic
  because of `MF-02`.
- **Replicated modes**: 9 arcs with a withheld residual `<= 2 px`, none of `>= 256` rows, `0` packed replicated
  blocks against a floor of 100. Fusion and IUT have no denominator on the tune split.
- **Strata**: no `MOPSglu x -10um` block; `r2a x -10um` from one map.

## Open items

1. Withheld-landmark residuals fail Rule 3 by a wide margin; local misregistration and landmark-patch precision
   are not separated (see the registration section).
2. `MF-02` is `UNRESOLVED` on both membranes (OM far outside the tolerance): the splice does not keep the density
   step.
3. The numerator bias of `D_m(192)` (rows outside H against rows inside) is observed, not explained by an
   experiment.
4. Figure inputs in `figures_data/` are intermediate panel inputs, not finished panels; `fig4b` holds no image
   pair.
