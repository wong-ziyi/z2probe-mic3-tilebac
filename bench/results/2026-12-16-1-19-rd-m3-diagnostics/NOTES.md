# RD19-M3 step 2B: M3 diagnostics (tune maps, descriptive, non-gating)

Label `selection_biased_tune_oof`, split tag `tune_oof (selection-biased)`, `0.0` GPU-h, `gating = False`. Smoke run: `False`. Maps scanned: `10`; matched `R1` eval maps: `20250629_005322, 20250630_043322, 20250630_200447, 20250630_202817`.

Command: `python scripts/tb_1_19_m3_diagnostics.py --out bench/results/2026-12-16-1-19-rd-m3-diagnostics --morph-summary bench/results/2026-12-16-1-19-rd-m3-morph-v2/m3_morph_summary.json --workers 16 --seed 119`

Firewall `TUNE_ONLY`, locked `True`, all probes denied `True`. Workers `16` (forkserver, 1 thread each), wall `50.6` s, CPU `1.1` min.

## 1. Matched-fold `S0` parity (`s0_matched_fold_parity`)

Status `TRACK_S_CLOSED_R1_HEURISTIC_PRUNED`. prior-corridor S0 vs whole-tile S1 is not like-for-like; S10 and S11 not admitted at R1 (0.425 GPU-h incl. profiling, 1 seed, 4 maps), S12/Detectron2/StructN2V not_run.

Reference kind `prior_contour_eligible_rows`. S0 predicts only inside the corridor of the annotated prior contour (precision is near 1 by construction, the displacement is bounded by the DP search range); the learned arms trace whole tiles and are charged every false-positive point near a cell. The matched maps remove the map-mix difference, not this one.

| scope | stratum | BF1@5px | coverage | median disp (px) | ordering error | border closures | precision | recall |
|---|---|---|---|---|---|---|---|---|
| `S0` 20250629_005322 | IM | 0.7093 | 0.5584 | 2.00 | 0.0000 | 0 | 0.9765 | 0.5569 |
| `S0` 20250629_005322 | OM | 0.7287 | 0.5874 | 2.00 | 0.0000 | 0 | 0.9743 | 0.5820 |
| `S0` 20250629_005322 | pooled | 0.7191 | 0.5729 | 2.00 | 0.0000 | 0 | 0.9754 | 0.5694 |
| `S0` 20250630_043322 | IM | 0.6977 | 0.5378 | 1.00 | 0.0000 | 0 | 0.9827 | 0.5409 |
| `S0` 20250630_043322 | OM | 0.7408 | 0.6119 | 2.00 | 0.0000 | 0 | 0.9658 | 0.6008 |
| `S0` 20250630_043322 | pooled | 0.7197 | 0.5749 | 2.00 | 0.0000 | 0 | 0.9737 | 0.5709 |
| `S0` 20250630_200447 | IM | 0.6997 | 0.5405 | 2.00 | 0.0000 | 0 | 0.9818 | 0.5435 |
| `S0` 20250630_200447 | OM | 0.7216 | 0.5609 | 2.00 | 0.0000 | 0 | 0.9908 | 0.5675 |
| `S0` 20250630_200447 | pooled | 0.7107 | 0.5507 | 2.00 | 0.0000 | 0 | 0.9864 | 0.5555 |
| `S0` 20250630_202817 | IM | 0.5883 | 0.4393 | 2.00 | 0.0000 | 0 | 0.9473 | 0.4266 |
| `S0` 20250630_202817 | OM | 0.7917 | 0.6589 | 1.00 | 0.0000 | 0 | 0.9870 | 0.6609 |
| `S0` 20250630_202817 | pooled | 0.6971 | 0.5491 | 1.00 | 0.0000 | 0 | 0.9711 | 0.5437 |
| `S0` SearchMap-macro | IM | 0.6737 | 0.5190 | 1.75 | 0.0000 | 0.0 | 0.9721 | 0.5170 |
| `S0` SearchMap-macro | OM | 0.7457 | 0.6048 | 1.75 | 0.0000 | 0.0 | 0.9795 | 0.6028 |
| `S0` SearchMap-macro | pooled | 0.7117 | 0.5619 | 1.75 | 0.0000 | 0.0 | 0.9767 | 0.5599 |
| `S0` pooled | IM | 0.6794 | 0.5234 | 2.00 | 0.0000 | 0 | 0.9740 | 0.5216 |
| `S0` pooled | OM | 0.7443 | 0.6031 | 2.00 | 0.0000 | 0 | 0.9786 | 0.6005 |
| `S0` pooled | pooled | 0.7127 | 0.5632 | 2.00 | 0.0000 | 0 | 0.9765 | 0.5611 |
| `S10` pooled (recorded) | IM | 0.3042 | 0.5732 | 2.72 | 0.0069 | 0 | 0.2374 | 0.4234 |
| `S10` pooled (recorded) | OM | 0.2637 | 0.5719 | 2.60 | 0.0069 | 0 | 0.1901 | 0.4305 |
| `S10` pooled (recorded) | pooled | 0.2823 | 0.5726 | 2.66 | 0.0069 | 0 | 0.2108 | 0.4269 |
| `S11` pooled (recorded) | IM | 0.4886 | 0.5222 | 2.18 | 0.0000 | 0 | 0.5606 | 0.4330 |
| `S11` pooled (recorded) | OM | 0.4930 | 0.5560 | 1.94 | 0.0000 | 0 | 0.5178 | 0.4704 |
| `S11` pooled (recorded) | pooled | 0.4908 | 0.5391 | 2.06 | 0.0000 | 0 | 0.5374 | 0.4517 |

Coverage equals the rule-2 retention path: `True` (`95040` of `168738` eligible rows).

Paired exposures on `28` overlap arcs (`56` curves): `S0` paired BF1@5px `0.7425`; recorded `S10` `0.4618`, `S11` `0.5279`. both exposures are traced along the same annotated contour (the later one moved by the overlap-table shift, which is not refined) within the DP search range, while the learned arms trace freely; the paired values of S0 and of the learned arms are therefore not like-for-like either.

`S11` (recorded): ordering error `0.0000`, border closures `0`, matched-only precision@5px `0.8866`; per-map BF1@5px mean by medium: `MOPSglu` `0.314`, `r2a` `0.617` (descriptive; medium and map are confounded).

GPU-h including profiling: `0.424678421`.

| Track S arm | executed | status | GPU-h |
|---|---|---|---|
| `S10_region_only_unet` | `True` | `HEURISTIC_PRUNED` | 0.1696 |
| `S11_dual_head` | `True` | `HEURISTIC_PRUNED` | 0.2504 |
| `S12_skeleton_recall_or_cldice_if_fragmenting` | `False` | `not_run` | NA |
| `optional_fold_safe_structn2v` | `False` | `not_run` | NA |
| `optional_one_tier1_family` | `False` | `not_run` | NA |

## 2. Prior-only `d_peri` null (`prior_only_d_peri_null`)

Status `UNRESOLVED (descriptive only under frozen Rule 3; L1-as-frozen)`. This entry has no pass state.

prior-only paired d_peri: MAE 0.000 nm, P90 0.000 nm, rank correlation 1.000 over 43 arcs on 10 maps; both exposures read the annotated separation of one shared contour on the same rows, so this agreement holds by construction and carries no image evidence. Pixel snapping (M20, same arcs, recomputed here) moves the arc value by a median of 2.521 nm from the prior and gives MAE 3.058 nm, P90 5.969 nm, rank correlation 0.707; the snapped value follows the prior with rank correlation 0.734, and the snap shifts of the two exposures agree with rank correlation 0.234. The first of these two correlations is the share of the M20 agreement that the shared contour supplies, the second the between-exposure agreement that it cannot supply; neither is a repeatability pass.

| method | MAE (nm) | P90 (nm) | rank correlation | paired arcs | maps |
|---|---|---|---|---|---|
| prior only (no snapping) | 0.000 | 0.000 | 1.000 | 43 | 10 |
| `M20` snapped, recomputed on the same arcs | 3.058 | 5.969 | 0.707 | 40 | 10 |
| `M20` snapped, morphometry summary | 3.058 | 5.969 | 0.707 | 40 | 10 |

## 3. Registration search-window null (`registration_search_window_null`)

Status `RULE_3_FAILED_UNCHANGED`, rule 3 `FAILED`, `gating = False`. frozen rule 3 (withheld-landmark median <= 2 px, P90 <= 5 px, >= 30 arcs, >= 4 maps) failed at M1 and is not re-decided here; this entry cannot change it.

observed per-arc residual median 6.06 px is below the mismatched-partner null median 9.08 px by 3.02 px (Mann-Whitney p 0.0021, 43 against 43 arcs), so it is distinguishable from the search-window null; it stays above the rule-3 limits, two landmarks of one arc differ by a median of 9.58 px, and rule 3 stays FAILED; known-shift synthetic recovery at matched noise: median estimate error 0.17 px.

Arcs: `76` tested, `43` pass the both-view QC, `43` measured on `10` maps. Step-by-step replication equals the library function: `True`.

| quantity | n | median (px) | P90 (px) | tangential median | radial median |
|---|---|---|---|---|---|
| observed (per arc) | 43 | 6.06 | 14.34 | 4.31 | 2.35 |
| null: full mismatched pair | 43 | 9.08 | 14.92 | 6.23 | 4.35 |
| null: landmark-only shuffle | 43 | 8.77 | 14.96 | 6.62 | 4.27 |

Landmark against landmark inside one arc (`47` pairs): median `9.58` px, P90 `16.91` px.
Mann-Whitney p (observed smaller than null): full pair `0.0021`, landmark-only `0.0113`.

Known-shift synthetic recovery on `12` real crops (with base raw_crop the noise already in the crop moves with the content and acts as extra texture, so that base is an optimistic bound; base lowpass_crop (Gaussian 2 px) removes most of it first. A synthetic pair has no specimen change, drift or distortion between views):

| base | shift (dx, dy) px | pairs | estimate error median (px) | P90 | landmark tangential median | landmark radial median |
|---|---|---|---|---|---|---|
| `lowpass_crop` | dx0_dy0 | 12 | 0.209 | 0.351 | 0.465 | 0.201 |
| `lowpass_crop` | dx1_dy0 | 12 | 0.143 | 0.338 | 0.587 | 0.304 |
| `lowpass_crop` | dx2_dy0 | 12 | 0.196 | 0.367 | 0.506 | 0.252 |
| `lowpass_crop` | dx2_dy2 | 12 | 0.140 | 0.294 | 0.540 | 0.231 |
| `lowpass_crop` | dx4_dy0 | 12 | 0.159 | 0.475 | 0.653 | 0.341 |
| `lowpass_crop` | overall | 60 | 0.172 | 0.373 | 0.540 | 0.253 |
| `raw_crop` | dx0_dy0 | 12 | 0.074 | 0.106 | 0.186 | 0.075 |
| `raw_crop` | dx1_dy0 | 12 | 0.070 | 0.100 | 0.148 | 0.100 |
| `raw_crop` | dx2_dy0 | 12 | 0.083 | 0.134 | 0.194 | 0.171 |
| `raw_crop` | dx2_dy2 | 12 | 0.089 | 0.135 | 0.163 | 0.047 |
| `raw_crop` | dx4_dy0 | 12 | 0.060 | 0.094 | 0.204 | 0.113 |
| `raw_crop` | overall | 60 | 0.075 | 0.125 | 0.173 | 0.088 |

## Limits

- Tune SearchMaps only; every number is selection-biased and descriptive.
- No frozen threshold, gate or claim level changes: rule 3 stays as recorded and the `d_peri` entry is not a pass.
- The `S0` reference is the annotated prior contour, so `BF1` and displacement are agreement measures.
- An arm of Track S without a run is `not_run`; the `R1` prune is a resource heuristic.
