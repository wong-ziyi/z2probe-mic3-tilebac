# TileBac 1.19 benchmark artifact (tune maps only)

Copyright (c) 2026 Okayama University. Released under the MIT License (SPDX-License-Identifier: MIT).

Standalone, plot-ready numbers from the configuration bundle `068f454f2c238578` (status: ratified by a human reviewer). Split tag of
every number: `tune_oof (selection-biased)`.

- `s_of_l_curve.json`: synthetic-gap detection rate S(L) at 51-408 nm for OM and IM with exact Clopper-Pearson
  intervals, the analytic `D_m(L)`, the density-step retention diagnostic and the eight-method matched comparison.
- `artefact_atlas_a1_a5.json`: row counts, fractions and plot styles of the artefact classes A1-A5 and one
  normalized 192 x 192 px crop per populated class. A3 and A4 need an executed detector and are an explicit 0.
- `leak_free_split_summary.json`: the 19-SearchMap partition (10 tune, 6 locked review, 3 sealed) by static id and
  the Roboflow export leakage audit. No locked or sealed SearchMap file was opened to build this folder.

S(408 nm) is 0.282 for OM and 0.339 for IM at an observed presumed-intact call rate of 0.013 / 0.016. Neither
membrane passed the analytic triage of synthetic-gap detectability, so the detector track is retired (recorded
status `RETIRED_G1A_SKIPP`) and no detector output is reported.

## How to read the numbers

- **Synthetic detection.** Every S(L) value is potentially optimistic synthetic performance; biological sensitivity unknown. A synthetic splice is easier to
  find than an unknown real gap may be, and no labelled real gap exists to measure against.
- **Legacy comparator `P00`.** On the same 687 presumed-intact OM blocks the legacy 5 px contrast score calls
  630/687 at its nominal threshold and 10/687 at the threshold calibrated
  out-of-fold. The nominal threshold is not usable on these images. The calibrated count is an observed,
  selection-biased screen value.
- **Classical against learned contours.** 2 learned contour arm(s) were trained (1 seed(s), 4 evaluation maps, 0.425 GPU-h including profiling); none was admitted at R1. The comparison is not like-for-like: the classical
  contour `S0` is searched inside a +/- 8 px corridor around the annotated prior contour, while the
  learned arms `S1` trace the whole tile without that prior. It does not rank the two approaches.
- **Level of the frozen configuration.** Strict level `L0`; level after human ratification
  `L1`. Both are reported; neither includes a detection or break-count result.

## Limits

- **Prior exposure.** Earlier development baselines pooled all 16 development SearchMaps, so the locked review
  maps informed the decision thresholds. They are review data and are not independent test data.
- **Simulation model.** The organiser data carry no break labels. S(L) measures the detectability of synthetic
  gap splices, not accuracy against break truth. The density-step retention diagnostic is `UNRESOLVED`, so the
  splice model is not validated as a physical gap.
- **Evidence level.** Calibration and evaluation share the ten tune maps (out-of-fold), so every number is
  selection-biased. The conformal threshold cannot resolve 1% within a fold, so every rate is an observed screen
  value, not a certified rate.
