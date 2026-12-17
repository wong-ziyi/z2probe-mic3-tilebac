# Workstream A: overlap census (A0) and translation-only registration (A1)

Split: tune (dev folds 0-1), selection-biased. Source files: `a0_census.json`, `a1_registration_summary.json`, `run_record.json`.

## Step A0: census (contour geometry only, no pixel read)

| convention | pairs with arcs | arcs | cells | maps | 2-D blocks (all / disjoint / per cell) | max 192-row blocks |
|---|---|---|---|---|---|---|
| earlier_annotated | 46 | 73 | 44 | 10 | 73 / 69 / 44 | 36 |
| either_tile_annotated | 52 | 80 | 48 | 10 | 80 / 76 / 48 | 39 |

Kill gate A0 (>= 30 arcs on >= 4 maps, earlier-annotated): **PASS**. Estimation / withheld regions disjoint in both views on 52 of 52 pairs (buffer 36 px).

## Step A1: withheld 2-D block residuals

Gate subset: primary_earlier_disjoint (earlier tile annotated, blocks pairwise disjoint within a pair, common overlap >= 90% finite).

| arm | arcs | maps | median px | P90 px | AUC vs 180-degree null | known-shift median px | gate |
|---|---|---|---|---|---|---|---|
| A00 | 69 | 10 | 2.29 | 14.64 | 0.773 | n/a | baseline (not leak-free) |
| A10 | 68 | 10 | 4.70 | 14.05 | 0.732 | 0.065 | FAIL |
| A11 | 68 | 10 | 4.16 | 14.22 | 0.736 | 0.052 | FAIL |

Kill gate A1: **KILL** (selected arm A11, selected on the same tune data).
Known-shift recovery: 24 strips, 96 trials; A10 median 0.065 px (P90 0.112), A11 median 0.052 px (P90 0.101).
Withheld-perturbation check on 10 pairs: A10 bit-identical True, A11 bit-identical True.
Montage prior vs overlap prior: median 35.93 px, max 100.98 px; after the 4x-binned coarse step: median 4.05 px.
A00 block residuals are not leak-free: the frozen estimator may read pixels of the 2-D block; they are a descriptive baseline. Its own withheld-landmark residual is unchanged.

## Run

Step `all`, 16 workers, seed 119, 37.1 s, commit `8a940fab10b58faeac4607ec539de7d6396dbec2`. No held-out or sealed data was read (firewall self-test: 5/5 denied).

## R2 Addendum (2026-12-17): A10 prior source and protocol deviation (audit finding M1)

Disclosure only. Nothing above this heading was changed (SHA-256 of this file before the addendum: `7409d7ae510fdccc769d1994ee976f76f4f37bf1b682333342d2d787f14e211c`), no number was re-computed and no file of this folder other than this one was touched.

- **`prior_source = overlap_prior`.** In this run every `A10` estimate was initialised from the stored overlap prior of the tile pair: the common box, the rounded read offset in `F` and the 16 px search window all come from that prior. `A11` inherits the `A10` estimate.
- **`from_montage_coarse=True` was diagnostic only.** The run called `estimate_a10_strip_translation(..., montage_shift_yx=montage, from_montage_coarse=True)`. That flag computes the montage prior and its 4x-binned coarse phase correlation and stores them under `a10.montage`; neither feeds the `A10` translation, the `A11` refinement or any block residual. The line "Montage prior vs overlap prior: median 35.93 px, max 100.98 px; after the 4x-binned coarse step: median 4.05 px" above is that diagnostic.
- **Protocol deviation.** The frozen protocol text of step A1 names `A10` as "montage-prior + whole-common-overlap-strip band-pass 2D phase correlation, translation-only". The implemented `A10` is the overlap-prior strip phase correlation described above, not a montage-prior estimator. The montage-prior variant was not run, so this folder holds no measurement of it.
- **Kill gate A1: KILL, unchanged.** The table and the gate above stand verbatim (`A11` on tune: 68 arcs on 10 maps, median 4.16 px, P90 14.22 px, AUC 0.736; frozen limits 2.0 px / 5.0 px / 0.90). The deviation is not a reason to re-open the gate: the limits are not loosened and no result is re-scored.
- **Scope of the recorded bit-identity check.** "Withheld-perturbation check on 10 pairs" was run on cropped overlap boxes with one arc per pair and without the montage arguments, so it did not exercise the `from_montage_coarse=True` call path. That path is now covered by a synthetic unit test (`tests/test_1_19_v11.py::test_v11_a10_prior_source_and_montage_coarse_bit_identity`), not by a re-run on the tune data.
- **Code after this addendum.** `estimate_a10_strip_translation` now returns `prior_source`, `from_montage_coarse`, `montage_diagnostic`, `montage_used_for_estimate` (always `False`) and `protocol_note`; later runs carry these fields in each pair record. `a1_registration_summary.json` in this folder predates them and was not rewritten.
- **Synthetic-vs-real contrast (Protocol Amendment 3a §1):** sub-pixel recovery (`0.052 px`) on synthetic white-noise translation shifts, not confirmable per 192 px 2D block at `0.293 e-/A^2` against the `180°`-rotated partner null (`AUC 0.736`). Workstream C multi-view fusion is closed; paired `L2` repeatability remains unmet.
