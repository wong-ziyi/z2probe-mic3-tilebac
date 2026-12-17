# Challenge 1.19 (`TileBac`) — Protocol Amendment 3b (Prospective Zero-Retraining `B1.1` Refinement Lock)

- **Issued & Committed Pre-Run (`B-2`):** `2026-12-17 07:17 JST` · **Worktree:** `/tmp/wt_mic119_v11` (`feat/challenge-1-19-v11`)
- **Basis:** Unanimous Cycle-27 two-family blind diagnosis (**GPT 6.3 Astra** + **Claude Fable 5.2**, `$0.00` paid spend on `tier1_oauth`) tracing `B1_two_stage_dp`'s IM strict point-wise precision drop (`0.590 -> 0.527`) and near-miss on the 5-fold promotion gate (`0.7344` vs `0.75`, `+0.0297` vs `+0.03`, `5/7` met) to Stage-2 unsupported IM generation in `geometry_v11.py:805–894`.
- **Immutable Prior Results (`B-3`):** Frozen `v0.1.0` (`c113f66`, `517c191`, `4d57361`), all `23` frozen `v0.1.0` modules, and `b1-5fold` (`B1_stage1_only` `0.7410` / `B1_two_stage_dp` `0.7344`, status `FAIL`) remain untouched and reported alongside `B1.1`. All `7/7` 5-fold promotion thresholds remain **100% UNCHANGED**.

## 1. Zero-Retraining Checkpoint Provenance Lock
- Reuses strictly the **5 already-trained `b1_5fold` Stage-1 checkpoints** (`0 GPU-h` additional training!), fail-closed SHA-256 verified against the exact recorded `b1-5fold` digests before inference:
  - Fold 0: `97b3d34dac5c7877` · Fold 1: `b61266d2b660347e` · Fold 2: `8c75a3aa25937387` · Fold 3: `9e6cf8e2293a2bc8` · Fold 4: `9dbb0c761ab4bfba`
- Strict `TUNE_ONLY` firewall (`split_1_19_v2.json` SHA-256 verified; `0` `locked_dev` / `0` `sealed_test` reads; annotation-perturbation invariance test proving `max_abs_diff == 0.0` across all `B1.1` inference outputs!).

## 2. Prospective `B1.1` Ablation Ladder & Pre-Declared Primary Arm (`B-2`)
Implemented cleanly in additive code (`src/mic_agent/tilebac_1_19/geometry_b1_1.py` + `scripts/tb_1_19_v11_b1_1.py`, leaving `geometry_v11.py` original `B1` functions intact):

1. **`B1.1-A` (Evidence-Gated IM Emission + Stage-1 Union — Ablation 1):**
   - Pass Stage-1 `im_bnd` into Stage 2; emit a Stage-2 IM row ONLY where local Stage-1 IM support (`found` dilated `<= 12` rows OR sampled `im_bnd >= t_bnd`) holds. **NEVER emit `im_fallback = -14 px` as an output**; emit OM-only on unsupported rows.
   - Union back unattached Stage-1 IM lines and short Stage-1 OM lines (`< 32` rows) that Stage 2 previously discarded, so Stage 2 cannot lose Stage-1 true positives.
2. **`B1.1-B` (`B1.1-A` + Tightened `±4 px` Probability-Anchored Coupled DP + Per-Row Orientation — Ablation 2):**
   - Narrow Stage-2 IM half-search range from `8 px -> 4 px` (within the `5 px` tolerance), match `im_clamp` to `im_search`, anchor DP costs with Stage-1 membrane probability ridges + `dp_cut_ribbon` `coupling` so IM tracks OM common-mode shift.
   - Compute smoothed per-row inward orientation (split polylines at orientation sign flips; drop near-zero orientation runs).
3. **`B1.1-C` (**PRE-DECLARED PRIMARY ARM** — `B1.1-B` + Prospective Extended `t_bnd` Grid + Subpixel Ridge + OM Support Filter):**
   - Prospectively extend `T_BND_GRID` to `[0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55]` (selected **strictly on each fold's `early_stop` SearchMap**; `eval` maps read once after lock!).
   - Refine 4× Stage-1 skeleton vertices to subpixel probability-ridge peaks along local normals prior to native snapping.
   - Retain an OM contour only if it carries interior support (`orientation_score` margin) OR an inward Stage-1 IM partner within `3–26 px`.

## 3. Unchanged 7/7 5-Fold Promotion Gate & Stop Rule (`B-3`)
- Evaluated on **`B1.1-C`** (primary) across all `10/10` `tune` SearchMaps (OOF) using the **frozen official scorer** (`BF1@5px >= 0.75`, `coverage >= 0.70`, `median_disp <= 5.0 px`, `ordering_error <= 2%`, `border_closures == 0`, `bf1_minus_matched_S0 >= +0.03`, `min_per_map_BF1 >= 0.60`), WITH **strict point-wise precision & BF1**, autonomous morphometry (`d_peri`, `kappa`, `H_d`), and per-tile contours (`< 10 MiB`, fail-closed) reported beside it.
- **Hard Stop Rule:** This is the **FINAL** `v1.1.0` geometry iteration. If `B1.1-C` clears `7/7` gates cleanly, freeze the `v1.1.0` bundle for two-family blind audit and escalate `prior_exposed_reread` / `G5` decision to Member #2. If `B1.1-C` misses any gate, stop geometry iteration cleanly (no `B1.2`), preserve the complete honest empirical record (`B1.1`, `B1`, `A1`, `D`, `E`), and present Member #2 the clean promotion vs `v0.1.0` fallback decision well ahead of `Dec 17 22:00 JST`.
