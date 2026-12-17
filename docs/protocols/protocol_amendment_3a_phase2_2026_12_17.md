# Challenge 1.19 (`TileBac`) — Protocol Amendment 3a (Pre-Phase-2 Clarifications & Frozen Locks)

- **Issued & Committed Pre-Phase-2 (`B-2`):** `2026-12-17 00:22 JST` · **Worktree:** `/tmp/wt_mic119_v11` (`feat/challenge-1-19-v11`)
- **Basis:** Unanimous two-family Phase-1 blind audit (**GPT 6.3 Astra** + **Claude Fable 5.2**, `$0.00` paid spend on `tier1_oauth`) on `276bee9`.
- **Frozen `v0.1.0` Preserved (`B-3`):** `origin/main_branch@c113f66`, `517c191`, `4d57361`, and all 23 frozen `v0.1.0` files remain byte-identical.

## 1. Workstream A (`A1 = KILL`) & Workstream C Closure
- **Kill Gate `A1 = KILL` is upheld** (`A11` `4.16 px > 2.0 px`, `P90 14.22 > 5.0 px`, `AUC 0.736 < 0.90`). Workstream C multi-view fusion is **CLOSED**.
- **Protocol Deviation Recorded:** `A10` evaluated the overlap prior rather than the montage prior (`registration_v11.py:561-568`; montage coarse step logged diagnostically at `4.05 px` median). Preserve the `KILL` outcome unchanged.
- **Precision Wording:** Report the synthetic-vs-real contrast strictly as *"sub-pixel recovery (`0.052 px`) on synthetic white-noise translation shifts, not confirmable per 192 px 2D block at `0.293 e⁻/Å²` against the `180°`-rotated partner null (`AUC 0.736`)"*. Paired `L2` repeatability stays unmet unless separately resolved.

## 2. Workstream B (`B1` 5-Fold Scale-Up Locks)
- **`train_roles_used = "fit+calibration"` (7 SearchMaps/fold, `G1a` retired):** Explicitly ratified and disclosed. `B1` trains on 7 tune SearchMaps per fold (vs `S11`'s 5 maps), so `S11 -> B1` includes both architectural/sampling fixes and data volume; conformal calibration role is spent for `v1.1.0`; `early_stop` maps are `r2a` in all 5 folds (disclosed).
- **Primary Arm & Fixed Hyperparameters for Folds 2–4 (keep Folds 0–1 unchanged; zero retraining):**
  - Primary autonomous arm: **`B1_two_stage_dp`** (mandatory ablation: `B1_stage1_only`; separate non-autonomous comparison: `B2_s0r`).
  - Fix `min_path_score = None` (all 6 `DP_SCORE_GRID` values produced identical early-stop BF1 on Folds 0–1; do not extend the grid after seeing eval maps).
  - Keep `t_int` / `t_bnd` grid unchanged (`0.40` upper edge disclosed).
- **Mandatory Phase-2 Engineering & Diagnostic Additions (non-modifying to frozen official scorer per `B-3`):**
  1. **Independent Allowlist & Payload Hash Check:** Validate every cache member against frozen `bench/results/2026-12-16-1-19-rd-m0/split_1_19_v2.json` `tune` IDs BEFORE packing AND BEFORE training; log cache/checkpoint/split SHA-256s in receipts.
  2. **Supplementary Strict Point-Wise Precision/BF1:** Report `strict_pointwise_precision_5px` and `strict_pointwise_bf1_5px` (every traced point in verified quadrants is a hit iff within `5 px` of the same-membrane reference, closing the `8–24 px` blind corridor) **beside** the frozen official scorer across all 5 folds (`0..4`, re-evaluating existing Folds 0–1 checkpoints without retraining!).
  3. **Save Per-Tile Contours & Autonomous Morphometry:** Persist per-tile Stage-1 & Stage-2 polylines, `separation_px`, and autonomous `d_peri` / `kappa` / `H_d` (with valid-row denominators, abstentions, per-map distributions) + add an **annotation-perturbation invariance unit test** proving `B1` Stage 1 & Stage 2 outputs are bit-identical when annotations are perturbed while holding input pixels fixed.
  4. **Full 5-Fold Promotion Gate (unchanged):** Pooled 5-fold `tune` OOF `BF1@5px >= 0.75`, `coverage >= 0.70`, `median_disp <= 5.0 px`, `ordering_error <= 2%`, `0` border closures, `>= +0.03` BF1 over matched `S0`, AND every single tune map `>= 0.60`.

## 3. Workstream D (`EO7` Real Closed-Loop Label-Free Active Learning Protocol)
- **Pool & Label-Free Integrity:** Candidate pool is built strictly from `tune` training-map tiles using ONLY image-derived features, permitted acquisition metadata (defocus/media), and Stage-1 model epistemic TTA disagreement (ZERO annotation cell/background point tables for unlabeled tiles; reveal labels ONLY after selection!).
- **Matched Compute & No Low-Label Early-Stop Leakage:**
  - Hold **optimizer update steps constant** across `K = 8, 16, 24, 40` (e.g., fixed `1,200` optimizer steps per run, NOT fixed epochs!).
  - Do NOT use a fully labeled `early_stop` SearchMap for selection inside a low-label AL study: use fixed optimizer steps and fixed thresholds (`t_int = 0.50`, `t_bnd = 0.40`).
  - Paired design: **`K = 8 -> 16 -> 24 -> 40`**, **`3` seeds × `2` folds (`6` paired curves)**, identical initial `K=8` tiles per `(seed, fold)` for **Random Uniform (`B-5`)** vs **Label-Free Structure-Aware (`Q_acquire_v11`)**.
  - Execute Stage-1 training on **Google Colab A100/L4 (`colab/colab_dispatch.sh`, dry-run -> `--apply`, `<= 180 CU`, verified tune-only `4×` cache, stop runtime & verify `colab --auth adc sessions`)**; optionally run local Stage-2 DP on returned checkpoints for `d_peri(K)`.
  - **Prospective Win Criterion (unchanged):** Mean paired `ΔBF1@5px` over `K` `> 0` in **`>= 5/6`** seed×fold units; otherwise report honestly as measured learning curves.
