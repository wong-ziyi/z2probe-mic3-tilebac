<!-- Copyright (c) 2026 Okayama University. SPDX-License-Identifier: MIT -->
# Challenge 1.19 (`TileBac`) — Protocol Amendment 3c (Pre-Declared `locked_dev` Re-Read Inference Rule)

- **Copyright (c) 2026 Okayama University · Licence: MIT**
- **Dated:** `2026-12-17` (JST). **Status:** pre-execution lock (`B-2`): this text is frozen before any `v1.1.0`
  inference touches a `locked_dev` SearchMap. At the time of writing `0` `locked_dev` tiles and `0` `sealed_test`
  files have been opened by any `v1.1.0` code, and `0 GPU-h` were spent on this amendment.
- **Scope:** the single, optional, human-authorized `locked_dev` falsification read of the frozen `v1.1.0` geometry
  (`prior_exposed_reread`, Protocol Amendment 3, section 3). Nothing here changes a threshold of Amendment 3, 3a or
  3b; nothing here re-scores an earlier run (`B-3`).
- **Driver:** `scripts/tb_1_19_v11_locked_reread.py` (refuses to run without
  `--confirm-human-reread-authorization`; `--dry-run` verifies the frozen inputs and opens no data file). Both
  modes also require `--bundle-sha256 <sha256>`, the digest of the authorized frozen bundle, given independently
  of the bundle file: the driver refuses unless the bytes of the bundle have this digest, before it parses the
  bundle or accepts any pin in it. Option names must be written in full (no abbreviation is accepted).
- **Frozen bundle:** `bench/results/2026-12-17-1-19-v11-freeze/frozen_bundle.json` pins this file by SHA-256. It
  also pins the frozen `v0.1.0` evaluator module `src/mic_agent/tilebac_1_19/locked_eval.py` under
  `v0_1_0_evaluator_hashes`, beside the `v1.1.0` code files and the 23 frozen `v0.1.0` library modules.

## 1. Candidate

- **`B1.1-C` only** (the primary arm declared in Amendment 3b before its run). `0` training epochs and `0` tuning
  of any kind on `locked_dev`: no threshold, grid, filter constant or checkpoint is selected there.
- `B1.1-B` may be run **only** as a declared secondary ablation row (`--with-ablation-b`). It is reported beside
  the primary arm, enters no criterion and is **not eligible for promotion**, whatever it scores.
- `B1.1-A`, `B1_stage1_only` and `B1_two_stage_dp` are not run on `locked_dev`.

## 2. Stage 1: the ensemble rule

The 5-fold `tune` run evaluated each checkpoint out-of-fold on its own two `eval` SearchMaps. No `locked_dev`
SearchMap belongs to a fold, so a single deployment rule is declared here:

- **Equal-weight arithmetic mean (`1/5` each)** of the inverse-TTA-4 probability maps `om_int`, `om_bnd` and
  `im_bnd` (each `float32`) of **all five pinned fp32 Stage-1 checkpoints**. The maps are accumulated in `float32`
  in fold order `0, 1, 2, 3, 4` and divided by `5`. No per-fold weight, no selection among folds, no median.
- Per checkpoint the inference call is the unchanged `geometry_v11.predict_tile_4x(model, feats, device, tta=4)`
  of the `B1.1` run (dihedral views `0, 2, 4, 6`, each prediction mapped back before averaging). The weights stay
  fp32. Converting the weights or the pipeline to fp16 is **not allowed** without a separate parity proof.
- Inputs per tile, as in the `tune` cache: `feat_4x = geometry_v11.build_4x_features(raw, quantum = 0.125)` stored
  as `float16`, and the native plane `unet.robust_normalize_tile(raw)` stored as `float16` and read as `float32`.

Pinned checkpoints (fp32, every tensor `torch.float32`; verified by byte length and SHA-256 against both the frozen
bundle and `geometry_b1_1.FROZEN_B1_CKPT_SHA256` before anything else is read):

| fold | path | bytes | SHA-256 |
|---|---|---|---|
| 0 | `runs/1_19_v11/checkpoints/b1_r1/b1_fold_0.pt` | `13,247,448` | `97b3d34dac5c7877afc5f9c0ff2d2b2cff10128100f9901c9c07b572ffb51ab9` |
| 1 | `runs/1_19_v11/checkpoints/b1_r1/b1_fold_1.pt` | `13,247,448` | `b61266d2b660347ed5aa91e8802a029c224c2523ddd862c1d9f5f63282108626` |
| 2 | `runs/1_19_v11/checkpoints/b1_5fold/b1_fold_2.pt` | `13,247,512` | `8c75a3aa25937387408465906b5a379056e04f5c360b14bf715ef01d19190175` |
| 3 | `runs/1_19_v11/checkpoints/b1_5fold/b1_fold_3.pt` | `13,247,512` | `9e6cf8e2293a2bc8cc7f023789348dd825427d25d183ff7fec2822cd2853953e` |
| 4 | `runs/1_19_v11/checkpoints/b1_5fold/b1_fold_4.pt` | `13,247,512` | `9dbb0c761ab4bfbaabf500c5479300f4448936ab797e4ab485d43ff5af645ea1` |

Total: `66,237,432 B` (`63.17 MiB`).

## 3. Stage 2: snap and fixed thresholds

- Unchanged `geometry_b1_1.snap_b1_1_c` (and `geometry_b1_1.stage1_contours`) with every fixed constant of the
  `B1.1` run as recorded in `b1_1_summary.json["fixed_parameters"]`.
- **One fixed threshold pair: `t_int = 0.50`, `t_bnd = 0.35`.** These are the medians of the five per-fold
  `early_stop` selections of `B1.1-C` in the committed `B1.1` run: `t_int` `[0.5, 0.5, 0.5, 0.5, 0.6]` -> `0.50`;
  `t_bnd` `[0.50, 0.55, 0.35, 0.30, 0.35]` -> `0.35`. They were selected on `tune` `early_stop` SearchMaps only.
- The optional `B1.1-B` ablation row uses the **same fixed pair** (`0.50`, `0.35`) with
  `geometry_b1_1.snap_b1_1_b`. (Its own per-fold medians would be `0.60` / `0.35`; the pair of the primary arm is
  used on purpose so that the ablation differs from the primary arm in the algorithm only.)

## 4. Explicit ensemble disclosure

**The 5-model equal-weight ensemble at one fixed threshold pair is a new deployment rule. It was never evaluated
on `tune`.** Every committed `tune` number of `B1.1-C` (pooled `BF1@5px` `0.7548`, `7/7` gate checks) comes from
single out-of-fold checkpoints with per-fold thresholds. The ensemble **must not** be checked on `tune`: every
`tune` SearchMap was a training or `early_stop` SearchMap of four of the five checkpoints, so such a number would be
in-sample. The `locked_dev` read is therefore the first and only measurement of this rule, and it may fail.

## 5. Two-stage separation of the read

1. **Autonomous prediction phase.** The tiles of the six `locked_dev` SearchMaps are listed from
   `index/split_audit.json` and `index/mrc_metadata_dev.csv` only (`dev_fold` in `{2, 3}`, exactly the six
   SearchMaps). Every listed tile is predicted, so the prediction set cannot depend on which tiles carry an
   annotation. The annotation file is **not opened** in this phase. The contours, their index, the annotation-free
   `M23` morphometry of the paired runs and `predictions_sha256.json` are written to disk first.
2. **Evaluator scoring phase.** Only after the digests of the files on disk matched `predictions_sha256.json` is the
   annotation index opened. The scored contours are the bytes that were hashed.

## 6. Pre-declared falsification bar (from Amendment 3, unchanged)

Reference: the untouched `v0.1.0` locked read `4d57361`
(`bench/results/2026-12-16-1-19-rd-m4-locked/locked_read_summary.json`, `s0`).

- Pooled official `BF1@5px >= v0.1.0 + 0.03`, that is `>= 0.6866636986219016 + 0.03 = 0.7166636986219016`; **and**
- a strictly higher official `BF1@5px` than `v0.1.0` on **at least `5` of the `6`** locked SearchMaps:

  | SearchMap | `v0.1.0` `4d57361` `BF1@5px` |
  |---|---|
  | `20250629_232628` | `0.706104` |
  | `20250630_013149` | `0.686210` |
  | `20250630_022609` | `0.679897` |
  | `20250630_024108` | `0.636893` |
  | `20250630_033356` | `0.701490` |
  | `20250630_035030` | `0.691450` |

  (the driver compares against the unrounded values of the summary file); **and**
- `border_closures == 0`; **and** `ordering_error <= 0.02` (an undefined value fails).

Reporting rules:

- Both the official metric and the supplementary `strict_pointwise` metric are reported side by side with the
  `v0.1.0` `4d57361` values, under the label
  **`prior_exposed_reread (falsification comparison vs v0.1.0 4d57361)`**. The `v0.1.0` read recorded no
  `strict_pointwise` value; that cell is reported as absent and is not recomputed.
- The two sides differ in kind and this is stated with every number: `v0.1.0` `S0` starts from the annotated prior
  contour, `B1.1-C` is annotation-free and its official metric carries the false-positive penalty.
- `locked_dev` was already read once by `v0.1.0`, so this read is prior-exposed. It can falsify the `tune` result;
  it cannot confirm it as a held-out estimate.
- **A failure is published openly and `v0.1.0` ships unchanged.** No threshold is loosened afterwards and no second
  `locked_dev` read follows (`B-3`).
- **`G5 sealed_test` stays permanently excluded:** registration gate `A1` ended in `KILL`, which leaves level `L2`
  unmet, so the conditions of Amendment 3 for a sealed read cannot be met. The driver refuses every path, argument
  or index row that names the sealed partition or a sealed SearchMap.

## 7. External MIT release-asset plan for the weights

- `.pt` checkpoints are **never committed to Git** (the repository keeps every file `< 10 MiB` and carries no
  weights). `runs/` is ignored by Git.
- The five fp32 checkpoints (`63.17 MiB` in total) are to be published as **external MIT-licensed GitHub Release
  assets** of the public challenge repository, together with a `SHA256SUMS.txt` that lists the five digests above.
  Publishing is a human act and is not done by any script here.
- Every loader verifies byte length and SHA-256 **fail-closed at load time** against the pinned digests before a
  tensor is used; a missing or different file refuses the run.
