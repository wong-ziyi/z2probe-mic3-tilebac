# 1.19 v1.1.0: pre-locked frozen bundle

- Copyright (c) 2026 Okayama University. Licence: MIT. Dated 2026-12-17.
- `frozen_bundle.json` (schema `tb_1_19_v11_frozen_bundle_v1`, version `v1.1.0-pre-locked-freeze`), SHA-256 `373eae90d7f8721452eeec55b85497fe88f597b28b8d04872dde8a6daf8b5c87`. Written by `python scripts/tb_1_19_v11_freeze.py`.
- **`locked_dev` and `sealed_test` were NOT accessed.** No file below the data folder was opened to build this bundle, no model was loaded and no inference was run: 0 GPU-h, 0 remote runs, 0 re-runs of `B1.1` or of the active-learning study.
- The re-read driver was exercised with `--dry-run` and on synthetic fixtures only. A live run needs `--confirm-human-reread-authorization`, which is a human decision.
- Both a live run and `--dry-run` also need `--bundle-sha256 373eae90d7f8721452eeec55b85497fe88f597b28b8d04872dde8a6daf8b5c87`: the driver compares the bytes of the bundle with this digest before it parses the bundle or accepts any pin in it, so a substituted bundle is refused. The digest is passed by the human who authorizes the read; it is not read from the bundle.

## What is frozen

- Candidate: `B1.1-C` only. `B1.1-B` may be reported as a declared ablation row; it is not eligible for promotion.
- Stage 1: `equal_1_over_5_inverse_tta4_fp32`: the equal-weight mean (1/5) of the inverse-TTA-4 probability maps of the five fp32 checkpoints.
- Stage 2: `geometry_b1_1.snap_b1_1_c` at `t_int = 0.50`, `t_bnd = 0.35` (medians of the five per-fold early_stop selections of B1.1-C in the committed B1.1 run: t_int [0.5, 0.5, 0.5, 0.5, 0.6], t_bnd [0.50, 0.55, 0.35, 0.30, 0.35]).
- Disclosure: the five-checkpoint equal-weight ensemble is a new deployment rule that was never evaluated on tune and must not be checked there (it would be in-sample).
- Tune status: B1.1-C passed 7/7 checks of the 5-fold promotion gate; selection_biased_tune_oof, second pass, non-confirmatory.
- Registration: `KILL`. Active learning: `MEASURED_LEARNING_CURVES_ONLY`. `sealed_test` excluded: registration gate A1 ended in KILL, which leaves level L2 unmet.

## Falsification bar (Protocol Amendment 3, unchanged)

- Pooled official BF1@5px at least `0.7166636986219016` (`v0.1.0` `4d57361` `0.6866636986219016` + `0.03`).
- Higher than `v0.1.0` on at least 5 of 6 locked SearchMaps; border closures = 0; ordering error <= 0.02.
- On failure: published as measured; v0.1.0 ships unchanged.

| locked SearchMap | `v0.1.0` BF1@5px |
|---|---|
| `20250629_232628` | 0.706104 |
| `20250630_013149` | 0.686210 |
| `20250630_022609` | 0.679897 |
| `20250630_024108` | 0.636893 |
| `20250630_033356` | 0.701490 |
| `20250630_035030` | 0.691450 |

## Pinned inputs

| input | path | SHA-256 |
|---|---|---|
| `split_1_19_v2` | `bench/results/2026-12-16-1-19-rd-m0/split_1_19_v2.json` | `2ac3df8011af5f270d69c98579a8187d6467cad8aec251d33a3e16a8b79916a9` |
| `protocol_amendment_3c` | `knowledge/handoff/protocol_amendment_3c_locked_reread_2026_12_17.md` | `a4b8441dba018c4b110b1137cd4da809dcc55a0ee3af123b750a3a9f24605c54` |
| `v0_1_0_locked_summary` | `bench/results/2026-12-16-1-19-rd-m4-locked/locked_read_summary.json` | `9608988a7e0e5d06c1a6143f5bd8a60939aa9669c6834a81f306ea7a049a4d22` |

- `code_hashes`: 13 v1.1.0 code files. `v0_1_0_library_hashes`: 23 frozen `v0.1.0` modules. `v0_1_0_evaluator_hashes`: 1 frozen `v0.1.0` evaluator module (`src/mic_agent/tilebac_1_19/locked_eval.py`). The re-read driver recomputes all of them and refuses on any difference.

## Checkpoints (fp32, outside Git)

| fold | path | bytes | SHA-256 |
|---|---|---|---|
| 0 | `runs/1_19_v11/checkpoints/b1_r1/b1_fold_0.pt` | 13,247,448 | `97b3d34dac5c7877afc5f9c0ff2d2b2cff10128100f9901c9c07b572ffb51ab9` |
| 1 | `runs/1_19_v11/checkpoints/b1_r1/b1_fold_1.pt` | 13,247,448 | `b61266d2b660347ed5aa91e8802a029c224c2523ddd862c1d9f5f63282108626` |
| 2 | `runs/1_19_v11/checkpoints/b1_5fold/b1_fold_2.pt` | 13,247,512 | `8c75a3aa25937387408465906b5a379056e04f5c360b14bf715ef01d19190175` |
| 3 | `runs/1_19_v11/checkpoints/b1_5fold/b1_fold_3.pt` | 13,247,512 | `9e6cf8e2293a2bc8cc7f023789348dd825427d25d183ff7fec2822cd2853953e` |
| 4 | `runs/1_19_v11/checkpoints/b1_5fold/b1_fold_4.pt` | 13,247,512 | `9dbb0c761ab4bfbaabf500c5479300f4448936ab797e4ab485d43ff5af645ea1` |

Total 66,237,432 B (63.17 MiB). The weights are never committed (every tracked file stays under 10 MiB). Plan: release assets of the public challenge repository (a human act; not done by any script), licence MIT, with `SHA256SUMS.txt`; byte length and SHA-256 are verified fail-closed before a tensor is used.

## Untouched `v0.1.0`

- `git diff --stat c113f66..HEAD -- <paths>`: empty; the working tree is equal too.
- `git diff --stat 517c191..HEAD -- <23 files>`: empty; the working tree is equal too.
- `git diff --stat c113f66..HEAD -- <locked_eval.py> (and 4d57361..HEAD)`: empty; the working tree is equal too.
- `git diff --quiet HEAD -- <paths>`: no difference (5-fold `B1` results, `geometry_v11.py`, `geometry_b1_1.py`, `al_v11.py`).

## Verification

| command | result |
|---|---|
| `python -m pytest -q tests/test_1_19_v11.py tests/test_1_19_dashboard_v11.py (environment with torch)` | 61 passed, 0 failed, 0 skipped (51 in tests/test_1_19_v11.py, 10 in tests/test_1_19_dashboard_v11.py) |
| `python -m pytest -q tests/test_1_19_v11.py tests/test_1_19_dashboard_v11.py (environment without torch)` | 52 passed, 0 failed, 9 skipped (the 9 skips are the tests that need torch) |
| `python scripts/tb_1_19_v11_locked_reread.py --dry-run --bundle-sha256 <sha256 of the bundle> --ckpt-dirs runs/1_19_v11/checkpoints/b1_r1 runs/1_19_v11/checkpoints/b1_5fold --out <new folder>` | exit 0, DRY_RUN_OK: data_reads 0, bundle digest equal to --bundle-sha256, 13 code hashes, 23 library hashes and 1 evaluator hash (locked_eval.py) verified, 5 fp32 checkpoints (66,237,432 B) verified, firewall self-test 8 of 8 probes stopped, output folder not created |
| `python scripts/tb_1_19_v11_locked_reread.py --dry-run ... with no --bundle-sha256, with a 63-digit value, and with 64 zeros` | exit 2 each, REFUSED (required; not a SHA-256 digest; SHA-256 differs from --bundle-sha256), output folder not created |
| `python scripts/tb_1_19_v11_locked_reread.py with the abbreviated options --con, --conf, --bun, --dry` | exit 2 each, REFUSED: invalid arguments (unrecognized arguments) |
| `python scripts/tb_1_19_dashboard_v11.py --v11-dir bench/results --check-page --out <temporary file>` | exit 0, CHECK_PAGE PASS |
| `git diff --quiet 517c191 -- <23 frozen v0.1.0 modules>` | exit 0 (no difference) |
| `git diff --quiet c113f66 -- src/mic_agent/tilebac_1_19/locked_eval.py (and against 4d57361)` | exit 0 for both anchors (no difference); git diff --stat <anchor>..HEAD is empty for both |
| `git diff --quiet c113f66 -- <2 frozen v0.1.0 result folders>` | exit 0 (no difference); also exit 0 against 4d57361 for the locked-read folder |
| `git diff --quiet HEAD -- geometry_v11.py geometry_b1_1.py al_v11.py <5-fold B1, B1.1 and active-learning result folders>` | exit 0 (no difference) |
