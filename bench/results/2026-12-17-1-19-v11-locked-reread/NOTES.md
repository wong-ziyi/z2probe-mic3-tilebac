# 1.19 v1.1.0 geometry: locked-dev re-read

- Label: `prior_exposed_reread (falsification comparison vs v0.1.0 4d57361)`.
- Split: locked_dev (six SearchMaps), prior-exposed re-read. Protocol Amendment 3c, frozen before this read.
- Command: `python scripts/tb_1_19_v11_locked_reread.py --bundle-sha256 373eae90d7f8721452eeec55b85497fe88f597b28b8d04872dde8a6daf8b5c87 --ckpt-dirs runs/1_19_v11/checkpoints/b1_r1 runs/1_19_v11/checkpoints/b1_5fold --data-root 1.19 --device cuda --workers 16 --with-ablation-b --confirm-human-reread-authorization --out bench/results/2026-12-17-1-19-v11-locked-reread`
- Rule: `B1.1-C`, ensemble `equal_1_over_5_inverse_tta4_fp32`, `t_int = 0.5`, `t_bnd = 0.35`, TTA 4, 0 training epochs, no tuning on locked-dev.
- Disclosure: the five-checkpoint equal-weight ensemble at one fixed threshold pair was never evaluated on tune; this read is its first and only measurement.
- Caveat: v0.1.0 S0 starts from the annotated prior contour; the v1.1.0 arm is annotation-free and its official metric carries the false-positive penalty.
- The predictions were written and hashed before the annotation index was opened (`predictions_sha256.json`). The sealed partition was not touched; no tune SearchMap was read.

## Falsification bar

**FALSIFICATION_BAR_MET** (the human decides on promotion; nothing is promoted by this script).

| check | met |
|---|---|
| `delta_pooled_bf1_5px>=0.03` | yes |
| `maps_won>=5/6` | yes |
| `border_closures==0` | yes |
| `ordering_error<=0.02` | yes |

Pooled official BF1@5px 0.7623 against v0.1.0 0.6867 (difference 0.0757); 6 of 6 SearchMaps higher.

## Side by side (pooled)

| method | kind | BF1@5px | precision | recall | coverage | strict BF1@5px | strict precision |
|---|---|---|---|---|---|---|---|
| `v0.1.0 4d57361 S0` | annotation-conditioned classical baseline, locked read of v0.1.0 | 0.6867 | 0.9675 | 0.5322 | 0.5388 | n/a | n/a |
| `B1.1-C` | primary arm, annotation-free | 0.7623 | 0.8451 | 0.6943 | 0.8057 | 0.6287 | 0.5744 |
| `B1.1-B` | declared ablation row, not promotable | 0.7690 | 0.8478 | 0.7036 | 0.8115 | 0.6384 | 0.5842 |

## Per SearchMap (primary arm)

| SearchMap | v0.1.0 BF1@5px | BF1@5px | difference | higher | strict BF1@5px |
|---|---|---|---|---|---|
| `20250629_232628` | 0.7061 | 0.7563 | 0.0502 | yes | 0.6514 |
| `20250630_013149` | 0.6862 | 0.7768 | 0.0906 | yes | 0.6714 |
| `20250630_022609` | 0.6799 | 0.7124 | 0.0325 | yes | 0.6147 |
| `20250630_024108` | 0.6369 | 0.8239 | 0.1870 | yes | 0.6831 |
| `20250630_033356` | 0.7015 | 0.7269 | 0.0254 | yes | 0.5724 |
| `20250630_035030` | 0.6915 | 0.8409 | 0.1494 | yes | 0.6665 |

## Reading

- This SearchMap set was read once before by v0.1.0, so the result is prior-exposed: it can falsify the tune result, it is not a held-out estimate.
- The strict point-wise values are supplementary; v0.1.0 recorded none.
- Morphometry of the paired runs (annotation-free, `M23`): `predictions_morphometry.json`.


## 2026-12-17 Authorization, Full 6-Map & Morphometry Addendum

- **Human authorization:** Granted in-session at `2026-12-17 10:56 JST` for ONE single-pass falsification re-read on `locked_dev` under `Protocol Amendment 3c`, external MIT hosting of the five fp32 checkpoints (`66,237,432 B` = `63.17 MiB` total outside Git history), and keeping `sealed_test` permanently untouched.
- **Label & protocol:** `prior_exposed_reread (falsification comparison vs v0.1.0 4d57361)` (`0` training epochs, `0` tuning on locked SearchMaps). Because `v0.1.0` (`4d57361`) previously evaluated this six-map partition, this pass tests falsification relative to `v0.1.0` rather than claiming an unseen split.
- **Pinned commit & bundle lock:** `e03aed31931372451c8a90ab3215ad469aed6829` (`freeze_bundle_sha256 = 373eae90d7f8721452eeec55b85497fe88f597b28b8d04872dde8a6daf8b5c87`); all 13 `v1.1.0` source hashes, `split_1_19_v2.json`, locked evaluator digest, and 5 fp32 checkpoints authenticated pre-read (prediction-before-reference lock = `True`).
- **Public command (dataset path redacted):** `<venv>/bin/python scripts/tb_1_19_v11_locked_reread.py --bundle-sha256 373eae90d7f8721452eeec55b85497fe88f597b28b8d04872dde8a6daf8b5c87 --ckpt-dirs runs/1_19_v11/checkpoints/b1_r1 runs/1_19_v11/checkpoints/b1_5fold --data-root <local_1_19_dir> --device cuda --workers 16 --with-ablation-b --confirm-human-reread-authorization --out bench/results/2026-12-17-1-19-v11-locked-reread`
- **Hardware & wall time:** NVIDIA RTX 3090 (`cuda`, `workers=16`): Phase 1 (`294` predicted tiles, equal `1/5` inverse-TTA-4 fp32 ensemble + Stage-2 snap + `predictions_sha256.json` lock) `536.5 s`; Phase 2 (locked scoring + `M23` morphometry) `10.6 s`; total `547.1 s` (`0` training epochs).
- **Process teardown note:** After Phase 2 completed and persisted all outputs atomically (exit code `0`), Python's `multiprocessing.util._remove_temp_dir` atexit finalizer raised a benign `SealedAccessViolation` on `os.scandir` over a `pymp-*` temporary directory because the active file firewall remained locked through interpreter teardown; no output was affected.

### Complete Pooled & Stratified Comparison (`locked_dev`, `n_maps=6`, `n_arcs=50`, `n_eligible_rows=235,558`)

- **Falsification verdict (`B1.1-C` primary):** `FALSIFICATION_BAR_MET` (`delta_pooled_bf1_5px = +0.0757` >= `0.03`; `maps_won = 6/6` >= `5/6`; `border_closures = 0`; `ordering_error = 0.0`). Human decides promotion; `B1.1-B` is reported strictly as a non-promotable ablation.

| Stratum / Arm | Kind | BF1@5px | Precision | Recall | Coverage | Med disp (px) | Ord err | Closures | Strict BF1@5px | Strict P | Strict R |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v0.1.0 4d57361 S0` (pooled) | annotation-conditioned prior baseline | 0.6867 | 0.9675 | 0.5322 | 0.5388 | 1.9999 | 0.0000 | 0 | n/a | n/a | n/a |
| `B1.1-C` (pooled) | primary arm, annotation-free | 0.7623 | 0.8451 | 0.6943 | 0.8057 | 1.6320 | 0.0000 | 0 | 0.6287 | 0.5744 | 0.6943 |
| `B1.1-C` (OM) | primary arm, outer membrane | 0.7754 | 0.8529 | 0.7109 | 0.8102 | 1.4805 | 0.0000 | 0 | 0.6480 | 0.5954 | 0.7109 |
| `B1.1-C` (IM) | primary arm, inner membrane | 0.7491 | 0.8371 | 0.6778 | 0.8011 | 1.7996 | 0.0000 | 0 | 0.6094 | 0.5536 | 0.6778 |
| `B1.1-B` (pooled) | declared ablation, non-promotable | 0.7690 | 0.8478 | 0.7036 | 0.8115 | 1.6079 | 0.0000 | 0 | 0.6384 | 0.5842 | 0.7036 |
| `B1.1-B` (OM) | declared ablation, outer membrane | 0.7837 | 0.8576 | 0.7214 | 0.8151 | 1.4546 | 0.0000 | 0 | 0.6591 | 0.6066 | 0.7214 |
| `B1.1-B` (IM) | declared ablation, inner membrane | 0.7542 | 0.8378 | 0.6858 | 0.8079 | 1.7877 | 0.0000 | 0 | 0.6177 | 0.5620 | 0.6858 |

### Complete Per-SearchMap Breakdown (`locked_dev`, `6` maps; `B1.1-C` primary & `B1.1-B` non-promotable ablation vs untouched `v0.1.0 4d57361`)

| SearchMap | Elig rows (OM+IM) | `v0.1.0` BF1 / Cov | `B1.1-C` BF1 (`delta`) | `B1.1-C` P / R | `B1.1-C` Cov / Disp (px) | `B1.1-C` Ord / Cls | `B1.1-C` Strict BF1 / P | `B1.1-B` BF1 / Cov / Strict BF1 (non-promotable) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `20250629_232628` (`10` tiles, `3` arcs) | 23774 | 0.7061 / 0.5492 | 0.7563 (`+0.0502`) | 0.8611 / 0.6743 | 0.8090 / 1.8507 | 0.0000 / 0 | 0.6514 / 0.6301 | 0.7758 / 0.8196 / 0.6751 |
| `20250630_013149` (`12` tiles, `4` arcs) | 30114 | 0.6862 / 0.5292 | 0.7768 (`+0.0906`) | 0.8293 / 0.7305 | 0.8178 / 1.4016 | 0.0000 / 0 | 0.6714 / 0.6212 | 0.7789 / 0.8188 / 0.6749 |
| `20250630_022609` (`12` tiles, `6` arcs) | 48426 | 0.6799 / 0.5352 | 0.7124 (`+0.0325`) | 0.8059 / 0.6383 | 0.7648 / 1.8296 | 0.0000 / 0 | 0.6147 / 0.5928 | 0.7259 / 0.7757 / 0.6339 |
| `20250630_024108` (`13` tiles, `5` arcs) | 28050 | 0.6369 / 0.4928 | 0.8239 (`+0.1870`) | 0.8654 / 0.7862 | 0.8942 / 1.6362 | 0.0000 / 0 | 0.6831 / 0.6040 | 0.8255 / 0.8874 / 0.6868 |
| `20250630_033356` (`30` tiles, `21` arcs) | 71132 | 0.7015 / 0.5533 | 0.7269 (`+0.0254`) | 0.8313 / 0.6458 | 0.7643 / 1.6890 | 0.0000 / 0 | 0.5724 / 0.5139 | 0.7308 / 0.7736 / 0.5789 |
| `20250630_035030` (`13` tiles, `11` arcs) | 34062 | 0.6915 / 0.5524 | 0.8409 (`+0.1494`) | 0.9097 / 0.7817 | 0.8644 / 1.4163 | 0.0000 / 0 | 0.6665 / 0.5809 | 0.8440 / 0.8667 / 0.6719 |

### Autonomous `M23` Locked Morphometry Summary (`B1.1-C`, annotation-free, descriptive single-view)

- **Denominators & abstention rates:** `6` SearchMaps, `294` tiles (`172` with Stage-2 run, `170` with valid segment; `tile_abstention_rate = 0.4218`); `523` candidate runs (`486` `MEASURED`, `37` `ABSTAINED_SHORT_RUN`; `run_abstention_rate = 0.0707`); `2538/2538` valid segments (`segment_abstention_rate = 0.0000`); `240190/241668` valid rows (`row_abstention_rate = 0.0061`).
- **Per-run medians (`IQR`, `n`):** `d_peri_median_nm = 29.6341 nm` (`IQR 5.7653`, `P10-P90 22.6564-36.5723 nm`, `n=486`); `d_peri_dp_median_nm = 28.9805 nm` (`IQR 4.5543`, `n=486`); `H_d = 0.3110` (`IQR 0.1221`, `n=486`); `|kappa|@102nm = 0.004368 / nm` (`IQR 0.002101`, `n=485`); `|kappa|@204nm = 0.001856 / nm` (`IQR 0.000754`, `n=381`); `|kappa|@408nm = 0.001713 / nm` (`IQR 0.000779`, `n=276`).
- **Per-segment medians (`IQR`, `n`):** `d_peri_nm = 29.5980 nm` (`IQR 8.5256`, `n=2538`); `d_peri_dp_nm = 30.0776 nm` (`IQR 4.6672`, `n=2538`); `H_d = 0.2375` (`IQR 0.1559`, `n=2538`); `|kappa|@102nm = 0.004155 / nm` (`n=2537`); `|kappa|@204nm = 0.001898 / nm` (`n=2427`); `|kappa|@408nm = 0.001741 / nm` (`n=1898`).
- **Descriptive disclosure:** Single-view `M23` morphometry readouts are descriptive and exploratory on this split; cross-view physical repeatability (`L2`) remains unresolved because the multi-view registration branch stopped at Kill Gate `A1`.

### Sealed Partition, File-Size & Digest Provenance

- **`sealed_test` exclusion:** `sealed_test` was never opened (`sealed_test_touched = False`) and remains permanently excluded because `A1` registration termination left multi-view `L2` unmet.
- **Artifact sizes (`< 10 MiB` per file):** Every file in `bench/results/2026-12-17-1-19-v11-locked-reread/` is strictly under `10 MiB` (largest: `predictions_b1_1_c.npz` at `3,647,262 B` and `predictions_b1_1_b.npz` at `3,621,177 B`), so no artifact needed relocation outside the tracked results folder.
- **Digest provenance:** Lines 1-47 of this file (`2959 B`) remain byte-for-byte identical to the original `run_record.json` digest (`394d6696f92e0dc08c4e0b7dd458bcebf8885a7d4e8e54b79daa6cfef935ed09`), while `run_record.json` and all 6 other generated result/prediction files remain untouched. Final appended `NOTES.md` and unchanged output digests are recorded separately in `notes_addendum_sha256.json`.
