<div align="center">

# Z² Probe · Challenge 1.19 (TileBac) `v1.1.1`

**Autonomous Physics-Guided Cryo-EM Bacterial Envelope Localization & Single-View Detectability Limits (`0.293 e⁻/Å²`)**

Machine Learning for Microscopy Hackathon 3 (MLM3) · Challenge 1.19 (TileBac) · Team Z² Probe · Okayama University, Japan

[![CI](https://img.shields.io/github/actions/workflow/status/wong-ziyi/z2probe-mic3-tilebac/ci.yml?branch=main&label=CI)](https://github.com/wong-ziyi/z2probe-mic3-tilebac/actions/workflows/ci.yml)
[![Release](https://img.shields.io/static/v1?label=release&message=v1.1.1&color=0969da)](https://github.com/wong-ziyi/z2probe-mic3-tilebac/releases/tag/v1.1.2)
[![License: MIT](https://img.shields.io/badge/license-MIT-2da44e)](LICENSE)
[![Interactive Explorer](https://img.shields.io/badge/Interactive%20Explorer-Online-8250df)](https://www.wong-ziyi.com/z2probe-mic3-tilebac/)
[![HF Weights](https://img.shields.io/badge/Weights-Hugging%20Face%2063.17%20MiB-f59e0b)](https://huggingface.co/W751747834/z2probe-mic3-tilebac-weights)

**[Two-Page Paper (PDF)](https://github.com/wong-ziyi/z2probe-mic3-tilebac/releases/download/v1.1.2/Z2Probe_Challenge_1_19_Report.pdf)** · **[Two-Minute Video (1080p MP4)](https://github.com/wong-ziyi/z2probe-mic3-tilebac/releases/download/v1.1.2/Z2Probe_Challenge_1_19_Video_1080p.mp4)** · **[Interactive Reviewer Explorer](https://www.wong-ziyi.com/z2probe-mic3-tilebac/)** · **[External Weights (HF Hub)](https://huggingface.co/W751747834/z2probe-mic3-tilebac-weights)** · **[Run on Your Own Tile](#quick-start--run-on-your-own-tilebac-tile)**

</div>

---

This repository quantifies bacterial outer-membrane (OM) and inner-membrane (IM) geometry in ultralow-dose (`0.293 e⁻/Å²`, `2.128 nm/px`) cryo-EM montages of *Pantoea* sp. YR343 and establishes when single-view break counting is physically identifiable:

- **Autonomous Two-Stage Pipeline (`v1.1.0` / `v1.1.1`):** Requires **zero manual annotation prior at inference**. Stage 1 is a 5-fold cross-validation ensemble of one lightweight whole-cell U-Net (`RegionRimUNet4x`, 4-way dihedral TTA, `63.17 MiB` external checkpoints on Hugging Face Hub — *five CV folds of one architecture, not the five organizer pretrained architectures*, which mix AGPL/non-commercial/external weights we kept separate for permissive standalone deployment). Stage 2 refines sub-pixel OM/IM contours via an evidence-gated `±4 px` coupled physics dynamic program (`B1.1-C`).
- **Frozen Classical Baseline & Physics Audit (`v0.1.0`):** Preserved untouched alongside our step-orthogonal CTF detectability gate, five-category artefact taxonomy (`A1`–`A5`), overlap-registration negative control, and 42-run structure-aware active-learning study.

![Physics-guided autonomous localization and ultralow-dose failure anatomy](docs/assets/fig1_mechanism_and_cryoem.png)

---

## Quick Start & Run on Your Own TileBac Tile

### 1. Install & Instant CPU Demo (No PyTorch, No Downloads, `< 5 s`)

```bash
git clone https://github.com/wong-ziyi/z2probe-mic3-tilebac && cd z2probe-mic3-tilebac
python -m venv .venv && . .venv/bin/activate
make install        # pip install -e ".[test]" (pure CPU; PyTorch not required)
make infer-demo     # runs scripts/tb_1_19_infer.py --demo-synthetic -> runs/infer_demo/
make replay         # offline verification of frozen code, manifests, receipts & Explorer (~4 s on CPU)
make test           # full unit, isolation, provenance, inference & Explorer test suite
```

### 2. Run End-to-End Inference on Any Native `4096×4096` TileBac Tile (`.mrc`, `.npy`, `.tif`, `.png`)

```bash
# Install PyTorch (CPU or CUDA wheel for your platform)
pip install torch

# Fetch & SHA-256 verify all 5 external fold checkpoints (63.17 MiB) from Hugging Face Hub:
python scripts/fetch_v11_weights.py \
  --base-url https://huggingface.co/W751747834/z2probe-mic3-tilebac-weights/resolve/88e02f26b2e3d12f21121a7836d0efe1991338fb \
  --out runs/1_19_v11/checkpoints/v11_ensemble

# Run autonomous inference on a native 4096x4096 TileBac micrograph (use DEVICE=cuda if GPU is available):
make infer IMAGE=/path/to/native_tile.mrc OUT=runs/my_tile DEVICE=cpu

# Or invoke the CLI directly (without reference masks):
python scripts/tb_1_19_infer.py \
  --image /path/to/native_tile.mrc \
  --weights runs/1_19_v11/checkpoints/v11_ensemble \
  --device cpu \
  --out runs/my_tile

# Optional: add post-prediction accuracy scoring against reference masks:
python scripts/tb_1_19_infer.py \
  --image /path/to/native_tile.mrc \
  --weights runs/1_19_v11/checkpoints/v11_ensemble \
  --device cpu \
  --out runs/my_tile \
  --om-mask /path/to/om_mask.png \
  --im-mask /path/to/im_mask.png
```

*(Backup weight mirror: replace `--base-url` with `https://github.com/wong-ziyi/z2probe-mic3-tilebac/releases/download/v1.1.2`. Verified live on native `4096×4096` `Tile_30522420_31.mrc` in `6.8 s` on RTX 3090.)*

**Outputs written to `runs/my_tile/`:**
- `overlay.png` — Colorblind-safe Okabe-Ito cryo-EM overlay (OM colored by local apparent `d_peri`, IM cyan, `200 nm` scale bar, break-status banner).
- `contours.json` & `contours.csv` — Sub-pixel OM/IM trajectories (`membrane`, `trace_id`, `point_idx`, `x_px`, `y_px`).
- `morphometry.csv` — Per-segment apparent `d_peri` (nm), `H_d`, and multi-scale `|κ|` (`102/204/408 nm`).
- `summary.json` — Localization summary, morphometry, polar/lateral summary, modeled `D_m(204/306/408 nm)` ceiling vs `2.58`, `A1`–`A5` shares, reason-coded unavailable biological break counts (`null`), and structure-aware active-learning triage score.
- `provenance.json` — Verified checkpoint SHA-256 digests, thresholds, device, and runtime (plus `metrics.json` when optional masks are supplied).

*(Three cleanly distinct verification layers: `make replay` checks frozen code, reported receipts, and the weight manifest offline on CPU; `scripts/fetch_v11_weights.py` downloads and verifies the actual checkpoint bytes against SHA-256; `scripts/tb_1_19_infer.py` runs actual micrograph inference with PyTorch. Stitched montages must be tiled to native `4096×4096` tiles before inference.)*

---

## Challenge 1.19 Seven-Output Coverage & Status

| # | Official Expected Output | Status in `v1.1.2` | Demonstrated Result / Honest Scope |
|---|---|---|---|
| 1 | Discontinuity detection & localization | **Feasibility ceiling + artefact localization** | Extended zero-prior OM/IM localization (`6/6` review maps won, `0.7623` primary / `0.6287` strict `BF1@5px`) + 5-category taxonomy (`A1` border, `A2` drift, `A5` noise-limited populated; `A3` single-view & `A4` replicated break candidates inactive because median `D_m(408 nm) < 2.58`). |
| 2 | Break count, missing length & continuity | **Withheld (`null`, reason-coded)** | Explicitly reported as `null` rather than zero because single-view `D_m(408 nm)` (`1.76 IM / 1.89 OM`) and overlap registration (`4.16 px` dev / `8.29 px` review) remain below feasibility; localization coverage (`80.6%`) is never substituted for biological continuity. |
| 3 | Polar/lateral & IM–OM break co-localization | **Measured dev null + co-localization N/A** | Development polar-vs-lateral contrast was null (`Δd_peri = 0.02 ± 0.79 nm`, `10` maps); biological IM–OM break co-localization is `null` (`NA_NO_QUALIFIED_DETECTOR`). |
| 4 | Separation, curvature & heterogeneity | **Demonstrated (apparent CTF fringes)** | Review autonomous apparent `d_peri = 29.60 nm/segment` (IQR `25.81–34.33`; `29.63 nm/run`, `H_d = 0.311`, `124/294 = 42.2%` tiles abstaining; classical cell-level `30.15 nm` with ~`6.0 nm` apparent fringe widths) + multi-scale `|κ|` at `102/204/408 nm`. |
| 5 | Cryo-EM overlay visualization | **Demonstrated + single-tile CLI export** | Real native cryo-EM overlays in Fig. 1b, online Interactive Cryo-EM Predictions Gallery & Popup Inspector (`43` specimens, `6.05 MiB`), and live `overlay.png` export on any user tile via `scripts/tb_1_19_infer.py`. |
| 6 | Measurement accuracy & reliability | **Demonstrated** | Dual primary + strict `BF1@5px` (`10.64 nm` tolerance), precision/recall shift, naive detector failure audit (`91.7%` intact alerts; `10.6%` calibrated `S(408)`), overlap registration controls, and dev repeatability bounds (`H_d r = 0.17`, `κ r = 0.24`). |
| 7 | Optional active learning workflow | **Demonstrated (42 runs)** | Structure-aware acquisition on unlabeled images followed by supervised retraining across `6` paired units (`1,200` updates): no consistent BF1 gain over uniform (`3/6` positive, mean `Δ = -0.0030`); exploratory `2.6×` tighter `K = 40` spacing SD (`0.74 vs 1.95 nm`). |

---

## Headline Quantitative Results

Evaluated in a single pass across six previously reviewed SearchMaps (`235,558` eligible rows, `50` arcs, `90` scored tiles — a prior-exposed comparison against our untouched `v0.1.0` baseline, **not** an unseen blind test). At native `2.128 nm/px` sampling, `5 px` tolerance corresponds to **`10.64 nm`**. Primary `BF1@5px` evaluates corridor-matched reference curves; strict point-wise `BF1@5px` additionally penalizes every unmatched predicted point.

| Method (`6` previously reviewed maps) | Primary BF1@5px | Precision@5px | Recall@5px | Coverage | Strict Point-Wise BF1@5px | Strict Precision@5px | Maps Won |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen baseline (`v0.1.0`, manual contour prior) | `0.6867` | `0.9675` | `0.5322` | `53.88%` | not recorded | not recorded | — |
| **Autonomous two-stage (`v1.1.0` primary, zero prior)** | **`0.7623`** (`+7.57 pp`) | `0.8451` | `0.6943` | **`80.57%`** | **`0.6287`** | `0.5744` | **`6/6`** |

- **Per-map wins (`6/6`):** `+2.54` to `+18.70 pp` (`OM 0.7754` / `IM 0.7491`), median displacement `1.632 px` (`3.47 nm`) vs `2.000 px`, `0.0%` ordering error, `0` border closures; paired dual-membrane `paired_bf1_5px = 0.5808`.
- **Pre-declared ablation:** Unconstrained snapping (`B1.1-B`) scored `0.7690` (`6/6`, strict `0.6384`) and was excluded by pre-evaluation protocol ([Protocol Amendment 3c](docs/protocols/protocol_amendment_3c_locked_reread_2026_12_17.md)) rather than substituted.
- **Evidence receipts:** [`locked_reread_summary.json`](bench/results/2026-12-17-1-19-v11-locked-reread/locked_reread_summary.json) and [`frozen_bundle.json`](bench/results/2026-12-17-1-19-v11-freeze/frozen_bundle.json) (SHA-256 `373eae90d7f8721452eeec55b85497fe88f597b28b8d04872dde8a6daf8b5c87`).

![6/6 autonomous localization gains, detectability ceiling, and closed-loop active learning](docs/assets/fig2_v11_results_ceiling_and_al.png)

---

## Interactive Reviewer Explorer

- **Online Web App:** [https://www.wong-ziyi.com/z2probe-mic3-tilebac/](https://www.wong-ziyi.com/z2probe-mic3-tilebac/)
- **Offline Single-File Copy:** [`docs/dashboard/index.html`](docs/dashboard/index.html) (`4.98 MiB`, self-contained with zero external network calls — open directly in any browser or rebuild via `make replay`).

---

## What Does Not Work and Scope

- **Sealed test split untouched:** Because overlap registration failed its `2.0 px` accuracy gate (`4.16 px` dev / `8.29 px` review) and single-view modeled detectability stayed below our `2.58` criterion (`1.76 IM / 1.89 OM`), all three sealed test SearchMaps remain permanently untouched and excluded. No script opens a sealed SearchMap.
- **Not a like-for-like comparison:** The `v0.1.0` baseline starts from an annotated contour prior, whereas `v1.1.0` runs without contours and carries unmatched false positives (primary precision `96.75% -> 84.51%`, strict precision `0.5744`, strict `v0.1.0` baseline unrecorded).
- **Single-pass ensemble evaluation:** The five-fold `float32` ensemble at fixed median thresholds (`t_int = 0.50`, `t_bnd = 0.35`) was evaluated once on the six review maps.
- **Apparent CTF fringes & morphometric caveats:** At `2.128 nm/px` (Nyquist `4.26 nm`), the ~`4–6 nm` lipid bilayer is unresolved; ~`30 nm` spacing reflects apparent CTF fringe separation (not bilayer thickness). Autonomous review spacing (`29.60 nm/segment`, `124/294 = 42.2%` tiles abstaining across `n = 6` maps) is uncalibrated and uses run/segment units distinct from cell-level `v0.1.0` (`30.15 nm`); autonomous `102 nm` curvature is `+21%` rougher on dev (`0.00381 vs 0.00315 nm⁻¹`), and paired dev repeatability fails for `H_d` (`r = 0.17`) and `102 nm` curvature (`r = 0.24`).
- **Active learning outcome:** `42` runs yield measured learning curves only (`3/6` positive `BF1@5px`, mean `-0.0030`); the narrower `K = 40` spacing spread is exploratory.

---

## Protocols, Provenance & Data

- **Pre-Frozen Protocols:** [Amendment 3](docs/protocols/protocol_amendment_3_v11_2026_12_16.md), [3a](docs/protocols/protocol_amendment_3a_phase2_2026_12_17.md), [3b](docs/protocols/protocol_amendment_3b_b1_1_2026_12_17.md), and [3c](docs/protocols/protocol_amendment_3c_locked_reread_2026_12_17.md).
- **Provenance Digest Ledger:** [`portable_provenance_v11.json`](bench/results/2026-12-17-1-19-v11-export-kit/portable_provenance_v11.json) and [`weights_manifest_v11.json`](weights_manifest_v11.json).
- **Upstream Dataset (Not Redistributed):** TileBac (*Pantoea* sp. YR343 ultralow-dose cryo-EM montages), Madugula, Massenburg, Williams et al. (2026), bioRxiv `10.64898/2026.06.08.731030`, ORNL Constellation DOI `10.13139/ORNLNCCS/3025229` (`LynnMass/tilebac-ULDM-benchmark-dataset`; exact training tile mirror `Lynnicia/TileBac-ultralow-dose-montage-tiles@32dcc64671a58d855fd46b29abd45978f7a43f89`). SearchMap-grouped split: [`split_1_19_v2.json`](bench/results/2026-12-16-1-19-rd-m0/split_1_19_v2.json).

---

## Pre-Hackathon, Audio & AI-Assisted Disclosures

- **Hackathon vs. Pre-Hackathon Boundary:** All Challenge 1.19 physics models, 5-fold U-Net geometry code, evidence-gated coupled DP, step-orthogonal CTF detectability ceiling, 5-category artefact taxonomy, active-learning harness, standalone inference CLI, interactive Reviewer Explorer, paper figures, and documentation were authored during Machine Learning for Microscopy Hackathon 3 (December 15–17, 2026) after problem release. Only the generic subprocess-isolation shell (`src/mic_agent/evaluator.py`, `episode.py`, `instrument.py`, `tools.py`, `log.py`) comes from our pre-hackathon open benchmark preparation scaffold.
- **Companion Video Audio:** The accompanying 2-minute video uses local `IndexTTS 2.5` speech synthesis in the team leader's voice for audio narration only; zero scientific micrographs, metrics, or plots are generated or modified.
- **AI-Assisted Development:** Team Z² Probe — **Kun Zhao** (Team Leader; Department of Oral Rehabilitation and Regenerative Medicine) and **Ziyi Wang** (Department of Advanced International and Information Dentistry), Graduate School of Medicine, Dentistry and Pharmaceutical Sciences, **Okayama University, Japan** — directed all scientific hypotheses, protocol freezes, verification audits, and publication decisions using AI coding and editorial assistants under human verification.

## License

Team-authored code and the five external Stage-1 checkpoints are licensed under the **MIT License** (see [`LICENSE`](LICENSE)), `Copyright (c) 2026 Okayama University`. Third-party packages (`numpy`, `scipy`, `matplotlib`, `jsonschema`, `pyyaml`, `pytest`, optional `torch`) and the upstream ORNL TileBac dataset retain their own licenses.
