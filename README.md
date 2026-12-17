<div align="center">

# Z² Probe · Challenge 1.19 (TileBac) `v1.1.0`

**Autonomous Physics-Guided Cryo-EM Bacterial Envelope Localization & Single-View Detectability Limits (`0.293 e⁻/Å²`)**

Machine Learning for Microscopy Hackathon 3 (MLM3) · Challenge 1.19 (TileBac) · Team Z² Probe · Okayama University, Japan  
MIT License · `Copyright (c) 2026 Okayama University`

[![CI](https://img.shields.io/github/actions/workflow/status/wong-ziyi/z2probe-mic3-tilebac/ci.yml?branch=main&label=CI)](https://github.com/wong-ziyi/z2probe-mic3-tilebac/actions/workflows/ci.yml)
[![Release](https://img.shields.io/static/v1?label=release&message=v1.1.0&color=0969da)](https://github.com/wong-ziyi/z2probe-mic3-tilebac/releases/tag/v1.1.0)
[![License: MIT](https://img.shields.io/badge/license-MIT-2da44e)](LICENSE)
[![Interactive Explorer](https://img.shields.io/badge/Interactive%20Explorer-Online%20Zero--CDN-8250df)](https://www.wong-ziyi.com/z2probe-mic3-tilebac/)
[![HF Weights](https://img.shields.io/badge/MIT%20Weights-Hugging%20Face%2063.17%20MiB-f59e0b)](https://huggingface.co/W751747834/z2probe-mic3-tilebac-weights)

**[Two-Page Paper (PDF)](https://github.com/wong-ziyi/z2probe-mic3-tilebac/releases/download/v1.1.0/Z2Probe_Challenge_1_19_Report.pdf)** · **[Two-Minute Video (1080p MP4)](https://github.com/wong-ziyi/z2probe-mic3-tilebac/releases/download/v1.1.0/Z2Probe_Challenge_1_19_Video_1080p.mp4)** · **[Interactive Reviewer Explorer](https://www.wong-ziyi.com/z2probe-mic3-tilebac/)** · **[External MIT Weights (HF Hub)](https://huggingface.co/W751747834/z2probe-mic3-tilebac-weights)** · **[What Does Not Work](#what-does-not-work-and-scope)** · **[Quick Start](#quick-start)**

</div>

---

This repository ships two releases side by side on native `2.128 nm/px` ultralow-dose (`0.293 e⁻/Å²`) cryo-EM montages of *Pantoea* sp. YR343:

- **`v1.1.0` (Promoted Autonomous Geometry):** A two-stage pipeline requiring **zero manual annotation prior at inference time**. Stage 1 is a 5-fold full-precision whole-cell U-Net ensemble with 4-way dihedral test-time augmentation (`63.17 MiB` external MIT weights on Hugging Face Hub, never vendored in Git); Stage 2 turns probability maps into outer-membrane (OM) and inner-membrane (IM) contours via an evidence-gated `±4 px` coupled physics dynamic program (`B1.1-C`).
- **`v0.1.0` (Frozen Classical Baseline):** The gate-controlled classical pipeline (`S0`) starting from an annotated prior contour, preserved untouched with its replay and provenance record alongside our analytic step-orthogonal CTF detectability ceiling, 5-class artefact atlas (`A1`–`A5`), and overlap registration audit.

![Physics-guided autonomous localization and ultralow-dose failure anatomy](docs/assets/fig1_mechanism_and_cryoem.png)

---

## Headline Results (`v1.1.0` Autonomous vs. Frozen `v0.1.0` Baseline)

One single-pass locked re-read of the six `locked_dev` SearchMaps (`235,558` eligible rows, `50` arcs, `90` scored tiles), labeled **`prior_exposed_reread`**. Because these maps were seen during earlier development, this is a falsification comparison against the untouched `v0.1.0` baseline — **not** an unseen held-out test.

| Method (`6` locked review maps, `prior_exposed_reread`) | Pooled BF1@5px | Precision@5px | Recall@5px | Coverage | Strict Point-Wise BF1@5px | Strict Precision@5px | SearchMaps Won |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline: `v0.1.0 4d57361 S0` (classical, manual contour prior) | `0.6867` | `0.9675` | `0.5322` | `53.88%` | not recorded | not recorded | — |
| **Promoted `v1.1.0` `B1.1-C` (zero prior, primary arm)** | **`0.7623`** (`+0.0757`) | `0.8451` | `0.6943` | **`80.57%`** | **`0.6287`** | `0.5744` | **`6/6`** |

- **Gain (`FALSIFICATION_BAR_MET`):** Pooled `BF1@5px` rises from `0.6867` to **`0.7623`** (`+0.0757` = `+7.57 pp`, `2.5×` the pre-frozen `+0.03` bar; `OM 0.7754` / `IM 0.7491`), winning **`6/6` SearchMaps** (`+2.54` to `+18.70 pp`), lifting coverage from `53.88%` to **`80.57%`** (`+26.7 pp`), and reducing median displacement from `2.000 px` to **`1.632 px` (`3.47 nm`)** with `0.0%` ordering error and `0` border closures.
- **Precision Trade-off & Strict Metrics:** The gain is recall- and coverage-driven. Official `Precision@5px` shifts from `0.9675` to `0.8451` (`-12.24 pp`). Under the strict point-wise scorer (counting every unmatched predicted point), `B1.1-C` reaches `BF1@5px = 0.6287` with strict precision `0.5744`; paired dual-membrane `paired_bf1_5px = 0.5808`.
- **Pre-Declared Ablation Discipline:** Unconstrained ablation `B1.1-B` scored `0.7690` (`6/6` maps, strict `0.6384`), but was pre-declared non-promotable in [Protocol Amendment 3c](docs/protocols/protocol_amendment_3c_locked_reread_2026_12_17.md) before the run and intentionally not substituted.
- **Detectability Ceiling, Artefact Atlas & Active Learning:** At `L = 408 nm`, median modeled single-view detectability `D_m(408 nm)` stays below our `2.58` feasibility threshold on both review (`1.890 OM / 1.761 IM`) and development (`1.949 OM / 1.842 IM`) cohorts, and translation-only overlap registration fails its `2.0 px` gate (`4.16 px` across `68` dev arcs, `AUC 0.736`; `8.29 px` across `27` review arcs, `p = 0.100`). Break counting is retired (`break_count: null`, `A3/A4 = N/A`) across `294,814` review intervals (`54.8% A5`, `29.0% A2`, `16.2% A1`). Across `42` from-scratch active-learning runs (`6` paired seed × fold units, `1,200` updates), active learning shows no consistent `BF1@5px` advantage over uniform sampling (`3/6` positive, mean `Δ = -0.0030`), with an exploratory `2.6×` narrower apparent `d_peri` SD at `K = 40` (`0.74 vs 1.95 nm`).
- **Evidence Receipts:** [`locked_reread_summary.json`](bench/results/2026-12-17-1-19-v11-locked-reread/locked_reread_summary.json), [`frozen_bundle.json`](bench/results/2026-12-17-1-19-v11-freeze/frozen_bundle.json) (SHA-256 `373eae90d7f8721452eeec55b85497fe88f597b28b8d04872dde8a6daf8b5c87`), and [Protocol Amendment 3c](docs/protocols/protocol_amendment_3c_locked_reread_2026_12_17.md).

![6/6 autonomous localization gains, detectability ceiling, and closed-loop active learning](docs/assets/fig2_v11_results_ceiling_and_al.png)

---

## What Does Not Work and Scope

- **Scope Rule (`sealed_test` Permanently Excluded):** `A1 = KILL -> L2 unmet -> sealed_test permanently excluded`. Because single-view break detectability and rigid overlap registration remain below feasibility, all three sealed test SearchMaps remain permanently untouched and excluded. No script here opens a sealed SearchMap.
- **Not a Like-for-Like Comparison:** The `v0.1.0` baseline starts from an annotated contour prior, whereas `v1.1.0` is fully annotation-free and carries the unmatched false-positive penalty.
- **Precision Cost & Unrecorded Strict Baseline:** Official `Precision@5px` drops `-12.24 pp` (`0.9675 -> 0.8451`), strict point-wise precision is `0.5744`, and `v0.1.0` did not record strict point-wise metrics.
- **Single-Pass Ensemble Evaluation:** The 5-fold `float32` ensemble at fixed median thresholds (`t_int = 0.50`, `t_bnd = 0.35`) was evaluated for the first and only time on `locked_dev` (`prior_exposed_reread`).
- **Apparent CTF Fringes & Descriptive Morphometry:** At `2.128 nm/px` (Nyquist `4.26 nm`), the ~`4–6 nm` lipid bilayer is unresolved; autonomous apparent `d_peri` (`29.60 nm/segment`, `29.63 nm/run`; `124/294 = 42.2%` tiles abstaining across `n = 6` maps) is an uncalibrated single-view description on run/segment units distinct from cell-level `v0.1.0` (`30.15 nm`), and autonomous `102 nm` curvature is `+21%` rougher on development (`0.00381 vs 0.00315 nm⁻¹`) while `204 nm` agrees (`0.00181 vs 0.00179`).
- **Active Learning Scope:** `42` runs yield measured learning curves only (`3/6` positive `BF1@5px`, mean `-0.0030`); the `K = 40` spacing spread reduction is exploratory.

---

## Quick Start

Tier-1 verification requires **CPU only**, **no PyTorch**, **no external weights**, and **no raw micrographs**:

```bash
git clone https://github.com/wong-ziyi/z2probe-mic3-tilebac && cd z2probe-mic3-tilebac
python -m venv .venv && . .venv/bin/activate
make install        # pip install -e ".[test]" (pure CPU; PyTorch not required)
make test           # 11 test suites (unit, isolation, provenance & dashboard checks)
make replay         # offline Tier-1 replay of both v0.1.0 & v1.1.0 (< 5 s on CPU)
```

`make replay` runs `scripts/tb_1_19_replay.py` (`v0.1.0`) and `scripts/tb_1_19_replay_v11.py` (`v1.1.0`), authenticating every frozen code file, execution-layer file, protocol pin, locked re-read receipt, weights manifest, and portable provenance digest by SHA-256 (failing closed with exit code `1` on a single-byte change), running a deterministic synthetic geometry check, and regenerating the zero-CDN Explorer at `runs/replay_v11/review_v11.html`.

---

## External MIT Weights (Hugging Face Hub & GitHub Release)

The five full-precision (`float32`) Stage-1 U-Net checkpoints (`66,237,432` bytes = `63.17 MiB`, MIT License, fitted exclusively on the `10` tuning SearchMaps) are **not** stored in Git. Their byte lengths and SHA-256 digests are pinned in [`weights_manifest_v11.json`](weights_manifest_v11.json) (identical copy at [`bench/results/2026-12-17-1-19-v11-export-kit/weights_manifest_v11.json`](bench/results/2026-12-17-1-19-v11-export-kit/weights_manifest_v11.json)).

Fetch and verify all 5 checkpoints directly from **Hugging Face Hub** (pinned at commit `88e02f26b2e3d12f21121a7836d0efe1991338fb`):

```bash
python scripts/fetch_v11_weights.py   --base-url https://huggingface.co/W751747834/z2probe-mic3-tilebac-weights/resolve/88e02f26b2e3d12f21121a7836d0efe1991338fb   --out runs/1_19_v11/checkpoints/v11_ensemble
```

*(Backup GitHub Release mirror: replace `--base-url` with `https://github.com/wong-ziyi/z2probe-mic3-tilebac/releases/download/v1.1.0`, or audit an existing folder with `--verify-only`.)* Every download streams to a temporary `.part` file and atomically verifies both exact byte length and SHA-256 before placement; any mismatch fails closed (`exit 1`) without leaving unverified bytes on disk.

### Optional PyTorch Dependency (Tier 2)
`torch` (`BSD-3-Clause`, with `Apache-2.0`, `BSL-1.0`, and `MIT` wheel components) is needed only for GPU/checkpoint micrograph inference or retraining (`scripts/tb_1_19_v11_*.py`, `colab/run_1_19_v11_*.py`). It is intentionally omitted from `pyproject.toml` so automated Tier-1 licence checks remain clean and CPU-light.

---

## Interactive Reviewer Explorer (Zero-CDN)

- **Online Web Explorer:** [https://www.wong-ziyi.com/z2probe-mic3-tilebac/](https://www.wong-ziyi.com/z2probe-mic3-tilebac/)
- **Offline Single-File Copy:** [`docs/dashboard/index.html`](docs/dashboard/index.html) (`4.98 MiB < 10 MiB`, zero external CDNs or network calls — open directly in any browser, or regenerate via `make replay`).

---

## Protocols, Provenance & Data

- **Pre-Frozen Protocols:** [Amendment 3](docs/protocols/protocol_amendment_3_v11_2026_12_16.md), [3a](docs/protocols/protocol_amendment_3a_phase2_2026_12_17.md), [3b](docs/protocols/protocol_amendment_3b_b1_1_2026_12_17.md), and [3c](docs/protocols/protocol_amendment_3c_locked_reread_2026_12_17.md).
- **Portable Provenance Digest Ledger:** [`portable_provenance_v11.json`](bench/results/2026-12-17-1-19-v11-export-kit/portable_provenance_v11.json) (SHA-256 digests of frozen code, release files, external weights, excluded large prediction archives, and amendments).
- **Upstream Cryo-EM Dataset (Not Redistributed):** TileBac (*Pantoea* sp. YR343 ultralow-dose cryo-EM montages), ORNL Constellation DOI `10.13139/ORNLNCCS/3025229`, bioRxiv `10.64898/2026.06.08.731030`, MIT mirror `Lynnicia/TileBac-ultralow-dose-montage-tiles@32dcc64671a58d855fd46b29abd45978f7a43f89`. SearchMap-grouped split: [`split_1_19_v2.json`](bench/results/2026-12-16-1-19-rd-m0/split_1_19_v2.json).

---

## Pre-Hackathon, External Tooling & AI-Assisted Disclosures

- **Hackathon vs. Pre-Hackathon Boundary:** All Challenge 1.19 physics models, 5-fold U-Net geometry code, evidence-gated coupled dynamic programming, step-orthogonal CTF detectability ceiling, 5-class artefact atlas, closed-loop active-learning experiments, interactive Reviewer Explorer, paper figures, and documentation were authored during Machine Learning for Microscopy Hackathon 3 (December 15–17, 2026) after problem release. The generic subprocess-isolation runner shell (`src/mic_agent/evaluator.py`, `episode.py`, `instrument.py`, `tools.py`, `log.py`) comes from our pre-hackathon open MIT benchmark preparation scaffold.
- **Companion Video Audio Disclosure:** The accompanying 2-minute presentation video uses local `IndexTTS 2.5` speech synthesis in the team leader's voice for audio narration only; zero scientific micrographs, metrics, or plots are generated or modified.
- **AI-Assisted Development:** Team Z² Probe — **Kun Zhao** (Team Leader; Department of Oral Rehabilitation and Regenerative Medicine) and **Ziyi Wang** (Department of Advanced International and Information Dentistry), Graduate School of Medicine, Dentistry and Pharmaceutical Sciences, **Okayama University, Japan** — directed all scientific hypotheses, protocol freezes, verification audits, and publication decisions, using AI coding and editorial assistants under human verification.

## License

MIT License (see [`LICENSE`](LICENSE)), `Copyright (c) 2026 Okayama University`. Third-party packages and the upstream ORNL TileBac dataset retain their respective licenses.
