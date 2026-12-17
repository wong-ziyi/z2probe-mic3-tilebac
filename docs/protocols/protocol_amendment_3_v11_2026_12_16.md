# Challenge 1.19 (`TileBac`) — Protocol Amendment 3 & `v1.1.0` Breakthrough Extension Brief

- **Issued & Frozen (Pre-Run per `B-2`):** `2026-12-16 22:40 JST` · **Branch / Worktree:** `feat/challenge-1-19-v11` at `/tmp/wt_mic119_v11` (branched from two-family approved `c113f66`)
- **Authorization:** User explicit go-ahead (`2026-12-16 22:28 JST`) authorizing high-ROI scientific extensions across all Challenge `1.19` Expected Outputs (`EO1–EO7`) and Google Colab GPU utilization (`U-4`, `6,838.77 CU` balance / `4,338.77 CU` headroom above `2,500 CU` floor; hard `v1.1.0` Colab budget cap `<= 500 CU`).
- **Co-Designed by Two-Family Strategy Council (`RT-2`/`RT-4`):** Independent code-verified diagnoses from **GPT 6.3 Astra** and **Claude Fable 5.2** (`$0.00` paid spend on free `tier1_oauth`).
- **Immutable Safety Net (`v0.1.0`, `B-2`/`B-3`):** Frozen `v0.1.0` on `origin/main_branch@c113f66` (`a2b1e65` frozen `S0`, `4d57361` locked dev, `517c191` M5 kit, `c113f66` deliverables) stays **100% untouched**. All original `v0.1.0` failures (`strict L0`, `Rule 3 FAIL`, `G1a SKIPP`, `23 < 30` paired arcs, `INSUFFICIENT_PACKET`) stay reported verbatim alongside any `v1.1.0` results. If `v1.1.0` misses its gates or deadline (**`2026-12-17 22:00 JST`**, preserving `>= 11.8 h` ahead of the `Dec 18 09:48 JST` buffer), we ship `v0.1.0` + Workstream E cleanly.

---

## 1. Code-Verified Root Causes of `v0.1.0` Bottlenecks (Both Model Families Converged)

1. **Rule 3 Registration (`src/mic_agent/tilebac_1_19/registration.py`):**
   - `registration.py` already performs 2D phase correlation (`phase_correlate_2d`), but `measure_withheld_landmark_residual()` evaluates displacement on **32-row × ±48 px** straight membrane patches (`d' ≈ 0.8`) within a `±8 px` search box, where a random noise peak has mean radius **`~6.1 px`** (matching observed tune `6.06 px` and locked `8.29 px` vs `9.09 px` 180° null, `p=0.100`). Meanwhile known-shift recovery on real crops is `0.17 px` and `tile_to_montage_ncc_median = 0.9078`.
2. **Strict `L0` Geometry (`unet.py`, `scripts/tb_1_19_track_s.py`, `geometry.py`):**
   - `S11`'s `0.665` crop `val_bf1` vs `0.491` full-tile `BF1` came from 5 concrete defects:
     (a) **59,111 off-cell false positives** (`crop_corners` drew only 1 background crop per 3 cell crops, `>512 px` from cells -> zero hard negatives; precision crashed `0.887` matched-only -> `0.537` official);
     (b) **MOPSglu domain shift** (Fold 0 had 0 MOPSglu maps -> `BF1 0.30–0.33` on MOPSglu vs `0.60–0.64` on r2a);
     (c) **Longest-path-only tracer** (`extract_open_contours` kept only 1 path per component -> `3,870` polylines, recall `0.45`);
     (d) **Small `1×` 200 nm context** (smaller than one cell width) and crop-band max-pool selection (`~7.07 px` diagonal) mismatched to tile-level Euclidean `5 px` `BF1`;
     (e) **S0 oracle-prior asymmetry:** Classical `S0` achieves `0.9675` precision ONLY by conditioning on the annotated contour prior, and loses recall (`0.5322`) / coverage (`0.5388`) by packing non-overlapping 192-row blocks.
3. **Single-View `G1a` & Multi-View `L3` Physics (`glrt.py`):**
   - Single-view locked `D_m(408 nm) = 1.89 OM / 1.76 IM < 2.58`. Even ideal independent-noise coherent 2-view fusion (`sqrt(2)`) yields only `2.67 OM / 2.49 IM` at 408 nm (destroyed by noise correlation `ρ > 0.074`), `G2` requires both 306 and 408 nm, and `tune` has `0` packed replicated blocks against `100` intact / `99` cell floors. Therefore **`L3` qualification is NOT a critical-path target**; Workstream C delivers a rigorous **empirical `0.293 vs 0.586 e⁻/Å²` multi-view dose-vs-detectability curve + denoiser gap-retention falsifier**.
4. **Excluded Leakage / Physically Unsound Traps:**
   - **DO NOT** use upstream `1024-U-Net-ULDM.pt` as our submitted model (upstream Roboflow split leaked `8/8` parent SearchMaps across train/val; at most cite as a leak-exposed external reference if needed).
   - **DO NOT** use Noise2Void blind-spot denoising on raw cryo-EM (`lag-1 = 0.58–0.73` correlated ice noise requires a `~4 px` blind spot that erases the `4.26 nm` CTF fringe).

---

## 2. Prioritized `v1.1.0` Workstreams, Decision Tree & Kill Gates

All development runs **strictly on the `10` `tune` SearchMaps** (5-fold SearchMap-grouped CV in `split_1_19_v2.json`). **ZERO** access to `locked_dev` during development and **ZERO** access to `sealed_test/` (`3` virgin maps). Any data uploaded to Google Colab MUST be a **tune-only** `4×`-binned compact cache (`<400 MB`, allowlist-verified against `split_1_19_v2.json` — zero `locked_dev` or `sealed_test` pixels ever leave the machine!).

### Workstream E (`EO5`, P0 — Immediate Parallel Track, CPU, `~95%` certainty)
- **Owner:** Dedicated subagent (`scripts/tb_1_19_dashboard_v11.py` + tests inside `/tmp/wt_mic119_v11`).
- **Scope:** Upgrade the static HTML dashboard to a **truly interactive, zero-CDN, `<12 MB` offline vanilla JS/Canvas/SVG Cryo-EM Explorer**:
  - Interactive SearchMap / cell selector, smooth mouse pan & wheel/button zoom on native cryo-EM crops/overlays.
  - Toggleable visualization layers (`Raw Cryo-EM`, `OM & IM Contours`, `A1–A5 Artefact Atlas`, `d_peri Separation`, `S0 vs v1.1 Comparison` when available).
  - Live click-to-inspect cell morphometry, uncertainty, split-tag badges (`strict=L0 / ratified=L1 / locked_dev_review` or `v1.1.0`), and MIT provenance table.
  - Must pass `check_page` (`0` external CDNs, `0` private paths/jargon, `<10 MiB`/file) and headless-Chrome DOM/interaction smoke tests. Ships immediately on `v0.1.0` data and auto-ingests `v1.1.0` if promoted.

### Workstream A (`EO4` + `Rule 3b`, P0 — Immediate CPU Sprint, `22:45 – 03:00 JST`)
- **Owner:** `1.19-worker` (`0bb98e7c`) inside `/tmp/wt_mic119_v11` (`src/mic_agent/tilebac_1_19/registration_v11.py` — keep frozen `registration.py` byte-identical!).
- **Step A0 (Census First, `<= 45 min`):** Compute exact `tune`-only physical overlap support census (valid common FOV, eligible paired arcs, independent cells/maps, independent `>= 128×128 px` 2D pole/bend withheld blocks, theoretical max replicated blocks).
  - **Kill Gate A0:** If `< 30` physical paired arcs across `>= 4` tune maps are geometrically possible, log `UNRESOLVED_BY_CENSUS` and terminate confirmatory paired repeatability cleanly.
- **Step A1 (Translation-Only Global-to-Local Registration, `2–3 h` CPU):**
  - Compare `A00` (frozen `v0.1.0`), `A10` (montage-prior + whole-common-overlap-strip band-pass 2D phase correlation, translation-only), and `A11` (`A10` + per-cell translation refinement within `±3 px`; NO ECC/affine overfitting at `0.293 e⁻/Å²`).
  - Evaluate strictly on **withheld `>= 128×128 px` 2D pole/bend blocks** (spatially disjoint from estimation mask) + **`180°` rotated-partner null** + **known-shift recovery**!
  - **Kill Gate A1 (`03:00 JST`):** Kill A (and Workstream C fusion) if 2D-block withheld residual median **`> 2.0 px`**, P90 **`> 5.0 px`**, mismatched-partner **`AUC < 0.90`**, or known-shift recovery **`> 0.5 px`**.

### Workstream B (`L0 -> L2` Autonomous Geometry + `EO4`, P0 — Main GPU Sprint, `22:45 – 10:30 JST`)
- **Owner:** `1.19-worker` (`0bb98e7c`) inside `/tmp/wt_mic119_v11` (`src/mic_agent/tilebac_1_19/geometry_v11.py`, `scripts/tb_1_19_v11_geometry.py`, Colab driver `colab/run_1_19_v11_geom.py` — keep all 23 frozen `v0.1.0` files byte-identical!).
- **Compute:** Local RTX 3090 (`24 GiB`) + Google Colab A100/L4 (`colab/colab_dispatch.sh` dry-run first, `--apply`, `<= 250 CU` for Workstream B, tune-only `4×`-binned cache).
- **Step B0 (`<= 45 min`):** Exact `S11` scorer decomposition (verify identical predictions under crop-band vs tile-Euclidean scoring) + build `4×`-binned **tune-only** training/eval cache.
- **Step B1 (Primary Arm — Standalone Autonomous 2-Stage Pipeline, ZERO annotation prior at inference!):**
  - **Stage 1 (Coarse Whole-Cell Region U-Net at `4×` binning):** `512×512` crops see whole quadrants & whole cells (`~4.3 µm` FOV!); trained on filled-polygon cell masks + rim probability maps with **`50%` uniform/hard-negative background crops**, **MOPSglu-stratified sampling**, `60–80` epochs, cosine LR, EMA, 360° flip/rot + Poisson-Gaussian shot-noise augmentation, multi-branch contour tracer (`>= 24 px`, NOT longest-path-only!), and **model selection strictly on tile-level Euclidean `BF1@5px`**! Compact MIT weights (`<15 MB`).
  - **Stage 2 (Physics-Constrained S0 Coupled DP Snap inside the Stage-1 predicted rim corridor):** Removes the annotation oracle completely while preserving S0's `~0.97` precision and true CTF-fringe alignment!
- **Step B2 (Secondary Comparison Arm — `S0-R` Coverage-Rescuing Refiner, explicitly labeled annotation-conditioned):** Recovers S0's dropped non-block rows cleanly; ALWAYS reported separately from autonomous B1 so autonomous segmentation and annotation-conditioned refinement are never conflated!
- **Kill Gate B-R1 (`03:00 JST`, Folds 0–1 on `tune`):** Kill B1 if Fold 0–1 full-tile Euclidean `BF1@5px < 0.69` or official precision `< 0.80` (diagnose & adjust once if clear bug; else pivot GPU budget to B2 + D).
- **Full 5-Fold `tune` OOF Gate (`09:30 JST`):** Promote B1 only if pooled 5-fold `tune` OOF achieves:
  - **`BF1@5px >= 0.75`**, **`coverage >= 0.70`**, **`median_disp <= 5.0 px`**, **`ordering_error <= 2%`**, **`0` border closures**, **`>= +0.03` BF1 over matched `S0`**, AND **no tune map `< 0.60`**!

### Workstream D (`EO7` Real Closed-Loop GPU Active Learning Curve, P1 — `03:00 – 11:00 JST`)
- **Owner:** `1.19-worker` (`0bb98e7c`) on Google Colab A100/L4 (`<= 180 CU`, tune-only `4×`-binned cache).
- **Design:** Real closed-loop retraining of fast Stage-1 Region U-Net at **`K = 8 -> 16 -> 24 -> 40` tiles**, **`3` random seeds × `2` SearchMap folds**, comparing **uniform random (`B-5`)** vs **strictly label-free structure-aware acquisition** (epistemic ensemble/TTA disagreement + defocus & media/image-feature diversity; ZERO annotation-derived features!).
- **Prospective Win Criterion:** Mean paired `ΔBF1@5px` over `K` `> 0` in **`>= 5/6`** seed×fold units. Regardless of win or tie, publish the exact measured `BF1(K)` & `d_peri(K)` learning curves honestly!

### Workstream C (`EO1–EO2` Multi-View Dose-vs-Detectability Curve + Denoiser Gap-Retention, P1 — Conditional on A1 Passing, `03:00 – 11:00 JST`)
- **Owner:** `1.19-worker` (`0bb98e7c`) on CPU / RTX 3090.
- **Design:** Inject identical matched synthetic splices (`L = 102, 204, 306, 408 nm`) into **BOTH** aligned views (`T` and `F`) of A1-passing overlap pairs; score at **`0.293 e⁻/Å²` (single-view)** vs **`0.586 e⁻/Å²` (coherent 2-view physical fusion)**, measure empirical inter-view noise correlation `ρ`, fit the exact empirical dose required to reach `D_m = 2.58`, AND run a **denoiser gap-retention falsifier** (train compact overlap-pair Noise2Noise denoiser on tune overlaps -> inject splices BEFORE denoising -> measure whether denoising hallucinates/fills true membrane gaps!).
- **Scope Lock:** `L3` break qualification remains `UNRESOLVED_BY_FLOOR` unless frozen `G2` (`306` & `408 nm`, `100` intact / `99` cell floors) is genuinely met; the dose-vs-detectability curve & gap-retention falsifier stand on their own as high-impact physical significance!

---

## 3. Prospective Freeze, `locked_dev` Re-Read & `G5 sealed_test/` Governance (`B-1..B-5`, `U-1..U-2`)

1. **Freeze (`10:30 JST` Dec 17):** Freeze winning `v1.1.0` code, weights, and thresholds into `bench/results/2026-12-17-1-19-v11-freeze/` with SHA-256 bundle manifest + blind two-family review BEFORE any locked or sealed read.
2. **Paired Repeatability (`L2` Gate):** Requires **Geometry PASS** + **Rule 3b PASS** (`<= 2.0 px` median, `<= 5.0 px` P90, `AUC >= 0.90` vs 180° null) + **independently traced per-view** paired `d_peri` **`MAE <= 6.4 nm`**, **`P90 <= 15.0 nm`**, **`>= 30` paired arcs across `>= 4` maps** (separately label any expanded autonomous-cell overlap pool without conflating with annotated-cell `L2`).
3. **`locked_dev` Re-Read (`prior_exposed_reread`, Falsification Only):** Because `G4_LOCKED_READ` is single-use (`4d57361`), running the frozen `v1.1.0` bundle ONCE on the `6` `locked_dev` maps requires **explicit human authorization**, MUST be labeled `prior_exposed_reread (falsification comparison vs v0.1.0 4d57361)`, and preserves `4d57361` untouched.
4. **`G5 sealed_test/` (`3` Virgin Maps — STRICTLY LOCKED UNLESS EXPLICIT HUMAN `morphology_only` AUTHORIZATION!):**
   - Wheel Controller will recommend asking Member #2 to unlock `sealed_test/` (`morphology_only` scope ONLY; detection remains hard-blocked by `INSUFFICIENT_PACKET`) **ONLY IF** ALL of the following hold by **`Dec 17 13:00 JST`**:
     - Frozen `v1.1.0` passes **strict `L2` on 5-fold `tune` CV AND `locked_dev` falsification** with **`BF1@5px >= 0.77`**, **`coverage >= 0.72`**, **`>= +0.03` BF1 over `v0.1.0` pooled and on `>= 5/6` maps**, **`Rule 3b median <= 1.8 px` / `P90 <= 4.5 px`**, and paired `d_peri` passes;
     - Clean-clone replay passes, zero licence/leakage/claim-lint failures;
     - Pre-registered 3-map sealed evaluation requires all `3/3` maps represented, `>= 30` independent paired arcs overall, unchanged numerical tolerances, and reports every map individually (pre-declaring any `>= 4`-map original floor as `unresolved_by_3map_census`).
   - If ANY condition is missed, keep `sealed_test/` **permanently untouched** and ship `v1.1.0-dev` (or fallback `v0.1.0` `c113f66` + Workstream E explorer).

---

## 4. Hard Schedule (JST, Dec 16–17)

| Window (JST) | Milestone | Hard Stop / Fallback |
|---|---|---|
| **Dec 16 22:45 – Dec 17 03:00** | **E** interactive explorer (parallel subagent) + **A0/A1** CPU registration + **B0/B1** Folds 0–1 on RTX 3090 / Colab | Kill Gates A1 & B-R1 at `03:00 JST` |
| **Dec 17 03:00 – 10:30** | **B** full 5-fold CV + **D** Colab real AL curve (`K=8..40`) + **C** empirical `0.293 vs 0.586` dose curve & gap-retention | Tune gate freeze by `10:30 JST` |
| **Dec 17 10:30 – 15:00** | `v1.1.0` freeze + two-family blind audit + (if authorized) single-pass `prior_exposed_reread` & conditional `G5` decision | If missed by `13:00 JST`, freeze dev-only `v1.1.0` |
| **Dec 17 15:00 – 22:00** | Clean-room MIT kit export, deliverables refresh (`Reporter`), strict lint, final two-family sign-off | **Hard stop `22:00 JST`** -> preserves `>= 11.8 h` for human recording & flip before `Dec 18 09:48 JST` buffer |
