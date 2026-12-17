# Locked Development Review Evaluation (Prior-Exposed)

- Split: `dev_review_v2_prior_exposed` (locked_dev (prior-exposed review)). The reviewers had prior exposure to these maps, so every number below is a development-review number and not an independent test result.
- Claim level: strict_level `L0`, ratified_level `L1` (ratified 2026-12-16T10:20:47+09:00; aggregation unit: pooled eligible rows per membrane).
- Classical geometry audit: pass = True; rule 1 ok = True; rule 2 coverage OM 0.5510, IM 0.5265; pooled coverage 0.5388 (126912 of 235558 eligible rows).
- Detector: retired at the feasibility screen and not executed here; no threshold was fitted and no break call was made. `L_min` is unresolved and `break_count` is `null` (not measured, not a count).
- Blind `Q_eval` packet: committed before review; status `INSUFFICIENT_PACKET`.
- Inspection crops: the emitted inspection crops form a descriptive visual QC packet only, under the retired-detector `INSUFFICIENT_PACKET` status. The original quota failure is preserved with zero redraws, and this packet is distinct from a qualifying `Q_eval` packet.
- Morphometry: `d_peri` is reported descriptively only. Paired repeatability is UNRESOLVED (pair MAE 3.22 nm, 23 arcs) under the frozen registration criteria.
- Compute: 0 GPU-h spent by this read; replay reserve 2.5 GPU-h intact = True.
- Release: DEV_ONLY_READY; v0.2.0 is blocked. Sealed maps were not accessed or displayed.
