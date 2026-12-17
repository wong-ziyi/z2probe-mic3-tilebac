# Copyright (c) 2026 Okayama University
# SPDX-License-Identifier: MIT
"""Confound falsifiers ``F1..F6`` for the Track M biomarkers on tune SearchMaps (``dev_fold 0-1`` only).

The unit of inference is the SearchMap: every test summarises a map first and then compares maps, so cells of one
map are never treated as independent. The primary effect of a biomarker is the polar minus lateral difference,
the mean over maps of ``median(polar) - median(lateral)``.

The six checks follow the frozen protocol numbering (roadmap section 4.4):

* ``F1_defocus``: drop the ``-10 um`` map ``20250630_025955``; tolerance rule on the primary effect.
* ``F2_dose_snr``: stratify units by ``flank_snr`` quartile; the stratified (Mantel-Haenszel-weighted) polar minus
  lateral effect must satisfy the tolerance rule. A Breslow-Day-style heterogeneity statistic across quartiles is
  reported as a diagnostic only, never as evidence of equivalence.
* ``F3_seam_proximity``: keep only units with ``d_seam_px > 64``; tolerance rule, plus the ``matched_seam_rates``
  control (share of seam-band units in polar and lateral regions).
* ``F4_polygon_offset_jitter``: needs at least five primary-effect estimates re-measured under ``+/- 2 px`` contour
  jitter with re-snapping; passes iff at least 4 of 5 satisfy the tolerance rule. Without them it is ``unresolved``.
* ``F5_border_proximity``: complete cells (``strict_complete``) with ``d_edge_px > 64`` and ``d_quadrant_px > 64``;
  tolerance rule.
* ``F6_media_clustering``: exact ``C(10, 2) = 45`` map-label permutations (2 ``MOPSglu`` against 8 ``r2a`` maps,
  smallest attainable p ``1 / 45``; exploratory). A ``C(16, 2) = 120`` variant exists only as an explicitly requested
  descriptive post-``G4`` mode.

Tolerance rule: same sign and ``|change| <= 25%`` of the primary effect. Statuses: ``pass``, ``confounded``,
``unresolved`` (frozen floor: fewer than 3 maps or 20 cells, or required evidence missing),
``not_evaluable_null_primary`` (``F1..F5`` when the primary effect is within ``EFFECT_MIN_SE`` map-level standard
errors of zero: there is no effect whose survival could be tested, so the check never passes) and
``descriptive_post_g4`` (``F6`` post-``G4`` mode only). Secondary analyses (defocus and medium group shifts,
curvature coupling, the covariate-adjusted polar/lateral coefficient, acquisition-order drift) are returned under
``extra_diagnostics`` and never enter a falsifier status. A status is a statement about confounding in the measured
biomarker. It carries no mechanism.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping

import numpy as np
from scipy import stats

from .schema import LOCKED_IDS, SEALED_IDS, TUNE_IDS

FALSIFIERS = ("F1_defocus", "F2_dose_snr", "F3_seam_proximity", "F4_polygon_offset_jitter", "F5_border_proximity",
              "F6_media_clustering")
NULL_PRIMARY = "not_evaluable_null_primary"
UNRESOLVED = "unresolved"
DESCRIPTIVE_POST_G4 = "descriptive_post_g4"
STATUSES = ("pass", "confounded", UNRESOLVED, NULL_PRIMARY, DESCRIPTIVE_POST_G4)
EXTRA_DIAGNOSTICS = ("defocus_group_shift", "medium_group_shift", "seam_border_distance_associations",
                     "curvature_coupling", "polar_lateral_adjusted", "acquisition_order")
BIOMARKERS = ("d_peri_nm", "H_d")
DISTANCE_KEYS = ("d_seam_px", "d_edge_px", "d_quadrant_px")
CURVATURE_KEY = "kappa_abs_102"
FLANK_SNR_KEY = "flank_snr"
F1_DROP_MAP = "20250630_025955"      # frozen: the single -10 um tune map
N_QUARTILES = 4
MIN_JITTERS = 5                      # frozen: five jitter replicates
F6_TUNE_LABELLINGS = 45              # frozen: C(10, 2)
F6_POST_G4_LABELLINGS = 120          # descriptive only: C(16, 2)

MIN_MAPS = 3                         # frozen floor: fewer maps is unresolved
MIN_CELLS = 20                       # frozen floor: fewer cells is unresolved
TOLERANCE = 0.25                     # frozen: same sign and |change| <= 25% of the primary effect
EXCLUSION_PX = 64.0                  # frozen: seam band and border proximity
JITTER_SURVIVAL_MIN = 4              # frozen: at least 4 of 5 jitters
ALPHA = 0.05                         # level of the association tests per falsifier (not frozen by the protocol)
ASSOCIATION_MIN_ABS_R = 0.20         # descriptive: smallest mean within-map rank correlation that is flagged
EFFECT_MIN_SE = 2.0                  # the tolerance rule is evaluated only if |primary| > 2 map-level SE
MIN_REGION_UNITS = 3
MIN_ASSOCIATION_UNITS = 8
LABEL_TUNE = "selection_biased_tune_oof"

PROTOCOL_CROSSWALK = {
    "F1_defocus": "protocol F1 (drop the -10 um map 20250630_025955: same sign, change <= 25%)",
    "F2_dose_snr": "protocol F2 (flank-SNR quartile stratification: same sign, change <= 25%; heterogeneity "
                   "diagnostic only). The biomarkers are continuous, so the stratified estimate is a "
                   "Mantel-Haenszel-weighted difference of medians rather than a CMH odds ratio",
    "F3_seam_proximity": "protocol F3 (exclude the seam band +/- 64 px, matched_seam_rates control)",
    "F4_polygon_offset_jitter": "protocol F4 (+/- 2 px jitter with re-snapping, >= 4/5)",
    "F5_border_proximity": "protocol F5 (complete cells, drop units <= 64 px from tile / quadrant borders)",
    "F6_media_clustering": "protocol F6 (exact C(10,2) = 45 tune map-label permutations, exploratory)",
}


# ------------------------------------------------------------------ helpers


def _value(record: Mapping, key) -> float:
    v = record.get(key)
    if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
        return math.nan
    v = float(v)
    return v if math.isfinite(v) else math.nan


def check_tune_scope(maps, require_tune: bool = True) -> None:
    """Refuse sealed or locked SearchMaps always, and (by default) any map outside the tune set."""
    maps = {str(m) for m in maps}
    if maps & SEALED_IDS or maps & LOCKED_IDS:
        raise PermissionError("falsifiers run on tune SearchMaps only (dev_fold 0-1)")
    if require_tune and not maps <= TUNE_IDS:
        raise PermissionError("unknown SearchMap ids: falsifiers run on the tune set only")


class _Table:
    """Column view of unit records."""

    def __init__(self, units):
        self.units = [u for u in units if isinstance(u, Mapping)]
        self.map = np.array([str(u.get("map")) for u in self.units], dtype=object)
        self.cell = np.array([f"{u.get('map')}|{u.get('cell', i)}" for i, u in enumerate(self.units)], dtype=object)
        self.region = np.array([u.get("region") if u.get("region") in ("polar", "lateral") else ""
                                for u in self.units], dtype=object)
        self.maps = sorted(set(self.map))
        self._cache = {}

    def col(self, key) -> np.ndarray:
        if key not in self._cache:
            self._cache[key] = np.array([_value(u, key) for u in self.units], float)
        return self._cache[key]

    def label(self, key) -> dict:
        """Map-level label (the first value seen on each map)."""
        out = {}
        for u in self.units:
            if u.get(key) is not None:
                out.setdefault(str(u.get("map")), str(u.get(key)))
        return out

    def flag(self, key) -> np.ndarray:
        """Boolean column: true only where the unit carries exactly ``True``."""
        return np.array([u.get(key) is True for u in self.units], bool)

    def n_cells(self, mask=None) -> int:
        return len(set(self.cell if mask is None else self.cell[mask]))


def _floor(n_maps: int, n_cells: int) -> list:
    reasons = []
    if n_maps < MIN_MAPS:
        reasons.append(f"n_maps<{MIN_MAPS}")
    if n_cells < MIN_CELLS:
        reasons.append(f"n_cells<{MIN_CELLS}")
    return reasons


def map_medians(table: _Table, key, mask=None) -> dict:
    y = table.col(key)
    keep = np.isfinite(y) if mask is None else np.isfinite(y) & mask
    return {m: float(np.median(y[keep & (table.map == m)])) for m in table.maps if (keep & (table.map == m)).any()}


def primary_effect(table: _Table, key, mask=None) -> dict:
    """Polar minus lateral difference of ``key``: the mean over maps of the within-map difference of medians.
    A map contributes if it has at least ``MIN_REGION_UNITS`` finite units in each region."""
    y = table.col(key)
    keep = np.isfinite(y) if mask is None else np.isfinite(y) & mask
    per_map = {}
    for m in table.maps:
        polar = y[keep & (table.map == m) & (table.region == "polar")]
        lateral = y[keep & (table.map == m) & (table.region == "lateral")]
        if len(polar) >= MIN_REGION_UNITS and len(lateral) >= MIN_REGION_UNITS:
            per_map[m] = float(np.median(polar) - np.median(lateral))
    v = np.array(list(per_map.values()), float)
    n = len(v)
    effect = float(v.mean()) if n else math.nan
    se = float(v.std(ddof=1) / math.sqrt(n)) if n >= 2 else math.nan
    return {"effect": effect, "se_map": se, "n_maps": n, "per_map": per_map,
            "evaluable": bool(n >= MIN_MAPS and math.isfinite(se) and abs(effect) > EFFECT_MIN_SE * se)}


def tolerance_rule(primary: Mapping, restricted: Mapping) -> dict:
    """Frozen survival rule: the restricted estimate keeps the sign of the primary one and differs from it by at
    most 25% of the primary effect (inclusive after rounding to 12 decimals). ``evaluable`` is false when the
    primary effect is within ``EFFECT_MIN_SE`` map-level standard errors of zero or the restricted estimate has
    fewer than ``MIN_MAPS`` maps; a non-evaluable rule neither passes nor fails."""
    p, r = primary["effect"], restricted["effect"]
    out = {"primary": p, "restricted": r, "n_maps_primary": primary["n_maps"],
           "n_maps_restricted": restricted["n_maps"], "evaluable": False, "same_sign": None, "rel_change": None,
           "ok": None}
    if not primary["evaluable"] or restricted["n_maps"] < MIN_MAPS or not math.isfinite(r):
        return out
    rel = round(abs(r - p) / abs(p), 12)
    same = (p > 0) == (r > 0) and r != 0
    out.update(evaluable=True, same_sign=bool(same), rel_change=rel, ok=bool(same and rel <= TOLERANCE))
    return out


def exact_label_permutation(values: Mapping, minority: set) -> dict:
    """Exact two-sided permutation test of the difference of map-level means between the ``minority`` maps and the
    rest, over all ``C(n, k)`` relabellings (45 for two maps against eight)."""
    maps = sorted(values)
    k = len([m for m in maps if m in minority])
    n = len(maps)
    out = {"n_maps": n, "n_minority": k, "n_labellings": 0, "difference": math.nan, "p_value": math.nan,
           "min_p": math.nan}
    if k == 0 or k == n:
        return out
    v = np.array([values[m] for m in maps], float)
    total = v.sum()

    def diff(idx):
        s = v[list(idx)].sum()
        return s / k - (total - s) / (n - k)

    observed = diff([i for i, m in enumerate(maps) if m in minority])
    null = np.array([diff(c) for c in itertools.combinations(range(n), k)])
    out.update(n_labellings=int(len(null)), difference=float(observed), min_p=1.0 / len(null),
               p_value=float((np.abs(null) >= abs(observed) - 1e-12).sum() / len(null)))
    return out


def within_map_association(table: _Table, x_key, y_key, mask=None) -> dict:
    """Rank correlation of ``y`` with ``x`` inside each map, after removing the (map, region) medians of both, so
    that a polar / lateral difference cannot produce it. Maps need ``MIN_ASSOCIATION_UNITS`` finite units. The
    per-map correlations are combined on the Fisher z scale and tested against zero with a one-sample t-test
    over maps."""
    x, y = table.col(x_key), table.col(y_key)
    keep = np.isfinite(x) & np.isfinite(y)
    if mask is not None:
        keep &= mask
    per_map = {}
    for m in table.maps:
        sel = keep & (table.map == m)
        if sel.sum() < MIN_ASSOCIATION_UNITS:
            continue
        xs, ys, reg = x[sel].copy(), y[sel].copy(), table.region[sel]
        for g in set(reg):
            xs[reg == g] -= np.median(xs[reg == g])
            ys[reg == g] -= np.median(ys[reg == g])
        if np.ptp(xs) == 0 or np.ptp(ys) == 0:
            continue
        per_map[m] = float(np.corrcoef(stats.rankdata(xs), stats.rankdata(ys))[0, 1])
    r = np.array(list(per_map.values()), float)
    out = {"x": x_key, "y": y_key, "n_maps": int(len(r)), "per_map_r": per_map, "mean_r": math.nan,
           "p_value": math.nan, "n_units": int(keep.sum())}
    if len(r) >= MIN_MAPS:
        z = np.arctanh(np.clip(r, -0.999999, 0.999999))
        out["mean_r"] = float(np.tanh(z.mean()))
        out["p_value"] = float(stats.ttest_1samp(z, 0.0).pvalue) if np.ptp(z) > 0 else (0.0 if z[0] != 0 else 1.0)
    return out


def _flag_association(assoc: Mapping, n_tests: int) -> bool:
    return bool(assoc["n_maps"] >= MIN_MAPS and math.isfinite(assoc["p_value"])
                and assoc["p_value"] <= ALPHA / max(n_tests, 1) and abs(assoc["mean_r"]) >= ASSOCIATION_MIN_ABS_R)


def _combine(statuses) -> str:
    """Status of a falsifier from its per-biomarker statuses. A demonstrated break (``confounded``) is reported
    first; otherwise any null primary effect, then any unresolved biomarker, prevents ``pass``."""
    statuses = list(statuses)
    for status in ("confounded", NULL_PRIMARY, UNRESOLVED):
        if status in statuses:
            return status
    return "pass" if statuses and all(s == "pass" for s in statuses) else UNRESOLVED


def _survival(table: _Table, key, keep, restricted: Mapping = None) -> dict:
    """Frozen survival check of one biomarker: primary effect against the estimate restricted to ``keep`` (or a
    supplied ``restricted`` estimate). Order: frozen floor on the primary support (``unresolved``), null primary
    (``not_evaluable_null_primary``), frozen floor on the restricted support (``unresolved``), tolerance rule."""
    primary = primary_effect(table, key)
    if restricted is None:
        restricted = primary_effect(table, key, keep)
    n_cells = table.n_cells(keep & np.isfinite(table.col(key)))
    rule = tolerance_rule(primary, restricted)
    out = {"primary": primary, "restricted": restricted, "n_cells_restricted": n_cells, "rule": rule, "reasons": []}
    if primary["n_maps"] < MIN_MAPS:
        out.update(status=UNRESOLVED, reasons=[f"primary_n_maps<{MIN_MAPS}"])
    elif not primary["evaluable"]:
        out.update(status=NULL_PRIMARY, reasons=[f"primary_effect_within_{EFFECT_MIN_SE:g}_map_se_of_zero"])
    elif restricted["n_maps"] < MIN_MAPS or n_cells < MIN_CELLS or not rule["evaluable"]:
        out.update(status=UNRESOLVED, reasons=_floor(restricted["n_maps"], n_cells) or ["restricted_not_evaluable"])
    elif rule["ok"]:
        out["status"] = "pass"
    else:
        out.update(status="confounded", reasons=["same_sign_violated" if not rule["same_sign"]
                                                 else f"rel_change>{TOLERANCE:g}"])
    return out


def _result(fid, table, floor_reasons, per: Mapping, missing=(), **details) -> dict:
    """Assemble one falsifier result. The whole-table frozen floor and missing required evidence give
    ``unresolved`` unless a biomarker has a null primary effect (reported as such) or is ``confounded``."""
    statuses = [e["status"] for e in per.values()]
    reasons = list(floor_reasons) + list(missing)
    if floor_reasons:
        status = UNRESOLVED
    else:
        status = _combine(statuses + ([UNRESOLVED] if missing else []))
    reasons += [f"{b}:{r}" for b, e in per.items() for r in e.get("reasons", [])]
    return {"id": fid, "status": status, "reasons": reasons, "n_maps": len(table.maps),
            "n_cells": table.n_cells(), "label": LABEL_TUNE, "biomarker_status": {b: e["status"] for b, e in per.items()},
            "biomarkers": dict(per), **details}


# ------------------------------------------------------------------ cross-map pairs


def cross_map_pairs(table: _Table, biomarkers=BIOMARKERS, t_bins: int = 5) -> dict:
    """All ``C(n_maps, 2)`` map pairs (45 for the ten tune maps): the difference of map medians of each biomarker
    (also in units of the pooled between-map scaled MAD), whether the two maps share a defocus stratum and a
    medium, and the correlation of the two maps' biomarker profiles along the normalized arc coordinate ``t``
    (``t_bins`` bins; NaN without ``t``). ``summary`` contrasts within-stratum and cross-stratum pairs."""
    stratum, media = table.label("stratum"), table.label("media")
    medians = {b: map_medians(table, b) for b in biomarkers}
    scale = {}
    for b in biomarkers:
        v = np.array(list(medians[b].values()), float)
        scale[b] = 1.4826 * float(np.median(np.abs(v - np.median(v)))) if len(v) else math.nan
    t = table.col("t")
    profiles = {}
    for b in biomarkers:
        y = table.col(b)
        for m in table.maps:
            sel = (table.map == m) & np.isfinite(y) & np.isfinite(t)
            which = np.clip((t[sel] * t_bins).astype(int), 0, t_bins - 1)
            profiles[b, m] = np.array([np.median(y[sel][which == k]) if (which == k).any() else math.nan
                                       for k in range(t_bins)])
    pairs = []
    for a, c in itertools.combinations(table.maps, 2):
        item = {"map_a": a, "map_b": c,
                "same_stratum": stratum.get(a) == stratum.get(c) if a in stratum and c in stratum else None,
                "same_media": media.get(a) == media.get(c) if a in media and c in media else None}
        for b in biomarkers:
            if a in medians[b] and c in medians[b]:
                delta = medians[b][a] - medians[b][c]
                item[f"delta_{b}"] = delta
                item[f"z_{b}"] = delta / scale[b] if scale[b] and math.isfinite(scale[b]) else math.nan
            else:
                item[f"delta_{b}"] = item[f"z_{b}"] = math.nan
            pa, pc = profiles[b, a], profiles[b, c]
            ok = np.isfinite(pa) & np.isfinite(pc)
            item[f"profile_r_{b}"] = (float(np.corrcoef(pa[ok], pc[ok])[0, 1])
                                      if ok.sum() >= 3 and np.ptp(pa[ok]) > 0 and np.ptp(pc[ok]) > 0 else math.nan)
        pairs.append(item)
    summary = {}
    for b in biomarkers:
        for name, want in (("within_stratum", True), ("cross_stratum", False)):
            v = np.array([abs(p[f"delta_{b}"]) for p in pairs if p["same_stratum"] is want], float)
            v = v[np.isfinite(v)]
            summary[f"{b}_{name}"] = {"n_pairs": int(len(v)),
                                      "median_abs_delta": float(np.median(v)) if len(v) else math.nan}
    return {"n_maps": len(table.maps), "n_pairs": len(pairs), "pairs": pairs, "summary": summary}




# ------------------------------------------------------------------ F1..F6 (frozen protocol)


def _as_table(units) -> _Table:
    return units if isinstance(units, _Table) else _Table(units)


def f1_defocus(table, biomarkers=BIOMARKERS, minority: str = "-10um", drop_map: str = F1_DROP_MAP) -> dict:
    """Protocol ``F1``: drop the ``-10 um`` map (``20250630_025955`` and any map whose ``stratum`` label equals
    ``minority``) and apply the tolerance rule to the primary effect. ``unresolved`` when no such map is present
    or the remaining support is below the frozen floor."""
    table = _as_table(table)
    labels = table.label("stratum")
    dropped = sorted({m for m in table.maps if m == drop_map or labels.get(m) == minority})
    keep = np.array([m not in dropped for m in table.map], bool)
    missing = [] if dropped else [f"no_{minority}_map_to_drop"]
    per = {b: _survival(table, b, keep) for b in biomarkers}
    return _result("F1_defocus", table, _floor(len(table.maps), table.n_cells()), per, missing,
                   minority=minority, dropped_maps=dropped)


def _snr_quartiles(table: _Table) -> tuple:
    """Quartile index (0..3, -1 where ``flank_snr`` is not finite) from the pooled finite ``flank_snr`` values."""
    snr = table.col(FLANK_SNR_KEY)
    ok = np.isfinite(snr)
    strata = np.full(len(snr), -1, int)
    edges = []
    if ok.any():
        edges = [float(e) for e in np.quantile(snr[ok], [0.25, 0.5, 0.75])]
        strata[ok] = np.searchsorted(np.array(edges), snr[ok], side="right")
    return strata, edges, int((~ok).sum())


def _stratified_effect(table: _Table, key, strata) -> dict:
    """Polar minus lateral difference of medians inside each (map, stratum) cell, pooled within a map with
    Mantel-Haenszel weights ``n_polar * n_lateral / (n_polar + n_lateral)``, then averaged over maps."""
    y = table.col(key)
    ok = np.isfinite(y) & (strata >= 0)
    per_map, used = {}, set()
    for m in table.maps:
        num = den = 0.0
        for q in sorted(set(strata[ok & (table.map == m)])):
            sel = ok & (table.map == m) & (strata == q)
            polar, lateral = y[sel & (table.region == "polar")], y[sel & (table.region == "lateral")]
            if len(polar) >= MIN_REGION_UNITS and len(lateral) >= MIN_REGION_UNITS:
                w = len(polar) * len(lateral) / (len(polar) + len(lateral))
                num += w * float(np.median(polar) - np.median(lateral))
                den += w
                used.add(int(q))
        if den > 0:
            per_map[m] = num / den
    v = np.array(list(per_map.values()), float)
    return {"effect": float(v.mean()) if len(v) else math.nan, "n_maps": int(len(v)), "per_map": per_map,
            "se_map": float(v.std(ddof=1) / math.sqrt(len(v))) if len(v) >= 2 else math.nan,
            "strata_used": sorted(used)}


def f2_dose_snr(table, biomarkers=BIOMARKERS) -> dict:
    """Protocol ``F2``: stratify units by ``flank_snr`` quartile and apply the tolerance rule to the stratified
    polar minus lateral effect. Requires a finite ``flank_snr`` on every unit and four quartiles that each
    contribute at least one (map, quartile) contrast; otherwise ``unresolved``. ``heterogeneity`` is a
    Breslow-Day-style Cochran Q across the quartile effects: a diagnostic, never a proof of equivalence (the
    quartile effects share maps, so its p-value is approximate)."""
    table = _as_table(table)
    strata, edges, n_missing = _snr_quartiles(table)
    missing = []
    if n_missing == len(table.units):
        missing.append("flank_snr_column_missing")
    elif n_missing:
        missing.append(f"flank_snr_not_finite_for_{n_missing}_units")
    if len(set(strata[strata >= 0])) < N_QUARTILES:
        missing.append(f"fewer_than_{N_QUARTILES}_flank_snr_quartiles")
    per = {}
    for b in biomarkers:
        pooled = _stratified_effect(table, b, strata)
        entry = _survival(table, b, strata >= 0, pooled)
        quartiles = []
        for q in range(N_QUARTILES):
            e = primary_effect(table, b, strata == q)
            quartiles.append({"quartile": q + 1, "effect": e["effect"], "se_map": e["se_map"], "n_maps": e["n_maps"]})
        entry["quartile_effects"] = quartiles
        if len(pooled["strata_used"]) < N_QUARTILES and entry["status"] in ("pass", "confounded"):
            entry.update(status=UNRESOLVED, reasons=[f"only_{len(pooled['strata_used'])}_quartiles_contribute"])
        het = {"statistic": None, "df": None, "p_value": None, "kind": "breslow_day_style_cochran_q",
               "note": "diagnostic heterogeneity check only; a large p-value is not evidence of equivalence"}
        if all(math.isfinite(x["se_map"]) and x["se_map"] > 0 for x in quartiles):
            w = np.array([1.0 / x["se_map"] ** 2 for x in quartiles])
            eff = np.array([x["effect"] for x in quartiles])
            stat = float((w * (eff - (w * eff).sum() / w.sum()) ** 2).sum())
            het.update(statistic=stat, df=N_QUARTILES - 1, p_value=float(stats.chi2.sf(stat, N_QUARTILES - 1)))
        entry["heterogeneity"] = het
        per[b] = entry
    return _result("F2_dose_snr", table, _floor(len(table.maps), table.n_cells()), per, missing,
                   quartile_edges=edges, n_units_without_flank_snr=n_missing, equivalence_claimed=False)


def matched_seam_rates(table: _Table, in_band) -> dict:
    """Control for ``F3``: share of seam-band units among polar and among lateral units, pooled and as the mean
    over maps of the within-map shares, so a seam imbalance between the regions is visible."""
    out = {}
    for region in ("polar", "lateral"):
        sel = table.region == region
        per_map = [float(in_band[sel & (table.map == m)].mean()) for m in table.maps if (sel & (table.map == m)).any()]
        out[region] = {"n_units": int(sel.sum()), "n_in_band": int((in_band & sel).sum()),
                       "rate_pooled": float(in_band[sel].mean()) if sel.any() else math.nan,
                       "rate_map_mean": float(np.mean(per_map)) if per_map else math.nan}
    out["rate_difference_polar_minus_lateral"] = out["polar"]["rate_map_mean"] - out["lateral"]["rate_map_mean"]
    return out


def f3_seam_proximity(table, biomarkers=BIOMARKERS) -> dict:
    """Protocol ``F3``: keep only units with a finite ``d_seam_px > 64`` (the ``MS2`` seam band is excluded; tile
    and quadrant borders belong to ``F5``) and apply the tolerance rule. Records ``matched_seam_rates``."""
    table = _as_table(table)
    d = table.col("d_seam_px")
    keep = np.isfinite(d) & (d > EXCLUSION_PX)
    in_band = np.isfinite(d) & (d <= EXCLUSION_PX)
    missing = [] if np.isfinite(d).any() else ["d_seam_px_column_missing"]
    per = {b: _survival(table, b, keep) for b in biomarkers}
    return _result("F3_seam_proximity", table, _floor(len(table.maps), table.n_cells()), per, missing,
                   exclusion_px=EXCLUSION_PX, n_units_in_seam_band=int(in_band.sum()),
                   n_units_without_d_seam=int((~np.isfinite(d)).sum()),
                   matched_seam_rates=matched_seam_rates(table, in_band))


def _jitter_values(jitter_effects, key) -> list:
    raw = jitter_effects.get(key) if isinstance(jitter_effects, Mapping) else None
    if raw is None or isinstance(raw, (str, bytes, Mapping)) or not hasattr(raw, "__iter__"):
        return []
    values = []
    for item in raw:
        v = _value(item, "effect") if isinstance(item, Mapping) else _value({"v": item}, "v")
        if math.isfinite(v):
            values.append(v)
    return values


def f4_polygon_offset_jitter(table, biomarkers=BIOMARKERS, jitter_effects: Mapping = None) -> dict:
    """Protocol ``F4``: ``jitter_effects`` maps each biomarker to at least five primary-effect estimates
    re-measured after ``+/- 2 px`` contour jitter and re-snapping. A biomarker passes iff at least 4 of 5 (80%)
    of the finite estimates satisfy the tolerance rule. Missing, ``None`` or fewer than five finite estimates is
    ``unresolved``; this check can never pass without jitter evidence."""
    table = _as_table(table)
    per = {}
    for b in biomarkers:
        primary = primary_effect(table, b)
        values = _jitter_values(jitter_effects, b)
        rules = [tolerance_rule(primary, {"effect": v, "n_maps": primary["n_maps"]}) for v in values]
        survived = sum(r["ok"] is True for r in rules)
        entry = {"primary": primary, "jitter": {"n": len(values), "survived": survived, "effects": values,
                                                "required": f">={JITTER_SURVIVAL_MIN}/{MIN_JITTERS}"},
                 "rules": rules, "reasons": []}
        if primary["n_maps"] < MIN_MAPS:
            entry.update(status=UNRESOLVED, reasons=[f"primary_n_maps<{MIN_MAPS}"])
        elif not primary["evaluable"]:
            entry.update(status=NULL_PRIMARY, reasons=[f"primary_effect_within_{EFFECT_MIN_SE:g}_map_se_of_zero"])
        elif len(values) < MIN_JITTERS:
            entry.update(status=UNRESOLVED, reasons=[f"fewer_than_{MIN_JITTERS}_valid_jitter_effects"])
        elif survived * MIN_JITTERS >= JITTER_SURVIVAL_MIN * len(values):
            entry["status"] = "pass"
        else:
            entry.update(status="confounded", reasons=["primary_effect_unstable_under_jitter"])
        per[b] = entry
    missing = [] if isinstance(jitter_effects, Mapping) and jitter_effects else ["jitter_effects_missing"]
    return _result("F4_polygon_offset_jitter", table, _floor(len(table.maps), table.n_cells()), per, missing)


def f5_border_proximity(table, biomarkers=BIOMARKERS) -> dict:
    """Protocol ``F5``: complete cells only (``strict_complete is True``), dropping units within 64 px of a tile
    or quadrant border (kept: finite ``d_edge_px > 64`` and ``d_quadrant_px > 64``); tolerance rule."""
    table = _as_table(table)
    complete = table.flag("strict_complete")
    edge, quad = table.col("d_edge_px"), table.col("d_quadrant_px")
    keep = complete & np.isfinite(edge) & (edge > EXCLUSION_PX) & np.isfinite(quad) & (quad > EXCLUSION_PX)
    missing = []
    if not complete.any():
        missing.append("strict_complete_missing")
    for name, col in (("d_edge_px", edge), ("d_quadrant_px", quad)):
        if not np.isfinite(col).any():
            missing.append(f"{name}_column_missing")
    per = {b: _survival(table, b, keep) for b in biomarkers}
    return _result("F5_border_proximity", table, _floor(len(table.maps), table.n_cells()), per, missing,
                   exclusion_px=EXCLUSION_PX, n_units_complete=int(complete.sum()), n_units_kept=int(keep.sum()))


def f6_media_clustering(table, biomarkers=BIOMARKERS, minority: str = "MOPSglu", *, allow_post_g4: bool = False,
                        require_tune: bool = True) -> dict:
    """Protocol ``F6``: exact two-sided map-label permutation of the map medians, ``MOPSglu`` against ``r2a``.

    Tune mode needs exactly ``C(10, 2) = 45`` labellings (2 minority maps among 10; smallest attainable
    p ``1 / 45 = 0.0222``); any other layout is ``unresolved``. The test is exploratory, at ``ALPHA`` divided by
    the number of biomarkers. The post-``G4`` mode (``allow_post_g4=True`` together with ``require_tune=False``)
    accepts locked-dev maps, needs ``C(16, 2) = 120`` labellings and is strictly descriptive: its status is
    ``descriptive_post_g4`` and never ``pass`` or ``confounded``. Sealed maps are refused in every mode.
    """
    table = _as_table(table)
    post = allow_post_g4 is True and require_tune is False
    if post:
        if set(table.maps) & SEALED_IDS:
            raise PermissionError("F6 never reads sealed SearchMaps")
    else:
        check_tune_scope(table.maps, require_tune)
    expected = F6_POST_G4_LABELLINGS if post else F6_TUNE_LABELLINGS
    labels = table.label("media")
    minority_maps = {m for m, v in labels.items() if v == minority}
    level = ALPHA / max(len(biomarkers), 1)
    per = {}
    for b in biomarkers:
        med = {m: v for m, v in map_medians(table, b).items() if m in labels}
        perm = exact_label_permutation(med, minority_maps)
        entry = {"permutation": perm, "level": level, "reasons": []}
        if perm["n_labellings"] != expected:
            entry.update(status=UNRESOLVED, reasons=[f"n_labellings={perm['n_labellings']}!=C({'16' if post else '10'},2)"
                                                     f"={expected}"])
        elif post:
            entry["status"] = DESCRIPTIVE_POST_G4
        elif perm["min_p"] > level:
            entry.update(status=UNRESOLVED, reasons=[f"permutation_min_p>{level:g}"])
        elif perm["p_value"] <= level:
            entry.update(status="confounded", reasons=["media_shift"])
        else:
            entry["status"] = "pass"
        per[b] = entry
    statuses = [e["status"] for e in per.values()]
    if post:
        status = DESCRIPTIVE_POST_G4 if statuses and all(s == DESCRIPTIVE_POST_G4 for s in statuses) else UNRESOLVED
    else:
        status = _combine(statuses)
    return {"id": "F6_media_clustering", "status": status,
            "reasons": [f"{b}:{r}" for b, e in per.items() for r in e["reasons"]], "n_maps": len(table.maps),
            "n_cells": table.n_cells(), "label": "descriptive_post_g4" if post else LABEL_TUNE,
            "mode": "post_g4_descriptive" if post else "tune_exploratory", "expected_labellings": expected,
            "min_p": 1.0 / expected, "minority": minority, "minority_maps": sorted(minority_maps),
            "exploratory": True, "biomarker_status": {b: e["status"] for b, e in per.items()}, "biomarkers": per}


# ------------------------------------------------------------------ extra diagnostics (never a falsifier status)


def group_shift_diagnostic(table, key, minority_value, biomarkers=BIOMARKERS, permutation: bool = False) -> dict:
    """Map-level shift of the ``minority_value`` maps (``stratum`` or ``media``) against the other maps: a t-test
    with the between-map variance of the reference maps and, optionally, the exact label permutation.
    Descriptive only."""
    labels = table.label(key)
    minority = {m for m, v in labels.items() if v == minority_value}
    reference = [m for m in table.maps if m in labels and m not in minority]
    per = {}
    for b in biomarkers:
        med = map_medians(table, b)
        ref = np.array([med[m] for m in reference if m in med], float)
        mino = np.array([med[m] for m in sorted(minority) if m in med], float)
        entry = {"n_minority_maps": int(len(mino)), "n_reference_maps": int(len(ref))}
        if len(mino) and len(ref) >= MIN_MAPS:
            sd = float(ref.std(ddof=1))
            shift = float(mino.mean() - ref.mean())
            se = sd * math.sqrt(1.0 / len(mino) + 1.0 / len(ref))
            p = float(2.0 * stats.t.sf(abs(shift) / se, len(ref) - 1)) if se > 0 else (0.0 if shift else 1.0)
            entry.update(shift=shift, reference_sd=sd, p_value=p)
            if permutation:
                entry["permutation"] = exact_label_permutation(
                    {m: med[m] for m in list(reference) + sorted(minority) if m in med}, minority)
        per[b] = entry
    return {"diagnostic_only": True, "factor": key, "minority": minority_value, "minority_maps": sorted(minority),
            "biomarkers": per}


def distance_association_diagnostic(table, biomarkers=BIOMARKERS) -> dict:
    """Within-map rank correlation of each biomarker with the seam, tile-edge and quadrant-cut distances."""
    present = [k for k in DISTANCE_KEYS if np.isfinite(table.col(k)).any()]
    n_tests = len(present) * len(biomarkers)
    per = {}
    for b in biomarkers:
        per[b] = {}
        for k in present:
            assoc = within_map_association(table, k, b)
            per[b][k] = dict(assoc, flagged=_flag_association(assoc, n_tests))
    return {"diagnostic_only": True, "distances": present, "biomarkers": per}


def curvature_coupling_diagnostic(table, biomarkers=BIOMARKERS) -> dict:
    """Within-map rank correlation of each biomarker with ``|kappa@102 nm|`` inside (map, region) strata."""
    per = {}
    for b in biomarkers:
        assoc = within_map_association(table, CURVATURE_KEY, b)
        per[b] = dict(assoc, flagged=_flag_association(assoc, len(biomarkers)))
    return {"diagnostic_only": True, "covariate_present": bool(np.isfinite(table.col(CURVATURE_KEY)).any()),
            "biomarkers": per}


def _polar_coefficient(table, key, covariates) -> dict:
    """OLS coefficient of the polar indicator in ``y ~ map + polar (+ covariates)`` on units with a region."""
    y = table.col(key)
    keep = np.isfinite(y) & (table.region != "")
    cols = [table.col(c) for c in covariates]
    for c in cols:
        keep &= np.isfinite(c)
    maps = sorted(set(table.map[keep]))
    n = int(keep.sum())
    p = len(maps) + 1 + len(cols)
    if n <= p + 1 or not (table.region[keep] == "polar").any() or not (table.region[keep] == "lateral").any():
        return {"effect": math.nan, "se": math.nan, "n_units": n, "n_maps": len(maps)}
    design = [(table.map[keep] == m).astype(float) for m in maps]
    design.append((table.region[keep] == "polar").astype(float))
    for c in cols:
        v = c[keep]
        sd = v.std()
        design.append((v - v.mean()) / sd if sd > 0 else np.zeros(n))
    x = np.column_stack(design)
    beta, _, rank, _ = np.linalg.lstsq(x, y[keep], rcond=None)
    if rank < x.shape[1]:
        return {"effect": math.nan, "se": math.nan, "n_units": n, "n_maps": len(maps)}
    resid = y[keep] - x @ beta
    cov = np.linalg.inv(x.T @ x) * float(resid @ resid) / (n - p)
    k = len(maps)
    return {"effect": float(beta[k]), "se": float(math.sqrt(cov[k, k])), "n_units": n, "n_maps": len(maps)}


def polar_lateral_adjusted_diagnostic(table, biomarkers=BIOMARKERS) -> dict:
    """Polar minus lateral coefficient with map fixed effects, before and after adding ``|kappa@102 nm|`` and the
    distance covariates that are present. The standard errors are unit-level OLS values. Descriptive only."""
    covariates = [k for k in (CURVATURE_KEY,) + DISTANCE_KEYS if np.isfinite(table.col(k)).any()]
    per = {}
    for b in biomarkers:
        raw, adj = _polar_coefficient(table, b, []), _polar_coefficient(table, b, covariates)
        raw["evaluable"] = bool(math.isfinite(raw["effect"]) and math.isfinite(raw["se"]) and raw["n_maps"] >= MIN_MAPS
                                and abs(raw["effect"]) > EFFECT_MIN_SE * raw["se"])
        per[b] = {"raw": raw, "adjusted": adj, "adjustment_rule": tolerance_rule(raw, adj)}
    return {"diagnostic_only": True, "covariates": covariates, "biomarkers": per}


def acquisition_order_diagnostic(pairs, biomarkers=("d_peri",), require_tune: bool = True) -> dict:
    """Drift between the earlier exposure ``T`` and the later exposure ``F`` of paired overlap arcs.

    ``pairs`` are paired-unit records with ``map`` and ``<biomarker>_T`` / ``<biomarker>_F``. Per biomarker: the
    mean over maps of the per-map median of ``F - T``, an exact two-sided sign-flip permutation p-value over
    maps, and the share of pairs with a positive drift with its exact binomial p-value (pairs of one map are not
    independent). Descriptive only; ``flagged`` marks a map-level sign-flip p-value at or below ``ALPHA``.
    """
    pairs = [p for p in (pairs or []) if isinstance(p, Mapping)]
    maps = np.array([str(p.get("map")) for p in pairs], dtype=object)
    check_tune_scope(set(maps), require_tune)
    names = sorted(set(maps))
    per = {}
    for b in biomarkers:
        drift = np.array([_value(p, f"{b}_F") - _value(p, f"{b}_T") for p in pairs], float)
        ok = np.isfinite(drift)
        per_map = {m: float(np.median(drift[ok & (maps == m)])) for m in names if (ok & (maps == m)).any()}
        v = np.array(list(per_map.values()), float)
        entry = {"n_pairs": int(ok.sum()), "n_maps": int(len(v)), "per_map_median_drift": per_map,
                 "mean_drift": float(v.mean()) if len(v) else math.nan, "p_value": math.nan, "min_p": math.nan,
                 "positive_fraction": float((drift[ok] > 0).mean()) if ok.any() else math.nan,
                 "sign_p_value": math.nan}
        n_nonzero = int((drift[ok] != 0).sum())
        if n_nonzero:
            entry["sign_p_value"] = float(stats.binomtest(int((drift[ok] > 0).sum()), n_nonzero, 0.5).pvalue)
        if 1 <= len(v) <= 16:
            signs = np.array(list(itertools.product((-1.0, 1.0), repeat=len(v))))
            null = np.abs(signs @ v) / len(v)
            entry["p_value"] = float((null >= abs(v.mean()) - 1e-12).mean())
            entry["min_p"] = 2.0 / len(signs)
        elif len(v) > 16:
            entry["p_value"], entry["min_p"] = float(stats.ttest_1samp(v, 0.0).pvalue), 0.0
        entry["testable"] = bool(math.isfinite(entry["min_p"]) and entry["min_p"] <= ALPHA)
        entry["flagged"] = bool(entry["testable"] and entry["p_value"] <= ALPHA)
        per[b] = entry
    return {"diagnostic_only": True, "n_maps": len(names), "n_pairs": len(pairs),
            "below_floor": bool(len(names) < MIN_MAPS or len(pairs) < MIN_CELLS), "label": LABEL_TUNE,
            "biomarkers": per}


# ------------------------------------------------------------------ driver


def run_falsifiers(units, pairs=None, *, biomarkers=BIOMARKERS, jitter_effects: Mapping = None,
                   require_tune: bool = True) -> dict:
    """Run the frozen ``F1..F6`` on tune units and return the per-falsifier statistics, the ``C(n_maps, 2)``
    cross-map pairs, the six confound-check statuses and the secondary ``extra_diagnostics``.

    ``units`` are per-cell (or per-arc) records with ``map``, ``cell``, ``stratum`` (``-5um`` / ``-10um``),
    ``media`` (``r2a`` / ``MOPSglu``), ``region`` (``polar`` / ``lateral`` or absent), the biomarkers
    (``d_peri_nm``, ``H_d``), ``flank_snr`` (``F2``), ``d_seam_px`` (``F3``), ``strict_complete``, ``d_edge_px``
    and ``d_quadrant_px`` (``F5``) and, where known, ``kappa_abs_102`` and ``t``. ``jitter_effects`` maps each
    biomarker to at least five jittered primary-effect estimates (``F4``; without it ``F4`` is ``unresolved``).
    ``pairs`` are the paired overlap units of the acquisition-order diagnostic. Sealed or locked SearchMap ids
    raise ``PermissionError``; with ``require_tune`` (default) so does any id outside the tune set.
    """
    table = _Table(units)
    check_tune_scope(table.maps, require_tune)
    results = {
        "F1_defocus": f1_defocus(table, biomarkers),
        "F2_dose_snr": f2_dose_snr(table, biomarkers),
        "F3_seam_proximity": f3_seam_proximity(table, biomarkers),
        "F4_polygon_offset_jitter": f4_polygon_offset_jitter(table, biomarkers, jitter_effects),
        "F5_border_proximity": f5_border_proximity(table, biomarkers),
        "F6_media_clustering": f6_media_clustering(table, biomarkers, require_tune=require_tune),
    }
    checks = [{"id": fid, "status": results[fid]["status"]} for fid in FALSIFIERS]
    if any(c["status"] not in STATUSES for c in checks):
        raise AssertionError("a falsifier returned a status outside the closed set")
    extra = {
        "defocus_group_shift": group_shift_diagnostic(table, "stratum", "-10um", biomarkers),
        "medium_group_shift": group_shift_diagnostic(table, "media", "MOPSglu", biomarkers, permutation=True),
        "seam_border_distance_associations": distance_association_diagnostic(table, biomarkers),
        "curvature_coupling": curvature_coupling_diagnostic(table, biomarkers),
        "polar_lateral_adjusted": polar_lateral_adjusted_diagnostic(table, biomarkers),
        "acquisition_order": acquisition_order_diagnostic(pairs, require_tune=require_tune),
    }
    return {"scope": "tune dev_fold 0-1 only", "label": LABEL_TUNE, "n_maps": len(table.maps),
            "n_units": len(table.units), "n_cells": table.n_cells(), "biomarkers": list(biomarkers),
            "primary_effects": {b: primary_effect(table, b) for b in biomarkers},
            "cross_map_pairs": cross_map_pairs(table, biomarkers), "falsifiers": results,
            "confound_checks": checks, "extra_diagnostics": extra, "protocol_crosswalk": dict(PROTOCOL_CROSSWALK)}
