# Copyright (c) 2026 Okayama University
# SPDX-License-Identifier: MIT
"""Closed five-class artefact taxonomy ``A1..A5`` for rows and 192-row blocks (standard library only).

Every record receives exactly one class by ordered first-match rules on explicit exclusion codes and QC values:

1. ``A1_tiling_border``: overlaps or lies within ``b`` of a tile edge (``MS0``), a quadrant cut (``MS1``) or the
   montage seam band (``MS2``, including ``MS2_OVERLAP_DUPLICATE``).
2. ``A2_segmentation``: neighbour or clutter contact (``MS3``), a DP path further than 6 px from the prior
   (``MS4``, ``dp_failed``), an IM / OM ordering error, a failed contour-jitter survival (``jitter_failed``) or a
   lost above-floor step (``step_loss_detected``).
3. ``A5_unresolved``: template retention ``eta < 0.25`` (``MS5``), a NaN-corrupted ribbon (``MF-02``), support
   shorter than the unresolved ``L_min``, an unknown exclusion code, or (geometry-only mode) no executed detector.
4. ``A4_replicated_candidate``: a registered dual exposure (residual ``<= 2 px``) with a both-view IUT call, both
   views readable, both flanks above the floor and both step retentions within ``|v - 1| <= 0.15``.
5. ``A3_unconfirmed_single_view``: a detectable single-view call, or a registered dual exposure called in one view
   whose partner view is clearly intact.
6. ``A5_unresolved``: every remaining record. Missing, ``None``, non-finite or contradictory evidence is never
   promoted to ``A3`` or ``A4``.

The assignment is a description of measurability and artefact attribution. It is not a statement about the
biological state of an envelope. Colours and markers are the Okabe-Ito pairs of the figure specification; a class
is never encoded by colour alone.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Mapping

from .schema import BLOCK_PX, ETA_ABSTAIN, MF02_MAX_NAN, PIXEL_NM, ROWS_TO_NM

ARTEFACT_CLASSES = ("A1_tiling_border", "A2_segmentation", "A3_unconfirmed_single_view", "A4_replicated_candidate",
                    "A5_unresolved")
ARTEFACT_STYLE = {
    "A1_tiling_border": {"color": "#E69F00", "marker": "square"},
    "A2_segmentation": {"color": "#CC79A7", "marker": "diamond"},
    "A3_unconfirmed_single_view": {"color": "#56B4E9", "marker": "triangle_up"},
    "A4_replicated_candidate": {"color": "#009E73", "marker": "circle"},
    "A5_unresolved": {"color": "#999999", "marker": "x"},
}
GEOMETRY_ONLY_CLASSES = ("A1_tiling_border", "A2_segmentation", "A5_unresolved")
RULE_ORDER = ("A1_tiling_border", "A2_segmentation", "A5_unresolved", "A4_replicated_candidate",
              "A3_unconfirmed_single_view", "A5_unresolved")
SPLIT_TAGS = ("tune_oof (selection-biased)", "locked_dev_review (prior-exposed)", "sealed_single_pass")

MS4_MAX_DP_OFFSET_PX = 6.0          # same limit as geometry.MS4_MAX_DP_OFFSET_PX (kept here to stay numpy-free)
A4_STEP_RETENTION_TOL = 0.15        # frozen: |v_real - 1| <= 0.15 in both exposures
A4_MAX_RESIDUAL_PX = 2.0            # registration residual at or below which a dual-exposure arc is "low residual"
EXEMPLAR_ROWS = BLOCK_PX            # 192 rows = one 408 nm block

_A1_PREFIXES = ("MS0", "MS1", "MS2")
_A1_CODES = ("quadrant_cut", "tile_border", "tile_edge", "seam", "seam_band", "edge")
_A2_PREFIXES = ("MS3", "MS4")
_A2_CODES = ("ordering_error", "neighbour_collision", "dp_failed", "jitter_failed", "step_loss_detected")
_A2_FLAGS = ("neighbour_collision", "ordering_error", "dp_failed", "jitter_failed", "step_loss_detected")
_A4_FLAGS = ("iut_passed", "readable_A", "readable_B", "flank_ok_A", "flank_ok_B")
_A5_PREFIXES = ("MS5", "MF02", "MF-02")
_A5_CODES = ("l_min_unresolved", "unresolved", "below_l_min", "eta_abstain")
_A1_FLAGS = ("edge", "seam", "quadrant_cut")
_KNOWN_NEUTRAL = ("", "OK", "MS6", "MS6_MEASURABLE", "REST")


def _finite(x):
    """A finite float or ``None`` (booleans, strings and non-finite values are not measurements)."""
    if isinstance(x, bool) or not isinstance(x, numbers.Real):
        return None
    v = float(x)
    return v if math.isfinite(v) else None


def _codes(record: Mapping) -> list:
    raw = record.get("exclusions", record.get("exclusion", ()))
    if raw is None:
        return []
    if isinstance(raw, str):
        raw = [raw]
    return [str(c) for c in raw]


def _max_abs_offset(value):
    """Largest ``|offset|`` of a scalar or a sequence; ``None`` when absent, NaN when any entry is not finite."""
    if value is None:
        return None
    items = list(value) if hasattr(value, "__iter__") and not isinstance(value, str) else [value]
    vals = [_finite(v) for v in items]
    if not vals or any(v is None for v in vals):
        return math.nan
    return max(abs(v) for v in vals)


def classify_record(record: Mapping, *, geometry_only: bool = False, l_min_rows=None) -> tuple:
    """``(class, reason)`` of one row or block record by the ordered first-match rules of this module.

    Recognised keys (all optional): ``exclusions`` (codes such as ``MS0_TILE_BORDER``, ``MS2_SEAM_BAND``,
    ``quadrant_cut``, ``MS3_CLUTTER_CONTACT``, ``MS4_DP_OFFSET``, ``ordering_error``, ``MS5_UNREADABLE_SNR``,
    ``MF02_NAN``), boolean flags ``edge`` / ``seam`` / ``quadrant_cut`` / ``neighbour_collision`` /
    ``ordering_error`` / ``dp_failed`` / ``jitter_failed`` / ``step_loss_detected`` / ``l_min_unresolved``,
    ``dp_offset`` (scalar or sequence, px), ``eta``, ``nan_fraction`` and ``length_rows``.

    Detector evidence (used only when ``geometry_only`` is false; flags count only when exactly ``True``):
    ``A4`` needs ``dual_exposure``, a finite ``reg_residual_px <= 2.0``, ``iut_passed``, ``readable_A``,
    ``readable_B``, ``flank_ok_A``, ``flank_ok_B`` and finite ``step_retention_A`` / ``step_retention_B`` with
    ``|v - 1| <= 0.15`` (inclusive after rounding to 12 decimals). ``A3`` needs either ``single_view``,
    ``single_view_detectable`` and ``called``, or ``dual_exposure`` with a finite ``reg_residual_px <= 2.0``,
    ``called_one_view`` and ``partner_intact``. Everything else is ``A5_unresolved``.
    A present but non-finite ``eta``, ``dp_offset`` or ``nan_fraction`` is unresolved evidence (``A5``), as is an
    exclusion code this module does not know.
    """
    if not isinstance(record, Mapping):
        raise TypeError("a record must be a mapping")
    codes = _codes(record)
    for code in codes:
        if code.startswith(_A1_PREFIXES) or code in _A1_CODES:
            return "A1_tiling_border", code
    for flag in _A1_FLAGS:
        if record.get(flag) is True:
            return "A1_tiling_border", flag
    for code in codes:
        if code.startswith(_A2_PREFIXES) or code in _A2_CODES:
            return "A2_segmentation", code
    for flag in _A2_FLAGS:
        if record.get(flag) is True:
            return "A2_segmentation", flag
    offset = _max_abs_offset(record.get("dp_offset"))
    if offset is not None and offset > MS4_MAX_DP_OFFSET_PX:
        return "A2_segmentation", "abs_dp_offset>6px"
    for code in codes:
        if code.startswith(_A5_PREFIXES) or code in _A5_CODES:
            return "A5_unresolved", code
    if offset is not None and math.isnan(offset):
        return "A5_unresolved", "dp_offset_not_finite"
    if "eta" in record:
        eta = _finite(record["eta"])
        if eta is None:
            return "A5_unresolved", "eta_not_finite"
        if eta < ETA_ABSTAIN:
            return "A5_unresolved", "eta<0.25"
    if "nan_fraction" in record:
        nan_fraction = _finite(record["nan_fraction"])
        if nan_fraction is None:
            return "A5_unresolved", "nan_fraction_not_finite"
        if nan_fraction > MF02_MAX_NAN:
            return "A5_unresolved", "nan_fraction>0.10"
    if record.get("l_min_unresolved") is True:
        return "A5_unresolved", "l_min_unresolved"
    if l_min_rows is not None and "length_rows" in record:
        length = _finite(record["length_rows"])
        if length is None or length < l_min_rows:
            return "A5_unresolved", "length<l_min"
    for code in codes:
        if code not in _KNOWN_NEUTRAL:
            return "A5_unresolved", f"unknown_exclusion:{code}"
    if geometry_only:
        return "A5_unresolved", "no_executed_detector"
    dual = record.get("dual_exposure") is True
    residual = _finite(record.get("reg_residual_px"))
    registered = dual and residual is not None and round(residual - A4_MAX_RESIDUAL_PX, 12) <= 0
    single = record.get("single_view") is True
    if dual and single:
        return "A5_unresolved", "contradictory_single_view_and_dual_exposure"
    retentions = [_finite(record.get(f"step_retention_{e}")) for e in ("A", "B")]
    steps_ok = all(v is not None and round(abs(v - 1.0) - A4_STEP_RETENTION_TOL, 12) <= 0 for v in retentions)
    if registered and all(record.get(f) is True for f in _A4_FLAGS) and steps_ok:
        if record.get("partner_intact") is True:
            return "A5_unresolved", "contradictory_iut_call_and_partner_intact"
        return "A4_replicated_candidate", "registered_both_view_iut_call_with_step_retention"
    if (single and record.get("single_view_detectable") is True and record.get("called") is True
            and record.get("iut_passed") is not True):
        return "A3_unconfirmed_single_view", "single_view_detectable_call"
    if (registered and record.get("called_one_view") is True and record.get("partner_intact") is True
            and record.get("iut_passed") is not True):
        return "A3_unconfirmed_single_view", "one_view_call_partner_intact"
    if dual and residual is None:
        return "A5_unresolved", "reg_residual_missing"
    if dual and not registered:
        return "A5_unresolved", "reg_residual>2px"
    if dual:
        return "A5_unresolved", "dual_exposure_evidence_incomplete"
    return "A5_unresolved", "detector_evidence_missing_or_indeterminate"


def classify_rows_and_blocks(records, *, geometry_only: bool = False, l_min_rows=None) -> dict:
    """Assign every record to exactly one of ``A1..A5``.

    ``geometry_only=True`` is the fallback when no detector was executed: records that pass the ``A1`` / ``A2``
    rules are ``A5_unresolved``, so only ``{A1, A2, A5}`` are populated. Returns ``assignments`` (input order, each
    with ``index``, ``id``, ``class``, ``reason``, ``color``, ``marker`` and ``length_rows``), ``counts`` and
    ``rows_by_class`` over all five classes, and ``exhaustive`` (always true: the counts sum to the input length
    and no record holds two classes; the function raises otherwise).
    """
    records = list(records)
    assignments = []
    counts = {c: 0 for c in ARTEFACT_CLASSES}
    rows = {c: 0 for c in ARTEFACT_CLASSES}
    for i, record in enumerate(records):
        cls, reason = classify_record(record, geometry_only=geometry_only, l_min_rows=l_min_rows)
        if cls not in ARTEFACT_STYLE:
            raise AssertionError(f"class outside the closed set: {cls}")
        length = _finite(record.get("length_rows"))
        length = int(length) if length is not None and length >= 0 else 1
        counts[cls] += 1
        rows[cls] += length
        assignments.append({"index": i, "id": record.get("id", i), "class": cls, "reason": reason,
                            "length_rows": length, **ARTEFACT_STYLE[cls]})
    populated = tuple(c for c in ARTEFACT_CLASSES if counts[c])
    if sum(counts.values()) != len(records) or len(assignments) != len(records):
        raise AssertionError("the A1..A5 partition is not exhaustive")
    if geometry_only and not set(populated) <= set(GEOMETRY_ONLY_CLASSES):
        raise AssertionError("geometry-only mode populated a detector class")
    total = len(records)
    return {"classes": ARTEFACT_CLASSES, "rule_order": RULE_ORDER, "geometry_only": bool(geometry_only),
            "n": total, "assignments": assignments, "counts": counts, "rows_by_class": rows,
            "fractions": {c: (counts[c] / total if total else math.nan) for c in ARTEFACT_CLASSES},
            "populated": populated, "exhaustive": True}


def extract_atlas_exemplars(records, classification=None, *, rows: int = EXEMPLAR_ROWS, **classify_kwargs) -> dict:
    """One ``rows``-row (192 rows, 408 nm) exemplar record per populated class.

    Candidates are records whose ``length_rows`` equals ``rows``. Within a class the pick is the smallest
    ``(exemplar_priority, str(id), index)``, so it does not depend on the input order of distinct ids. Every
    candidate must carry an explicit ``split_tag`` from ``SPLIT_TAGS``; the tag is copied to the exemplar
    unchanged and a missing or unknown tag raises ``ValueError``. Classes with members but no ``rows``-row
    candidate are listed in ``missing``.
    """
    records = list(records)
    if classification is None:
        classification = classify_rows_and_blocks(records, **classify_kwargs)
    assignments = classification["assignments"]
    if len(assignments) != len(records):
        raise ValueError("classification does not match the records")
    best = {}
    for record, a in zip(records, assignments):
        if _finite(record.get("length_rows")) != float(rows):
            continue
        tag = record.get("split_tag")
        if tag not in SPLIT_TAGS:
            raise ValueError(f"record {a['id']!r} has no valid split_tag")
        priority = _finite(record.get("exemplar_priority"))
        key = (priority if priority is not None else 0.0, str(a["id"]), a["index"])
        if a["class"] not in best or key < best[a["class"]][0]:
            best[a["class"]] = (key, record, a)
    exemplars = []
    for cls in ARTEFACT_CLASSES:
        if cls not in best:
            continue
        _, record, a = best[cls]
        item = {"class": cls, "color": a["color"], "marker": a["marker"], "id": a["id"], "index": a["index"],
                "reason": a["reason"], "length_rows": int(rows),
                "length_nm": ROWS_TO_NM.get(int(rows), round(rows * PIXEL_NM, 1)), "split_tag": record["split_tag"]}
        for key in ("map", "tile", "cell", "membrane", "start_row"):
            if key in record:
                item[key] = record[key]
        exemplars.append(item)
    populated = classification["populated"]
    return {"rows": int(rows), "exemplars": exemplars,
            "missing": [c for c in populated if c not in best],
            "unpopulated": [c for c in ARTEFACT_CLASSES if c not in populated]}
