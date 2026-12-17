# Copyright (c) 2026 Okayama University
# SPDX-License-Identifier: MIT
"""Fold-safe StructN2V blind-spot masks and the ``G-DN1..G-DN5`` denoising guards (standard library only).

A denoiser is an optional Track S arm (``SPEC-1.19-RD-05``). It may influence measurements only if every guard
passes; one failed guard demotes it to a display-only watermark. The guard slots of ``evaluate_denoising_guards``:

- ``G-DN1`` fold-safe interior data (``check_denoiser_fold_isolation``).
- ``G-DN2`` splices are written into raw data before denoising (``verify_splice_before_denoise``).
- ``G-DN3`` flank floors on the raw input and on the denoised output (``check_flank_floors`` on both).
- ``G-DN4`` no deterioration: per-length sensitivity at 204 / 306 / 408 nm, intact-call rate and paired agreement.
- ``G-DN5`` mandatory BF1@5px gain of at least +0.02 on matched out-of-fold support, with a bounded regression
  of any secondary metric.

Evidence is fail-closed: a missing, boolean, non-finite or out-of-domain value fails its guard.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

from .schema import LOCKED_IDS, SEALED_IDS

GUARDS = ("G-DN1", "G-DN2", "G-DN3", "G-DN4", "G-DN5")
DISPLAY_ONLY = "DISPLAY_ONLY_WATERMARK"
ACF_THRESHOLD = 0.1
CONTOUR_BUFFER_PX = 24
BF1_MIN_GAIN = 0.02
INTACT_MAX_RATE = 0.01
SHAM_MAX_RATE = 0.02
STEP_RETENTION_TOL = 0.15
SENSITIVITY_LENGTHS_NM = (204, 306, 408)
REGRESSION_MAX_ABS = 0.02
FORBIDDEN_ROLES = ("calibration", "eval", "early_stop")


def _finite(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def empirical_acf_mask_offsets(lag1_rho, *, threshold: float = ACF_THRESHOLD, max_radius: int = 8) -> dict:
    """StructN2V blind-spot offsets ``(dy, dx)`` whose predicted noise correlation exceeds ``threshold``.

    ``lag1_rho`` is the measured lag-1 autocorrelation of ice noise: one number gives the radial model
    ``rho(d) = rho ** hypot(dy, dx)``; a pair ``(rho_y, rho_x)`` gives the directional separable model
    ``rho_y ** |dy| * rho_x ** |dx|``. The centre pixel is always masked. ``truncated`` is True when a lag at the
    ``max_radius`` edge still exceeds the threshold, i.e. the mask does not cover the full correlated support.
    """
    if isinstance(lag1_rho, Sequence):
        if len(lag1_rho) != 2:
            raise ValueError("lag1_rho must be a number or a (rho_y, rho_x) pair")
        rho_y, rho_x, mode = lag1_rho[0], lag1_rho[1], "directional"
    else:
        rho_y = rho_x = lag1_rho
        mode = "radial"
    if not (_finite(rho_y) and _finite(rho_x)) or max(abs(rho_y), abs(rho_x)) >= 1.0:
        raise ValueError("lag-1 correlations must be finite with |rho| < 1")
    if not _finite(threshold) or not 0.0 < threshold < 1.0:
        raise ValueError("threshold must be in (0, 1)")
    if isinstance(max_radius, bool) or not isinstance(max_radius, int) or max_radius < 1:
        raise ValueError("max_radius must be a positive integer")
    ay, ax = abs(float(rho_y)), abs(float(rho_x))

    def rho(dy: int, dx: int) -> float:
        if dy == 0 and dx == 0:
            return 1.0
        if mode == "radial":
            return ay ** math.hypot(dy, dx)
        return (ay ** abs(dy)) * (ax ** abs(dx))

    span = range(-max_radius, max_radius + 1)
    offsets = [(dy, dx) for dy in span for dx in span if rho(dy, dx) > threshold]
    truncated = any(max(abs(dy), abs(dx)) == max_radius for dy, dx in offsets)
    return {"offsets": offsets, "mode": mode, "threshold": float(threshold), "max_radius": max_radius,
            "radius_y": max(abs(dy) for dy, _ in offsets), "radius_x": max(abs(dx) for _, dx in offsets),
            "n_offsets": len(offsets), "truncated": truncated}


def check_denoiser_fold_isolation(split_fold: dict, sample_records: list, *, rf_half_px: int = 32,
                                  buffer_px: int = CONTOUR_BUFFER_PX) -> dict:
    """``G-DN1``: the denoiser trains on fit maps only, on crops whose receptive field avoids contours and overlaps.

    ``split_fold`` is one fold of ``split_1_19_v2.json``. Each record of ``sample_records`` describes one training
    crop: ``searchmap``, ``in_overlap_arc`` (must be exactly ``False``) and ``min_contour_dist_px`` (crop-centre
    distance to the nearest contour, at least ``buffer_px + rf_half_px``). Missing fields and an empty record list
    fail the guard.
    """
    if buffer_px < CONTOUR_BUFFER_PX or rf_half_px < 0:
        raise ValueError(f"buffer_px must be >= {CONTOUR_BUFFER_PX} and rf_half_px >= 0")
    required = float(buffer_px + rf_half_px)
    violations = []
    train = [str(s) for s in split_fold.get("denoiser_train", ())]
    fit = {str(s) for s in split_fold.get("fit", ())}
    if not train:
        violations.append("denoiser_train_empty")
    outside_fit = sorted(set(train) - fit)
    if outside_fit:
        violations.append(f"denoiser_train_not_subset_of_fit:{','.join(outside_fit)}")
    forbidden = {role: {str(s) for s in split_fold.get(role, ())} for role in FORBIDDEN_ROLES}
    forbidden["locked_dev"] = {str(s) for s in LOCKED_IDS} | {str(s) for s in split_fold.get("locked_dev", ())}
    forbidden["sealed_test"] = {str(s) for s in SEALED_IDS} | {str(s) for s in split_fold.get("sealed_test", ())}
    for role, members in forbidden.items():
        hit = sorted(set(train) & members)
        if hit:
            violations.append(f"denoiser_train_overlaps_{role}:{','.join(hit)}")
    if not sample_records:
        violations.append("no_training_crop_records")
    for i, record in enumerate(sample_records):
        if not isinstance(record, Mapping):
            violations.append(f"record_{i}:not_a_mapping")
            continue
        searchmap = record.get("searchmap")
        if searchmap is None or str(searchmap) not in set(train):
            violations.append(f"record_{i}:searchmap_not_in_denoiser_train:{searchmap}")
        if record.get("in_overlap_arc") is not False:
            violations.append(f"record_{i}:in_overlap_arc_not_false")
        dist = record.get("min_contour_dist_px")
        if not _finite(dist) or dist < required:
            violations.append(f"record_{i}:min_contour_dist_px_below_{required:g}:{dist}")
    return {"guard": "G-DN1", "ok": not violations, "violations": violations, "required_contour_dist_px": required,
            "rf_half_px": int(rf_half_px), "buffer_px": int(buffer_px), "n_records": len(sample_records)}


def verify_splice_before_denoise(events) -> bool:
    """``G-DN2``: True iff ``events`` is a list or tuple of strings in which both a ``"splice"`` and a
    ``"denoise"`` event occur and every splice precedes the earliest denoise. Anything else is False.

    Event names may carry a suffix after a colon, e.g. ``"splice:gap_408nm"``.
    """
    if not isinstance(events, (list, tuple)) or not all(isinstance(e, str) for e in events):
        return False
    kinds = [event.split(":", 1)[0].strip().lower() for event in events]
    if "splice" not in kinds or "denoise" not in kinds:
        return False
    last_splice = max(i for i, kind in enumerate(kinds) if kind == "splice")
    return last_splice < kinds.index("denoise")


def _rate(value) -> bool:
    return _finite(value) and 0.0 <= value <= 1.0


def check_flank_floors(*, intact_call_rate=None, sham_call_rate=None, step_retention=None, flank_abs=None,
                       flank_min=None) -> dict:
    """Flank floors for one image version (raw or denoised). All five values are required: intact calls in
    ``[0, 1]`` and ``<= 1%``, sham calls in ``[0, 1]`` and ``<= 2%``, step retention ``> 0`` with
    ``|v - 1| <= 0.15``, and flank contrast ``flank_abs >= flank_min`` with both ``>= 0``. A missing, boolean,
    non-finite or out-of-domain value fails its check."""
    checks = {
        "intact_le_1pct": _rate(intact_call_rate) and round(intact_call_rate - INTACT_MAX_RATE, 12) <= 0,
        "sham_le_2pct": _rate(sham_call_rate) and round(sham_call_rate - SHAM_MAX_RATE, 12) <= 0,
        "step_retention_within_0.15": _finite(step_retention) and step_retention > 0
        and round(abs(step_retention - 1.0) - STEP_RETENTION_TOL, 12) <= 0,
        "flank_above_floor": _finite(flank_abs) and _finite(flank_min) and flank_abs >= 0 and flank_min >= 0
        and round(flank_abs - flank_min, 12) >= 0,
    }
    checks = {name: bool(value) for name, value in checks.items()}
    return {"ok": all(checks.values()), "checks": checks, "failing": [k for k, v in checks.items() if not v]}


_FLOOR_KEYS = ("intact_call_rate", "sham_call_rate", "step_retention", "flank_abs", "flank_min")


def _floors(name: str, evidence) -> list:
    """Reasons why one flank-floor evidence dict fails (empty when it passes)."""
    if not isinstance(evidence, Mapping):
        return [f"{name}:not_a_mapping"]
    return [f"{name}:{check}" for check in check_flank_floors(**{k: evidence.get(k) for k in _FLOOR_KEYS})["failing"]]


def _sensitivity(mapping, length):
    """Sensitivity at ``length`` nm from a mapping keyed by ``204`` or ``"204"``; ``None`` unless a rate."""
    if not isinstance(mapping, Mapping):
        return None
    value = mapping.get(length, mapping.get(str(length)))
    return value if _rate(value) else None


def evaluate_denoising_guards(*, g_dn1_fold_ok=None, g_dn2_splice_before_denoise=None, raw_floors=None,
                              denoised_floors=None, s_raw=None, s_denoised=None, intact_raw=None, intact_den=None,
                              paired_raw=None, paired_den=None, bf1_raw=None, bf1_denoised=None,
                              regression_max_abs=None, bf1_min_gain: float = BF1_MIN_GAIN,
                              regression_allowed: float = REGRESSION_MAX_ABS) -> dict:
    """Combine ``G-DN1..G-DN5`` from explicit evidence. Any single failure, or any missing evidence, gives
    ``admitted=False`` and the display-only fallback; nothing has a passing default.

    * ``G-DN1``: ``g_dn1_fold_ok is True``. ``G-DN2``: ``g_dn2_splice_before_denoise is True``.
    * ``G-DN3``: ``raw_floors`` and ``denoised_floors`` are dicts of the five ``check_flank_floors`` values and
      both pass.
    * ``G-DN4``: ``s_raw`` / ``s_denoised`` give the sensitivity (a rate) at 204, 306 and 408 nm and none drops;
      the intact-call rate does not rise (``intact_raw - intact_den >= 0``); the paired agreement does not drop
      (``paired_den - paired_raw >= 0``). Differences are rounded to 12 decimals.
    * ``G-DN5``: BF1 values in ``[0, 1]`` with ``round(bf1_denoised - bf1_raw, 12) >= bf1_min_gain`` and a
      measured worst secondary-metric regression ``regression_max_abs`` that is finite, ``>= 0`` and at most
      ``regression_allowed`` (0.02).

    ``bf1_min_gain`` cannot be set below the mandatory +0.02 and ``regression_allowed`` cannot exceed 0.02.
    ``failing_guards`` lists the failing guard names in order; ``failure_reasons`` gives the details per guard.
    """
    if not _finite(bf1_min_gain) or bf1_min_gain < BF1_MIN_GAIN:
        raise ValueError(f"bf1_min_gain must be >= {BF1_MIN_GAIN} (mandatory gate)")
    if not _finite(regression_allowed) or not 0 <= regression_allowed <= REGRESSION_MAX_ABS:
        raise ValueError(f"regression_allowed must be in [0, {REGRESSION_MAX_ABS}]")
    reasons = {name: [] for name in GUARDS}
    if g_dn1_fold_ok is not True:
        reasons["G-DN1"].append("g_dn1_fold_ok_not_true")
    if g_dn2_splice_before_denoise is not True:
        reasons["G-DN2"].append("g_dn2_splice_before_denoise_not_true")
    reasons["G-DN3"] += _floors("raw_floors", raw_floors) + _floors("denoised_floors", denoised_floors)

    sensitivity_delta = {}
    for length in SENSITIVITY_LENGTHS_NM:
        raw, den = _sensitivity(s_raw, length), _sensitivity(s_denoised, length)
        if raw is None or den is None:
            reasons["G-DN4"].append(f"sensitivity_{length}nm_missing_or_invalid")
            continue
        sensitivity_delta[length] = round(den - raw, 12)
        if sensitivity_delta[length] < 0:
            reasons["G-DN4"].append(f"sensitivity_{length}nm_deteriorated")
    intact_delta = paired_delta = None
    if not (_rate(intact_raw) and _rate(intact_den)):
        reasons["G-DN4"].append("intact_rate_missing_or_invalid")
    else:
        intact_delta = round(intact_raw - intact_den, 12)
        if intact_delta < 0:
            reasons["G-DN4"].append("intact_rate_deteriorated")
    if not (_rate(paired_raw) and _rate(paired_den)):
        reasons["G-DN4"].append("paired_agreement_missing_or_invalid")
    else:
        paired_delta = round(paired_den - paired_raw, 12)
        if paired_delta < 0:
            reasons["G-DN4"].append("paired_agreement_deteriorated")

    gain = None
    if not (_rate(bf1_raw) and _rate(bf1_denoised)):
        reasons["G-DN5"].append("bf1_missing_or_invalid")
    else:
        gain = round(bf1_denoised - bf1_raw, 12)
        if gain < bf1_min_gain:
            reasons["G-DN5"].append(f"bf1_gain_below_{bf1_min_gain:g}")
    if not _finite(regression_max_abs) or regression_max_abs < 0:
        reasons["G-DN5"].append("regression_max_abs_missing_or_invalid")
    elif round(regression_max_abs - regression_allowed, 12) > 0:
        reasons["G-DN5"].append(f"regression_above_{regression_allowed:g}")

    guards = {name: not reasons[name] for name in GUARDS}
    failing = [name for name in GUARDS if not guards[name]]
    admitted = not failing
    gain_ok = gain is not None and gain >= bf1_min_gain
    return {"admitted": admitted, "fallback_status": None if admitted else DISPLAY_ONLY,
            "failing_guards": failing, "failure_reasons": {name: reasons[name] for name in failing},
            "guards": guards, "bf1_gain": gain, "bf1_min_gain": float(bf1_min_gain), "bf1_gain_ok": bool(gain_ok),
            "bf1_no_regression": not any(r.startswith("regression") for r in reasons["G-DN5"]),
            "regression_allowed": float(regression_allowed), "sensitivity_delta": sensitivity_delta,
            "intact_rate_delta": intact_delta, "paired_agreement_delta": paired_delta}
