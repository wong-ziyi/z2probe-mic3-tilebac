# Copyright (c) 2026 Okayama University
# SPDX-License-Identifier: MIT
"""``E4`` finalist selection and the ``G3`` frozen bundle (M3). Standard library only.

``select_e4_winner`` applies the frozen ``E4`` order: the hard safety / calibration / leakage filter first, then
more passing maps, a higher worst-map floor, then parsimony among the finalists whose primary metric is within
``max(0.01, 5%)`` of the best one, a higher primary metric and, last, the canonical SHA-256 of the configuration. ``build_frozen_bundle`` assembles the single bundle that the locked read
(M4) replays. It refuses to freeze when the ``2.5 GPU-h`` replay reserve is not intact, admits a learned geometry
only if a Track S arm passed ``G3`` admission, and stamps ``bundle_sha256`` over the canonical JSON of every
other key. ``verify_frozen_bundle`` recomputes that digest, so any later edit of the bundle is detected.

The bundle is fail-closed on human ratification. Without a complete in-session ratification record it carries
``status = "G3_PENDING_HUMAN_RATIFICATION"`` and ``g3_frozen = False`` and does not allow the locked read (M4).
The ``G4`` level is never hard-coded: ``g4_level_derivation`` reports the strict level of ``schema.eval_g4`` with
an unratified geometry (``L0``) next to the ratified level (``L1``, only once the ratification is valid).
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from datetime import datetime

from .scheduler import HARD_GPU_H, REPLAY_RESERVE_GPU_H
from .schema import LOCKED_IDS, SEALED_IDS, canonical_json_bytes, eval_g3_admission, eval_g4, sha256_json

BUNDLE_SCHEMA = "tb_1_19_frozen_bundle_v2"           # v2: replay / baseline / calibration / Q_eval / GPU accounting
LABEL = "selection_biased_tune_oof"
E4_SELECTION_ORDER = ("hard_safety_calibration_leakage_filter", "n_passing_maps", "worst_map_floor",
                      "parsimony_within_primary_tolerance", "primary_metric", "canonical_config_hash")
E4_PARSIMONY_ABS = 0.01                              # frozen: primary metrics within max(0.01, 5%) are equivalent
E4_PARSIMONY_REL = 0.05
S1_REQUIRED_RUNG = "R2"
S1_REQUIRED_FOLDS = [0, 1, 2, 3, 4]
S1_REQUIRED_EVAL_MAPS = 10
CALIBRATION_RETIRED = "INAPPLICABLE_RETIRED_G1A_SKIPP"
CALIBRATION_ACTIVE = "CALIBRATED_CONFORMAL"
M1_POOLED_N_C = {"OM": 161, "IM": 160}               # M1 pooled calibration counts (below the audited screen)
M1_SCREEN_AUDIT_N_C = 99
Q_EVAL_FROZEN = {"n_arcs": 24, "allow_arc_reuse": False, "max_per_cell": 1, "max_per_map": 5,
                 "n_hidden_repeats": 6, "n_calibration_items": 4, "calibration_min_length_nm": 306,
                 "shortage_rule": "INSUFFICIENT_PACKET", "shortage_status": "INSUFFICIENT_PACKET",
                 "disjoint_from_q_acquire": True,
                 "commit_scheme": "salted_sha256", "commit_required": True}
ACCOUNTING_TOL = 1e-9
E4_CAP = 3                                           # exploration_space.yaml E4.cap
S0_GEOMETRY = "S0_classical_coupled_dp"
DETECTOR_TRACK = "RETIRED_G1A_SKIPP"
CLASSICAL_AL_MODE = "classical_zero_gpu"
MORPH_BIOMARKERS = ("d_peri", "H_d", "kappa_102nm", "polar_lateral")
STATUS_PENDING = "G3_PENDING_HUMAN_RATIFICATION"
STATUS_FROZEN = "G3_FROZEN"
BUNDLE_STATUSES = (STATUS_PENDING, STATUS_FROZEN)
RATIFICATION_STATUS = "RATIFIED_IN_SESSION"
RATIFICATION_FLAGS = ("classical_geometry_pass_ratified", "option1_l1_as_frozen_ratified",
                      "mf05_mf06_residuals_acknowledged")
BLOCKING_RATIFICATIONS = ("classical_geometry_pass_protocol_s10", "option1_l1_as_frozen", "mf05_mf06_residuals")
Q_EVAL_SHORTAGE_STATUS = "INSUFFICIENT_PACKET"       # a packet shortage is never AWAITING_HUMAN_LOCK
TRACK_S_ARMS = ("S10_region_only_unet", "S11_dual_head", "S12_skeleton_recall_or_cldice_if_fragmenting",
                "optional_one_tier1_family", "optional_fold_safe_structn2v")   # exploration_space.yaml, Track S
ARM_NOT_RUN = "not_run"
# Canonical M4 locked-read contract (MF-R2-01): the single source of truth, shared with scripts/tb_1_19_freeze.py.
M4_ENTRYPOINT = "scripts/tb_1_19_evaluate_locked.py"
M4_REPLAY_MODE = "LOCKED_DEV_ONCE"
M4_REQUIRED_OUTPUTS = (
    "locked_read_summary.json", "predictions_sha256.json", "q_eval_blind_manifest.json",
    "q_eval_commit.json", "g4_claim_lock.json", "locked_display_crops.json",
    "figures_data/fig2b_baselines.json", "figures_data/fig2c_repeatability.json",
    "figures_data/fig3a_cell_overlay.json", "figures_data/fig3b_dperi_track.json",
    "figures_data/fig3c_curvature_polar.json", "figures_data/fig3d_outcome_panel.json",
    "run_record.json", "NOTES.md",
)
M4_DISPLAY_CROP_RULE = {
    "size_px": [192, 192],
    "normalization": "1st-99th percentile to 0..1",
    "centre": "the centre of the shown unit on its prior contour",
    "selection": "fixed before the read: per shown class the unit with the smallest id; no crop "
                 "is chosen, replaced or re-cropped after outcomes are seen",
    "sealed_maps": "never displayed",
}
REQUIRED_KEYS = (
    "status", "g3_frozen", "g4_level_derivation", "final_ledger_sha256", "track_s_reconciliation",
    "m4_locked_outputs_manifest",
    "schema", "label", "split_digest", "m0_census_digest", "m1_summary_sha256", "m3_morph_summary_sha256",
    "detector_track", "geometry_track", "track_s_outcome", "track_s_arms", "e4", "al_mode", "morphometry_config",
    "morphometry_g3_status", "q_acquire", "code_hashes", "gpu_budget", "gpu_accounting", "replay_spec",
    "baseline_spec", "calibration_record", "q_eval_spec", "bundle_sha256")


def _finite(name: str, value, minimum=None) -> float:
    ok = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    if not ok or (minimum is not None and value < minimum):
        raise ValueError(f"{name} must be a finite number" + ("" if minimum is None else f" >= {minimum}"))
    return float(value)


def _map(value) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _count(name: str, value) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _is_digest(value) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(ch in "0123456789abcdef" for ch in value)


def _plain(value):
    """Detached, JSON-canonical copy (raises ``ValueError`` on NaN or a non-JSON value)."""
    try:
        return json.loads(canonical_json_bytes(value))
    except TypeError as exc:
        raise ValueError(f"not JSON-serialisable: {exc}") from exc


def build_e4_candidate(config_id, *, safety_ok: bool, calibration_ok: bool, leakage_ok: bool, n_passing_maps: int,
                       worst_map_score: float, primary_metric: float, n_free_params: int,
                       config_payload: dict) -> dict:
    """One validated ``E4`` finalist. The three hard-filter flags must be real booleans; ``config_sha256`` is the
    SHA-256 of the canonical JSON of ``config_payload`` (the final tie-break)."""
    if not isinstance(config_id, str) or not config_id:
        raise ValueError("config_id must be a non-empty string")
    flags = {"safety_ok": safety_ok, "calibration_ok": calibration_ok, "leakage_ok": leakage_ok}
    if not all(isinstance(v, bool) for v in flags.values()):
        raise ValueError("safety_ok, calibration_ok and leakage_ok must be booleans")
    if not isinstance(config_payload, Mapping):
        raise ValueError("config_payload must be a mapping")
    payload = _plain(config_payload)
    return {"config_id": config_id, **flags, "hard_filter_pass": all(flags.values()),
            "n_passing_maps": _count("n_passing_maps", n_passing_maps),
            "worst_map_score": _finite("worst_map_score", worst_map_score),
            "primary_metric": _finite("primary_metric", primary_metric),
            "n_free_params": _count("n_free_params", n_free_params),
            "config_payload": payload, "config_sha256": sha256_json(payload)}


def select_e4_winner(candidates: list) -> dict:
    """Deterministic ``E4`` winner among at most three finalists.

    Every record is re-validated (so an edited ``hard_filter_pass`` or ``config_sha256`` has no effect). Finalists
    failing the hard filter are dropped. Among the rest, the pool is narrowed to the maximum ``n_passing_maps``
    and then to the best ``worst_map_score`` (within 1e-12). With ``best_primary`` the largest primary metric of
    that pool, every finalist with ``round(best_primary - primary_metric, 12) <= max(0.01, 0.05 * |best_primary|)``
    is equivalent on the primary metric (the frozen parsimony threshold); the winner is the one with the fewest
    free parameters, then the higher primary metric, then the smaller ``config_sha256``. The other finalists
    follow in ``(-n_passing_maps, -worst_map_score, -primary_metric, n_free_params, config_sha256)`` order.
    Raises ``ValueError`` when the list is malformed or no finalist passes the hard filter.
    """
    if not isinstance(candidates, (list, tuple)) or not 1 <= len(candidates) <= E4_CAP:
        raise ValueError(f"E4 takes between 1 and {E4_CAP} finalists")
    fields = ("safety_ok", "calibration_ok", "leakage_ok", "n_passing_maps", "worst_map_score", "primary_metric",
              "n_free_params", "config_payload")
    clean = []
    for c in candidates:
        if not isinstance(c, Mapping) or not all(f in c for f in fields):
            raise ValueError("every E4 finalist must come from build_e4_candidate")
        clean.append(build_e4_candidate(c.get("config_id"), **{f: c[f] for f in fields}))
    if len({c["config_id"] for c in clean}) != len(clean):
        raise ValueError("E4 config_id values must be unique")
    eligible = sorted((c for c in clean if c["hard_filter_pass"]),
                      key=lambda c: (-c["n_passing_maps"], -round(c["worst_map_score"], 12),
                                     -round(c["primary_metric"], 12), c["n_free_params"], c["config_sha256"]))
    if not eligible:
        raise ValueError("E4: no finalist passes the hard safety / calibration / leakage filter")
    top_maps = max(c["n_passing_maps"] for c in eligible)
    pool = [c for c in eligible if c["n_passing_maps"] == top_maps]
    best_worst = max(c["worst_map_score"] for c in pool)
    pool = [c for c in pool if best_worst - c["worst_map_score"] <= 1e-12]
    best_primary = max(c["primary_metric"] for c in pool)
    tolerance = max(E4_PARSIMONY_ABS, E4_PARSIMONY_REL * abs(best_primary))
    pool = [c for c in pool if round(best_primary - c["primary_metric"], 12) <= round(tolerance, 12)]
    winner = min(pool, key=lambda c: (c["n_free_params"], -c["primary_metric"], c["config_sha256"]))
    eligible = [winner] + [c for c in eligible if c is not winner]
    ranked = [dict(c, rank=i + 1) for i, c in enumerate(eligible)]
    parsimony = {"best_primary": best_primary, "tolerance": tolerance,
                 "equivalent_config_ids": sorted(c["config_id"] for c in pool)}
    rejected = [{"config_id": c["config_id"], "failed": [f for f in fields[:3] if not c[f]]}
                for c in clean if not c["hard_filter_pass"]]
    return {"selected": ranked[0], "ranked": ranked, "n_eligible": len(ranked), "n_candidates": len(clean),
            "rejected": rejected, "selection_order": list(E4_SELECTION_ORDER), "parsimony": parsimony}


def s1_admission_problems(record: Mapping) -> list:
    """Reasons why a Track S record is not an admitted learned geometry (empty when it is admitted).

    Admission needs a real (non-smoke) rung ``R2`` run over all five folds and the ten tune evaluation maps that
    ended ``PASSED``, with explicit ``g3_inputs`` (``s1`` and ``s0`` mappings) for which ``eval_g3_admission``
    returns true. The record's own ``g3_admission`` flag is never trusted."""
    if not isinstance(record, Mapping):
        return ["record_not_a_mapping"]
    problems = []
    if record.get("smoke") is not False:
        problems.append("smoke_not_false")
    if record.get("rung") != S1_REQUIRED_RUNG:
        problems.append(f"rung_not_{S1_REQUIRED_RUNG}")
    folds = record.get("folds")
    try:
        folds_ok = isinstance(folds, (list, tuple)) and sorted(folds) == S1_REQUIRED_FOLDS \
            and not any(isinstance(f, bool) for f in folds)
    except TypeError:
        folds_ok = False
    if not folds_ok:
        problems.append("folds_not_0_to_4")
    maps_eval = record.get("maps_eval")
    if not isinstance(maps_eval, (list, tuple)) or len(maps_eval) != S1_REQUIRED_EVAL_MAPS \
            or len({str(m) for m in maps_eval}) != S1_REQUIRED_EVAL_MAPS:
        problems.append(f"maps_eval_not_{S1_REQUIRED_EVAL_MAPS}_distinct_maps")
    if record.get("run_status") != "PASSED":
        problems.append("run_status_not_PASSED")
    inputs = record.get("g3_inputs")
    if not (isinstance(inputs, Mapping) and isinstance(inputs.get("s1"), Mapping)
            and isinstance(inputs.get("s0"), Mapping)):
        problems.append("g3_inputs_missing")
    else:
        try:
            admitted, reasons = eval_g3_admission(inputs["s1"], inputs["s0"])[:2]
        except Exception as exc:                         # malformed inputs never admit
            admitted, reasons = False, [f"{type(exc).__name__}"]
        if admitted is not True:
            problems.append("g3_admission_refused:" + ";".join(str(r) for r in (reasons or [])))
    return problems


def _s1_admitted(record: Mapping) -> bool:
    return not s1_admission_problems(record)


def morphometry_g3_status(m3_morph_summary: Mapping) -> dict:
    """``G3`` morphometry status of the governing paired tier, or of the reported ``E2`` selection tier when the
    run did not choose a governing one. The pass flag is recomputed: all four biomarkers must be ``PASS``."""
    census = _map(m3_morph_summary.get("paired_census"))
    tiers = _map(census.get("selected_by_tier"))
    reported = _map(_map(m3_morph_summary.get("e2")).get("selection")).get("tier")
    governing = census.get("governing_tier")
    governs = isinstance(governing, str) and governing in tiers
    tier, role = (governing, "governing") if governs else (reported, "reported")
    entry = tiers.get(tier) if isinstance(tier, str) else None
    if not isinstance(entry, Mapping):
        return {"tier": None, "tier_role": None, "statuses": {}, "floor_met": False, "g3_morphometry_pass": False,
                "status": "UNRESOLVED_NO_PAIRED_TIER"}
    statuses = {k: str(v) for k, v in _map(entry.get("statuses")).items()}
    passed = all(statuses.get(b) == "PASS" for b in MORPH_BIOMARKERS)
    return {"tier": tier, "tier_role": role, "statuses": statuses, "floor_met": entry.get("floor_met") is True,
            "g3_morphometry_pass": passed, "status": "PASS" if passed else "NOT_PASSED"}


def held_out_ids_in(value) -> list:
    """Locked or sealed SearchMap ids found anywhere in the JSON text (keys and values) of ``value``."""
    text = json.dumps(value, default=str)
    return sorted(m for m in LOCKED_IDS | SEALED_IDS if m in text)


def _reserve_intact(budget: Mapping) -> bool:
    try:
        cap, spent, reserve = (_finite(k, budget.get(k), 0.0) for k in
                               ("hard_cap_gpu_h", "gpu_h_spent_pre_replay", "replay_reserve_gpu_h"))
    except ValueError:
        return False
    return reserve >= REPLAY_RESERVE_GPU_H and round(cap - spent, 12) >= reserve


def _strs(value) -> bool:
    return (isinstance(value, (list, tuple)) and bool(value) and len(set(value)) == len(value)
            and all(isinstance(v, str) and v.strip() for v in value))


def _num(value, minimum=None) -> bool:
    ok = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    return ok and (minimum is None or value >= minimum)


def gpu_accounting_problems(accounting, gpu_h_spent_pre_replay) -> list:
    """``gpu_accounting`` schema: ``gpu_accounting_complete is True``; ``profiling_gpu_h >= 0``; ``runs``, a list
    of ``{"config_id", "gpu_h", "kind", ...}`` pre-replay runs (``kind`` is ``"train"`` or ``"profile"``; no
    replay run) whose ``gpu_h`` sum equals ``gpu_h_spent_pre_replay`` within 1e-9 and whose ``profile`` runs sum
    to ``profiling_gpu_h`` within 1e-9. An empty ``runs`` list is valid only for zero spend."""
    if not isinstance(accounting, Mapping):
        return ["gpu_accounting_not_a_mapping"]
    problems = []
    if accounting.get("gpu_accounting_complete") is not True:
        problems.append("gpu_accounting_complete_not_true")
    profiling = accounting.get("profiling_gpu_h")
    if not _num(profiling, 0.0):
        problems.append("profiling_gpu_h_invalid")
    runs = accounting.get("runs")
    if not isinstance(runs, (list, tuple)) or not all(
            isinstance(r, Mapping) and isinstance(r.get("config_id"), str) and r.get("config_id")
            and _num(r.get("gpu_h"), 0.0) and r.get("kind") in ("train", "profile") and r.get("replay") is not True
            for r in runs):
        return problems + ["runs_invalid"]
    if not _num(gpu_h_spent_pre_replay, 0.0) or \
            abs(math.fsum(r["gpu_h"] for r in runs) - gpu_h_spent_pre_replay) > ACCOUNTING_TOL:
        problems.append("runs_sum_differs_from_gpu_h_spent_pre_replay")
    if _num(profiling, 0.0) and \
            abs(math.fsum(r["gpu_h"] for r in runs if r["kind"] == "profile") - profiling) > ACCOUNTING_TOL:
        problems.append("profile_runs_sum_differs_from_profiling_gpu_h")
    return problems


def replay_spec_problems(spec) -> list:
    """``replay_spec`` schema: ``entrypoint`` exactly ``M4_ENTRYPOINT`` and ``mode`` exactly ``M4_REPLAY_MODE``,
    ``sealed_access_on_dev`` exactly the integer ``0``, and ``allowed_paths`` / ``excluded_paths`` (non-empty
    lists of distinct strings with no path in both). An optional ``entrypoint_sha256`` must be a SHA-256 hex
    digest."""
    if not isinstance(spec, Mapping):
        return ["replay_spec_not_a_mapping"]
    problems = [f"{k}_missing" for k in ("entrypoint", "mode") if not (isinstance(spec.get(k), str) and spec[k].strip())]
    if "entrypoint_missing" not in problems and spec.get("entrypoint") != M4_ENTRYPOINT:
        problems.append(f"entrypoint_not_{M4_ENTRYPOINT}")
    if "mode_missing" not in problems and spec.get("mode") != M4_REPLAY_MODE:
        problems.append(f"mode_not_{M4_REPLAY_MODE}")
    access = spec.get("sealed_access_on_dev")
    if isinstance(access, bool) or not isinstance(access, int) or access != 0:
        problems.append("sealed_access_on_dev_not_zero")
    for k in ("allowed_paths", "excluded_paths"):
        if not _strs(spec.get(k)):
            problems.append(f"{k}_invalid")
    if not problems and set(spec["allowed_paths"]) & set(spec["excluded_paths"]):
        problems.append("path_both_allowed_and_excluded")
    if "entrypoint_sha256" in spec and not _is_digest(spec["entrypoint_sha256"]):
        problems.append("entrypoint_sha256_invalid")
    return problems


def baseline_spec_problems(spec) -> list:
    """``baseline_spec`` schema: ``s0_geometry`` equal to the frozen ``S0`` name, ``s0_definition`` (a non-empty
    mapping) and ``e0_comparators`` (a non-empty list of distinct names of the matched ``E0`` comparators)."""
    if not isinstance(spec, Mapping):
        return ["baseline_spec_not_a_mapping"]
    problems = []
    if spec.get("s0_geometry") != S0_GEOMETRY:
        problems.append(f"s0_geometry_not_{S0_GEOMETRY}")
    if not isinstance(spec.get("s0_definition"), Mapping) or not spec["s0_definition"]:
        problems.append("s0_definition_missing")
    if not _strs(spec.get("e0_comparators")):
        problems.append("e0_comparators_invalid")
    return problems


def calibration_record_problems(record, detector_track: str = DETECTOR_TRACK) -> list:
    """``calibration_record`` schema. With the detector retired: ``status`` is
    ``"INAPPLICABLE_RETIRED_G1A_SKIPP"``, ``m1_pooled_n_c == {"OM": 161, "IM": 160}`` and
    ``screen_audit_n_c == 99`` (the M1 evidence the retirement rests on). With an active detector: ``status`` is
    ``"CALIBRATED_CONFORMAL"`` and ``conformal_parameters`` is a non-empty mapping of finite numbers. The status
    must agree with ``detector_track``."""
    if not isinstance(record, Mapping):
        return ["calibration_record_not_a_mapping"]
    status = record.get("status")
    if status == CALIBRATION_RETIRED:
        problems = [] if detector_track == DETECTOR_TRACK else ["status_contradicts_active_detector_track"]
        n_c = record.get("m1_pooled_n_c")
        if not (isinstance(n_c, Mapping) and dict(n_c) == M1_POOLED_N_C
                and not any(isinstance(v, bool) for v in n_c.values())):
            problems.append("m1_pooled_n_c_not_OM161_IM160")
        audit = record.get("screen_audit_n_c")
        if isinstance(audit, bool) or audit != M1_SCREEN_AUDIT_N_C:
            problems.append(f"screen_audit_n_c_not_{M1_SCREEN_AUDIT_N_C}")
        return problems
    if status == CALIBRATION_ACTIVE:
        problems = ["status_contradicts_retired_detector_track"] if detector_track == DETECTOR_TRACK else []
        params = record.get("conformal_parameters")
        if not isinstance(params, Mapping) or not params or not all(_num(v) for v in params.values()):
            problems.append("conformal_parameters_invalid")
        return problems
    return ["status_unknown"]


def q_eval_spec_problems(spec) -> list:
    """``q_eval_spec`` schema, every value frozen (``Q_EVAL_FROZEN``): ``n_arcs = 24`` distinct physical arcs with
    ``allow_arc_reuse = False``, ``max_per_cell = 1``, ``max_per_map = 5``, ``n_hidden_repeats = 6``,
    ``n_calibration_items = 4`` with ``calibration_min_length_nm = 306``, ``shortage_rule =
    "INSUFFICIENT_PACKET"``, ``disjoint_from_q_acquire = True``, ``commit_scheme = "salted_sha256"`` and
    ``commit_required = True``. An optional ``commit_sha256`` must be a SHA-256 hex digest."""
    if not isinstance(spec, Mapping):
        return ["q_eval_spec_not_a_mapping"]
    problems = []
    for key, want in Q_EVAL_FROZEN.items():
        got = spec.get(key)
        if type(got) is not type(want) or got != want:
            problems.append(f"{key}_not_{want}")
    if "commit_sha256" in spec and not _is_digest(spec["commit_sha256"]):
        problems.append("commit_sha256_invalid")
    if any(str(k).startswith("shortage") and v != Q_EVAL_SHORTAGE_STATUS for k, v in spec.items()):
        problems.append(f"shortage_must_resolve_to_{Q_EVAL_SHORTAGE_STATUS}")
    return problems


def human_ratification_problems(ratification) -> list:
    """Why a human ratification record is not valid (empty list: valid). Valid only if it is a mapping with
    ``status == "RATIFIED_IN_SESSION"``, the three flags ``classical_geometry_pass_ratified``,
    ``option1_l1_as_frozen_ratified`` and ``mf05_mf06_residuals_acknowledged`` each exactly ``True``, and a
    non-empty ISO-8601 ``ratified_at_iso``."""
    if not isinstance(ratification, Mapping):
        return ["human_ratification_absent"]
    problems = []
    if ratification.get("status") != RATIFICATION_STATUS:
        problems.append(f"status_not_{RATIFICATION_STATUS}")
    problems += [f"{flag}_not_true" for flag in RATIFICATION_FLAGS if ratification.get(flag) is not True]
    stamp = ratification.get("ratified_at_iso")
    try:
        if not isinstance(stamp, str) or not stamp.strip():
            raise ValueError
        datetime.fromisoformat(stamp)
    except ValueError:
        problems.append("ratified_at_iso_not_iso8601")
    return problems


def human_ratification_valid(ratification) -> bool:
    return not human_ratification_problems(ratification)


def _g4_level(geometry_pass) -> str:
    """``schema.eval_g4`` at freeze time: the detector is retired (not qualified, no passing membrane), the
    morphometry is not claimed (option 1: ``L1`` as frozen) and a ``Q_eval`` shortage resolves to
    ``INSUFFICIENT_PACKET``. Only ``geometry_pass`` varies."""
    return eval_g4(Q_EVAL_SHORTAGE_STATUS, geometry_pass, False, True, False, None, False, True, 0)


def derive_g4_level(human_ratification=None) -> dict:
    """``{"status", "g3_frozen", "g4_level_derivation"}`` of a bundle. The strict level (geometry not ratified)
    is always reported; the ratified level exists only under a valid ratification, whose own
    ``classical_geometry_pass_ratified`` flag is the ``geometry_pass`` given to ``schema.eval_g4``."""
    strict = _g4_level(False)
    if not human_ratification_valid(human_ratification):
        return {"status": STATUS_PENDING, "g3_frozen": False, "g4_level_derivation": {
            "strict_level": strict, "ratified_level": None, "blocking_ratifications": list(BLOCKING_RATIFICATIONS),
            "m4_locked_read_allowed": False}}
    ratified = _g4_level(human_ratification.get("classical_geometry_pass_ratified"))
    return {"status": STATUS_FROZEN, "g3_frozen": True, "g4_level_derivation": {
        "strict_level": strict, "ratified_level": ratified, "human_ratification": _plain(dict(human_ratification)),
        "m4_locked_read_allowed": True}}


def g4_level_derivation_problems(bundle: Mapping) -> list:
    """Consistency of ``status`` / ``g3_frozen`` / ``g4_level_derivation``, recomputed from the recorded
    ratification (the bundle's own flags are not trusted)."""
    status, derivation = bundle.get("status"), bundle.get("g4_level_derivation")
    problems = []
    if status not in BUNDLE_STATUSES:
        problems.append("status_unknown")
    if not isinstance(bundle.get("g3_frozen"), bool) or bundle.get("g3_frozen") != (status == STATUS_FROZEN):
        problems.append("g3_frozen_inconsistent_with_status")
    if not isinstance(derivation, Mapping):
        return problems + ["g4_level_derivation_not_a_mapping"]
    want = derive_g4_level(derivation.get("human_ratification"))
    if status != want["status"]:
        problems.append("status_not_supported_by_recorded_ratification")
    if _plain(dict(derivation)) != want["g4_level_derivation"]:
        problems.append("g4_level_derivation_differs_from_recomputed")
    return problems


def track_s_reconciliation_problems(reconciliation, track_s_records=None) -> list:
    """``track_s_reconciliation`` schema: ``arms`` maps each of the five Track S arms of ``exploration_space.yaml``
    to ``{"executed": bool, "status": str, ...}``. An arm that was not executed has ``status == "not_run"`` (a
    pruning label needs an executed run); an executed arm has another non-empty status and a finite
    ``gpu_h >= 0``. With ``track_s_records``, every record's arm (``"S10"`` matches ``"S10_..."``) must be an
    executed entry and every executed ``S1x`` entry must have a record."""
    arms = reconciliation.get("arms") if isinstance(reconciliation, Mapping) else None
    if not isinstance(arms, Mapping):
        return ["track_s_reconciliation_arms_not_a_mapping"]
    problems = [f"{arm}_missing" for arm in TRACK_S_ARMS if not isinstance(arms.get(arm), Mapping)]
    problems += [f"{arm}_unknown_arm" for arm in arms if arm not in TRACK_S_ARMS]
    executed = set()
    for arm in TRACK_S_ARMS:
        entry = arms.get(arm)
        if not isinstance(entry, Mapping):
            continue
        status = entry.get("status")
        if entry.get("executed") is False:
            if status != ARM_NOT_RUN:
                problems.append(f"{arm}_unrun_arm_must_be_{ARM_NOT_RUN}")
        elif entry.get("executed") is True:
            executed.add(arm)
            if not isinstance(status, str) or not status.strip() or status == ARM_NOT_RUN \
                    or not _num(entry.get("gpu_h"), 0.0):
                problems.append(f"{arm}_executed_arm_needs_status_and_gpu_h")
        else:
            problems.append(f"{arm}_executed_not_bool")
    if track_s_records is not None:
        ran = {str(_map(r).get("arm")) for r in track_s_records}
        short = {arm: arm.split("_")[0] for arm in TRACK_S_ARMS if arm.startswith("S1")}
        problems += [f"{r}_record_without_executed_entry" for r in sorted(ran)
                     if not any(code == r and arm in executed for arm, code in short.items())]
        problems += [f"{arm}_executed_without_record" for arm, code in short.items()
                     if arm in executed and code not in ran]
    return problems


def m4_locked_outputs_manifest_problems(manifest) -> list:
    """``m4_locked_outputs_manifest`` schema: a mapping whose ``required_outputs`` is a list of distinct names
    equal, as a set, to the canonical ``M4_REQUIRED_OUTPUTS`` (none missing, none extra) and whose
    ``display_crop_rule`` is a mapping equal to the canonical ``M4_DISPLAY_CROP_RULE``."""
    if not isinstance(manifest, Mapping) or not manifest:
        return ["m4_locked_outputs_manifest_empty"]
    problems = []
    req = manifest.get("required_outputs")
    if not _strs(req):
        problems.append("required_outputs_invalid")
    else:
        missing_out = sorted(set(M4_REQUIRED_OUTPUTS) - set(req))
        extra_out = sorted(set(req) - set(M4_REQUIRED_OUTPUTS))
        if missing_out:
            problems.append("required_outputs_missing")
        if extra_out:
            problems.append("required_outputs_extra")
    rule = manifest.get("display_crop_rule")
    if not isinstance(rule, Mapping) or not rule:
        problems.append("display_crop_rule_missing")
    elif _plain(dict(rule)) != M4_DISPLAY_CROP_RULE:
        problems.append("display_crop_rule_mismatch")
    return problems


def _section_problems(sections: Mapping, gpu_h_spent_pre_replay) -> dict:
    """Problems of the five frozen specification sections, by section name (only sections with problems)."""
    found = {
        "gpu_accounting": gpu_accounting_problems(sections.get("gpu_accounting"), gpu_h_spent_pre_replay),
        "replay_spec": replay_spec_problems(sections.get("replay_spec")),
        "baseline_spec": baseline_spec_problems(sections.get("baseline_spec")),
        "calibration_record": calibration_record_problems(sections.get("calibration_record")),
        "q_eval_spec": q_eval_spec_problems(sections.get("q_eval_spec")),
    }
    return {name: problems for name, problems in found.items() if problems}


def build_frozen_bundle(*, split_digest, m0_census_digest, m1_summary, m3_morph_summary, track_s_records,
                        q_acquire_summary, code_hashes, gpu_h_spent_pre_replay: float, replay_spec,
                        baseline_spec, calibration_record, q_eval_spec, gpu_accounting,
                        final_ledger_sha256: str, track_s_reconciliation: Mapping,
                        m4_locked_outputs_manifest: Mapping, human_ratification: Mapping | None = None,
                        replay_reserve_gpu_h: float = REPLAY_RESERVE_GPU_H,
                        hard_cap_gpu_h: float = HARD_GPU_H) -> dict:
    """Assemble the one ``G3`` frozen bundle. Every breach raises ``ValueError``; nothing is repaired silently.

    * GPU: ``replay_reserve_gpu_h >= 2.5`` and ``hard_cap_gpu_h - gpu_h_spent_pre_replay >= replay_reserve_gpu_h``.
    * Geometry: with no admitted Track S arm the bundle freezes the classical ``S0`` geometry and the 0-GPU
      ``Q_acquire`` mode. Admitted arms must each carry an ``e4_candidate``; the ``E4`` winner is frozen, and if
      none passes the hard filter the bundle falls back to ``S0`` and says so in ``track_s_outcome``.
    * ``Q_acquire`` must be a ``TUNE_ONLY`` summary with no locked or sealed SearchMap id.
    * ``gpu_accounting``, ``replay_spec``, ``baseline_spec``, ``calibration_record`` and ``q_eval_spec`` are
      required and must satisfy the schemas of ``gpu_accounting_problems``, ``replay_spec_problems``,
      ``baseline_spec_problems``, ``calibration_record_problems`` and ``q_eval_spec_problems``.
    * ``final_ledger_sha256`` (SHA-256 of the final GPU ledger), ``track_s_reconciliation`` (all five Track S
      arms, see ``track_s_reconciliation_problems``) and ``m4_locked_outputs_manifest`` are required.
    * ``human_ratification`` is the fail-closed gate: only a record that satisfies
      ``human_ratification_problems`` gives ``status = "G3_FROZEN"``. Without it the bundle is built with
      ``status = "G3_PENDING_HUMAN_RATIFICATION"``, ``g3_frozen = False`` and ``m4_locked_read_allowed = False``.
      Both the strict (``L0``) and the ratified ``G4`` level are reported, each from ``schema.eval_g4``.
    The two large summaries are pinned by the SHA-256 of their canonical JSON, not copied.
    """
    if not (_is_digest(split_digest) and _is_digest(m0_census_digest)):
        raise ValueError("split_digest and m0_census_digest must be lower-case SHA-256 hex digests")
    if not isinstance(code_hashes, Mapping) or not code_hashes or not all(_is_digest(v) for v in code_hashes.values()):
        raise ValueError("code_hashes must map at least one path to a SHA-256 hex digest")
    if not all(isinstance(x, Mapping) for x in (m1_summary, m3_morph_summary, q_acquire_summary)):
        raise ValueError("m1_summary, m3_morph_summary and q_acquire_summary must be mappings")
    if not isinstance(track_s_records, (list, tuple)) or not all(isinstance(r, Mapping) for r in track_s_records):
        raise ValueError("track_s_records must be a list of Track S summary records")
    budget = {"hard_cap_gpu_h": _finite("hard_cap_gpu_h", hard_cap_gpu_h, 0.0),
              "gpu_h_spent_pre_replay": _finite("gpu_h_spent_pre_replay", gpu_h_spent_pre_replay, 0.0),
              "replay_reserve_gpu_h": _finite("replay_reserve_gpu_h", replay_reserve_gpu_h, 0.0)}
    if not _reserve_intact(budget):
        raise ValueError(f"replay reserve breached: it must be >= {REPLAY_RESERVE_GPU_H} GPU-h and fit under the "
                         "hard cap minus the pre-replay spend")
    if not _is_digest(final_ledger_sha256):
        raise ValueError("final_ledger_sha256 must be a lower-case SHA-256 hex digest")
    bad_arms = track_s_reconciliation_problems(track_s_reconciliation, track_s_records)
    if bad_arms:
        raise ValueError("track_s_reconciliation is invalid: " + ", ".join(bad_arms))
    bad_manifest = m4_locked_outputs_manifest_problems(m4_locked_outputs_manifest)
    if bad_manifest:
        raise ValueError("m4_locked_outputs_manifest is invalid: " + ", ".join(bad_manifest))
    gate = derive_g4_level(human_ratification)
    levels = gate["g4_level_derivation"]
    if levels["strict_level"] != "L0" or levels["ratified_level"] not in (None, "L1"):
        raise ValueError(f"unexpected G4 derivation at freeze time: {levels}")
    sections = {"gpu_accounting": gpu_accounting, "replay_spec": replay_spec, "baseline_spec": baseline_spec,
                "calibration_record": calibration_record, "q_eval_spec": q_eval_spec}
    bad = _section_problems(sections, budget["gpu_h_spent_pre_replay"])
    if bad:
        raise ValueError("frozen bundle sections are invalid: "
                         + "; ".join(f"{name}: {', '.join(problems)}" for name, problems in bad.items()))
    budget["remaining_gpu_h"] = round(budget["hard_cap_gpu_h"] - budget["gpu_h_spent_pre_replay"], 12)
    budget["replay_reserve_intact"] = True
    if q_acquire_summary.get("scope") != "TUNE_ONLY" or held_out_ids_in(q_acquire_summary):
        raise ValueError("q_acquire_summary must be TUNE_ONLY and free of locked or sealed SearchMap ids")

    arms = [{"arm": str(r.get("arm")), "rung": r.get("rung"), "run_status": r.get("run_status"),
             "g3_admitted": _s1_admitted(r), "gpu_h": r.get("gpu_h"),
             "g3_reasons": list(_map(r.get("g3_admission")).get("reasons") or []),
             "admission_problems": s1_admission_problems(r)} for r in track_s_records]
    admitted = [r for r in track_s_records if _s1_admitted(r)]
    geometry, e4 = S0_GEOMETRY, None
    if admitted:
        finalists = [r.get("e4_candidate") for r in admitted]
        if not all(isinstance(c, Mapping) for c in finalists):
            raise ValueError("every admitted Track S arm needs an 'e4_candidate' (build_e4_candidate)")
        outcome = "S1_ADMITTED_BUT_E4_HARD_FILTER_REJECTED_ALL"
        if any(all(c.get(f) is True for f in ("safety_ok", "calibration_ok", "leakage_ok")) for c in finalists):
            e4 = select_e4_winner(finalists)
            geometry, outcome = e4["selected"]["config_id"], "S1_ADMITTED_E4_WINNER"
    elif not arms:
        outcome = "TRACK_S_NOT_RUN"
    elif all(a["run_status"] == "HEURISTIC_PRUNED" and a["rung"] == "R1" for a in arms):
        outcome = "R1_HEURISTIC_PRUNED_ALL_ARMS"
    else:
        outcome = "NO_ARM_ADMITTED"
    al_mode = q_acquire_summary.get("mode")
    if geometry == S0_GEOMETRY and al_mode != CLASSICAL_AL_MODE:
        raise ValueError(f"without an admitted learned geometry Q_acquire must use mode {CLASSICAL_AL_MODE!r}")
    config = _map(m3_morph_summary.get("paired_census")).get("selected_config")
    if not isinstance(config, str) or not config:
        raise ValueError("m3_morph_summary.paired_census.selected_config (the E2 morphometry config) is missing")
    core = _plain({
        **gate, "final_ledger_sha256": final_ledger_sha256, "track_s_reconciliation": track_s_reconciliation,
        "m4_locked_outputs_manifest": m4_locked_outputs_manifest,
        "schema": BUNDLE_SCHEMA, "label": LABEL, "split_digest": split_digest, "m0_census_digest": m0_census_digest,
        "m1_summary_sha256": sha256_json(_plain(m1_summary)),
        "m3_morph_summary_sha256": sha256_json(_plain(m3_morph_summary)),
        "detector_track": DETECTOR_TRACK, "geometry_track": geometry, "track_s_outcome": outcome,
        "track_s_arms": arms, "e4": e4, "al_mode": al_mode, "morphometry_config": config,
        "morphometry_g3_status": morphometry_g3_status(m3_morph_summary), "q_acquire": q_acquire_summary,
        "code_hashes": dict(code_hashes), "gpu_budget": budget, **sections})
    return {**core, "bundle_sha256": sha256_json(core)}


def verify_frozen_bundle(bundle: dict) -> dict:
    """Re-check a frozen bundle without trusting its own flags: required keys, the recomputed ``bundle_sha256``,
    the replay reserve from the recorded numbers, a ``TUNE_ONLY`` ``Q_acquire`` free of held-out ids, and the
    schemas of ``gpu_accounting`` (against the recorded pre-replay spend), ``replay_spec``, ``baseline_spec``,
    ``calibration_record`` and ``q_eval_spec`` (a shortage resolves to ``INSUFFICIENT_PACKET``), the ratification
    gate (``status`` one of the two bundle statuses, ``g3_frozen == (status == "G3_FROZEN")`` and a
    ``g4_level_derivation`` equal to the one recomputed from the recorded ratification), ``final_ledger_sha256``,
    ``track_s_reconciliation`` (all five arms; an unrun arm is ``not_run``) and ``m4_locked_outputs_manifest``.
    ``ok`` means the bundle is intact and consistent; it is ``True`` for a pending bundle too, so callers gate the
    locked read on the returned ``g3_frozen`` / ``m4_locked_read_allowed``, which are recomputed here.
    Returns ``{"ok", "checks", "problems", "bundle_sha256_recomputed", ...}`` and never raises on a bad bundle."""
    bundle = bundle if isinstance(bundle, Mapping) else {}
    missing = [k for k in REQUIRED_KEYS if k not in bundle]
    try:
        digest = sha256_json({k: v for k, v in bundle.items() if k != "bundle_sha256"})
    except (TypeError, ValueError):
        digest = None
    budget, q = _map(bundle.get("gpu_budget")), bundle.get("q_acquire")
    held = held_out_ids_in(q)
    checks = {"required_keys": not missing,
              "bundle_sha256": digest is not None and bundle.get("bundle_sha256") == digest,
              "replay_reserve_intact": budget.get("replay_reserve_intact") is True and _reserve_intact(budget),
              "q_acquire_tune_only": isinstance(q, Mapping) and q.get("scope") == "TUNE_ONLY" and not held}
    bad = _section_problems(bundle, budget.get("gpu_h_spent_pre_replay"))
    for name in ("gpu_accounting", "replay_spec", "baseline_spec", "calibration_record", "q_eval_spec"):
        checks[name] = name not in bad
    checks["schema"] = bundle.get("schema") == BUNDLE_SCHEMA
    gate_bad = g4_level_derivation_problems(bundle)
    status = bundle.get("status")
    checks["status"] = isinstance(status, str) and status in BUNDLE_STATUSES
    checks["g3_frozen"] = isinstance(bundle.get("g3_frozen"), bool) and \
        bundle.get("g3_frozen") == (status == STATUS_FROZEN)
    checks["g4_level_derivation"] = not gate_bad
    checks["final_ledger_sha256"] = _is_digest(bundle.get("final_ledger_sha256"))
    arms_bad = track_s_reconciliation_problems(bundle.get("track_s_reconciliation"))
    manifest_bad = m4_locked_outputs_manifest_problems(bundle.get("m4_locked_outputs_manifest"))
    checks["track_s_reconciliation"] = not arms_bad
    checks["m4_locked_outputs_manifest"] = not manifest_bad
    for name, found in (("g4_level_derivation", gate_bad), ("track_s_reconciliation", arms_bad),
                        ("m4_locked_outputs_manifest", manifest_bad)):
        if found:
            bad[name] = found
    problems = [name for name, ok in checks.items() if not ok]
    frozen = not problems and status == STATUS_FROZEN
    return {"ok": not problems, "checks": checks, "problems": problems, "missing_keys": missing,
            "status": status if checks["status"] else None, "g3_frozen": frozen, "m4_locked_read_allowed": frozen,
            "section_problems": bad, "held_out_ids_in_q_acquire": held, "bundle_sha256_recomputed": digest}
