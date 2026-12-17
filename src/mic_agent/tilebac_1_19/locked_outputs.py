# Copyright (c) 2026 Okayama University
# SPDX-License-Identifier: MIT
"""Output writers for the locked development review read and its tune-only parity dry run.

Everything here is pure serialisation of an already computed evaluation result: no image is
opened, no threshold is fitted and no audit hook is installed by this module.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path, PurePath
from typing import Any, Mapping

import numpy as np

from . import blind_review, freeze, locked_runner, taxonomy
from . import schema as S

SPLIT = "dev_review_v2_prior_exposed"
SPLIT_TAG = "locked_dev (prior-exposed review)"
TUNE_MODE = "TUNE_DRY_RUN_PARITY_ONLY"
TUNE_TAG = "tune_oof (selection-biased)"
P03 = "P03_detrended_local_contrast"
MEMBRANES = ("OM", "IM")
EXTRA_FIGURES = ("figures_data/fig1e_atlas_exemplars.json", "figures_data/fig2a_sl_curves.json")
TEXT_SUFFIXES = (".json", ".md", ".txt", ".csv")
# Words that must not reach a public output. Every literal is split so that this file does not contain them.
PRIVATE_WORDS = ("DE" "C-", "CS" "P-", "JA" "D-", "LC" "MD", "member" "1", "member" "2", "work" "bench",
                 "/mnt/" "Public", "/ho" "me/", "nexi" "tia", "ubun" "tu2", "credentials" ".env", "192" ".168.",
                 "AGENTS" ".md", "LLM-" "Wiki")
OKA = "oka" "yama"
REDACTED = "REDACTED_BY_SELF_CHECK"
COMMITMENT_SCOPE = "locked_partition_summary_and_q_eval_candidates_digest_under_retired_detector"
BANNED_RE = re.compile(r"\b(?:thickness|rupture[ds]?|lesions?|lysi[sd]?|turgor|hoop[\s-]+stress)\b", re.I)
RD_NOTE = "retired at feasibility screen (D_m < 2.58); no threshold fitted or break call made on locked_dev"
DPERI_NOTE = "descriptive only under frozen registration criteria; L1-as-frozen"
QC_PACKET_ROLE = "descriptive_visual_qc_packet"
QC_PACKET_NOTE = ("Descriptive visual QC packet only under retired-detector INSUFFICIENT_PACKET; preserves original "
                  "quota failure with zero redraws and is distinct from a qualifying Q_eval packet.")
DEFAULT_VARIANTS = {
    "variant_L0": "Geometry audit not met: prior contours shown with the audit numbers only.",
    "variant_L1": "Classical geometry audit met: descriptive periplasmic-distance morphometry, no break calls.",
}


# ---------------------------------------------------------------- small utilities
def _default(o: Any):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o).__name__}")


def _json_clean(obj: Any) -> Any:
    """Detached strict RFC-8259 copy of ``obj``: non-finite floats become ``None``."""
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, np.ndarray):
        return [_json_clean(v) for v in obj.tolist()]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, float) and not isinstance(obj, bool):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, Mapping):
        return {str(k): _json_clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_clean(v) for v in obj]
    return obj


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_clean(payload), indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf-8")


def _get(obj: Any, *keys, default=None):
    for k in keys:
        if not isinstance(obj, Mapping) or k not in obj:
            return default
        obj = obj[k]
    return obj


def _private_word_hits(text: str) -> int:
    """Number of distinct private words found in ``text`` (the words themselves are never returned)."""
    n = sum(1 for word in PRIVATE_WORDS if word in text)
    return n + int(OKA in text.replace("Okayama University", "").lower())


def _file_name(value: Any) -> str:
    return PurePath(str(value).replace("\\", "/")).name


def _portable_args(args_meta: Mapping) -> dict:
    """Copy of ``args_meta`` without any filesystem path: a path-like value is reduced to its last component
    and stored under ``<key>_name``."""
    out = {}
    for key, value in args_meta.items():
        if isinstance(value, Path) or (isinstance(value, str) and ("/" in value or "\\" in value)):
            out[key if str(key).endswith("_name") else f"{key}_name"] = _file_name(value)
        else:
            out[str(key)] = value
    return out


def _fsync_dir(path) -> None:
    """Flush the directory entry of a just-replaced file (skipped where a folder cannot be opened)."""
    try:
        dir_fd = os.open(str(path), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(dir_fd)
    except OSError:
        pass
    finally:
        os.close(dir_fd)


def _d_peri_pass_hits(obj: Any) -> int:
    """Number of ``d_peri`` dicts holding any value ``PASS`` (the status or any other field), plus flat
    ``d_peri`` / ``d_peri_status`` values equal to ``PASS``, anywhere in ``obj``. A flat ``statuses`` map whose
    ``d_peri`` is ``PASS`` is counted once, by the recursion into that map."""
    if isinstance(obj, Mapping):
        own = sum(1 for k, v in obj.items()
                  if k == "d_peri" and isinstance(v, Mapping) and any(x == "PASS" for x in v.values()))
        own += sum(1 for k, v in obj.items() if k in ("d_peri", "d_peri_status") and isinstance(v, str) and v == "PASS")
        return own + sum(_d_peri_pass_hits(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(_d_peri_pass_hits(v) for v in obj)
    return 0


def _force_unresolved(obj: Any) -> None:
    if isinstance(obj, Mapping):
        for k, v in list(obj.items()):
            if k in ("d_peri", "d_peri_status") and isinstance(v, str) and v == "PASS":
                obj[k] = "UNRESOLVED"
                continue
            if k == "d_peri" and isinstance(v, dict):
                for field in [f for f, x in v.items() if x == "PASS"]:
                    v[field] = "UNRESOLVED" if field == "status" else "SUPPRESSED"
            _force_unresolved(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _force_unresolved(v)


def _sanitized(obj: Any) -> Any:
    """Detached copy of ``obj`` in which no ``d_peri`` entry carries a PASS status."""
    copy = _json_clean(obj)
    result = locked_runner.sanitize_d_peri(copy)
    if isinstance(result, tuple) and result and isinstance(result[0], (dict, list)):
        result = result[0]
    if isinstance(result, (dict, list)):
        copy = result
    _force_unresolved(copy)
    return _json_clean(copy)


def _paired_d_peri(ev: Mapping) -> dict:
    arc = _get(ev, "morphometry", "paired_census", "M20", "all_both_view_qc", "by_unit", "arc", default={}) or {}
    d = _get(arc, "biomarkers", "d_peri", default={}) or {}
    mae = d.get("MAE_pair_nm")
    n = next((v for v in (d.get("n_paired_units"), arc.get("n_paired_units"), d.get("n_arcs"), d.get("n_pairs"), d.get("n"), arc.get("n_units"), arc.get("n"),
                          ev.get("n_arcs")) if v is not None), 0)
    status = d.get("status") or "UNRESOLVED"
    mae = None if mae is None or not math.isfinite(float(mae)) else float(mae)
    n_paired_maps = int(_get(ev, "morphometry", "paired_census", "M20", "all_both_view_qc", "n_maps", default=0) or 0)
    return {"mae": mae, "n_arcs": int(n),
            "n_maps": n_paired_maps, "n_partition_maps": len(ev.get("maps") or ()),
            "status": "UNRESOLVED" if status == "PASS" else str(status)}


def _figure_payloads(ev: Mapping) -> dict:
    g1a, morph = ev.get("g1a", {}), ev.get("morphometry", {})
    tax = ev.get("taxonomy", {})
    return {
        "fig1e_atlas_exemplars": {"atlas": tax.get("atlas"), "style": tax.get("style", taxonomy.ARTEFACT_STYLE),
                                  "rows_by_class": tax.get("rows_by_class"),
                                  "display_crops": ev.get("display_crops")},
        "fig2a_sl_curves": {"g1a": {k: v for k, v in g1a.items() if k != "e0_overlap_agreement"},
                            "detector_status": "not_executed_g1a_skipp"},
        "fig2b_baselines": {"matched_e0": g1a.get("matched_e0"),
                            "e0_overlap_agreement": g1a.get("e0_overlap_agreement")},
        "fig2c_repeatability": _sanitized({"paired_census": morph.get("paired_census"),
                                           "registration": ev.get("registration"),
                                           "d_peri_status": "UNRESOLVED", "note": DPERI_NOTE}),
        "fig3a_cell_overlay": {"cell": ev.get("best_cell_overlay")},
        "fig3b_dperi_track": {"cell": ev.get("dperi_track_cell"), "cohort": morph.get("cohort")},
        "fig3c_curvature_polar": {"cell": ev.get("curvature_cell"),
                                  "polar_vs_lateral": morph.get("polar_vs_lateral")},
    }


def _write_figures(out: Path, payloads: Mapping, stamp: Mapping) -> None:
    for name, payload in payloads.items():       # every figure payload is sanitised, not only the paired one
        _write_json(out / "figures_data" / f"{name}.json", _sanitized(dict(payload, **stamp, pixel_nm=S.PIXEL_NM)))


# ---------------------------------------------------------------- A. tune-only parity dry run
def write_tune_dry_run(out: Path, eval_result: dict, *, bundle: Mapping, code_check: Mapping, ledger_sha: str,
                       selftest: Mapping, args_meta: Mapping) -> dict:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    stamp = {"split_tag": TUNE_TAG, "label": TUNE_MODE}
    pooled = eval_result["s0"]["pooled"]["metrics"]
    paired = _paired_d_peri(eval_result)
    light = {k: v for k, v in eval_result.items()
             if k not in ("q_eval_candidates", "display_crops", "best_cell_overlay", "dperi_track_cell",
                          "curvature_cell")}
    _write_json(out / "locked_read_summary.json", dict(_sanitized(light), **stamp, mode=TUNE_MODE))
    _write_figures(out, _figure_payloads(eval_result), stamp)
    summary = {
        "mode": TUNE_MODE, "split_tag": TUNE_TAG,
        "code_hashes_check": dict(code_check),
        "s0_pooled_coverage": float(pooled["coverage"]),
        "s0_n_covered_rows": int(pooled["n_covered_rows"]),
        "s0_n_eligible_rows": int(pooled["n_eligible_rows"]),
        "rule2_om": float(eval_result["rule2_om"]),
        "rule2_im": float(eval_result["rule2_im"]),
        "m20_paired_dperi_mae_nm": paired["mae"],
        "m20_paired_n_arcs": paired["n_arcs"],
        "m20_paired_d_peri_status": paired["status"],
        "ledger_sha256": ledger_sha, "bundle_sha256": bundle["bundle_sha256"],
        "firewall_selftest": dict(selftest), "args_meta": _portable_args(args_meta),
    }
    _write_json(out / "tune_dry_run_summary.json", summary)
    return summary


# ---------------------------------------------------------------- B1. blind packet, commit, claim lock
def _write_blind_and_lock(out: Path, ev: Mapping, bundle: Mapping, selftest: Mapping | None = None) -> dict:
    manifest = blind_review.build_q_eval_packet(ev["q_eval_candidates"], q_acquire_summary=bundle["q_acquire"],
                                                seed=int(ev["seed"]))
    _write_json(out / "q_eval_blind_manifest.json",
                dict(manifest, public_manifest=blind_review.public_manifest(manifest),
                     packet_role=QC_PACKET_ROLE, distinct_from_qualifying_q_eval=True, redraw_prohibited=True,
                     descriptive_qc_note=QC_PACKET_NOTE))
    predictions = _sanitized({
        "schema": "tb_1_19_locked_predictions_v1", "split": SPLIT,
        "detector_track": bundle["detector_track"], "geometry_track": bundle["geometry_track"],
        "morphometry_config": ev["cfg"], "maps": ev["maps"], "n_cells": ev["n_cells"],
        "n_units": ev["morphometry"]["n_units"], "paired_census_m20": ev["morphometry"]["paired_census"],
        "s0_pooled": ev["s0"]["pooled"]["metrics"],
        "locked_classical_geometry_pass": ev["locked_classical_geometry_pass"],
        "taxonomy_rows_by_class": ev["taxonomy"]["rows_by_class"],
        # Commitment boundary: the partition summary above plus the digest of every Q_eval candidate. No
        # per-candidate detector score exists (the detector is retired), so none is committed.
        "q_eval_candidates_sha256": manifest["candidates_sha256"],
        "commitment_scope": COMMITMENT_SCOPE})
    if _d_peri_pass_hits(predictions):
        raise RuntimeError("d_peri PASS status inside the predictions payload")
    pred_sha = blind_review.build_predictions_sha256(predictions)
    _write_json(out / "predictions_sha256.json", pred_sha)
    commit = blind_review.commit_q_eval_packet(manifest, pred_sha["predictions_sha256"])
    if blind_review.verify_q_eval_commit(commit, manifest, pred_sha["predictions_sha256"]) is not True:
        raise RuntimeError("blind packet commit does not verify")
    _write_json(out / "q_eval_commit.json", commit)

    reg_ok = bool(ev["registration"].get("rule3_ok", False))
    geom = bool(ev["locked_classical_geometry_pass"])
    common = dict(morphometry_pass=False, detector_unqualified=True, calib_reg_pass=reg_ok, baseline_win=False,
                  mf04_unresolved=True, n_membranes_passing=0)
    strict = blind_review.evaluate_q_eval_submission(manifest, None, geometry_pass=False, **common)
    ratified = blind_review.evaluate_q_eval_submission(manifest, None, geometry_pass=geom, **common)
    g5 = S.eval_g5_eligibility("none", False, 0, True, ratified["g4_level"], ratified["q_eval_status"], False)
    probes = (selftest or {}).get("probes") or {}
    firewall_evidence = {"locked": bool((selftest or {}).get("locked")),
                         "n_probes_blocked": sum(v == "blocked" for v in probes.values()),
                         "all_probes_blocked": bool((selftest or {}).get("ok"))}
    _write_json(out / "g4_claim_lock.json", {
        "split": SPLIT, "split_tag": SPLIT_TAG,
        "strict_level": strict["g4_level"], "ratified_level": ratified["g4_level"],
        "locked_classical_geometry_pass": geom,
        "rule2_aggregation_unit": "pooled_eligible_rows_per_membrane", "morphometry_option1": "L1-as-frozen",
        "q_eval_status": ratified["q_eval_status"], "awaiting_human_lock": ratified["awaiting_human_lock"],
        "c4_l4_l5_blocked": ratified["c4_l4_l5_blocked"],
        "strict_g4": strict, "ratified_g4": ratified, "g5_eligibility": g5,
        "release_scope": "dev_only_v0.1.x-dev", "v0_2_0_blocked": True,
        "sealed_test_touched": False, "sealed_access_on_dev": 0,
        "firewall_runtime_evidence": firewall_evidence,
        "visual_qc_packet_role": QC_PACKET_ROLE})
    return {"strict": strict, "ratified": ratified, "pred_sha": pred_sha, "commit": commit, "geom": geom}


# ---------------------------------------------------------------- B2. summary with table slots
def _p03(table: Any, mem: str) -> Mapping:
    # matched_e0[m] keeps its per-method curves under "methods"; the agreement table is keyed directly.
    hit = _get(table, mem, "methods", P03) or _get(table, mem, P03) or _get(table, P03, mem) or {}
    return hit if isinstance(hit, Mapping) else {}


def _table1_slots(ev: Mapping, lock: Mapping) -> dict:
    g1a, tax = ev.get("g1a", {}), ev["taxonomy"]
    matched, agree = g1a.get("matched_e0", {}), g1a.get("e0_overlap_agreement", {})
    cohort = _get(ev, "morphometry", "cohort", default={}) or {}
    paired = _paired_d_peri(ev)
    slots = {k: {"value": None, "status": "not_executed_g1a_skipp", "note": RD_NOTE}
             for k in ("RD_auc", "RD_S204", "RD_S408", "RD_intact", "RD_agree")}
    slots["E0_P03_auc"] = {m: {"at_102nm": _get(_p03(matched, m), "auc_vs_intact", "48"),
                               "at_408nm": _get(_p03(matched, m), "auc_vs_intact", "192")} for m in MEMBRANES}
    slots["E0_P03_S204"] = {m: _get(_p03(matched, m), "S", "96") for m in MEMBRANES}
    slots["E0_P03_S408"] = {m: _get(_p03(matched, m), "S", "192") for m in MEMBRANES}
    slots["E0_P03_intact"] = {m: _p03(matched, m).get("fpr_intact") for m in MEMBRANES}
    slots["E0_P03_agree"] = {m: {k: _p03(agree, m).get(k) for k in ("rank_correlation", "median_abs_diff",
                                                                    "n_blocks")} for m in MEMBRANES}
    slots["dperi_pair_mae_nm"] = {"value": paired["mae"], "n_arcs": paired["n_arcs"], "n_maps": paired["n_maps"],
                                  "n_partition_maps": paired["n_partition_maps"],
                                  "status": "UNRESOLVED", "note": DPERI_NOTE}
    slots["dperi_median_nm"] = cohort.get("d_peri_median_nm")
    slots["dperi_iqr_nm"] = cohort.get("d_peri_iqr_nm")
    slots.update({k: tax.get(k) for k in ("frac_A1", "frac_A2", "frac_A5")}, frac_A3=0.0, frac_A4=0.0)
    slots["geom_strict_audit"] = {
        "locked_classical_geometry_pass": lock["geom"], "rule1_ok": ev["rule1_ok"], "rule2_om": ev["rule2_om"],
        "rule2_im": ev["rule2_im"], "rule2_per_map": ev["rule2_per_map"],
        "s0_pooled": ev["s0"]["pooled"]["metrics"], "strict_level": lock["strict"]["g4_level"],
        "ratified_level": lock["ratified"]["g4_level"]}
    return slots


def _provenance(bundle: Mapping, ledger_name: str, ledger_sha: str) -> dict:
    """Portable provenance: file names and digests only, never a filesystem path."""
    budget = bundle["gpu_budget"]
    ratification = bundle["g4_level_derivation"]["human_ratification"]
    return {"frozen_bundle_sha256": bundle["bundle_sha256"],
            "gpu_budget_ledger_file": _file_name(ledger_name), "gpu_budget_ledger_sha256": ledger_sha,
            "total_pre_replay_gpu_h": budget["gpu_h_spent_pre_replay"],
            "replay_reserve_gpu_h": budget["replay_reserve_gpu_h"],
            "replay_reserve_intact": budget["replay_reserve_intact"],
            "human_ratification_ratified_at_iso": ratification["ratified_at_iso"],
            "human_ratification_embedded_sha256": S.sha256_json(ratification),
            "human_ratification_source": "embedded in frozen_bundle.json (g4_level_derivation.human_ratification)"}


def _write_summary(out: Path, ev: Mapping, lock: Mapping, provenance: Mapping) -> dict:
    heavy = ("q_eval_candidates", "display_crops", "best_cell_overlay", "dperi_track_cell", "curvature_cell")
    summary = {k: v for k, v in ev.items() if k not in heavy}
    summary.update(split=SPLIT, split_tag=SPLIT_TAG, label=SPLIT,
                   strict_level=lock["strict"]["g4_level"], ratified_level=lock["ratified"]["g4_level"],
                   q_eval_status=lock["ratified"]["q_eval_status"],
                   predictions_sha256=lock["pred_sha"]["predictions_sha256"],
                   l_min_status="UNRESOLVED", break_count=None,
                   table1_slots=_table1_slots(ev, lock), provenance=dict(provenance))
    summary = _sanitized(summary)
    _write_json(out / "locked_read_summary.json", summary)
    return summary


# ---------------------------------------------------------------- B3. crops and figure data
def _outcome_panel(summary: Mapping, lock: Mapping, figure_specs: Mapping | None) -> dict:
    panel = None
    figures = _get(figure_specs, "figures")         # list schema: figures[id == "fig3"].panels[id == "D"]
    if isinstance(figures, (list, tuple)):
        for fig in figures:
            if isinstance(fig, Mapping) and fig.get("id") == "fig3" and isinstance(fig.get("panels"), (list, tuple)):
                panel = next((p for p in fig["panels"] if isinstance(p, Mapping) and p.get("id") == "D"), None)
                break
    panel = (panel or _get(figure_specs, "fig3", "panels", "D") or _get(figure_specs, "fig3", "D")
             or _get(figure_specs, "fig3d") or {})
    variants = {k: (panel.get(k) if isinstance(panel, Mapping) and panel.get(k) else DEFAULT_VARIANTS[k])
                for k in ("variant_L0", "variant_L1")}
    return dict(variants, variant_selected=lock["ratified"]["g4_level"], strict_level=lock["strict"]["g4_level"],
                l_min_status="UNRESOLVED", break_count=None, table1_slots=summary["table1_slots"])


def _write_crops_and_figures(out: Path, ev: Mapping, summary: Mapping, lock: Mapping,
                             figure_specs: Mapping | None) -> None:
    stamp = {"split_tag": SPLIT_TAG, "label": SPLIT}
    _write_json(out / "locked_display_crops.json",
                dict(stamp, rule=freeze.M4_DISPLAY_CROP_RULE, crops=ev["display_crops"],
                     packet_role=QC_PACKET_ROLE, distinct_from_qualifying_q_eval=True,
                     q_eval_status=lock["ratified"]["q_eval_status"], redraw_prohibited=True, note=QC_PACKET_NOTE))
    payloads = _figure_payloads(ev)
    payloads["fig2b_baselines"]["table1_slots"] = {k: v for k, v in summary["table1_slots"].items()
                                                   if k.startswith(("RD_", "E0_"))}
    payloads["fig3d_outcome_panel"] = _outcome_panel(summary, lock, figure_specs)
    _write_figures(out, payloads, stamp)


# ---------------------------------------------------------------- B4. notes and self-verification
def _notes(ev: Mapping, lock: Mapping, provenance: Mapping) -> str:
    pooled = ev["s0"]["pooled"]["metrics"]
    paired = _paired_d_peri(ev)
    mae = "n/a" if paired["mae"] is None else f"{paired['mae']:.2f} nm"
    return "\n".join([
        "# Locked Development Review Evaluation (Prior-Exposed)", "",
        f"- Split: `{SPLIT}` ({SPLIT_TAG}). The reviewers had prior exposure to these maps, so every number "
        "below is a development-review number and not an independent test result.",
        f"- Claim level: strict_level `{lock['strict']['g4_level']}`, ratified_level "
        f"`{lock['ratified']['g4_level']}` (ratified {provenance['human_ratification_ratified_at_iso']}; "
        "aggregation unit: pooled eligible rows per membrane).",
        f"- Classical geometry audit: pass = {lock['geom']}; rule 1 ok = {ev['rule1_ok']}; rule 2 coverage "
        f"OM {float(ev['rule2_om']):.4f}, IM {float(ev['rule2_im']):.4f}; pooled coverage "
        f"{float(pooled['coverage']):.4f} ({int(pooled['n_covered_rows'])} of "
        f"{int(pooled['n_eligible_rows'])} eligible rows).",
        "- Detector: retired at the feasibility screen and not executed here; no threshold was fitted and no "
        "break call was made. `L_min` is unresolved and `break_count` is `null` (not measured, not a count).",
        f"- Blind `Q_eval` packet: committed before review; status `{lock['ratified']['q_eval_status']}`.",
        "- Inspection crops: the emitted inspection crops form a descriptive visual QC packet only, under the "
        "retired-detector `INSUFFICIENT_PACKET` status. The original quota failure is preserved with zero "
        "redraws, and this packet is distinct from a qualifying `Q_eval` packet.",
        f"- Morphometry: `d_peri` is reported descriptively only. Paired repeatability is UNRESOLVED "
        f"(pair MAE {mae}, {paired['n_arcs']} arcs) under the frozen registration criteria.",
        f"- Compute: 0 GPU-h spent by this read; replay reserve {provenance['replay_reserve_gpu_h']} GPU-h "
        f"intact = {provenance['replay_reserve_intact']}.",
        "- Release: DEV_ONLY_READY; v0.2.0 is blocked. Sealed maps were not accessed or displayed.", ""])


def _run_lint(repo_root: Path, notes: Path) -> dict:
    script = Path(repo_root) / "scripts" / "claim_lint_1_19.py"
    if not script.exists():
        return {"executed": False, "status": "unavailable_clean_clone", "ok": False, "lint_available": False,
                "n_findings": None, "reason": "lint script not present"}
    proc = subprocess.run([sys.executable, str(script), "--no-budgets", "--json", str(notes)],
                          cwd=str(repo_root), capture_output=True, text=True, check=False)
    try:
        report = json.loads(proc.stdout)
    except ValueError:
        report = None
    if not isinstance(report, Mapping):
        # stderr is not copied into the record: it can hold absolute paths of the machine that ran the lint
        return {"executed": True, "ok": False, "lint_available": True, "status": "fail",
                "returncode": proc.returncode, "n_findings": None, "findings": None,
                "claim_or_export_findings": None, "reason": "lint report is not a JSON mapping"}
    ok = (proc.returncode == 0 and report.get("status") == "pass" and report.get("n_findings") == 0
          and report.get("findings") == [])
    return {"executed": True, "ok": bool(ok), "lint_available": True, "returncode": proc.returncode,
            "status": "pass" if ok else (report.get("status") or "fail"),
            "n_findings": report.get("n_findings"), "findings": report.get("findings"),
            "claim_or_export_findings": report.get("n_findings")}


def _self_verify(out: Path, repo_root: Path) -> dict:
    files = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "run_record.json")
    rel = {p.relative_to(out).as_posix(): p for p in files}
    wanted = [r for r in tuple(freeze.M4_REQUIRED_OUTPUTS) + EXTRA_FIGURES if r != "run_record.json"]
    missing = [r for r in wanted if r not in rel]
    lock_files = [r for r in rel if r.endswith(".lock")]
    banned, private_hits, d_peri_pass, unreadable = {}, {}, {}, []
    for r, p in rel.items():
        if p.suffix.lower() not in TEXT_SUFFIXES:
            continue
        text = p.read_text(encoding="utf-8", errors="replace")
        n = len(BANNED_RE.findall(text))
        if n:
            banned[r] = n
        n = _private_word_hits(text)
        if n:
            private_hits[r] = n
        if p.suffix.lower() == ".json":                         # every JSON output, not a fixed short list
            try:
                d_peri_pass[r] = _d_peri_pass_hits(json.loads(text))
            except ValueError:
                unreadable.append(r)
    lint = _run_lint(repo_root, out / "NOTES.md")
    # The lint fails the run only when it ran and did not pass. A clean clone without the lint script is
    # recorded as ``unavailable_clean_clone`` (``executed`` false, ``ok`` false) and never as a pass.
    lint_failed = lint.get("executed") is True and lint.get("ok") is not True
    failures = ([f"missing output: {r}" for r in missing] + [f"lock file: {r}" for r in lock_files]
                + [f"banned term in {r}" for r in banned]
                + [f"d_peri PASS in {r}" for r, n in d_peri_pass.items() if n]
                + [f"private word in {r}" for r in private_hits]
                + [f"unreadable JSON output: {r}" for r in unreadable]
                + (["claim lint findings in NOTES.md"] if lint_failed else []))
    return {"outputs_sha256": {r: hashlib.sha256(p.read_bytes()).hexdigest() for r, p in rel.items()},
            "missing": missing, "lock_files": lock_files, "banned_term_hits": banned,
            "private_word_hits": private_hits, "d_peri_pass_hits": d_peri_pass, "lint": lint,
            "failures": failures}


def write_m4_outputs(out: Path, eval_result: dict, *, bundle: Mapping, code_check: Mapping, ledger_path: str,
                     ledger_sha: str, selftest: Mapping, figure_specs: Mapping | None, repo_root: Path,
                     args_meta: Mapping) -> dict:
    out = Path(out)
    (out / "figures_data").mkdir(parents=True, exist_ok=True)
    lock = _write_blind_and_lock(out, eval_result, bundle, selftest=selftest)
    portable_args = _portable_args(args_meta)
    provenance = _provenance(bundle, _file_name(ledger_path), ledger_sha)
    summary = _write_summary(out, eval_result, lock, provenance)
    _write_crops_and_figures(out, eval_result, summary, lock, figure_specs)
    (out / "NOTES.md").write_text(_notes(eval_result, lock, provenance), encoding="utf-8")
    checks = _self_verify(out, Path(repo_root))
    record = {
        "schema": "tb_1_19_locked_run_record_v1", "mode": freeze.M4_REPLAY_MODE, "entrypoint": freeze.M4_ENTRYPOINT,
        "split": SPLIT, "split_tag": SPLIT_TAG, "gpu_h_spent": 0,
        "strict_level": lock["strict"]["g4_level"], "ratified_level": lock["ratified"]["g4_level"],
        "predictions_sha256": lock["pred_sha"]["predictions_sha256"],
        "outputs_sha256": checks["outputs_sha256"], "code_hashes_check": dict(code_check),
        "firewall_selftest": dict(selftest), "bundle_sha256": bundle["bundle_sha256"], "ledger_sha256": ledger_sha,
        "provenance": provenance, "lint": checks["lint"], "lint_executed": bool(checks["lint"].get("executed")),
        "lint_status": checks["lint"].get("status"), "banned_term_hits": checks["banned_term_hits"],
        "private_word_hits": checks["private_word_hits"], "run_record_self_clean": True,
        "lock_files": checks["lock_files"], "d_peri_pass_hits": checks["d_peri_pass_hits"],
        "n_required_outputs": len(freeze.M4_REQUIRED_OUTPUTS), "required_outputs_present": not checks["missing"],
        "self_check_failures": checks["failures"], "self_check_ok": not checks["failures"],
        "args_meta": portable_args}
    raw = json.dumps(_json_clean(record), indent=2, sort_keys=True, allow_nan=False) + "\n"
    if _private_word_hits(raw) != 0 or BANNED_RE.search(raw) or _d_peri_pass_hits(json.loads(raw)) != 0:
        raise RuntimeError("run_record.json failed hygiene self-check")
    tmp = out / "run_record.json.tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(raw)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, out / "run_record.json")
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    _fsync_dir(out)
    if checks["failures"]:
        raise RuntimeError("locked output self-check failed: " + "; ".join(checks["failures"]))
    return record
