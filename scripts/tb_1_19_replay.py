#!/usr/bin/env python3
# Copyright (c) 2026 Okayama University
# SPDX-License-Identifier: MIT
"""TileBac 1.19 offline replay: four checks that need no microscope data, no GPU and no network.

0. Portable evidence chain. ``<results-root>/2026-12-16-1-19-rd-m5-export-dryrun/portable_provenance.json`` is
   required. Every field of it is validated, and every digest whose file ships with the public clone is recomputed
   on disk: the 22 frozen code files unchanged since the freeze, the one package file updated for the static
   export, the 5 execution-layer files, the 2 public governance files, the 2 sanitized public derivatives of the
   frozen M3 bundle and outcome panel, and the 5 committed M4 lock and summary files. A missing record, a missing
   field, a missing file or a differing SHA-256 fails the replay. Originals that the export leaves out may be
   absent; a present copy must match its record. Digests of upstream or private sources that are not part of the
   clone are registered references and are validated for form only.
1. Committed results. After check 0 has authenticated them, the compact M4 locked-read files and the frozen M3
   bundle (the raw file when the checkout holds it, otherwise its sanitized public derivative) are parsed as strict
   RFC 8259 JSON and re-verified (bundle hash, claim-lock levels, unexecuted detector slots, the unresolved
   periplasm-width agreement, the Rule-2 coverage with its per-map exceptions, and the blind packet commitment).
2. Synthetic replay. Seeded noise ribbons with and without an injected gap of 24 / 48 / 96 / 192 rows are scored
   by the flank-minus-window GLRT, and a 24-block synthetic pool is queued by ``select_q_acquire``. Everything
   is run twice and must be bit-identical.
3. Dashboard (optional). If ``tb_1_19_dashboard.py`` sits next to this file it is asked to write
   ``<out>/review.html``.

The synthetic numbers show that the code runs and is deterministic. They are not a measurement on micrographs
and support no detection claim.

Modes. The default mode requires and verifies the complete portable provenance record and the committed results,
and the receipt says ``"mode": "verified_committed_provenance"``. Only ``--synthetic-only``, or an explicit
``--results-root`` that holds none of the three result folders above, skips checks 0 and 1; the receipt then says
``"mode": "synthetic_only_unverified"`` and ``"portable_provenance_verified": false``. A partial results tree never
passes. Exit codes: 0 pass, 1 verification failure, 2 bad arguments.
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PACKAGE_REL = Path("src") / "mic_agent" / "tilebac_1_19"
DEFAULT_RESULTS_ROOT = "bench/results"
M3_DIR = "2026-12-16-1-19-rd-m3-freeze-v4"
M4_DIR = "2026-12-16-1-19-rd-m4-locked"
M4_REQUIRED = ("g4_claim_lock.json", "locked_read_summary.json", "q_eval_blind_manifest.json", "q_eval_commit.json",
               "predictions_sha256.json", "run_record.json", "NOTES.md")
M5_DIR = "2026-12-16-1-19-rd-m5-export-dryrun"
PROVENANCE_NAME = "portable_provenance.json"
PROVENANCE_SCHEMA = "tb_1_19_portable_provenance_v1"
RESULTS_PREFIX = "bench/results/"
INIT_REL = "src/mic_agent/tilebac_1_19/__init__.py"
N_FROZEN_UNCHANGED, N_M5_REFACTORED, N_EXECUTION_LAYER, N_GOVERNANCE = 22, 1, 5, 2
GOVERNANCE_FILES = (("gpu_budget_ledger_path", "gpu_budget_ledger_sha256"),
                    ("ratification_path", "ratification_public_sha256"))
M4_LOCK_FILES = ("locked_read_summary.json", "g4_claim_lock.json", "predictions_sha256.json",
                 "q_eval_blind_manifest.json", "q_eval_commit.json")           # all five must sit under M4_DIR
BUNDLE_NAME = "frozen_bundle.json"
M3_FREEZE_COMMIT, M4_ANCHOR_COMMIT = "a2b1e65", "4d57361"
SEMVER_VERSION, RELEASE_SCOPE = "0.1.0", "dev_only_v0.1.x-dev"
SEALED_TEST_STATUS = "PERMANENTLY_UNTOUCHED_CONFIRMED_DEV_ONLY_V0_1_X_DEV"
REPLAY_RESERVE_GPU_H = 2.5
PUBLIC_RATIFIER = "project_maintainer"
DIRECTIVE_KEY = "user_verbatim_directive"
FORBIDDEN_TEXT = ("member" "2", "runs/" "1_19_rd")          # split, so this file does not hold the words itself
HUMAN_RATIFICATION = "g4_level_derivation.human_ratification."
SANITIZED_BUNDLE, SANITIZED_PANEL = "frozen_bundle_m3_public", "fig3d_outcome_panel_m3_public"
SANITIZED_DERIVATIVES = {
    SANITIZED_BUNDLE: (f"{RESULTS_PREFIX}{M3_DIR}/{BUNDLE_NAME}",
                       [HUMAN_RATIFICATION + "ratified_by", HUMAN_RATIFICATION + DIRECTIVE_KEY,
                        "gpu_accounting.ledger.path"]),
    SANITIZED_PANEL: (f"{RESULTS_PREFIX}{M3_DIR}/figures_data/fig3d_outcome_panel.json",
                      [HUMAN_RATIFICATION + "ratified_by", HUMAN_RATIFICATION + DIRECTIVE_KEY]),
}
M4_EXCLUDED_FILES = tuple(f"{RESULTS_PREFIX}{M4_DIR}/{rel}" for rel in (
    "figures_data/fig3a_cell_overlay.json", "figures_data/fig1e_atlas_exemplars.json", "locked_display_crops.json"))
M3_EXCLUDED_ORIGINALS = tuple(f"{RESULTS_PREFIX}{M3_DIR}/{rel}" for rel in ("NOTES.md", "run_record.json"))
PRIMARY_UPSTREAM = "primary_upstream_coco_train"
MODE_VERIFIED, MODE_SYNTHETIC = "verified_committed_provenance", "synthetic_only_unverified"
FILE_DIGEST_KEYS = ("file_sha256", "sha256", "file")
RECEIPT_SCHEMA = "tb_1_19_replay_receipt_v1"
RD_SLOT_STATUS = "not_executed_g1a_skipp"
RULE2_FLOOR = 0.50
RULE2_EXCEPTIONS = (("20250629_232628", "OM"), ("20250630_022609", "IM"), ("20250630_024108", "IM"))
GAP_LENGTHS_PX = (24, 48, 96, 192)
N_ROWS, N_COLS, N_TRIALS = 384, 41, 40
RIDGE_AMPLITUDE, RIDGE_SIGMA_PX, NOISE_SD = 0.22, 1.5, 1.0   # per-row d' near 0.3: 24 rows stay below AUC 1
TEMPLATE_HALF_PX = 10
N_BLOCKS = 24
MAX_DASHBOARD_BYTES = 20_000_000
PRIVATE_WORDS = ("/mnt/" + "Public", "nex" + "itia", "ubu" + "ntu2", "hei" + "yu", "credentials" + ".env",
                 "/ho" + "me/")


class ReplayError(Exception):
    """A replay check did not hold."""


def _require(condition, message: str) -> None:
    if not condition:
        raise ReplayError(message)


def _repo_root() -> Path:
    for base in (HERE, *HERE.parents, Path.cwd()):
        if (base / PACKAGE_REL / "__init__.py").is_file():
            return base
    return Path.cwd()


def _import_package(root: Path):
    src = str(root / "src")
    if (root / PACKAGE_REL).is_dir() and src not in sys.path:
        sys.path.insert(0, src)
    from mic_agent.tilebac_1_19 import acquisition, blind_review, freeze, glrt, locked_outputs, schema
    return {"acquisition": acquisition, "blind_review": blind_review, "freeze": freeze, "glrt": glrt,
            "locked_outputs": locked_outputs, "schema": schema}


def _reject_constant(token):
    raise ValueError(f"non-finite JSON constant {token}")


def _load_strict(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_constant)
    except (OSError, ValueError) as exc:
        raise ReplayError(f"{path.name}: not strict RFC 8259 JSON ({exc})") from exc


# ====================================================================== check 0: portable evidence chain


def _is_sha256(value) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _safe_rel(rel, what: str) -> Path:
    """A repository-relative POSIX path from the record; absolute paths and ``..`` are refused."""
    _require(isinstance(rel, str) and rel and "\\" not in rel, f"{PROVENANCE_NAME}: {what} is not a relative path")
    parts = rel.split("/")
    _require(not rel.startswith("/") and ":" not in parts[0] and all(p not in ("", ".", "..") for p in parts),
             f"{PROVENANCE_NAME}: {what} is not a clean relative path: {rel!r}")
    return Path(*parts)


def _under_results(results_root: Path, rel, what: str) -> Path:
    """A recorded ``bench/results/...`` path, resolved under ``--results-root`` rather than a fixed location."""
    _require(isinstance(rel, str) and rel.startswith(RESULTS_PREFIX),
             f"{PROVENANCE_NAME}: {what} does not sit under {RESULTS_PREFIX}: {rel!r}")
    return results_root / _safe_rel(rel[len(RESULTS_PREFIX):], what)


def _match_file(path: Path, expected, label: str) -> None:
    _require(_is_sha256(expected), f"{PROVENANCE_NAME}: no SHA-256 recorded for {label}")
    _require(path.is_file(), f"{label} is recorded in {PROVENANCE_NAME} but missing from this checkout")
    got = _sha256_file(path)
    _require(got == expected, f"{label}: SHA-256 {got} differs from {PROVENANCE_NAME} ({expected})")


def _section(prov: dict, key: str) -> dict:
    value = prov.get(key)
    _require(isinstance(value, dict) and value, f"{PROVENANCE_NAME}: section {key} is missing or empty")
    return value


def _lock_entry(locks: dict, name: str):
    stem = name[:-len(".json")]
    for key, value in locks.items():
        tail = str(key).replace("\\", "/").rsplit("/", 1)[-1]
        if tail in (name, stem):
            return value
    raise ReplayError(f"{PROVENANCE_NAME}: m4_lock_digests has no entry for {name}")


def _file_digest(entry, name: str) -> str:
    if isinstance(entry, dict):
        entry = next((entry[k] for k in FILE_DIGEST_KEYS if k in entry), None)
    _require(_is_sha256(entry), f"{PROVENANCE_NAME}: m4_lock_digests records no file SHA-256 for {name}")
    return entry


def _inner_digests(entry, word: str) -> list:
    """Recorded digests of a lock entry, other than the file digest, whose key names ``word``."""
    if not isinstance(entry, dict):
        return []
    return [v for k, v in entry.items() if k not in FILE_DIGEST_KEYS and word in str(k).lower()]


def _load_object(path: Path, label: str) -> dict:
    doc = _load_strict(path)
    _require(isinstance(doc, dict), f"{label}: not a JSON object")
    return doc


def _has_results(results_root: Path) -> bool:
    return any((results_root / folder).exists() for folder in (M3_DIR, M4_DIR, M5_DIR))


def _nonempty_str(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _check_sanitized(doc: dict, raw_text: str, san: dict, name: str) -> dict:
    """One sanitized public derivative: no private token, no directive, and a self-description equal to the record."""
    label = f"{name}.json"
    hits = [word for word in FORBIDDEN_TEXT if word in raw_text]
    _require(not hits, f"{label}: holds {len(hits)} private token(s)")
    _require(next(_find(doc, lambda k: k == DIRECTIVE_KEY), None) is None, f"{label}: holds a {DIRECTIVE_KEY} key")
    meta = doc.get("sanitization_metadata")
    _require(isinstance(meta, dict), f"{label}: sanitization_metadata is missing")
    keys = ["original_path", "original_file_sha256", "scrubbed_fields"]
    keys += ["original_bundle_sha256"] if name == SANITIZED_BUNDLE else []
    _require(sorted(meta) == sorted(keys), f"{label}: sanitization_metadata keys are {sorted(meta)}")
    for key in keys:
        _require(meta[key] == san.get(key), f"{label}: sanitization_metadata.{key} differs from {PROVENANCE_NAME}")
    ratification = (doc.get("g4_level_derivation") or {}).get("human_ratification") \
        if isinstance(doc.get("g4_level_derivation"), dict) else None
    _require(isinstance(ratification, dict) and ratification.get("ratified_by") == PUBLIC_RATIFIER,
             f"{label}: human_ratification.ratified_by is not {PUBLIC_RATIFIER}")
    return meta


def check_portable_provenance(results_root: Path, repo: Path, *, explicit_root: bool = False,
                              synthetic_only: bool = False) -> dict:
    """Validate the portable provenance record and fail closed. Reads nothing outside the repository root and
    ``--results-root``.

    Recomputed directly on disk (SHA-256 of the file in this checkout): the 22 unchanged frozen code files, the
    updated package file, the 5 execution-layer files, the 2 public governance files, the 2 sanitized public
    derivatives and the 5 M4 lock and summary files. All of these must be present. The raw frozen bundle, the two
    excluded M3 originals and the three excluded M4 files are recomputed whenever a copy is present.

    Registered metadata, validated structurally only (a well-formed SHA-256 and the expected fields): the
    ``upstream_annotations`` digests, ``ratification_original_private_sha256`` (which must also equal the digest
    quoted inside the public ratification file) and the digests of excluded originals that are absent. Their
    sources are external or private and are not part of a public clone.

    The record may be skipped in two cases only, and the result then says so: ``synthetic_only``, or an explicit
    results root that holds none of the three result folders. Otherwise a missing record is a failure."""
    if synthetic_only or (explicit_root and not _has_results(results_root)):
        return {"mode": MODE_SYNTHETIC, "portable_provenance_verified": False, "verified_frozen_unchanged": 0,
                "verified_m5_refactored": 0, "verified_execution_layer": 0, "verified_governance_files": 0,
                "verified_sanitized_derivatives": 0, "verified_m4_lock_files": 0, "sealed_test_touched": False}
    prov_path = results_root / M5_DIR / PROVENANCE_NAME
    _require(prov_path.is_file(), f"{M5_DIR}/{PROVENANCE_NAME} is missing: the committed results cannot be "
                                  f"verified (pass --synthetic-only for the unverified synthetic replay)")
    prov = _load_strict(prov_path)
    _require(isinstance(prov, dict) and prov.get("schema") == PROVENANCE_SCHEMA,
             f"{PROVENANCE_NAME}: schema is not {PROVENANCE_SCHEMA}")
    for key, value in (("m3_freeze_commit", M3_FREEZE_COMMIT), ("m4_anchor_commit", M4_ANCHOR_COMMIT),
                       ("semver_version", SEMVER_VERSION), ("release_scope", RELEASE_SCOPE),
                       ("sealed_test_status", SEALED_TEST_STATUS)):
        _require(type(prov.get(key)) is str and prov[key] == value, f"{PROVENANCE_NAME}: {key} is not {value!r}")
    _require(type(prov.get("v0_2_0_blocked")) is bool and prov["v0_2_0_blocked"] is True,
             f"{PROVENANCE_NAME}: v0_2_0_blocked is not true")
    hw = _section(prov, "train_hardware_and_hours")
    _require(type(hw.get("admitted_neural_weights")) is int and hw["admitted_neural_weights"] == 0,
             f"{PROVENANCE_NAME}: admitted_neural_weights is not 0")
    reserve = hw.get("replay_reserve_untouched_gpu_h")
    _require(type(reserve) in (int, float) and reserve == REPLAY_RESERVE_GPU_H,
             f"{PROVENANCE_NAME}: replay_reserve_untouched_gpu_h is not {REPLAY_RESERVE_GPU_H}")

    # frozen code: the files unchanged since the freeze, then the files updated for the static export
    frozen, updates = _section(prov, "frozen_23_m4_code_hashes"), _section(prov, "m5_static_export_updates")
    unknown = sorted(set(updates) - set(frozen))
    _require(not unknown, f"{PROVENANCE_NAME}: m5_static_export_updates names files outside the frozen set: {unknown}")
    unchanged = sorted(rel for rel in frozen if rel not in updates)
    _require(len(unchanged) == N_FROZEN_UNCHANGED and sorted(updates) == [INIT_REL],
             f"{PROVENANCE_NAME}: expected {N_FROZEN_UNCHANGED} unchanged frozen files and an update of {INIT_REL} "
             f"only, found {len(unchanged)} and {sorted(updates)}")
    for rel in unchanged:
        _match_file(repo / _safe_rel(rel, "a frozen code path"), frozen[rel], rel)
    for rel, entry in sorted(updates.items()):
        _require(isinstance(entry, dict), f"{PROVENANCE_NAME}: m5_static_export_updates[{rel}] is not an object")
        _require(_is_sha256(frozen[rel]) and entry.get("pre_m5_m4_sha256") == frozen[rel],
                 f"{PROVENANCE_NAME}: pre_m5_m4_sha256 of {rel} differs from its frozen digest")
        _match_file(repo / _safe_rel(rel, "an updated code path"), entry.get("post_m5_sha256"), rel)

    layer = _section(prov, "execution_layer_5_at_4d57361")
    _require(len(layer) == N_EXECUTION_LAYER,
             f"{PROVENANCE_NAME}: expected {N_EXECUTION_LAYER} execution-layer files, found {len(layer)}")
    for rel in sorted(layer):
        _match_file(repo / _safe_rel(rel, "an execution-layer path"), layer[rel], rel)

    governance = _section(prov, "portable_governance_files")
    governance_paths = {}
    for path_key, digest_key in GOVERNANCE_FILES:
        rel = governance.get(path_key)
        governance_paths[path_key] = _under_results(results_root, rel, path_key)
        _match_file(governance_paths[path_key], governance.get(digest_key), str(rel))
    private_receipt = governance.get("ratification_original_private_sha256")
    _require(_is_sha256(private_receipt),
             f"{PROVENANCE_NAME}: ratification_original_private_sha256 is not a SHA-256")
    rat_doc = _load_object(governance_paths["ratification_path"], "ratification_public.json")
    _require(rat_doc.get("original_private_receipt_sha256") == private_receipt,
             f"ratification_public.json: original_private_receipt_sha256 differs from {PROVENANCE_NAME}")
    _require(rat_doc.get("ratified_by") == PUBLIC_RATIFIER and DIRECTIVE_KEY not in rat_doc,
             f"ratification_public.json: not the scrubbed public receipt ({PUBLIC_RATIFIER}, no directive)")

    # lock digests: the raw-bundle entry is registered; the five M4 files must be present and are recomputed
    locks = _section(prov, "m4_lock_digests")
    bundle_entry = _lock_entry(locks, BUNDLE_NAME)
    bundle_file_sha = _file_digest(bundle_entry, BUNDLE_NAME)
    recorded = _inner_digests(bundle_entry, "bundle")
    _require(len(recorded) == 1 and _is_sha256(recorded[0]),
             f"{PROVENANCE_NAME}: m4_lock_digests records no valid bundle_sha256 for {BUNDLE_NAME}")
    bundle_sha = recorded[0]

    # sanitized public derivatives: both present, both recomputed, both self-describing
    sanitized = _section(prov, "sanitized_public_derivatives")
    _require(sorted(sanitized) == sorted(SANITIZED_DERIVATIVES),
             f"{PROVENANCE_NAME}: sanitized_public_derivatives must name exactly {sorted(SANITIZED_DERIVATIVES)}")
    public_docs = {}
    for name, (original_path, scrubbed) in sorted(SANITIZED_DERIVATIVES.items()):
        san = sanitized[name]
        _require(isinstance(san, dict), f"{PROVENANCE_NAME}: sanitized_public_derivatives[{name}] is not an object")
        _require(san.get("public_path") == f"{RESULTS_PREFIX}{M5_DIR}/{name}.json"
                 and san.get("original_path") == original_path and san.get("scrubbed_fields") == scrubbed
                 and _is_sha256(san.get("original_file_sha256")),
                 f"{PROVENANCE_NAME}: sanitized_public_derivatives[{name}] is incomplete or names other files")
        path = _under_results(results_root, san["public_path"], f"public_path of {name}")
        _match_file(path, san.get("public_sha256"), san["public_path"])
        public_docs[name] = _load_object(path, f"{name}.json")
        _check_sanitized(public_docs[name], path.read_text(encoding="utf-8"), san, name)
        original = _under_results(results_root, original_path, f"original_path of {name}")
        if original.is_file():                           # a development checkout: the original must match too
            _match_file(original, san["original_file_sha256"], original_path)
    public_bundle, bundle_san = public_docs[SANITIZED_BUNDLE], sanitized[SANITIZED_BUNDLE]
    _require(bundle_san["original_file_sha256"] == bundle_file_sha,
             f"{PROVENANCE_NAME}: the two recorded file digests of {BUNDLE_NAME} differ")
    _require(public_bundle.get("code_hashes") == frozen,
             f"{SANITIZED_BUNDLE}.json: code_hashes differ from frozen_23_m4_code_hashes in {PROVENANCE_NAME}")
    _require(public_bundle.get("status") == "G3_FROZEN" and public_bundle.get("g3_frozen") is True,
             f"{SANITIZED_BUNDLE}.json: not G3_FROZEN")
    _require(public_bundle.get("bundle_sha256") == bundle_san.get("original_bundle_sha256") == bundle_sha,
             f"{SANITIZED_BUNDLE}.json: bundle_sha256 differs from {PROVENANCE_NAME}")
    accounting = public_bundle.get("gpu_accounting")
    ledger = accounting.get("ledger") if isinstance(accounting, dict) else None
    _require(isinstance(ledger, dict) and ledger.get("path") == governance.get("gpu_budget_ledger_path")
             and ledger.get("sha256") == governance.get("gpu_budget_ledger_sha256"),
             f"{SANITIZED_BUNDLE}.json: gpu_accounting.ledger does not point at the public GPU ledger")
    panel = public_docs[SANITIZED_PANEL]
    _require(all(_nonempty_str(panel.get(key)) for key in ("variant_L0", "variant_L1")),
             f"{SANITIZED_PANEL}.json: variant_L0 / variant_L1 missing")

    n_locks = 0
    for name in M4_LOCK_FILES:
        entry, path = _lock_entry(locks, name), results_root / M4_DIR / name
        _match_file(path, _file_digest(entry, name), f"{M4_DIR}/{name}")
        n_locks += 1
        if name == "predictions_sha256.json":
            inner = _inner_digests(entry, "predictions")
            _require(inner and all(_is_sha256(v) for v in inner),
                     f"{PROVENANCE_NAME}: m4_lock_digests records no valid predictions_sha256 for {name}")
            doc = _load_object(path, f"{M4_DIR}/{name}")
            _require(all(v == doc.get("predictions_sha256") for v in inner),
                     f"{M4_DIR}/{name}: predictions_sha256 differs from {PROVENANCE_NAME}")
    raw_bundle = results_root / M3_DIR / BUNDLE_NAME
    if raw_bundle.is_file():
        _match_file(raw_bundle, bundle_file_sha, f"{M3_DIR}/{BUNDLE_NAME}")
        doc = _load_object(raw_bundle, f"{M3_DIR}/{BUNDLE_NAME}")
        _require(doc.get("bundle_sha256") == bundle_sha,
                 f"{M3_DIR}/{BUNDLE_NAME}: bundle_sha256 differs from {PROVENANCE_NAME}")
        _require(doc.get("code_hashes") == frozen,
                 f"{M3_DIR}/{BUNDLE_NAME}: code_hashes differ from frozen_23_m4_code_hashes in {PROVENANCE_NAME}")
        n_locks += 1

    # files left out of the export: absence is expected, but a present copy must still match its record
    excluded = _section(prov, "m4_excluded_oversize_or_crop_files")
    missing = [rel for rel in M4_EXCLUDED_FILES if rel not in excluded]
    _require(not missing, f"{PROVENANCE_NAME}: m4_excluded_oversize_or_crop_files lacks {missing}")
    historical = _section(prov, "excluded_unsanitized_historical_files")
    missing = [rel for rel in M3_EXCLUDED_ORIGINALS if rel not in historical]
    _require(not missing, f"{PROVENANCE_NAME}: excluded_unsanitized_historical_files lacks {missing}")
    for section, with_size in ((excluded, True), (historical, False)):
        for rel, entry in sorted(section.items()):
            _require(isinstance(entry, dict) and _is_sha256(entry.get("sha256")),
                     f"{PROVENANCE_NAME}: no SHA-256 recorded for the excluded file {rel}")
            size = entry.get("size_bytes")
            _require(not with_size or (type(size) is int and size > 0),
                     f"{PROVENANCE_NAME}: size_bytes of the excluded file {rel} is not a positive integer")
            path = _under_results(results_root, rel, "an excluded file path")
            if path.is_file():
                _match_file(path, entry["sha256"], rel)

    # upstream sources are not part of the clone: registered digests, checked for form
    upstream = _section(prov, "upstream_annotations")
    _require(PRIMARY_UPSTREAM in upstream, f"{PROVENANCE_NAME}: upstream_annotations lacks {PRIMARY_UPSTREAM}")
    for key, entry in sorted(upstream.items()):
        _require(isinstance(entry, dict) and _is_sha256(entry.get("sha256")) and _nonempty_str(entry.get("filename")),
                 f"{PROVENANCE_NAME}: upstream_annotations[{key}] lacks a filename or a valid SHA-256")

    return {"mode": MODE_VERIFIED, "portable_provenance_verified": True, "verified_frozen_unchanged": len(unchanged),
            "verified_m5_refactored": len(updates), "verified_execution_layer": len(layer),
            "verified_governance_files": len(GOVERNANCE_FILES), "verified_sanitized_derivatives": len(public_docs),
            "verified_m4_lock_files": n_locks, "sealed_test_touched": False}


# ====================================================================== check 1: committed results


def _find(obj, want):
    """Every ``(key, value)`` anywhere in ``obj`` whose key satisfies ``want``."""
    if isinstance(obj, dict):
        for key, value in obj.items():
            if want(key):
                yield key, value
            yield from _find(value, want)
    elif isinstance(obj, list):
        for value in obj:
            yield from _find(value, want)


def _check_rule2(summary) -> dict:
    audits = [v for _, v in _find(summary, lambda k: k == "geom_strict_audit") if isinstance(v, dict)]
    audits = audits or [d for d in _iter_dicts(summary) if "rule2_per_map" in d]
    _require(audits, "locked_read_summary.json: no Rule-2 audit found")
    out = None
    for audit in audits:
        om, im, per_map = audit.get("rule2_om"), audit.get("rule2_im"), audit.get("rule2_per_map")
        _require(all(isinstance(v, float) and math.isfinite(v) for v in (om, im)), "Rule-2 pooled rates not finite")
        _require(om >= RULE2_FLOOR and im >= RULE2_FLOOR, f"Rule-2 pooled coverage below {RULE2_FLOOR}")
        _require(isinstance(per_map, dict) and per_map, "Rule-2 per-map table missing")
        below = sorted((m, side) for m, row in per_map.items() for side in ("IM", "OM")
                       if not row[side] >= RULE2_FLOOR)
        _require(below == sorted(RULE2_EXCEPTIONS), f"Rule-2 per-map exceptions differ from the record: {below}")
        this = {"pooled_om": om, "pooled_im": im,
                "per_map_below_floor": [{"map": m, "membrane": side, "coverage": per_map[m][side]}
                                        for m, side in below]}
        _require(out is None or out == this, "Rule-2 audits inside the summary disagree")
        out = this
    return out


def _iter_dicts(obj):
    if isinstance(obj, dict):
        yield obj
        for value in obj.values():
            yield from _iter_dicts(value)
    elif isinstance(obj, list):
        for value in obj:
            yield from _iter_dicts(value)


def _check_public_bundle(bundle: dict, results_root: Path, freeze) -> None:
    """The sanitized bundle of a public clone. Scrubbing two ratification fields and the ledger path changes the
    hashed content, so the recomputed ``bundle_sha256`` is the one check that cannot hold; every other check of
    ``verify_frozen_bundle`` must. The recorded ``bundle_sha256`` is pinned by the provenance record instead."""
    label = f"{SANITIZED_BUNDLE}.json"
    locks = _load_object(results_root / M5_DIR / PROVENANCE_NAME, PROVENANCE_NAME).get("m4_lock_digests")
    _require(isinstance(locks, dict), f"{PROVENANCE_NAME}: section m4_lock_digests is missing")
    recorded = _inner_digests(_lock_entry(locks, BUNDLE_NAME), "bundle")
    _require(len(recorded) == 1 and _is_sha256(recorded[0]) and bundle.get("bundle_sha256") == recorded[0],
             f"{label}: bundle_sha256 differs from {PROVENANCE_NAME}")
    core = {k: v for k, v in bundle.items() if k != "sanitization_metadata"}
    _require(core.get("schema") == freeze.BUNDLE_SCHEMA, f"{label}: schema is not {freeze.BUNDLE_SCHEMA}")
    verdict = freeze.verify_frozen_bundle(core)
    failed = sorted(name for name, passed in verdict["checks"].items() if passed is not True)
    _require(failed == ["bundle_sha256"], f"{label}: failed verification beyond the expected hash change: {failed}")
    levels = core.get("g4_level_derivation")
    _require(isinstance(levels, dict) and levels.get("strict_level") == "L0" and levels.get("ratified_level") == "L1"
             and levels.get("m4_locked_read_allowed") is True, f"{label}: g4_level_derivation is not L0 / L1")


def check_committed_results(results_root: Path, mods, *, synthetic_only: bool = False) -> dict:
    """Semantic checks of the committed results. Call it after ``check_portable_provenance``, which authenticates
    the files read here by SHA-256; ``synthetic_only`` skips them and says so."""
    if synthetic_only:
        return {"committed_results_present": False, "committed_results_verified": False, "m4_levels": None,
                "rule2": None}
    m3, m4, m5 = results_root / M3_DIR, results_root / M4_DIR, results_root / M5_DIR
    raw_bundle, public_bundle = m3 / BUNDLE_NAME, m5 / f"{SANITIZED_BUNDLE}.json"
    _require(m4.is_dir(), f"{M4_DIR} is missing under the results root")
    _require(raw_bundle.is_file() or public_bundle.is_file(),
             f"neither {M3_DIR}/{BUNDLE_NAME} nor {M5_DIR}/{SANITIZED_BUNDLE}.json is present")
    missing = [name for name in M4_REQUIRED if not (m4 / name).is_file()]
    _require(not missing, f"{M4_DIR} lacks {missing}")
    docs = {}
    for folder in (m3, m4):
        for path in sorted(folder.glob("*.json")) if folder.is_dir() else ():
            docs[(folder.name, path.name)] = _load_strict(path)

    if raw_bundle.is_file():
        bundle = docs[(M3_DIR, BUNDLE_NAME)]
        _require(isinstance(bundle, dict), f"{M3_DIR}/{BUNDLE_NAME}: not a JSON object")
        _require(bundle.get("status") == "G3_FROZEN" and bundle.get("g3_frozen") is True, "bundle is not G3_FROZEN")
        verdict = mods["freeze"].verify_frozen_bundle(bundle)
        _require(verdict["ok"] is True, f"frozen bundle failed verification: {verdict.get('problems')}")
    if public_bundle.is_file():
        bundle = _load_object(public_bundle, f"{SANITIZED_BUNDLE}.json")
        _require(bundle.get("status") == "G3_FROZEN" and bundle.get("g3_frozen") is True,
                 f"{SANITIZED_BUNDLE}.json is not G3_FROZEN")
        _check_public_bundle(bundle, results_root, mods["freeze"])

    lock = docs[(M4_DIR, "g4_claim_lock.json")]
    expected = {"strict_level": "L0", "ratified_level": "L1", "locked_classical_geometry_pass": True,
                "q_eval_status": "INSUFFICIENT_PACKET", "v0_2_0_blocked": True, "sealed_access_on_dev": 0,
                "visual_qc_packet_role": "descriptive_visual_qc_packet"}
    for key, value in expected.items():
        got = lock.get(key)
        _require(type(got) is type(value) and got == value, f"g4_claim_lock.json: {key} is {got!r}")

    summary = docs[(M4_DIR, "locked_read_summary.json")]
    slots = [(k, v) for k, v in _find(summary, lambda k: k.startswith("RD_"))]
    _require(slots, "locked_read_summary.json: no RD_ slot found")
    for key, slot in slots:
        _require(isinstance(slot, dict) and slot.get("status") == RD_SLOT_STATUS and "value" in slot
                 and slot["value"] is None, f"locked_read_summary.json: slot {key} was executed or malformed")
    pair = [v for _, v in _find(summary, lambda k: k == "dperi_pair_mae_nm")]
    _require(pair and all(isinstance(v, dict) and v.get("status") == "UNRESOLVED" for v in pair),
             "locked_read_summary.json: dperi_pair_mae_nm is not UNRESOLVED")
    _require(mods["locked_outputs"]._d_peri_pass_hits(summary) == 0, "locked_read_summary.json: a d_peri PASS")
    rule2 = _check_rule2(summary)

    commit = docs[(M4_DIR, "q_eval_commit.json")]
    pred = docs[(M4_DIR, "predictions_sha256.json")]
    manifest = docs[(M4_DIR, "q_eval_blind_manifest.json")]
    _require(mods["blind_review"].verify_q_eval_commit(commit, predictions_sha256=pred["predictions_sha256"]) is True,
             "q_eval_commit.json does not verify against predictions_sha256.json")
    _require(manifest["public_manifest"]["manifest_sha256"] == commit["manifest_sha256"],
             "the blind manifest hash differs from the commitment")
    return {"committed_results_present": True, "committed_results_verified": True,
            "m4_levels": {"strict_level": lock["strict_level"], "ratified_level": lock["ratified_level"],
                          "q_eval_status": lock["q_eval_status"]},
            "rule2": rule2}


# ====================================================================== check 2: synthetic replay


def _intact_ribbon(rng) -> np.ndarray:
    """White noise plus a dark Gaussian ridge on the centre column (the membrane of a rectified ribbon)."""
    u = np.arange(N_COLS, dtype=np.float64) - (N_COLS - 1) / 2.0
    ridge = -RIDGE_AMPLITUDE * np.exp(-0.5 * (u / RIDGE_SIGMA_PX) ** 2)
    return rng.normal(0.0, NOISE_SD, size=(N_ROWS, N_COLS)) + ridge[None, :]


def synthetic_s_of_l(seed: int, glrt) -> dict:
    """AUC of the GLRT statistic, gap-injected against intact, at each gap length (same window, same seeds)."""
    aucs = {}
    u = np.arange(-TEMPLATE_HALF_PX, TEMPLATE_HALF_PX + 1, dtype=np.float64)
    template = -np.exp(-0.5 * (u / RIDGE_SIGMA_PX) ** 2)     # the ridge shape itself, dark at the centre
    for length in GAP_LENGTHS_PX:
        start = (N_ROWS - length) // 2
        positive, negative = [], []
        for trial in range(N_TRIALS):
            intact = _intact_ribbon(np.random.default_rng([seed, length, trial, 0]))
            other = _intact_ribbon(np.random.default_rng([seed, length, trial, 1]))
            broken = glrt.inject_synthetic_break(other, start, length, 1.0,
                                                 rng=np.random.default_rng([seed, length, trial, 2]))
            negative.append(float(glrt.glrt_score_segments(intact, [start], [length], template=template)["T"][0]))
            positive.append(float(glrt.glrt_score_segments(broken, [start], [length], template=template)["T"][0]))
        _require(all(math.isfinite(v) for v in positive + negative), f"non-finite GLRT score at L={length}")
        auc = glrt.compute_auc(positive, negative)
        _require(math.isfinite(auc), f"non-finite AUC at L={length}")
        aucs[str(length)] = auc
    return aucs


def synthetic_pool(seed: int, schema) -> list:
    """24 synthetic tune blocks, one per cell, with seeded signals and features (no image is read)."""
    rng = np.random.default_rng([seed, 24])
    maps = sorted(schema.TUNE_IDS)
    pool = []
    for i in range(N_BLOCKS):
        pool.append({
            "id": f"SYN-{i:02d}", "map": maps[i % len(maps)], "cell": f"syn_cell_{i:02d}",
            "medium": "MOPSglu" if i % 4 == 0 else "r2a", "stratum": "-10um" if i % 6 == 1 else "-5um",
            "region": "polar" if i % 3 == 0 else "lateral", "d_seam_px": float(rng.uniform(0.0, 400.0)),
            "jitter_instability": float(rng.uniform()), "morph_disagreement": float(rng.uniform()),
            "d_peri_nm": float(rng.normal(30.0, 3.0)), "H_d": float(rng.uniform()),
            "kappa_102": float(rng.normal(0.0, 1.0)), "t": float(rng.uniform()),
        })
    return pool


def synthetic_replay(seed: int, mods) -> dict:
    aucs = synthetic_s_of_l(seed, mods["glrt"])
    queue = mods["acquisition"].select_q_acquire(synthetic_pool(seed, mods["schema"]), k=N_BLOCKS)
    selected = [str(x) for x in queue["selected_ids"]]
    digest = hashlib.sha256(json.dumps(selected, separators=(",", ":")).encode("utf-8")).hexdigest()
    return {"aucs": aucs, "selected": selected, "digest": digest}


def check_synthetic(seed: int, mods) -> dict:
    first, second = synthetic_replay(seed, mods), synthetic_replay(seed, mods)
    _require(first == second, "the synthetic replay is not deterministic across two runs")
    aucs = first["aucs"]
    _require(aucs["192"] > aucs["24"], f"AUC at 192 rows does not exceed AUC at 24 rows: {aucs}")
    _require(aucs["192"] > 0.70, f"AUC at 192 rows is not above 0.70: {aucs}")
    selected = first["selected"]
    _require(len(selected) == N_BLOCKS and len(set(selected)) == N_BLOCKS,
             "Q_acquire did not return 24 distinct blocks")
    return {"synthetic_replay_aucs": aucs, "synthetic_deterministic": True, "q_acquire_selected": len(selected),
            "q_acquire_digest": first["digest"]}


# ====================================================================== check 3: dashboard


def check_dashboard(out: Path, results_root: Path, skip: bool) -> dict:
    script = HERE / "tb_1_19_dashboard.py"
    if skip or not script.is_file():
        return {"dashboard_built": False, "dashboard_bytes": None}
    target = out / "review.html"
    spec = importlib.util.spec_from_file_location("tb_1_19_dashboard", script)
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
        code = module.main(["--results-root", str(results_root), "--out", str(target)])
    except SystemExit as exc:
        code = exc.code
    except Exception as exc:
        raise ReplayError(f"dashboard build failed: {type(exc).__name__}: {exc}") from exc
    _require(code in (None, 0), f"dashboard build exited with {code!r}")
    _require(target.is_file(), "the dashboard wrote no review.html")
    data = target.read_bytes()
    _require(0 < len(data) < MAX_DASHBOARD_BYTES, f"review.html has {len(data)} bytes")
    # image payloads are base64 and can spell any short word by chance; only the readable text is scanned
    text = re.sub(r"[A-Za-z0-9+/=]{200,}", "", data.decode("utf-8", errors="replace")).lower()
    hits = [w for w in PRIVATE_WORDS if w.lower() in text]
    _require(not hits, f"review.html holds {len(hits)} private path or host word(s)")
    return {"dashboard_built": True, "dashboard_bytes": len(data)}


# ====================================================================== receipt and CLI


def write_receipt(out: Path, receipt: dict) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    target, tmp = out / "replay_receipt.json", out / f".replay_receipt.{os.getpid()}.tmp"
    try:
        tmp.write_text(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        os.replace(tmp, target)
    finally:
        if tmp.exists():
            tmp.unlink()
    return target


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="TileBac 1.19 offline replay (portable evidence chain, committed "
                                                 "results, synthetic GLRT and Q_acquire, optional dashboard).")
    parser.add_argument("--out", default="runs/replay")
    parser.add_argument("--seed", type=int, default=119)
    parser.add_argument("--results-root", default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--skip-dashboard", action="store_true")
    parser.add_argument("--synthetic-only", action="store_true",
                        help="skip the portable provenance record and the committed results; the receipt then says "
                             "mode=synthetic_only_unverified. Without this flag both are required and verified, "
                             "unless an explicit --results-root holds none of the result folders.")
    args = parser.parse_args(argv)                       # argparse exits with 2 on bad arguments
    t0 = time.perf_counter()
    if args.seed < 0:
        print("ERROR: --seed must be non-negative", file=sys.stderr)
        return 2
    root = _repo_root()
    explicit_root = args.results_root != DEFAULT_RESULTS_ROOT
    results_root = Path(args.results_root)
    if not results_root.is_absolute():
        results_root = (Path.cwd() / results_root) if explicit_root else (root / results_root)
    if explicit_root and not results_root.is_dir():
        print(f"ERROR: --results-root {args.results_root} does not exist", file=sys.stderr)
        return 2
    out = Path(args.out)
    try:
        synthetic_only = args.synthetic_only or (explicit_root and not _has_results(results_root))
        provenance = check_portable_provenance(results_root, root, explicit_root=explicit_root,
                                               synthetic_only=synthetic_only)
        mods = _import_package(root)
        committed = check_committed_results(results_root, mods, synthetic_only=synthetic_only)   # after check 0
        if not synthetic_only:
            _require(provenance["portable_provenance_verified"] is True and provenance["mode"] == MODE_VERIFIED
                     and committed["committed_results_verified"] is True,
                     "the portable provenance record or the committed results were not verified")
        synthetic = check_synthetic(args.seed, mods)
        out.mkdir(parents=True, exist_ok=True)
        dashboard = check_dashboard(out, results_root, args.skip_dashboard)
        receipt = {"schema": RECEIPT_SCHEMA, "seed": args.seed, **provenance, **committed, **synthetic, **dashboard,
                   "ok": True}
        receipt["elapsed_s"] = round(time.perf_counter() - t0, 3)
        write_receipt(out, receipt)
    except ReplayError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    except (ImportError, KeyError, TypeError, ValueError, OSError, PermissionError) as exc:
        print(f"FAIL: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(f"OK: TileBac 1.19 replay passed in {receipt['elapsed_s']:.2f}s (mode: {receipt['mode']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
