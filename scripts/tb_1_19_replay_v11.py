#!/usr/bin/env python3
# Copyright (c) 2026 Okayama University
# SPDX-License-Identifier: MIT
"""TileBac 1.19 v1.1.0 Tier-1 replay: four CPU-only steps that need no microscope data, no GPU, no network, no
checkpoint file and no PyTorch.

0. Bundle and code authentication. ``<results-root>/2026-12-17-1-19-v11-freeze/frozen_bundle.json`` must have the
   pinned SHA-256 and parse as strict RFC 8259 JSON. Every file it pins is hashed again on disk: the 13 v1.1.0 code
   files, the 23 v0.1.0 library files, the v0.1.0 evaluator, the SearchMap split, the v0.1.0 locked summary and
   Protocol Amendment 3c (read from ``knowledge/handoff/`` when that folder holds it, otherwise from
   ``docs/protocols/``; the digest is the same pinned one in both places).
1. Locked re-read, weights manifest and release record. ``notes_addendum_sha256.json`` must have the SHA-256 pinned
   in this script; it is hashed before it is parsed. The compact files of the single prior-exposed locked re-read
   are then compared with it: the final ``NOTES.md``, the first bytes of ``NOTES.md`` as the run wrote them, the
   summary, the prediction digests and the run record. The per-tile prediction files are large and may be absent
   from a clone; a copy that is present must match its digest. The recorded falsification outcome is checked again
   from the per-SearchMap numbers. The external weights manifest in the export-kit folder must have its pinned
   SHA-256 and describe the five float32 checkpoints of the frozen bundle (digests and byte counts only: no
   checkpoint is opened); a second copy at the repository root must hold the same bytes.
   ``portable_provenance_v11.json`` is mandatory. This script does not pin the digest of that record, because the
   record lists the digest of this script. Every field of the record is instead compared with data that is already
   authenticated (the pinned bundle, the pinned addendum, the pinned weights manifest, the pinned amendment and the
   verified summary), and every release-kit file it lists (three scripts, the weights manifest, five test files) is
   measured again on disk, byte length and SHA-256, before the explorer script is loaded. The explorer script and
   the weights fetch script are also pinned here by SHA-256 (neither of them hashes this script, so there is no
   cycle): a changed script is refused even when the record was changed with it.
2. Synthetic geometry replay. The primary arm of ``geometry_b1_1`` runs twice on one seeded synthetic tile with
   analytic probability maps; the two results must be bit-identical. Decoy changes outside the ridge support (a
   dark fringe in a far tile corner, sub-threshold probabilities in a far map corner) must leave every contour
   unchanged (``max_abs_diff == 0.0``).
3. Release explorer (unless ``--no-dashboard``). ``tb_1_19_dashboard_v11_release.py`` writes ``<out>/review_v11.html``
   with its static page check; the page must stay below 10 MiB (10,485,760 bytes). Afterwards the replay checks
   once more that no step imported PyTorch.

The synthetic numbers show that the code runs and is deterministic. They are not a measurement on micrographs.
The receipt ``<out>/v11_replay_receipt.json`` is written only when every step passed.
Exit codes: 0 pass, 1 verification failure, 2 bad arguments.
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import contextlib
import hashlib
import importlib.util
import io
import json
import os
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PACKAGE_REL = Path("src") / "mic_agent" / "tilebac_1_19"
DEFAULT_RESULTS_ROOT = "bench/results"
DEFAULT_OUT = "runs/replay_v11"
RESULTS_PREFIX = "bench/results/"
FREEZE_DIR = "2026-12-17-1-19-v11-freeze"
REREAD_DIR = "2026-12-17-1-19-v11-locked-reread"
KIT_DIR = "2026-12-17-1-19-v11-export-kit"
BUNDLE_NAME = "frozen_bundle.json"
BUNDLE_SCHEMA = "tb_1_19_v11_frozen_bundle_v1"
BUNDLE_SHA256 = "373eae90d7f8721452eeec55b85497fe88f597b28b8d04872dde8a6daf8b5c87"
HASH_GROUPS = (("code_hashes", 13), ("v0_1_0_library_hashes", 23), ("v0_1_0_evaluator_hashes", 1))
RESULT_PINS = ("split_1_19_v2", "v0_1_0_locked_summary")
AMENDMENT_KEY = "protocol_amendment_3c"
AMENDMENT_NAME = "protocol_amendment_3c_locked_reread_2026_12_17.md"
AMENDMENT_RELS = (f"knowledge/handoff/{AMENDMENT_NAME}", f"docs/protocols/{AMENDMENT_NAME}")
AMENDMENT_SHA256 = "a4b8441dba018c4b110b1137cd4da809dcc55a0ee3af123b750a3a9f24605c54"
ADDENDUM_NAME = "notes_addendum_sha256.json"
ADDENDUM_SCHEMA = "tb_1_19_notes_addendum_sha256_v1"
ADDENDUM_SHA256 = "f79605a21b23869bb12eb86f57a4eb895a45cfb3453e8a8ee4abb1af99552450"
SUMMARY_NAME, PREDICTIONS_NAME, RECORD_NAME, NOTES_NAME = (
    "locked_reread_summary.json", "predictions_sha256.json", "run_record.json", "NOTES.md")
SUMMARY_SCHEMA = "tb_1_19_v11_locked_reread_summary_v1"
PREDICTIONS_SCHEMA = "tb_1_19_v11_locked_reread_predictions_sha256_v1"
COMPACT_REREAD_FILES = (SUMMARY_NAME, PREDICTIONS_NAME, RECORD_NAME)       # always present, always hashed
ORIGINAL_NOTES_BYTES = 2959
ORIGINAL_NOTES_SHA256 = "394d6696f92e0dc08c4e0b7dd458bcebf8885a7d4e8e54b79daa6cfef935ed09"
PROVENANCE_V11_NAME = "portable_provenance_v11.json"
PROVENANCE_V11_SCHEMA = "tb_1_19_v11_portable_provenance_v1"
PROVENANCE_V11_MAX_BYTES = 1_000_000
REREAD_LABEL = "prior_exposed_reread (falsification comparison vs v0.1.0 4d57361)"
BAR_MET, PRIMARY_ARM, N_LOCKED_MAPS = "FALSIFICATION_BAR_MET", "B1.1-C", 6
POOLED_BF1_4DP, V0_POOLED_BF1_4DP = 0.7623, 0.6867
WEIGHTS_NAME = "weights_manifest_v11.json"
WEIGHTS_SCHEMA = "tb_1_19_v11_weights_manifest_v1"
WEIGHTS_MANIFEST_SHA256 = "09bebf2581eb4a10033fd827aa04e04a91b8b5990f7d3f2f5b08056cdb33c720"
N_CHECKPOINTS, CHECKPOINTS_TOTAL_BYTES = 5, 66237432
RELEASE_VERSION = "1.1.0"
DASHBOARD_SCRIPT = "tb_1_19_dashboard_v11_release.py"
DASHBOARD_SCRIPT_SHA256 = "d28159c7c5abf54f7d8a317a4f0b0ec404399633fe29f3025d4ad314a2807fcb"
FETCH_SCRIPT = "fetch_v11_weights.py"
FETCH_SCRIPT_SHA256 = "9377bc4a7c405b0a28e0dd18365296741c3a35931d0777783010b269c8621787"
PINNED_SCRIPTS = ((DASHBOARD_SCRIPT, DASHBOARD_SCRIPT_SHA256), (FETCH_SCRIPT, FETCH_SCRIPT_SHA256))
DASHBOARD_NAME = "review_v11.html"
MAX_DASHBOARD_BYTES = 10 * 1024 * 1024                                     # 10 MiB = 10,485,760 bytes
RECEIPT_NAME = "v11_replay_receipt.json"
RECEIPT_SCHEMA = "tb_1_19_replay_v11_receipt_v1"
SCENE_PX, SCENE_SEED, SCENE_CENTRE, SCENE_ASPECT = 384, 119, (190.0, 180.0), 1.25
OM_RADIUS_PX, IM_RADIUS_PX, DECOY_PX = 100.0, 88.0, 40
_LIB = "src/mic_agent/tilebac_1_19"
_B1_1, _B1_5FOLD = "2026-12-17-1-19-v11-b1-1", "2026-12-17-1-19-v11-b1-5fold"
EXECUTION_LAYER = (f"{_LIB}/locked_eval.py", f"{_LIB}/blind_review.py", f"{_LIB}/locked_runner.py",
                   f"{_LIB}/locked_outputs.py", "scripts/tb_1_19_evaluate_locked.py")
WEIGHTS_REL = f"{RESULTS_PREFIX}{KIT_DIR}/{WEIGHTS_NAME}"
RELEASE_KIT_FILES = (
    f"scripts/{DASHBOARD_SCRIPT}", "scripts/tb_1_19_replay_v11.py", f"scripts/{FETCH_SCRIPT}", WEIGHTS_REL,
    "tests/test_1_19_v11.py", "tests/test_1_19_dashboard_v11.py", "tests/test_1_19_dashboard_v11_release.py",
    "tests/test_1_19_v11_weights.py", "tests/test_1_19_v11_replay.py")
EXCLUDED_LARGE_FILES = (
    f"{RESULTS_PREFIX}{_B1_1}/autonomous_contours.npz", f"{RESULTS_PREFIX}{_B1_5FOLD}/autonomous_contours.npz",
    f"{RESULTS_PREFIX}{REREAD_DIR}/predictions_b1_1_b.npz", f"{RESULTS_PREFIX}{REREAD_DIR}/predictions_b1_1_c.npz",
    f"{RESULTS_PREFIX}{_B1_1}/autonomous_contours_index.json", f"{RESULTS_PREFIX}{_B1_1}/autonomous_morphometry.json",
    f"{RESULTS_PREFIX}{_B1_5FOLD}/autonomous_contours_index.json",
    f"{RESULTS_PREFIX}{_B1_5FOLD}/autonomous_morphometry.json",
    f"{RESULTS_PREFIX}{REREAD_DIR}/predictions_index.json",
    f"{RESULTS_PREFIX}{REREAD_DIR}/predictions_morphometry.json")
PROTOCOL_AMENDMENTS = {                                  # record key -> file name
    "protocol_amendment_3": "protocol_amendment_3_v11_2026_12_16.md",
    "protocol_amendment_3a": "protocol_amendment_3a_phase2_2026_12_17.md",
    "protocol_amendment_3b": "protocol_amendment_3b_b1_1_2026_12_17.md",
    AMENDMENT_KEY: AMENDMENT_NAME}
PUBLIC_AMENDMENT_DIR, ORIGINAL_AMENDMENT_DIR = "docs/protocols", "knowledge/handoff"
LOCKED_REREAD_KEYS = (
    "split", "primary_arm", "status", "summary_path", "summary_sha256", "pooled_bf1_5px", "v0_1_0_pooled_bf1_5px",
    "delta_pooled_bf1_5px", "maps_won", "n_maps", "coverage", "v0_1_0_coverage", "strict_pointwise_bf1_5px")
V0_SIDE_BY_SIDE_METHOD = "v0.1.0 4d57361 S0"
RECORD_DATED = "2026-12-17"
GIT_ANCHORS = {"v1_1_0_frozen_code_13_files": "e03aed3", "v1_1_0_locked_reread_record": "44d3022",
               "v0_1_0_execution_layer": "4d57361", "v0_1_0_release_kit": "c113f66"}
INIT_REL = f"{_LIB}/__init__.py"
INIT_PRE_SHA256 = "e99ed17637f81374e4e1faade20f830467ea639555ee87235c4304738f66d65d"
INIT_PRE_COMMIT = "4d57361"
TORCH_WHEEL_LICENCES = ["BSD-3-Clause", "Apache-2.0", "BSL-1.0", "MIT"]
SEALED_TEST = {"a1_registration_status": "KILL", "level_l2_met": False, "sealed_test_excluded": True,
               "sealed_test_touched": False, "statement": "A1 = KILL -> L2 unmet -> sealed_test permanently excluded"}
ASSETS_REL = "docs/assets"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


class ReplayError(Exception):
    """A replay check did not hold."""


def _require(condition, message: str) -> None:
    if not condition:
        raise ReplayError(message)


# ====================================================================== strict JSON, digests, paths


def _reject_constant(token):
    raise ValueError(f"non-finite JSON constant {token}")


def _unique_keys(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON key {key!r}")
        out[key] = value
    return out


def _load_object(path: Path, label: str) -> dict:
    """``path`` as strict RFC 8259 JSON (no NaN or Infinity, no duplicate key) holding one object."""
    _require(path.is_file(), f"{label} is missing")
    try:
        doc = json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_constant,
                         object_pairs_hook=_unique_keys)
    except (OSError, ValueError) as exc:
        raise ReplayError(f"{label}: not strict RFC 8259 JSON ({exc})") from exc
    _require(isinstance(doc, dict), f"{label}: not a JSON object")
    return doc


def _is_sha256(value) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _match_file(path: Path, expected, label: str) -> None:
    _require(_is_sha256(expected), f"{label}: no SHA-256 is recorded")
    _require(path.is_file() and not path.is_symlink(), f"{label} is pinned but missing from this checkout")
    got = _sha256_file(path)
    _require(got == expected, f"{label}: SHA-256 {got} differs from the recorded {expected}")


def _match_entry(path: Path, entry, label: str) -> None:
    """``path`` against a ``{"bytes": ..., "sha256": ...}`` record: byte length first, then SHA-256."""
    _require(isinstance(entry, dict) and type(entry.get("bytes")) is int and entry["bytes"] > 0
             and _is_sha256(entry.get("sha256")), f"{label}: the record lacks a positive byte length or a SHA-256")
    _require(path.is_file() and not path.is_symlink(), f"{label} is recorded but missing from this checkout")
    size = path.stat().st_size
    _require(size == entry["bytes"], f"{label}: {size} bytes on disk, the record says {entry['bytes']}")
    _match_file(path, entry["sha256"], label)


def _safe_rel(rel, what: str) -> Path:
    """A repository-relative POSIX path from a record; absolute paths and ``..`` are refused."""
    _require(isinstance(rel, str) and rel and "\\" not in rel, f"{what} is not a relative path")
    parts = rel.split("/")
    _require(not rel.startswith("/") and ":" not in parts[0] and all(p not in ("", ".", "..") for p in parts),
             f"{what} is not a clean relative path: {rel!r}")
    return Path(*parts)


def _under_results(results_root: Path, rel, what: str) -> Path:
    """A recorded ``bench/results/...`` path, resolved under ``--results-root``."""
    _require(isinstance(rel, str) and rel.startswith(RESULTS_PREFIX), f"{what} does not sit under {RESULTS_PREFIX}")
    return results_root / _safe_rel(rel[len(RESULTS_PREFIX):], what)


def _is(value, expected) -> bool:
    """Equality that also compares the type, so ``1`` never stands for ``True``."""
    return type(value) is type(expected) and value == expected


def _number(value) -> bool:
    return type(value) in (int, float) and value == value and abs(value) != float("inf")


# ====================================================================== step 0: bundle and code


def _resolve_amendment(repo: Path):
    for rel in AMENDMENT_RELS:
        if (repo / rel).is_file():
            return rel
    return None


def check_bundle(repo: Path, results_root: Path) -> tuple:
    """Authenticate the frozen bundle and every tracked file it pins. Returns ``(bundle, result)``."""
    label = f"{FREEZE_DIR}/{BUNDLE_NAME}"
    path = results_root / FREEZE_DIR / BUNDLE_NAME
    _require(path.is_file(), f"{label} is missing under the results root")
    got = _sha256_file(path)
    _require(got == BUNDLE_SHA256, f"{label}: SHA-256 {got} is not the pinned {BUNDLE_SHA256}")
    bundle = _load_object(path, label)
    _require(bundle.get("schema") == BUNDLE_SCHEMA, f"{label}: schema is not {BUNDLE_SCHEMA}")
    _require(bundle.get("primary_arm") == PRIMARY_ARM, f"{label}: primary_arm is not {PRIMARY_ARM}")
    _require(bundle.get("label") == REREAD_LABEL, f"{label}: label is not the prior-exposed re-read label")
    _require(bundle.get("a1_registration_status") == "KILL" and bundle.get("sealed_test_excluded") is True,
             f"{label}: sealed_test is not recorded as excluded after A1 = KILL")
    counts = {}
    for group, expected in HASH_GROUPS:
        table = bundle.get(group)
        _require(isinstance(table, dict) and len(table) == expected,
                 f"{label}: {group} does not hold exactly {expected} file(s)")
        for rel in sorted(table):
            _match_file(repo / _safe_rel(rel, f"a path of {group}"), table[rel], rel)
        counts[group] = len(table)
    for key in RESULT_PINS:
        pin = bundle.get(key)
        _require(isinstance(pin, dict), f"{label}: {key} is missing")
        _match_file(_under_results(results_root, pin.get("path"), f"path of {key}"), pin.get("sha256"),
                    str(pin.get("path")))
    pin = bundle.get(AMENDMENT_KEY)
    _require(isinstance(pin, dict) and pin.get("sha256") == AMENDMENT_SHA256 and pin.get("path") == AMENDMENT_RELS[0],
             f"{label}: {AMENDMENT_KEY} does not pin {AMENDMENT_RELS[0]} at {AMENDMENT_SHA256}")
    amendment = _resolve_amendment(repo)
    _require(amendment is not None, f"{AMENDMENT_NAME} is missing from {' and '.join(AMENDMENT_RELS)}")
    _match_file(repo / amendment, AMENDMENT_SHA256, amendment)
    return bundle, {"frozen_bundle_sha256": got, "verified_code_hashes": counts["code_hashes"],
                    "verified_library_hashes": counts["v0_1_0_library_hashes"],
                    "verified_evaluator_hashes": counts["v0_1_0_evaluator_hashes"],
                    "verified_pins": len(RESULT_PINS) + 1, "protocol_amendment_3c_path": amendment}


# ====================================================================== step 1: locked re-read and weights


def _check_notes(folder: Path, addendum: dict, record: dict) -> None:
    label = f"{REREAD_DIR}/{NOTES_NAME}"
    _require(addendum.get("schema") == ADDENDUM_SCHEMA and addendum.get("notes_file") == NOTES_NAME,
             f"{ADDENDUM_NAME}: schema or notes_file is not the expected one")
    _require(_is(addendum.get("original_notes_bytes"), ORIGINAL_NOTES_BYTES)
             and addendum.get("original_run_record_notes_sha256") == ORIGINAL_NOTES_SHA256,
             f"{ADDENDUM_NAME}: the original notes are not recorded as {ORIGINAL_NOTES_BYTES} bytes at "
             f"{ORIGINAL_NOTES_SHA256}")
    path = folder / NOTES_NAME
    _require(path.is_file(), f"{label} is missing")
    data = path.read_bytes()
    final = addendum.get("final_notes_sha256")
    _require(_is_sha256(final) and hashlib.sha256(data).hexdigest() == final
             and _is(addendum.get("final_notes_bytes"), len(data)),
             f"{label}: the file differs from final_notes_sha256 in {ADDENDUM_NAME}")
    _require(len(data) > ORIGINAL_NOTES_BYTES
             and hashlib.sha256(data[:ORIGINAL_NOTES_BYTES]).hexdigest() == ORIGINAL_NOTES_SHA256,
             f"{label}: the first {ORIGINAL_NOTES_BYTES} bytes are not the notes the run wrote")
    outputs = record.get("outputs_sha256")
    _require(isinstance(outputs, dict) and outputs.get(NOTES_NAME) == ORIGINAL_NOTES_SHA256,
             f"{RECORD_NAME}: outputs_sha256 does not carry the original notes digest")


def _field(doc: dict, key: str, label: str):
    """A mandatory field: there is no default for a key that is absent."""
    _require(isinstance(doc, dict) and key in doc, f"{label}: the mandatory field {key!r} is missing")
    return doc[key]


def _section(doc: dict, key: str, label: str) -> dict:
    value = _field(doc, key, label)
    _require(isinstance(value, dict) and value, f"{label}: {key} is not a non-empty object")
    return value


def _located(repo: Path, results_root: Path, rel, what: str) -> Path:
    """A recorded repository-relative path; one below ``bench/results/`` is looked up under ``--results-root``."""
    if isinstance(rel, str) and rel.startswith(RESULTS_PREFIX):
        return _under_results(results_root, rel, what)
    return repo / _safe_rel(rel, what)


def _check_pinned_scripts(repo: Path, table, label: str) -> None:
    """The two release scripts whose SHA-256 this script pins: the record must name the pinned digest and the file
    on disk must have it. A script changed together with its entry of the record is refused here, unloaded."""
    _require(isinstance(table, dict), f"{label}: release_kit_files is not an object")
    for name, pinned in PINNED_SCRIPTS:
        rel = f"scripts/{name}"
        entry = table.get(rel)
        _require(isinstance(entry, dict) and _is(entry.get("sha256"), pinned),
                 f"{label}: release_kit_files does not record {rel} at the pinned SHA-256 {pinned}")
        _match_file(repo / "scripts" / name, pinned, rel)


def _check_release_kit_files(repo: Path, results_root: Path, doc: dict, label: str) -> int:
    table = _section(doc, "release_kit_files", label)
    lacking = [rel for rel in RELEASE_KIT_FILES if rel not in table]
    _require(not lacking, f"{label}: release_kit_files lacks {lacking}")
    for rel in sorted(table):
        _match_entry(_located(repo, results_root, rel, "a path of release_kit_files"), table[rel], rel)
    _require(table[WEIGHTS_REL]["sha256"] == WEIGHTS_MANIFEST_SHA256,
             f"{label}: release_kit_files does not record the pinned weights manifest")
    _check_pinned_scripts(repo, table, label)
    return len(table)


def _text(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _exact(section: dict, expected: dict, texts: tuple, where: str) -> None:
    """``section`` holds exactly the keys of ``expected`` and ``texts``: the former with the expected value and
    type, the latter as non-empty strings."""
    _require(sorted(section) == sorted([*expected, *texts]),
             f"{where} does not hold exactly the keys {sorted([*expected, *texts])}")
    for key, value in expected.items():
        _require(_is(section[key], value), f"{where}.{key} is not {value!r}")
    for key in texts:
        _require(_text(section[key]), f"{where}.{key} is not a non-empty string")


def _check_record_statements(doc: dict, bundle: dict, label: str) -> None:
    """The date, the commit anchors, the one library file that changed after v0.1.0, the PyTorch statement and the
    sealed-test statement of the record. None of them may be absent or differ from the release."""
    _require(_is(_field(doc, "dated", label), RECORD_DATED), f"{label}: dated is not {RECORD_DATED!r}")
    _exact(_section(doc, "git_anchors", label), GIT_ANCHORS, ("note",), f"{label}: git_anchors")
    update = _section(doc, "v0_1_0_library_init_update", label)
    _require(sorted(update) == [INIT_REL] and isinstance(update[INIT_REL], dict),
             f"{label}: v0_1_0_library_init_update does not hold exactly the one entry {INIT_REL}")
    post = bundle["v0_1_0_library_hashes"].get(INIT_REL)
    _require(_is_sha256(post), f"{BUNDLE_NAME}: v0_1_0_library_hashes does not pin {INIT_REL}")
    _exact(update[INIT_REL], {"pre_sha256": INIT_PRE_SHA256, "pre_commit": INIT_PRE_COMMIT, "post_sha256": post},
           ("reason",), f"{label}: v0_1_0_library_init_update[{INIT_REL!r}]")
    _exact(_section(doc, "optional_torch", label),
           {"declared_in_optional_dependencies": False, "licences_in_wheels": TORCH_WHEEL_LICENCES},
           ("needed_for", "reason"), f"{label}: optional_torch")
    _exact(_section(doc, "sealed_test", label), SEALED_TEST, (), f"{label}: sealed_test")


def _check_execution_layer(repo: Path, doc: dict, label: str) -> int:
    table = _section(doc, "v0_1_0_execution_layer_5_at_4d57361", label)
    _require(sorted(table) == sorted(EXECUTION_LAYER),
             f"{label}: v0_1_0_execution_layer_5_at_4d57361 does not name exactly the 5 execution-layer files")
    for rel in EXECUTION_LAYER:
        _match_file(repo / _safe_rel(rel, "an execution-layer path"), table[rel], rel)
    return len(table)


def _check_external_checkpoints(doc: dict, bundle: dict, label: str) -> None:
    ext = _section(doc, "external_checkpoints", label)
    for key, value in (("n_files", N_CHECKPOINTS), ("total_bytes", CHECKPOINTS_TOTAL_BYTES), ("in_git", False),
                       ("license", "MIT"), ("dtype", "float32"), ("manifest_path", WEIGHTS_REL),
                       ("manifest_sha256", WEIGHTS_MANIFEST_SHA256)):
        _require(_is(_field(ext, key, f"{label}: external_checkpoints"), value),
                 f"{label}: external_checkpoints.{key} is not {value!r}")
    _require(_is(_field(ext, "ensemble_rule", f"{label}: external_checkpoints"), bundle.get("ensemble_rule")),
             f"{label}: external_checkpoints.ensemble_rule differs from {BUNDLE_NAME}")
    rows, frozen = _field(ext, "files", f"{label}: external_checkpoints"), _bundle_checkpoints(bundle)
    _require(isinstance(rows, list) and len(rows) == N_CHECKPOINTS and all(isinstance(r, dict) for r in rows)
             and all(type(r.get("fold")) is int for r in rows)
             and sorted(str(r["fold"]) for r in rows) == sorted(frozen),
             f"{label}: external_checkpoints.files does not list folds 0 to {N_CHECKPOINTS - 1}, once each")
    for row in rows:
        entry = frozen[str(row["fold"])]
        _require(row.get("sha256") == entry["sha256"] and _is(row.get("bytes"), entry["bytes"])
                 and row.get("filename") == entry["path"].rsplit("/", 1)[-1] and row.get("in_git") is False
                 and row.get("dtype") == "float32",
                 f"{label}: external checkpoint of fold {row['fold']} differs from {BUNDLE_NAME}")


def _check_provenance_reread(doc: dict, summary: dict, unchanged: dict, falsification: dict, label: str) -> None:
    section = _section(doc, "locked_reread", label)
    lacking = [key for key in LOCKED_REREAD_KEYS if key not in section]
    _require(not lacking, f"{label}: locked_reread lacks {lacking}")
    _require(section["summary_sha256"] == unchanged[SUMMARY_NAME],
             f"{label}: locked_reread.summary_sha256 is not the authenticated {SUMMARY_NAME}")
    _require(section["summary_path"] == f"{RESULTS_PREFIX}{REREAD_DIR}/{SUMMARY_NAME}",
             f"{label}: locked_reread.summary_path is not the committed summary")
    pooled = summary["arms"][PRIMARY_ARM]["pooled"]                # checked by _check_falsification
    rows = summary.get("side_by_side")
    old = [row for row in rows if isinstance(row, dict) and row.get("method") == V0_SIDE_BY_SIDE_METHOD] \
        if isinstance(rows, list) else []
    _require(len(old) == 1, f"{SUMMARY_NAME}: side_by_side does not hold exactly one row {V0_SIDE_BY_SIDE_METHOD!r}")
    expected = {
        "split": summary.get("split"), "primary_arm": PRIMARY_ARM, "status": BAR_MET,
        "pooled_bf1_5px": falsification["pooled_bf1_5px"],
        "v0_1_0_pooled_bf1_5px": falsification["v0_1_0_pooled_bf1_5px"],
        "delta_pooled_bf1_5px": falsification["delta_pooled_bf1_5px"],
        "maps_won": N_LOCKED_MAPS, "n_maps": N_LOCKED_MAPS, "coverage": pooled.get("coverage"),
        "v0_1_0_coverage": old[0].get("coverage"),
        "strict_pointwise_bf1_5px": pooled.get("strict_pointwise_bf1_5px")}
    _require(isinstance(expected["split"], str) and expected["split"]
             and all(_number(expected[k]) for k in ("coverage", "v0_1_0_coverage", "strict_pointwise_bf1_5px")),
             f"{SUMMARY_NAME}: split, coverage or the strict pointwise value is missing")
    _require(old[0].get("BF1_5px") == expected["v0_1_0_pooled_bf1_5px"],
             f"{SUMMARY_NAME}: the side-by-side v0.1.0 row disagrees with the falsification values")
    for key, value in expected.items():
        _require(_is(section[key], value), f"{label}: locked_reread.{key} differs from the authenticated summary")


def _check_excluded_large_files(results_root: Path, doc: dict, unchanged: dict, label: str) -> list:
    table = _section(doc, "excluded_large_files", label)
    lacking = [rel for rel in EXCLUDED_LARGE_FILES if rel not in table]
    _require(not lacking, f"{label}: excluded_large_files lacks {lacking}")
    present, prefix = [], f"{RESULTS_PREFIX}{REREAD_DIR}/"
    for rel in sorted(table):
        entry, path = table[rel], _under_results(results_root, rel, "a path of excluded_large_files")
        _require(isinstance(entry, dict) and type(entry.get("bytes")) is int and entry["bytes"] > 0
                 and _is_sha256(entry.get("sha256")),
                 f"{label}: excluded_large_files[{rel!r}] lacks a positive byte length or a SHA-256")
        if rel.startswith(prefix):
            _require(entry["sha256"] == unchanged.get(rel[len(prefix):]),
                     f"{label}: the digest of {rel} differs from {ADDENDUM_NAME}")
        if path.exists() or path.is_symlink():
            _match_entry(path, entry, rel)
            present.append(rel)
    return present


def _check_protocol_amendments(repo: Path, doc: dict, label: str) -> int:
    table = _section(doc, "protocol_amendments", label)
    _require(sorted(table) == sorted(PROTOCOL_AMENDMENTS),
             f"{label}: protocol_amendments does not name exactly {sorted(PROTOCOL_AMENDMENTS)}")
    verified = 0
    for key, name in sorted(PROTOCOL_AMENDMENTS.items()):
        item, where = table[key], f"{label}: protocol_amendments.{key}"
        _require(isinstance(item, dict) and item.get("public_path") == f"{PUBLIC_AMENDMENT_DIR}/{name}"
                 and all(_is_sha256(item.get(k)) for k in ("public_sha256", "original_sha256"))
                 and all(type(item.get(k)) is int and item[k] > 0 for k in ("public_bytes", "original_bytes")),
                 f"{where} lacks the public path, a byte length or a SHA-256")
        for folder, kind in ((PUBLIC_AMENDMENT_DIR, "public"), (ORIGINAL_AMENDMENT_DIR, "original")):
            path = repo / folder / name
            if path.exists() or path.is_symlink():
                _match_entry(path, {"bytes": item[f"{kind}_bytes"], "sha256": item[f"{kind}_sha256"]},
                             f"{folder}/{name}")
                verified += 1
    pin = table[AMENDMENT_KEY]
    _require(pin["public_sha256"] == pin["original_sha256"] == AMENDMENT_SHA256
             and pin["public_bytes"] == pin["original_bytes"],
             f"{label}: protocol_amendments.{AMENDMENT_KEY} is not the pinned {AMENDMENT_SHA256}")
    return verified


def _check_assets(repo: Path) -> int:
    """Reference figures of a clone, when it ships any: each ``docs/assets/*.png`` is a real, non-empty PNG file."""
    folder = repo / ASSETS_REL
    if not folder.is_dir():
        return 0
    _require(not folder.is_symlink(), f"{ASSETS_REL} is a symbolic link")
    count = 0
    for path in sorted(folder.glob("*.png")):
        _require(path.is_file() and not path.is_symlink(), f"{ASSETS_REL}/{path.name} is not a regular file")
        with open(path, "rb") as handle:
            head = handle.read(len(PNG_MAGIC))
        _require(head == PNG_MAGIC, f"{ASSETS_REL}/{path.name} is empty or not a PNG file")
        count += 1
    return count


def _check_provenance_v11(repo: Path, results_root: Path, bundle: dict, summary: dict, unchanged: dict,
                          falsification: dict) -> dict:
    """The mandatory portable provenance record of the release. Its own digest is not pinned here (the record lists
    the digest of this script, so a pin would be circular). Every field is compared with authenticated data instead,
    and every file the record lists is measured again on disk. Call it before any release script is loaded."""
    label = f"{KIT_DIR}/{PROVENANCE_V11_NAME}"
    path = results_root / KIT_DIR / PROVENANCE_V11_NAME
    _require(not path.is_symlink(), f"{label} is a symbolic link")
    _require(path.is_file(), f"{label} is missing; the release record is mandatory")
    _require(path.stat().st_size <= PROVENANCE_V11_MAX_BYTES, f"{label} is larger than {PROVENANCE_V11_MAX_BYTES} B")
    doc = _load_object(path, label)
    for key, value in (("schema", PROVENANCE_V11_SCHEMA), ("version", RELEASE_VERSION), ("label", REREAD_LABEL),
                       ("frozen_bundle_path", f"{RESULTS_PREFIX}{FREEZE_DIR}/{BUNDLE_NAME}"),
                       ("frozen_bundle_sha256", BUNDLE_SHA256)):
        _require(_is(_field(doc, key, label), value), f"{label}: {key} is not {value!r}")
    for key, group in (("frozen_v1_1_0_code_hashes", "code_hashes"),
                       ("v0_1_0_library_hashes", "v0_1_0_library_hashes"),
                       ("v0_1_0_evaluator_hashes", "v0_1_0_evaluator_hashes")):
        _require(_is(_field(doc, key, label), bundle[group]), f"{label}: {key} differs from {BUNDLE_NAME}")
    pins = _section(doc, "result_pins", label)
    _require(sorted(pins) == sorted(RESULT_PINS) and all(_is(pins[key], bundle[key]) for key in RESULT_PINS),
             f"{label}: result_pins differs from {BUNDLE_NAME}")
    kit_files = _check_release_kit_files(repo, results_root, doc, label)      # before any release script is loaded
    execution = _check_execution_layer(repo, doc, label)
    _check_external_checkpoints(doc, bundle, label)
    _check_provenance_reread(doc, summary, unchanged, falsification, label)
    excluded_present = _check_excluded_large_files(results_root, doc, unchanged, label)
    amendments = _check_protocol_amendments(repo, doc, label)
    _check_record_statements(doc, bundle, label)
    return {"portable_provenance_v11_present": True, "portable_provenance_v11_sha256": _sha256_file(path),
            "verified_release_kit_files": kit_files, "verified_execution_layer_files": execution,
            "verified_excluded_large_files_present": len(excluded_present),
            "verified_protocol_amendment_copies": amendments, "verified_asset_pngs": _check_assets(repo)}


def _check_falsification(summary: dict, bundle: dict) -> dict:
    label = f"{REREAD_DIR}/{SUMMARY_NAME}"
    _require(summary.get("schema") == SUMMARY_SCHEMA and summary.get("label") == REREAD_LABEL,
             f"{label}: schema or label is not the expected one")
    _require(summary.get("primary_arm") == PRIMARY_ARM, f"{label}: primary_arm is not {PRIMARY_ARM}")
    fals = summary.get("falsification")
    _require(isinstance(fals, dict) and fals.get("status") == BAR_MET and fals.get("passed") is True,
             f"{label}: falsification.status is not {BAR_MET}")
    checks, values, per_map = fals.get("checks"), fals.get("values"), fals.get("per_map")
    _require(isinstance(checks, dict) and len(checks) == 4 and all(v is True for v in checks.values()),
             f"{label}: not all four falsification checks are true")
    _require(isinstance(values, dict) and isinstance(per_map, dict), f"{label}: falsification values are missing")
    bar = bundle.get("falsification_bar")
    _require(isinstance(bar, dict), f"{BUNDLE_NAME}: falsification_bar is missing")
    pooled, old, delta = (values.get(k) for k in ("pooled_bf1_5px", "v0_1_0_pooled_bf1_5px", "delta_pooled_bf1_5px"))
    _require(all(_number(v) for v in (pooled, old, delta)), f"{label}: pooled BF1 values are not finite numbers")
    _require(round(pooled, 4) == POOLED_BF1_4DP and round(old, 4) == V0_POOLED_BF1_4DP,
             f"{label}: pooled BF1_5px {pooled!r} vs {old!r} is not {POOLED_BF1_4DP} vs {V0_POOLED_BF1_4DP}")
    _require(old == bar.get("v0_1_0_baseline_pooled_bf1_5px") and abs((pooled - old) - delta) < 1e-12,
             f"{label}: the v0.1.0 baseline or the pooled delta differs from the frozen bundle")
    arm = (summary.get("arms") or {}).get(PRIMARY_ARM) if isinstance(summary.get("arms"), dict) else None
    _require(isinstance(arm, dict) and isinstance(arm.get("pooled"), dict) and isinstance(arm.get("per_map"), dict)
             and arm["pooled"].get("BF1_5px") == pooled,
             f"{label}: arms[{PRIMARY_ARM}] disagrees with the pooled value")
    baseline = bar.get("v0_1_0_baseline_per_map_bf1_5px")
    _require(isinstance(baseline, dict) and sorted(per_map) == sorted(baseline) and len(per_map) == N_LOCKED_MAPS,
             f"{label}: the per-SearchMap table does not name the {N_LOCKED_MAPS} SearchMaps of the frozen bundle")
    won = 0
    for name, row in sorted(per_map.items()):
        _require(isinstance(row, dict) and _number(row.get("bf1_5px")) and row.get("v0_1_0_bf1_5px") == baseline[name]
                 and isinstance(arm["per_map"].get(name), dict)
                 and arm["per_map"][name].get("BF1_5px") == row["bf1_5px"],
                 f"{label}: the per-SearchMap row {name} disagrees with the bundle or the arm table")
        _require(row.get("won") is (row["bf1_5px"] > baseline[name]), f"{label}: the won flag of {name} is wrong")
        won += row["bf1_5px"] > baseline[name]
    _require(_is(values.get("maps_won"), N_LOCKED_MAPS) and won == N_LOCKED_MAPS
             and _is(values.get("n_maps"), N_LOCKED_MAPS), f"{label}: maps_won is not {N_LOCKED_MAPS}")
    closures, ordering = values.get("border_closures"), values.get("ordering_error")
    _require(all(_number(bar.get(k)) for k in ("delta_bf1_min", "maps_won_min", "border_closures_max",
                                               "ordering_error_max")) and _number(ordering) and _number(closures),
             f"{label}: the bar or its measured values are not finite numbers")
    _require(delta >= bar["delta_bf1_min"] and won >= bar["maps_won_min"] and closures <= bar["border_closures_max"]
             and ordering <= bar["ordering_error_max"], f"{label}: the recorded values do not meet the frozen bar")
    return {"status": fals["status"], "primary_arm": PRIMARY_ARM, "maps_won": won, "n_maps": N_LOCKED_MAPS,
            "pooled_bf1_5px": pooled, "v0_1_0_pooled_bf1_5px": old, "delta_pooled_bf1_5px": delta}


def _bundle_checkpoints(bundle: dict) -> dict:
    table = bundle.get("checkpoints")
    _require(isinstance(table, dict) and sorted(table) == [str(i) for i in range(N_CHECKPOINTS)],
             f"{BUNDLE_NAME}: checkpoints does not name folds 0 to {N_CHECKPOINTS - 1}")
    for fold, entry in table.items():
        _require(isinstance(entry, dict) and _is_sha256(entry.get("sha256")) and type(entry.get("bytes")) is int
                 and entry.get("in_git") is False and entry.get("dtype") == "float32"
                 and isinstance(entry.get("path"), str),
                 f"{BUNDLE_NAME}: checkpoint record {fold} is incomplete")
    _require(_is(bundle.get("checkpoints_total_bytes"), CHECKPOINTS_TOTAL_BYTES)
             and sum(e["bytes"] for e in table.values()) == CHECKPOINTS_TOTAL_BYTES,
             f"{BUNDLE_NAME}: the checkpoints do not total {CHECKPOINTS_TOTAL_BYTES} bytes")
    return table


def check_weights_manifest(repo: Path, results_root: Path, bundle: dict) -> dict:
    """The external weights manifest against its pinned SHA-256 and the frozen bundle. The export-kit copy is the
    canonical one and must exist; a copy at the repository root, when there is one, must hold the same bytes, so
    neither copy can replace the other. Digests and byte counts only; no weight is read."""
    kit_label = f"{KIT_DIR}/{WEIGHTS_NAME}"
    kit_copy, root_copy = results_root / KIT_DIR / WEIGHTS_NAME, repo / WEIGHTS_NAME
    _require(kit_copy.is_file() and not kit_copy.is_symlink(), f"{kit_label} is missing under the results root")
    _match_file(kit_copy, WEIGHTS_MANIFEST_SHA256, kit_label)
    data = kit_copy.read_bytes()
    _require(hashlib.sha256(data).hexdigest() == WEIGHTS_MANIFEST_SHA256, f"{kit_label} changed while it was read")
    root_verified = False
    if root_copy.exists() or root_copy.is_symlink():
        _match_file(root_copy, WEIGHTS_MANIFEST_SHA256, WEIGHTS_NAME)
        _require(root_copy.read_bytes() == data,
                 f"{WEIGHTS_NAME} at the repository root is not byte-identical to {kit_label}")
        root_verified = True
    try:
        doc = json.loads(data.decode("utf-8"), parse_constant=_reject_constant, object_pairs_hook=_unique_keys)
    except ValueError as exc:
        raise ReplayError(f"{kit_label}: not strict RFC 8259 JSON ({exc})") from exc
    _require(isinstance(doc, dict), f"{kit_label}: not a JSON object")
    frozen = _bundle_checkpoints(bundle)
    for key, value in (("schema", WEIGHTS_SCHEMA), ("version", RELEASE_VERSION), ("in_git", False),
                       ("license", "MIT"), ("total_bytes", CHECKPOINTS_TOTAL_BYTES), ("dtype", "float32"),
                       ("frozen_bundle_sha256", BUNDLE_SHA256), ("primary_arm", PRIMARY_ARM)):
        _require(_is(doc.get(key), value), f"{WEIGHTS_NAME}: {key} is not {value!r}")
    for key in ("ensemble_rule", "thresholds", "tta"):
        _require(key in bundle and _is(doc.get(key), bundle[key]), f"{WEIGHTS_NAME}: {key} differs from {BUNDLE_NAME}")
    rows = doc.get("checkpoints")
    _require(isinstance(rows, list) and len(rows) == N_CHECKPOINTS and all(isinstance(r, dict) for r in rows),
             f"{WEIGHTS_NAME}: checkpoints does not list {N_CHECKPOINTS} files")
    _require(sorted(str(r.get("fold")) for r in rows) == sorted(frozen)
             and all(type(r.get("fold")) is int for r in rows), f"{WEIGHTS_NAME}: the folds are not 0 to 4, once each")
    for row in rows:
        entry = frozen[str(row["fold"])]
        _require(row.get("sha256") == entry["sha256"] and _is(row.get("bytes"), entry["bytes"])
                 and row.get("filename") == entry["path"].rsplit("/", 1)[-1] and row.get("in_git") is False
                 and row.get("dtype") == "float32",
                 f"{WEIGHTS_NAME}: checkpoint of fold {row['fold']} differs from {BUNDLE_NAME}")
    _require(sum(r["bytes"] for r in rows) == CHECKPOINTS_TOTAL_BYTES,
             f"{WEIGHTS_NAME}: the byte counts do not add up to total_bytes")
    try:
        kit_copy.relative_to(repo / DEFAULT_RESULTS_ROOT)
        shown = WEIGHTS_REL
    except ValueError:
        shown = f"<results-root>/{KIT_DIR}/{WEIGHTS_NAME}"
    return {"weights_manifest_path": shown, "weights_manifest_sha256": WEIGHTS_MANIFEST_SHA256,
            "weights_root_copy_verified": root_verified, "verified_checkpoint_records": len(rows),
            "checkpoints_total_bytes": CHECKPOINTS_TOTAL_BYTES, "weights_in_git": False, "weights_license": "MIT"}


def check_locked_reread(repo: Path, results_root: Path, bundle: dict) -> dict:
    """The committed locked re-read. Call it after ``check_bundle``."""
    folder = results_root / REREAD_DIR
    _require(folder.is_dir(), f"{REREAD_DIR} is missing under the results root")
    _match_file(folder / ADDENDUM_NAME, ADDENDUM_SHA256, f"{REREAD_DIR}/{ADDENDUM_NAME}")      # before it is parsed
    addendum = _load_object(folder / ADDENDUM_NAME, f"{REREAD_DIR}/{ADDENDUM_NAME}")
    unchanged = addendum.get("unchanged_files_sha256")
    _require(isinstance(unchanged, dict) and all(name in unchanged for name in COMPACT_REREAD_FILES),
             f"{ADDENDUM_NAME}: unchanged_files_sha256 lacks one of {list(COMPACT_REREAD_FILES)}")
    verified, absent = [], []
    for name in sorted(unchanged):                       # hash first, parse afterwards
        _require(_safe_rel(name, "a re-read file name").name == name and _is_sha256(unchanged[name]),
                 f"{ADDENDUM_NAME}: unchanged_files_sha256[{name!r}] is not a file name with a SHA-256")
        if name in COMPACT_REREAD_FILES or (folder / name).is_file():
            _match_file(folder / name, unchanged[name], f"{REREAD_DIR}/{name}")
            verified.append(name)
        else:
            absent.append(name)                          # a large per-tile file that a clone may leave out
    summary = _load_object(folder / SUMMARY_NAME, f"{REREAD_DIR}/{SUMMARY_NAME}")
    predictions = _load_object(folder / PREDICTIONS_NAME, f"{REREAD_DIR}/{PREDICTIONS_NAME}")
    record = _load_object(folder / RECORD_NAME, f"{REREAD_DIR}/{RECORD_NAME}")
    _check_notes(folder, addendum, record)

    # every digest of a prediction file agrees across the four records
    files = predictions.get("files")
    _require(predictions.get("schema") == PREDICTIONS_SCHEMA and isinstance(files, dict) and files,
             f"{PREDICTIONS_NAME}: schema or files is not the expected one")
    outputs = record["outputs_sha256"]
    _require(isinstance(summary.get("predictions_sha256"), dict)
             and sorted(summary["predictions_sha256"]) == sorted(files),
             f"{SUMMARY_NAME}: predictions_sha256 names other files than {PREDICTIONS_NAME}")
    for name, entry in sorted(files.items()):
        _require(isinstance(entry, dict) and _is_sha256(entry.get("sha256")) and type(entry.get("bytes")) is int
                 and entry["sha256"] == unchanged.get(name) == outputs.get(name) == summary["predictions_sha256"][name],
                 f"the recorded digests of {name} disagree")
        if (folder / name).is_file():
            _require((folder / name).stat().st_size == entry["bytes"], f"{REREAD_DIR}/{name}: wrong byte length")
    for name in COMPACT_REREAD_FILES[:2]:
        _require(outputs.get(name) == unchanged[name], f"{RECORD_NAME}: outputs_sha256[{name}] differs")

    falsification = _check_falsification(summary, bundle)
    for name, doc in ((SUMMARY_NAME, summary), (RECORD_NAME, record)):
        _require(doc.get("frozen_bundle_sha256") == doc.get("authorized_bundle_sha256") == BUNDLE_SHA256,
                 f"{name}: the run was not made on the pinned frozen bundle")
        _require(doc.get("sealed_test_touched") is False and doc.get("tune_touched") is False,
                 f"{name}: sealed_test_touched or tune_touched is not false")
        _require(doc.get("predictions_persisted_before_reference_open") is True and doc.get("label") == REREAD_LABEL
                 and _is(doc.get("training_epochs"), 0),
                 f"{name}: the single-pass record (predictions first, zero training epochs) does not hold")
    _require(predictions.get("predictions_persisted_before_reference_open") is True
             and predictions.get("label") == REREAD_LABEL,
             f"{PREDICTIONS_NAME}: predictions_persisted_before_reference_open is not true")
    _require(record.get("status") == BAR_MET and record.get("code_sha256") == bundle["code_hashes"],
             f"{RECORD_NAME}: status or code_sha256 differs from the frozen bundle")
    frozen = _bundle_checkpoints(bundle)
    _require(summary.get("checkpoint_sha256") == {fold: entry["sha256"] for fold, entry in frozen.items()},
             f"{SUMMARY_NAME}: checkpoint_sha256 differs from the frozen bundle")
    for key in ("thresholds", "tta", "ensemble_rule"):
        _require(key in bundle and _is(summary.get(key), bundle[key]), f"{SUMMARY_NAME}: {key} differs from the bundle")
    weights = check_weights_manifest(repo, results_root, bundle)
    provenance = _check_provenance_v11(repo, results_root, bundle, summary, unchanged, falsification)
    return {"verified_reread_files": len(verified) + 1, "reread_files_verified": sorted(verified + [NOTES_NAME]),
            "reread_files_absent_format_checked": absent, "notes_original_prefix_verified": True,
            "notes_addendum_sha256": ADDENDUM_SHA256, "falsification": falsification,
            "label": REREAD_LABEL, "sealed_test_touched": False, "tune_touched": False,
            "predictions_persisted_before_reference_open": True, **weights, **provenance}


# ====================================================================== step 2: synthetic geometry replay


def _scene(np, ndimage):
    """One seeded synthetic tile: an elliptical cell with a dark OM fringe and a dark IM fringe 12 px inside it,
    with analytic Stage-1 probability maps at one quarter of the tile size. No image file is read."""
    size, centre = SCENE_PX, np.array(SCENE_CENTRE)
    yy, xx = np.mgrid[0:size, 0:size]
    radius = np.hypot((xx - centre[0]) / SCENE_ASPECT, yy - centre[1])
    rng = np.random.default_rng(SCENE_SEED)
    tile = (rng.normal(0.0, 0.25, (size, size)) - 2.0 * np.exp(-(radius - OM_RADIUS_PX) ** 2 / 4.5)
            - 2.0 * np.exp(-(radius - IM_RADIUS_PX) ** 2 / 4.5)).astype(np.float32)
    y4, x4 = np.mgrid[0:size // 4, 0:size // 4]
    radius_4x = np.hypot((4.0 * x4 + 1.5 - centre[0]) / SCENE_ASPECT, 4.0 * y4 + 1.5 - centre[1])

    def ridge(distance_1x):
        return np.exp(-(distance_1x / 4.0) ** 2 / (2.0 * 0.9 ** 2)).astype(np.float32)

    prob = {"om_int": ndimage.gaussian_filter((radius_4x < OM_RADIUS_PX).astype(np.float32), 0.7),
            "om_bnd": ridge(radius_4x - OM_RADIUS_PX), "im_bnd": ridge(radius_4x - IM_RADIUS_PX)}
    return tile, prob, centre


def _decoys(np, tile, prob, t_int: float, t_bnd: float) -> tuple:
    """Copies of the scene with changes outside the ridge support only: a dark fringe in the far tile corner and
    probabilities below both thresholds in the far corner of every map."""
    tile_d = tile.copy()
    rows = np.mgrid[0:DECOY_PX, 0:DECOY_PX][0]
    tile_d[-DECOY_PX:, -DECOY_PX:] -= (3.0 * np.exp(-(rows - DECOY_PX / 2.0) ** 2 / 4.5)).astype(np.float32)
    prob_d = {key: value.copy() for key, value in prob.items()}
    corner = DECOY_PX // 4 - 2
    prob_d["om_int"][-corner:, -corner:] = np.float32(0.6 * t_int)
    prob_d["om_bnd"][-corner:, -corner:] = np.float32(0.6 * t_bnd)
    prob_d["im_bnd"][-corner:, -corner:] = np.float32(0.6 * t_bnd)
    return tile_d, prob_d


def _digest(np, node, digest) -> None:
    """Feed every array, number and key of a nested result into ``digest``, bit for bit."""
    if isinstance(node, dict):
        for key in sorted(node, key=str):
            digest.update(f"k:{key};".encode("utf-8"))
            _digest(np, node[key], digest)
    elif isinstance(node, (list, tuple)):
        digest.update(f"l:{len(node)};".encode("utf-8"))
        for value in node:
            _digest(np, value, digest)
    elif isinstance(node, np.ndarray):
        digest.update(f"a:{node.dtype.str}:{node.shape};".encode("utf-8"))
        digest.update(np.ascontiguousarray(node).tobytes())
    elif isinstance(node, (float, np.floating)):
        digest.update(b"f:" + np.float64(node).tobytes())
    else:
        digest.update(f"s:{node!r};".encode("utf-8"))


def _result_digest(np, result: dict) -> str:
    digest = hashlib.sha256()
    _digest(np, {key: result[key] for key in ("arm", "t_int", "t_bnd", "contours", "snaps", "counts")}, digest)
    return digest.hexdigest()


def _max_abs_diff(np, first: dict, second: dict) -> float:
    """Largest absolute coordinate difference between two contour sets; any change of layout is a failure."""
    worst = 0.0
    for side in ("OM", "IM"):
        a, b = first[side], second[side]
        _require(len(a) == len(b), f"the synthetic replay changed the number of {side} contours")
        for one, two in zip(a, b):
            one, two = np.asarray(one, float), np.asarray(two, float)
            _require(one.shape == two.shape, f"the synthetic replay changed the length of a {side} contour")
            if one.size:
                worst = max(worst, float(np.abs(one - two).max()))
    return worst


def check_synthetic(repo: Path, bundle: dict) -> dict:
    """Run the frozen primary arm twice on the synthetic scene, then on three decoy variants."""
    torch_before = "torch" in sys.modules
    src = str(repo / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    import numpy as np
    from scipy import ndimage

    from mic_agent.tilebac_1_19 import geometry_b1_1

    module_file = Path(geometry_b1_1.__file__).resolve()
    _require(module_file == (repo / PACKAGE_REL / "geometry_b1_1.py").resolve(),
             "geometry_b1_1 was imported from outside the authenticated repository")
    _require(geometry_b1_1.PRIMARY_ARM == bundle["primary_arm"] == PRIMARY_ARM,
             "the primary arm of geometry_b1_1 differs from the frozen bundle")
    _require({str(k): v for k, v in geometry_b1_1.FROZEN_B1_CKPT_SHA256.items()}
             == {k: v["sha256"] for k, v in _bundle_checkpoints(bundle).items()},
             "the checkpoint digests pinned in geometry_b1_1 differ from the frozen bundle")
    thresholds = bundle.get("thresholds")
    _require(isinstance(thresholds, dict) and all(_number(thresholds.get(k)) for k in ("t_int", "t_bnd")),
             f"{BUNDLE_NAME}: thresholds are missing")
    t_int, t_bnd = float(thresholds["t_int"]), float(thresholds["t_bnd"])
    snap = geometry_b1_1.SNAP_FUNCTIONS[PRIMARY_ARM]

    tile, prob, centre = _scene(np, ndimage)
    first = snap(tile, prob, t_int, t_bnd)
    tile_2, prob_2, _ = _scene(np, ndimage)                                  # rebuilt from the seed, not copied
    second = snap(tile_2, prob_2, t_int, t_bnd)
    digest = _result_digest(np, first)
    identical = digest == _result_digest(np, second) and _max_abs_diff(np, first["contours"],
                                                                         second["contours"]) == 0.0
    _require(identical, "the synthetic geometry replay is not bit-identical across two runs")

    def radial_error(lines, target):
        _require(len(lines) > 0, "the synthetic replay traced no contour")
        points = np.vstack(lines)
        return float(np.median(np.abs(np.hypot((points[:, 0] - centre[0]) / SCENE_ASPECT, points[:, 1] - centre[1])
                                      - target))), int(len(points))

    om_error, om_rows = radial_error(first["contours"]["OM"], OM_RADIUS_PX)
    im_error, im_rows = radial_error(first["contours"]["IM"], IM_RADIUS_PX)
    _require(om_error < 1.5 and im_error < 1.5 and om_rows > 500 and im_rows > 500 and len(first["snaps"]) >= 1,
             f"the synthetic envelope was not recovered (OM {om_error:.3f} px, IM {im_error:.3f} px)")

    tile_d, prob_d = _decoys(np, tile, prob, t_int, t_bnd)
    _require(not np.array_equal(tile_d, tile) and not all(np.array_equal(prob_d[k], prob[k]) for k in prob),
             "the decoy inputs do not differ from the scene")
    decoy_diff = 0.0
    for name, (tile_x, prob_x) in (("tile", (tile_d, prob)), ("probability", (tile, prob_d)),
                                   ("tile_and_probability", (tile_d, prob_d))):
        result = snap(tile_x, prob_x, t_int, t_bnd)
        diff = _max_abs_diff(np, first["contours"], result["contours"])
        _require(diff == 0.0 and _result_digest(np, result) == digest,
                 f"a decoy outside the ridge support ({name}) changed the contours (max_abs_diff {diff!r})")
        decoy_diff = max(decoy_diff, diff)
    _require(torch_before or "torch" not in sys.modules, "the Tier-1 replay imported torch")
    return {"synthetic_bit_identical": True, "synthetic_decoy_max_abs_diff": decoy_diff,
            "synthetic_decoy_variants": 3, "synthetic_result_sha256": digest, "synthetic_arm": PRIMARY_ARM,
            "synthetic_thresholds": {"t_int": t_int, "t_bnd": t_bnd}, "synthetic_om_rows": om_rows,
            "synthetic_im_rows": im_rows, "synthetic_om_median_error_px": round(om_error, 6),
            "synthetic_im_median_error_px": round(im_error, 6), "torch_imported": "torch" in sys.modules}


# ====================================================================== step 3: release explorer


def check_dashboard(repo: Path, results_root: Path, out: Path, skip: bool) -> dict:
    if skip:
        return {"dashboard_built": False, "dashboard_bytes": None, "dashboard_sha256": None}
    script = repo / "scripts" / DASHBOARD_SCRIPT
    _require(script.is_file(), f"scripts/{DASHBOARD_SCRIPT} is missing (pass --no-dashboard to skip the explorer)")
    target = out / DASHBOARD_NAME
    if target.is_file():
        target.unlink()                                  # never report a page left by an earlier run
    label = f"{KIT_DIR}/{PROVENANCE_V11_NAME}"           # the pins once more, right before the script is loaded
    record = _load_object(results_root / KIT_DIR / PROVENANCE_V11_NAME, label)
    _check_pinned_scripts(repo, record.get("release_kit_files"), label)
    printed = io.StringIO()
    try:
        spec = importlib.util.spec_from_file_location("tb_1_19_dashboard_v11_release", script)
        module = importlib.util.module_from_spec(spec)
        with contextlib.redirect_stdout(printed):
            spec.loader.exec_module(module)
            code = module.main(["--repo-root", str(repo), "--v11-dir", str(results_root), "--out", str(target),
                                "--check-page"])
    except SystemExit as exc:
        code = exc.code
    except Exception as exc:
        raise ReplayError(f"explorer build failed: {type(exc).__name__}: {exc}") from exc
    _require(code in (None, 0), f"explorer build exited with {code!r}: {printed.getvalue().strip()[-600:]}")
    _require(target.is_file(), f"the explorer wrote no {DASHBOARD_NAME}")
    data = target.read_bytes()
    _require(0 < len(data) < MAX_DASHBOARD_BYTES,
             f"{DASHBOARD_NAME} has {len(data)} bytes (limit {MAX_DASHBOARD_BYTES})")
    return {"dashboard_built": True, "dashboard_bytes": len(data),
            "dashboard_sha256": hashlib.sha256(data).hexdigest()}


# ====================================================================== receipt and CLI


def write_receipt(out: Path, receipt: dict) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    target, tmp = out / RECEIPT_NAME, out / f".v11_replay_receipt.{os.getpid()}.tmp"
    try:
        tmp.write_text(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        os.replace(tmp, target)
    finally:
        if tmp.exists():
            tmp.unlink()
    return target


def _detect_repo_root() -> Path:
    for base in (HERE, *HERE.parents, Path.cwd()):
        if (base / PACKAGE_REL / "__init__.py").is_file():
            return base
    return Path.cwd()


def run(repo: Path, results_root: Path, out: Path, no_dashboard: bool) -> dict:
    t0 = time.perf_counter()
    torch_before = "torch" in sys.modules
    stale = out / RECEIPT_NAME
    if stale.is_file():
        stale.unlink()                                   # a failed run must not leave an earlier PASS behind
    bundle, authenticated = check_bundle(repo, results_root)
    reread = check_locked_reread(repo, results_root, bundle)
    synthetic = check_synthetic(repo, bundle)
    out.mkdir(parents=True, exist_ok=True)
    dashboard = check_dashboard(repo, results_root, out, no_dashboard)
    torch_after = "torch" in sys.modules                 # after the explorer too, right before the receipt
    _require(torch_before or not torch_after, "the Tier-1 replay imported torch")
    receipt = {"schema": RECEIPT_SCHEMA, "status": "PASS", "version": RELEASE_VERSION, "tier": 1,
               **authenticated, **reread, **synthetic, **dashboard}
    receipt["torch_imported"] = torch_after
    receipt["wall_seconds"] = round(time.perf_counter() - t0, 3)
    write_receipt(out, receipt)
    return receipt


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="TileBac 1.19 v1.1.0 Tier-1 replay (frozen bundle and code hashes, "
                                                 "locked re-read records, synthetic geometry, release explorer).")
    parser.add_argument("--repo-root", default=None,
                        help="repository root; by default it is found from src/mic_agent/tilebac_1_19/__init__.py")
    parser.add_argument("--results-root", default=None, help="results folder (default: <repo>/bench/results)")
    parser.add_argument("--out", default=DEFAULT_OUT, help=f"output folder (default: {DEFAULT_OUT})")
    parser.add_argument("--no-dashboard", action="store_true", help=f"do not build <out>/{DASHBOARD_NAME}")
    parser.add_argument("--json", action="store_true", help="print the receipt as one JSON document")
    args = parser.parse_args(argv)                       # argparse exits with 2 on bad arguments
    repo = Path(args.repo_root).resolve() if args.repo_root else _detect_repo_root().resolve()
    if not (repo / PACKAGE_REL / "__init__.py").is_file():
        print(f"ERROR: no {PACKAGE_REL.as_posix()}/__init__.py under the repository root", file=sys.stderr)
        return 2
    results_root = Path(args.results_root).resolve() if args.results_root else repo / DEFAULT_RESULTS_ROOT
    if args.results_root and not results_root.is_dir():
        print(f"ERROR: --results-root {args.results_root} does not exist", file=sys.stderr)
        return 2
    if not args.out:
        print("ERROR: --out must name a folder", file=sys.stderr)
        return 2
    try:
        receipt = run(repo, results_root, Path(args.out), args.no_dashboard)
    except ReplayError as exc:
        message = str(exc)
    except (ImportError, KeyError, TypeError, ValueError, AttributeError, OSError) as exc:
        message = f"{type(exc).__name__}: {exc}"
    else:
        if args.json:
            print(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False))
        else:
            print(f"OK: TileBac 1.19 v1.1.0 replay passed in {receipt['wall_seconds']:.2f}s "
                  f"({receipt['falsification']['status']}, {PRIMARY_ARM} "
                  f"{receipt['falsification']['pooled_bf1_5px']:.4f} vs "
                  f"{receipt['falsification']['v0_1_0_pooled_bf1_5px']:.4f}, prior-exposed re-read)")
        return 0
    if args.json:
        print(json.dumps({"schema": RECEIPT_SCHEMA, "status": "FAIL", "error": message}, indent=2, sort_keys=True))
    print(f"FAIL: {message}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
