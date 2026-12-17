# Copyright (c) 2026 Okayama University
# SPDX-License-Identifier: MIT
"""Checks of the Challenge 1.19 v1.1.0 Tier-1 replay (``scripts/tb_1_19_replay_v11.py``).

The replay runs through its command line: once on this checkout, and on small copies below ``tmp_path`` that hold
only the files a clean public clone ships (no per-tile prediction file, the amendment under ``docs/protocols/``).
Each copy is then changed in one place and the replay must refuse it with exit code 1. No microscope data, no
checkpoint and no PyTorch is needed.

The copy carries ``portable_provenance_v11.json`` of this checkout. Its ``release_kit_files`` table is written again
from the files of the copy, as the export gate does, so that a test can change one release file and expect exactly
that refusal. The two tests that replay this checkout itself need the record of the checkout to be current: after an
edit of a release-kit file they fail until the export gate has written the record again.
"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

try:
    from mic_agent import public_export
except ImportError:  # a clean clone may ship without the export checker
    public_export = None

REPLAY_REL = "scripts/tb_1_19_replay_v11.py"
TEST_REL = "tests/test_1_19_v11_replay.py"
MANIFEST_REL = "submission/release_manifests/mic_1_19_v11.json"
V0_MANIFEST_REL = "submission/release_manifests/mic_1_19.json"
REPLAY = REPO_ROOT / REPLAY_REL
RESULTS = "bench/results"
FREEZE_REL = f"{RESULTS}/2026-12-17-1-19-v11-freeze/frozen_bundle.json"
REREAD_REL = f"{RESULTS}/2026-12-17-1-19-v11-locked-reread"
KIT_REL = f"{RESULTS}/2026-12-17-1-19-v11-export-kit"
WEIGHTS_REL = f"{KIT_REL}/weights_manifest_v11.json"
WEIGHTS_SHA256 = "09bebf2581eb4a10033fd827aa04e04a91b8b5990f7d3f2f5b08056cdb33c720"
ADDENDUM_SHA256 = "f79605a21b23869bb12eb86f57a4eb895a45cfb3453e8a8ee4abb1af99552450"
PROVENANCE_REL = f"{KIT_REL}/portable_provenance_v11.json"
DASHBOARD_REL = "scripts/tb_1_19_dashboard_v11_release.py"
FETCH_REL = "scripts/fetch_v11_weights.py"
INIT_REL = "src/mic_agent/tilebac_1_19/__init__.py"
STATEMENT_KEYS = ("dated", "git_anchors", "v0_1_0_library_init_update", "optional_torch", "sealed_test")
KIT_FILES = (DASHBOARD_REL, "scripts/tb_1_19_replay_v11.py", "scripts/fetch_v11_weights.py", WEIGHTS_REL,
             "tests/test_1_19_v11.py", "tests/test_1_19_dashboard_v11.py", "tests/test_1_19_dashboard_v11_release.py",
             "tests/test_1_19_v11_weights.py", "tests/test_1_19_v11_replay.py")
EXECUTION_LAYER = ("src/mic_agent/tilebac_1_19/locked_eval.py", "src/mic_agent/tilebac_1_19/blind_review.py",
                   "src/mic_agent/tilebac_1_19/locked_runner.py", "src/mic_agent/tilebac_1_19/locked_outputs.py",
                   "scripts/tb_1_19_evaluate_locked.py")
AMENDMENT_NAME = "protocol_amendment_3c_locked_reread_2026_12_17.md"
AMENDMENT_RELS = (f"knowledge/handoff/{AMENDMENT_NAME}", f"docs/protocols/{AMENDMENT_NAME}")
AMENDMENT_SHA256 = "a4b8441dba018c4b110b1137cd4da809dcc55a0ee3af123b750a3a9f24605c54"
BUNDLE_SHA256 = "373eae90d7f8721452eeec55b85497fe88f597b28b8d04872dde8a6daf8b5c87"
ORIGINAL_NOTES_BYTES = 2959
ORIGINAL_NOTES_SHA256 = "394d6696f92e0dc08c4e0b7dd458bcebf8885a7d4e8e54b79daa6cfef935ed09"
COMPACT_REREAD = ("locked_reread_summary.json", "predictions_sha256.json", "run_record.json",
                  "notes_addendum_sha256.json", "NOTES.md")
LARGE_REREAD = ("predictions_b1_1_b.npz", "predictions_b1_1_c.npz", "predictions_index.json",
                "predictions_morphometry.json")
RECEIPT_SCHEMA = "tb_1_19_replay_v11_receipt_v1"
MAX_DASHBOARD_BYTES = 10 * 1024 * 1024
HEADER = "# Copyright (c) 2026 Okayama University\n# SPDX-License-Identifier: MIT\n"
# Written in two halves, so that this file does not hold the words it looks for.
PRIVATE_WORDS = ("DE" "C-", "CS" "P-", "JA" "D-", "LC" "MD", "member" "1", "member" "2", "work" "bench", "/mn" "t/",
                 "/ho" "me/")
PLACE = "oka" "yama"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _run(script: Path, *args, cwd=None) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(script), *[str(a) for a in args]], capture_output=True, text=True,
                          timeout=600, cwd=cwd)


def _amendment_source() -> Path:
    return next(REPO_ROOT / rel for rel in AMENDMENT_RELS if (REPO_ROOT / rel).is_file())


def _clean_clone(tmp_path: Path) -> Path:
    """A copy of the files the replay needs, as a clean public clone holds them: every file the frozen bundle pins,
    the compact re-read records, the weights manifest and the replay itself. The large per-tile prediction files
    are left out and the amendment sits under ``docs/protocols/``."""
    repo = tmp_path / "clone"
    bundle = _json(REPO_ROOT / FREEZE_REL)
    rels = [FREEZE_REL, PROVENANCE_REL, "src/mic_agent/__init__.py",
            bundle["split_1_19_v2"]["path"], bundle["v0_1_0_locked_summary"]["path"]]
    rels += [*KIT_FILES, *EXECUTION_LAYER]
    rels += [f"{REREAD_REL}/{name}" for name in COMPACT_REREAD]
    for group in ("code_hashes", "v0_1_0_library_hashes", "v0_1_0_evaluator_hashes"):
        rels += list(bundle[group])
    for rel in dict.fromkeys(rels):
        target = repo / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO_ROOT / rel, target)
    amendment = repo / AMENDMENT_RELS[1]
    amendment.parent.mkdir(parents=True)
    shutil.copyfile(_amendment_source(), amendment)
    _sync_provenance(repo)
    return repo


def _sync_provenance(repo: Path, change=None) -> dict:
    """Write ``release_kit_files`` of the copied record again from the files of ``repo`` (byte length and SHA-256,
    as the export gate records them), then apply ``change(record)``."""
    path = repo / PROVENANCE_REL
    record = _json(path)
    record["release_kit_files"] = {rel: {"bytes": (repo / rel).stat().st_size, "sha256": _sha256(repo / rel)}
                                   for rel in KIT_FILES}
    record["external_checkpoints"]["manifest_sha256"] = WEIGHTS_SHA256
    if change is not None:
        change(record)
    path.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    return record


def _load_replay_module():
    """The replay as a module, for the checks that the command line can no longer reach once a pin refuses first."""
    keep = sys.dont_write_bytecode
    spec = importlib.util.spec_from_file_location("tb_1_19_replay_v11_under_test", REPLAY)
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = keep
    return module


def _replay_clone(repo: Path, out: Path, *extra) -> subprocess.CompletedProcess:
    return _run(repo / REPLAY_REL, "--out", out, "--no-dashboard", "--json", *extra, cwd=repo.parent)


def _assert_refused(done: subprocess.CompletedProcess, out: Path, needle: str) -> None:
    assert done.returncode == 1, (done.returncode, done.stdout[-600:], done.stderr[-600:])
    assert "FAIL" in done.stderr and needle in done.stderr, done.stderr[-800:]
    report = json.loads(done.stdout)
    assert report["status"] == "FAIL" and report["schema"] == RECEIPT_SCHEMA and needle in report["error"]
    assert not (out / "v11_replay_receipt.json").exists()


# ================================================================ the replay on this checkout
def test_replay_end_to_end_on_this_checkout(tmp_path):
    out = tmp_path / "replay_v11"
    done = _run(REPLAY, "--out", out, "--json", cwd=tmp_path)
    assert done.returncode == 0, done.stderr[-4000:]
    receipt = _json(out / "v11_replay_receipt.json")
    assert json.loads(done.stdout) == receipt
    assert receipt["schema"] == RECEIPT_SCHEMA and receipt["status"] == "PASS" and receipt["version"] == "1.1.0"
    assert receipt["frozen_bundle_sha256"] == BUNDLE_SHA256 == _sha256(REPO_ROOT / FREEZE_REL)
    assert (receipt["verified_code_hashes"], receipt["verified_library_hashes"],
            receipt["verified_evaluator_hashes"], receipt["verified_pins"]) == (13, 23, 1, 3)
    assert receipt["protocol_amendment_3c_path"] in AMENDMENT_RELS
    assert receipt["verified_checkpoint_records"] == 5 and receipt["checkpoints_total_bytes"] == 66237432
    assert receipt["weights_in_git"] is False and receipt["weights_license"] == "MIT"
    assert receipt["weights_manifest_path"] == WEIGHTS_REL and receipt["weights_manifest_sha256"] == WEIGHTS_SHA256
    assert receipt["weights_root_copy_verified"] is (REPO_ROOT / "weights_manifest_v11.json").is_file()
    assert receipt["notes_addendum_sha256"] == ADDENDUM_SHA256
    assert receipt["portable_provenance_v11_present"] is True
    assert receipt["portable_provenance_v11_sha256"] == _sha256(REPO_ROOT / PROVENANCE_REL)
    assert receipt["verified_release_kit_files"] == 9 and receipt["verified_execution_layer_files"] == 5
    falsification = receipt["falsification"]
    assert falsification["status"] == "FALSIFICATION_BAR_MET" and falsification["primary_arm"] == "B1.1-C"
    assert falsification["maps_won"] == falsification["n_maps"] == 6
    assert round(falsification["pooled_bf1_5px"], 4) == 0.7623
    assert round(falsification["v0_1_0_pooled_bf1_5px"], 4) == 0.6867
    assert receipt["label"].startswith("prior_exposed_reread")
    assert receipt["sealed_test_touched"] is False and receipt["tune_touched"] is False
    assert receipt["predictions_persisted_before_reference_open"] is True
    assert receipt["notes_original_prefix_verified"] is True
    assert set(COMPACT_REREAD) - {"notes_addendum_sha256.json"} <= set(receipt["reread_files_verified"])
    assert sorted(receipt["reread_files_verified"] + receipt["reread_files_absent_format_checked"]) == sorted(
        set(COMPACT_REREAD) - {"notes_addendum_sha256.json"} | set(LARGE_REREAD))
    assert receipt["synthetic_bit_identical"] is True and receipt["synthetic_decoy_max_abs_diff"] == 0.0
    assert receipt["synthetic_decoy_variants"] == 3 and receipt["torch_imported"] is False
    assert isinstance(receipt["wall_seconds"], float) and 0.0 < receipt["wall_seconds"] < 120.0
    page = out / "review_v11.html"
    assert receipt["dashboard_built"] is True and page.is_file()
    assert receipt["dashboard_bytes"] == page.stat().st_size and 0 < page.stat().st_size < MAX_DASHBOARD_BYTES
    assert receipt["dashboard_sha256"] == _sha256(page)
    assert sorted(p.name for p in out.iterdir()) == ["review_v11.html", "v11_replay_receipt.json"]


def test_no_dashboard_synthetic_replay_is_deterministic(tmp_path):
    receipts = []
    for name in ("first", "second"):
        out = tmp_path / name
        done = _run(REPLAY, "--out", out, "--no-dashboard", cwd=tmp_path)
        assert done.returncode == 0, done.stderr[-4000:]
        assert done.stdout.startswith("OK: ") and "FALSIFICATION_BAR_MET" in done.stdout
        assert sorted(p.name for p in out.iterdir()) == ["v11_replay_receipt.json"]
        receipts.append(_json(out / "v11_replay_receipt.json"))
    first, second = ({k: v for k, v in r.items() if k != "wall_seconds"} for r in receipts)
    assert first == second
    assert first["dashboard_built"] is False and first["dashboard_bytes"] is None and first["dashboard_sha256"] is None
    assert len(first["synthetic_result_sha256"]) == 64 and first["synthetic_bit_identical"] is True
    assert first["synthetic_arm"] == "B1.1-C" and first["synthetic_thresholds"] == {"t_int": 0.5, "t_bnd": 0.35}
    assert first["synthetic_om_rows"] > 500 and first["synthetic_im_rows"] > 500
    assert first["synthetic_om_median_error_px"] < 1.5 and first["synthetic_im_median_error_px"] < 1.5


def test_bad_arguments_exit_with_2(tmp_path):
    assert _run(REPLAY, "--no-such-flag", cwd=tmp_path).returncode == 2
    empty = tmp_path / "empty"
    empty.mkdir()
    done = _run(REPLAY, "--repo-root", empty, "--out", tmp_path / "o", cwd=tmp_path)
    assert done.returncode == 2 and "ERROR" in done.stderr
    done = _run(REPLAY, "--results-root", tmp_path / "absent", "--out", tmp_path / "o", cwd=tmp_path)
    assert done.returncode == 2 and "ERROR" in done.stderr
    assert not (tmp_path / "o").exists()


# ================================================================ a clean clone, then one change at a time
def test_clean_clone_copy_passes_without_the_large_files(tmp_path):
    repo, out = _clean_clone(tmp_path), tmp_path / "out"
    done = _replay_clone(repo, out)
    assert done.returncode == 0, done.stderr[-4000:]
    receipt = _json(out / "v11_replay_receipt.json")
    assert receipt["status"] == "PASS" and receipt["protocol_amendment_3c_path"] == AMENDMENT_RELS[1]
    assert receipt["reread_files_absent_format_checked"] == sorted(LARGE_REREAD)
    assert receipt["verified_reread_files"] == 4 and receipt["portable_provenance_v11_present"] is True
    assert receipt["portable_provenance_v11_sha256"] == _sha256(repo / PROVENANCE_REL)
    assert receipt["verified_release_kit_files"] == 9 and receipt["verified_execution_layer_files"] == 5
    assert receipt["verified_excluded_large_files_present"] == 0 and receipt["verified_asset_pngs"] == 0
    assert receipt["verified_protocol_amendment_copies"] == 1          # the clone holds 3c only
    assert receipt["weights_manifest_path"] == WEIGHTS_REL and receipt["weights_root_copy_verified"] is False
    assert receipt["weights_manifest_sha256"] == WEIGHTS_SHA256 == _sha256(repo / WEIGHTS_REL)
    assert receipt["notes_addendum_sha256"] == ADDENDUM_SHA256 and receipt["torch_imported"] is False
    # The same tree through explicit roots, with the weights manifest at the repository root as well: the export-kit
    # copy stays the recorded one and the root copy is compared with it.
    shutil.copyfile(repo / WEIGHTS_REL, repo / "weights_manifest_v11.json")
    done = _run(REPLAY, "--repo-root", repo, "--results-root", repo / RESULTS, "--out", tmp_path / "out2",
                "--no-dashboard", "--json", cwd=tmp_path)
    assert done.returncode == 0, done.stderr[-4000:]
    second = json.loads(done.stdout)
    assert second["weights_manifest_path"] == WEIGHTS_REL and second["weights_root_copy_verified"] is True
    # A results folder outside the repository is named as such.
    moved = tmp_path / "results_elsewhere"
    shutil.copytree(repo / RESULTS, moved)
    done = _run(REPLAY, "--repo-root", repo, "--results-root", moved, "--out", tmp_path / "out3", "--no-dashboard",
                "--json", cwd=tmp_path)
    assert done.returncode == 0, done.stderr[-4000:]
    assert json.loads(done.stdout)["weights_manifest_path"] == \
        "<results-root>/2026-12-17-1-19-v11-export-kit/weights_manifest_v11.json"
    # Reference figures, when a clone ships them, must be real PNG files.
    assets = repo / "docs" / "assets"
    assets.mkdir(parents=True)
    (assets / "figure.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 16)
    done = _replay_clone(repo, out)
    assert done.returncode == 0 and json.loads(done.stdout)["verified_asset_pngs"] == 1
    (assets / "empty.png").write_bytes(b"")
    _assert_refused(_replay_clone(repo, out), out, "docs/assets/empty.png")              # the earlier PASS is removed


# ================================================================ the mandatory release record
def test_replay_refuses_a_missing_or_empty_release_record(tmp_path):
    repo, out = _clean_clone(tmp_path), tmp_path / "out"
    assert _replay_clone(repo, out).returncode == 0
    record = repo / PROVENANCE_REL
    kept = record.read_bytes()
    record.unlink()
    _assert_refused(_replay_clone(repo, out), out, "portable_provenance_v11.json is missing")
    record.write_text("{}", encoding="utf-8")
    _assert_refused(_replay_clone(repo, out), out, "portable_provenance_v11.json: the mandatory field 'schema'")
    record.write_text("[]", encoding="utf-8")
    _assert_refused(_replay_clone(repo, out), out, "portable_provenance_v11.json: not a JSON object")
    record.unlink()
    elsewhere = tmp_path / "record_elsewhere.json"
    elsewhere.write_bytes(kept)
    try:
        os.symlink(elsewhere, record)
    except (OSError, NotImplementedError):
        return
    _assert_refused(_replay_clone(repo, out), out, "portable_provenance_v11.json is a symbolic link")


def _drop(*keys):
    def change(record):
        node = record
        for key in keys[:-1]:
            node = node[key]
        del node[keys[-1]]
    return change


def _put(value, *keys):
    def change(record):
        node = record
        for key in keys[:-1]:
            node = node[key]
        node[keys[-1]] = value
    return change


def _drop_all(*keys):
    def change(record):
        for key in keys:
            del record[key]
    return change


_REREAD_FILE = f"{REREAD_REL}/predictions_index.json"
_CODE_FILE = "src/mic_agent/tilebac_1_19/geometry_b1_1.py"
RECORD_CHANGES = {
    "no_schema": (_drop("schema"), "the mandatory field 'schema'"),
    "other_schema": (_put("tb_1_19_portable_provenance_v1", "schema"), "schema is not"),
    "other_version": (_put("1.0.0", "version"), "version is not"),
    "other_label": (_put("held_out", "label"), "label is not"),
    "no_bundle_digest": (_drop("frozen_bundle_sha256"), "the mandatory field 'frozen_bundle_sha256'"),
    "other_bundle_digest": (_put("0" * 64, "frozen_bundle_sha256"), "frozen_bundle_sha256 is not"),
    "other_bundle_path": (_put(FREEZE_REL + "x", "frozen_bundle_path"), "frozen_bundle_path is not"),
    "code_hash": (_put("0" * 64, "frozen_v1_1_0_code_hashes", _CODE_FILE), "frozen_v1_1_0_code_hashes differs"),
    "no_library_hashes": (_drop("v0_1_0_library_hashes"), "the mandatory field 'v0_1_0_library_hashes'"),
    "evaluator_hash": (_put({}, "v0_1_0_evaluator_hashes"), "v0_1_0_evaluator_hashes differs"),
    "result_pin": (_put("0" * 64, "result_pins", "split_1_19_v2", "sha256"), "result_pins differs"),
    "execution_layer_digest": (_put("0" * 64, "v0_1_0_execution_layer_5_at_4d57361", EXECUTION_LAYER[2]),
                               "locked_runner.py: SHA-256"),
    "execution_layer_short": (_drop("v0_1_0_execution_layer_5_at_4d57361", EXECUTION_LAYER[4]),
                              "exactly the 5 execution-layer files"),
    "checkpoints_n_files": (_put(4, "external_checkpoints", "n_files"), "external_checkpoints.n_files"),
    "checkpoints_total": (_put(1, "external_checkpoints", "total_bytes"), "external_checkpoints.total_bytes"),
    "checkpoints_in_git": (_put(True, "external_checkpoints", "in_git"), "external_checkpoints.in_git"),
    "checkpoints_license": (_put("Apache-2.0", "external_checkpoints", "license"), "external_checkpoints.license"),
    "checkpoints_no_manifest_digest": (_drop("external_checkpoints", "manifest_sha256"),
                                       "the mandatory field 'manifest_sha256'"),
    "checkpoints_manifest_digest": (_put("0" * 64, "external_checkpoints", "manifest_sha256"),
                                    "external_checkpoints.manifest_sha256"),
    "checkpoint_digest": (_put("0" * 64, "external_checkpoints", "files", 1, "sha256"),
                          "external checkpoint of fold 1"),
    "checkpoint_size": (_put(1, "external_checkpoints", "files", 4, "bytes"), "external checkpoint of fold 4"),
    "reread_summary_digest": (_put("0" * 64, "locked_reread", "summary_sha256"), "locked_reread.summary_sha256"),
    "reread_no_coverage": (_drop("locked_reread", "coverage"), "locked_reread lacks ['coverage']"),
    "reread_no_summary_digest": (_drop("locked_reread", "summary_sha256"), "locked_reread lacks ['summary_sha256']"),
    "reread_maps_won": (_put(5, "locked_reread", "maps_won"), "locked_reread.maps_won"),
    "reread_status": (_put("FALSIFICATION_BAR_NOT_MET", "locked_reread", "status"), "locked_reread.status"),
    "reread_pooled": (_put(0.9, "locked_reread", "pooled_bf1_5px"), "locked_reread.pooled_bf1_5px"),
    "reread_old_coverage": (_put(0.1, "locked_reread", "v0_1_0_coverage"), "locked_reread.v0_1_0_coverage"),
    "reread_strict": (_put(0.9, "locked_reread", "strict_pointwise_bf1_5px"),
                      "locked_reread.strict_pointwise_bf1_5px"),
    "reread_split": (_put("sealed_test", "locked_reread", "split"), "locked_reread.split"),
    "excluded_short": (_drop("excluded_large_files", _REREAD_FILE), "excluded_large_files lacks"),
    "excluded_digest": (_put("0" * 64, "excluded_large_files", _REREAD_FILE, "sha256"),
                        "predictions_index.json differs from notes_addendum_sha256.json"),
    "excluded_no_size": (_drop("excluded_large_files", _REREAD_FILE, "bytes"), "lacks a positive byte length"),
    "amendment_short": (_drop("protocol_amendments", "protocol_amendment_3a"), "protocol_amendments does not name"),
    "amendment_3c_digest": (_put("0" * 64, "protocol_amendments", "protocol_amendment_3c", "public_sha256"),
                            AMENDMENT_NAME),
    "amendment_3c_original": (_put("0" * 64, "protocol_amendments", "protocol_amendment_3c", "original_sha256"),
                              "protocol_amendments.protocol_amendment_3c is not the pinned"),
    "amendment_3_no_digest": (_drop("protocol_amendments", "protocol_amendment_3", "public_sha256"),
                              "protocol_amendments.protocol_amendment_3 lacks"),
    "kit_no_table": (_drop("release_kit_files"), "the mandatory field 'release_kit_files'"),
    "kit_short": (_drop("release_kit_files", "tests/test_1_19_v11_weights.py"), "release_kit_files lacks"),
    "kit_digest": (_put("0" * 64, "release_kit_files", "scripts/fetch_v11_weights.py", "sha256"),
                   "scripts/fetch_v11_weights.py: SHA-256"),
    "kit_size": (_put(7, "release_kit_files", "tests/test_1_19_v11.py", "bytes"), "tests/test_1_19_v11.py: "),
    "kit_no_size": (_drop("release_kit_files", DASHBOARD_REL, "bytes"), "lacks a positive byte length"),
    "kit_replay_digest": (_put("0" * 64, "release_kit_files", REPLAY_REL, "sha256"), f"{REPLAY_REL}: SHA-256"),
    # The five statements of the record: none may be absent, alone or together, and none may say something else.
    **{f"no_{key}": (_drop(key), f"the mandatory field {key!r}") for key in STATEMENT_KEYS},
    "no_statement_at_all": (_drop_all(*STATEMENT_KEYS), "the mandatory field 'dated'"),
    "other_dated": (_put("2026-12-18", "dated"), "dated is not '2026-12-17'"),
    "anchors_empty": (_put({}, "git_anchors"), "git_anchors is not a non-empty object"),
    "anchor_reread": (_put("deadbee", "git_anchors", "v1_1_0_locked_reread_record"),
                      "git_anchors.v1_1_0_locked_reread_record is not '44d3022'"),
    "anchor_short": (_drop("git_anchors", "v0_1_0_release_kit"), "git_anchors does not hold exactly the keys"),
    "anchor_extra": (_put("0000000", "git_anchors", "another"), "git_anchors does not hold exactly the keys"),
    "anchor_no_note": (_put("", "git_anchors", "note"), "git_anchors.note is not a non-empty string"),
    "init_other_file": (_put({"pre_commit": "4d57361"}, "v0_1_0_library_init_update", "src/mic_agent/__init__.py"),
                        "v0_1_0_library_init_update does not hold exactly the one entry"),
    "init_pre_digest": (_put("0" * 64, "v0_1_0_library_init_update", INIT_REL, "pre_sha256"), "pre_sha256 is not"),
    "init_pre_commit": (_put("c113f66", "v0_1_0_library_init_update", INIT_REL, "pre_commit"),
                        "pre_commit is not '4d57361'"),
    "init_post_digest": (_put("0" * 64, "v0_1_0_library_init_update", INIT_REL, "post_sha256"),
                         "post_sha256 is not"),
    "init_no_reason": (_drop("v0_1_0_library_init_update", INIT_REL, "reason"),
                       "does not hold exactly the keys"),
    "torch_declared": (_put(True, "optional_torch", "declared_in_optional_dependencies"),
                       "optional_torch.declared_in_optional_dependencies is not False"),
    "torch_licences": (_put(["MIT"], "optional_torch", "licences_in_wheels"),
                       "optional_torch.licences_in_wheels is not"),
    "torch_no_reason": (_put(7, "optional_torch", "reason"), "optional_torch.reason is not a non-empty string"),
    "torch_no_purpose": (_drop("optional_torch", "needed_for"), "optional_torch does not hold exactly the keys"),
    "sealed_included": (_put(False, "sealed_test", "sealed_test_excluded"),
                        "sealed_test.sealed_test_excluded is not True"),
    "sealed_a1_pass": (_put("PASS", "sealed_test", "a1_registration_status"),
                       "sealed_test.a1_registration_status is not 'KILL'"),
    "sealed_touched": (_put(True, "sealed_test", "sealed_test_touched"),
                       "sealed_test.sealed_test_touched is not False"),
    "sealed_l2_met": (_put(True, "sealed_test", "level_l2_met"), "sealed_test.level_l2_met is not False"),
    "sealed_touched_as_0": (_put(0, "sealed_test", "sealed_test_touched"),
                            "sealed_test.sealed_test_touched is not False"),
    "sealed_statement": (_put("A1 = PASS", "sealed_test", "statement"), "sealed_test.statement is not"),
    "sealed_short": (_drop("sealed_test", "level_l2_met"), "sealed_test does not hold exactly the keys"),
}


@pytest.mark.parametrize("case", sorted(RECORD_CHANGES))
def test_replay_fails_closed_on_one_change_of_the_release_record(tmp_path, case):
    repo, out = _clean_clone(tmp_path), tmp_path / "out"
    change, needle = RECORD_CHANGES[case]
    _sync_provenance(repo, change)
    _assert_refused(_replay_clone(repo, out), out, needle)


def _kit_file_changed(repo: Path) -> str:
    path = repo / "tests/test_1_19_dashboard_v11.py"
    path.write_bytes(path.read_bytes().replace(b"Copyright", b"Copyleft!", 1))            # the same byte length
    return "tests/test_1_19_dashboard_v11.py: SHA-256"


def _kit_file_removed(repo: Path) -> str:
    (repo / "scripts/fetch_v11_weights.py").unlink()
    return "scripts/fetch_v11_weights.py is recorded but missing"


def _execution_layer_changed(repo: Path) -> str:
    path = repo / EXECUTION_LAYER[3]
    path.write_bytes(path.read_bytes() + b"\n")
    return "locked_outputs.py: SHA-256"


def _excluded_file_wrong(repo: Path) -> str:
    target = repo / RESULTS / "2026-12-17-1-19-v11-b1-1" / "autonomous_morphometry.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("{}\n", encoding="utf-8")
    return "autonomous_morphometry.json: 3 bytes on disk"


def _other_amendment_wrong(repo: Path) -> str:
    (repo / "docs/protocols/protocol_amendment_3b_b1_1_2026_12_17.md").write_text("changed\n", encoding="utf-8")
    return "docs/protocols/protocol_amendment_3b_b1_1_2026_12_17.md: "


@pytest.mark.parametrize("change", [_kit_file_changed, _kit_file_removed, _execution_layer_changed,
                                    _excluded_file_wrong, _other_amendment_wrong],
                         ids=lambda f: f.__name__.lstrip("_"))
def test_replay_measures_every_recorded_file_again(tmp_path, change):
    repo, out = _clean_clone(tmp_path), tmp_path / "out"
    needle = change(repo)
    _assert_refused(_replay_clone(repo, out), out, needle)


def test_a_changed_explorer_script_is_refused_before_it_is_loaded(tmp_path):
    """The record is checked in step 1; the explorer script is loaded in step 3. A changed script must therefore be
    refused while it is still plain bytes: the marker file it would write on import never appears."""
    out = tmp_path / "out"
    for idx, same_length in enumerate((False, True)):
        repo = _clean_clone(tmp_path / f"case_{idx}")
        marker = tmp_path / f"marker_{idx}.txt"
        script = repo / DASHBOARD_REL
        text = script.read_text(encoding="utf-8")
        payload = f"\nopen({str(marker)!r}, 'w').write('loaded')\n"
        if same_length:                                  # the payload replaces the same number of bytes
            changed = text[:len(HEADER)] + payload + text[len(HEADER) + len(payload):]
            needle = f"{DASHBOARD_REL}: SHA-256"
        else:
            changed, needle = text + payload, f"{DASHBOARD_REL}: {len((text + payload).encode('utf-8'))} bytes"
        script.write_text(changed, encoding="utf-8")
        assert (len(changed.encode("utf-8")) == len(text.encode("utf-8"))) is same_length
        done = _run(repo / REPLAY_REL, "--out", out, "--json", cwd=tmp_path)           # with the explorer step
        _assert_refused(done, out, needle)
        assert not marker.exists() and not (out / "review_v11.html").exists()


def _import_marker(marker: Path) -> str:
    return f"\nopen({str(marker)!r}, 'w').write('loaded')\n"


def _change_with_record(repo: Path, rel: str, payload: str) -> None:
    """Change the script ``rel`` (the payload goes right after the licence header, so it would run first on import)
    and write its new byte length and SHA-256 into the record: both sides of the pair agree again."""
    script = repo / rel
    text = script.read_text(encoding="utf-8")
    head = text.index(HEADER) + len(HEADER)
    script.write_text(text[:head] + payload + text[head:], encoding="utf-8")
    record = _sync_provenance(repo)
    assert record["release_kit_files"][rel] == {"bytes": script.stat().st_size, "sha256": _sha256(script)}


def test_an_explorer_script_changed_together_with_the_record_is_refused_unloaded(tmp_path):
    """The record and the explorer script are changed as a pair, so every length and digest of the record matches
    the files. The digest pinned in the replay is the one thing left, and it refuses before the script is loaded."""
    replay = _load_replay_module()
    repo, out, marker = _clean_clone(tmp_path), tmp_path / "out", tmp_path / "marker.txt"
    _change_with_record(repo, DASHBOARD_REL, _import_marker(marker))
    assert _sha256(repo / DASHBOARD_REL) != replay.DASHBOARD_SCRIPT_SHA256
    needle = f"release_kit_files does not record {DASHBOARD_REL} at the pinned SHA-256 {replay.DASHBOARD_SCRIPT_SHA256}"
    for extra in ((), ("--no-dashboard",)):              # with the explorer step, then without it
        done = _run(repo / REPLAY_REL, "--out", out, "--json", *extra, cwd=tmp_path)
        _assert_refused(done, out, needle)
        assert not marker.exists() and not (out / "review_v11.html").exists()
    # The record names the pinned digest again while the file stays changed: the file itself is refused.
    _sync_provenance(repo, _put(replay.DASHBOARD_SCRIPT_SHA256, "release_kit_files", DASHBOARD_REL, "sha256"))
    _assert_refused(_run(repo / REPLAY_REL, "--out", out, "--json", cwd=tmp_path), out, f"{DASHBOARD_REL}: SHA-256")
    assert not marker.exists()
    # The explorer step holds the same pins on its own, right before it loads the script.
    for with_changed_record in (True, False):
        pin = None if with_changed_record else _put(replay.DASHBOARD_SCRIPT_SHA256, "release_kit_files",
                                                    DASHBOARD_REL, "sha256")
        _sync_provenance(repo, pin)
        out.mkdir(exist_ok=True)
        with pytest.raises(replay.ReplayError) as refused:
            replay.check_dashboard(repo, repo / RESULTS, out, False)
        assert (needle if with_changed_record else f"{DASHBOARD_REL}: SHA-256") in str(refused.value)
        assert not marker.exists() and not (out / "review_v11.html").exists()


def test_a_fetch_script_changed_together_with_the_record_is_refused(tmp_path):
    replay = _load_replay_module()
    repo, out, marker = _clean_clone(tmp_path), tmp_path / "out", tmp_path / "marker.txt"
    _change_with_record(repo, FETCH_REL, _import_marker(marker))
    assert _sha256(repo / FETCH_REL) != replay.FETCH_SCRIPT_SHA256
    needle = f"release_kit_files does not record {FETCH_REL} at the pinned SHA-256 {replay.FETCH_SCRIPT_SHA256}"
    _assert_refused(_replay_clone(repo, out), out, needle)
    _assert_refused(_run(repo / REPLAY_REL, "--out", out, "--json", cwd=tmp_path), out, needle)
    assert not marker.exists() and not (out / "review_v11.html").exists()
    out.mkdir(exist_ok=True)
    with pytest.raises(replay.ReplayError) as refused:                       # the explorer step, on its own
        replay.check_dashboard(repo, repo / RESULTS, out, False)
    assert needle in str(refused.value) and not (out / "review_v11.html").exists()
    _sync_provenance(repo, _put(replay.FETCH_SCRIPT_SHA256, "release_kit_files", FETCH_REL, "sha256"))
    _assert_refused(_replay_clone(repo, out), out, f"{FETCH_REL}: SHA-256")


# ================================================================ the two copies of the weights manifest
def _altered_weights(repo: Path) -> bytes:
    doc = _json(repo / WEIGHTS_REL)
    doc["release_url_base"] = "https://example.com/other"
    return (json.dumps(doc, indent=1) + "\n").encode("utf-8")


def test_replay_refuses_a_changed_weights_manifest_in_either_place(tmp_path):
    kit_label, out = "2026-12-17-1-19-v11-export-kit/weights_manifest_v11.json", tmp_path / "out"

    def error_of(repo: Path) -> str:
        done = _replay_clone(repo, out)
        assert done.returncode == 1 and not (out / "v11_replay_receipt.json").exists(), done.stdout[-600:]
        return json.loads(done.stdout)["error"]

    # 1. Only the export-kit copy exists and it is changed.
    repo = _clean_clone(tmp_path / "a")
    (repo / WEIGHTS_REL).write_bytes(_altered_weights(repo))
    assert error_of(repo).startswith(f"{kit_label}: SHA-256")
    # 2. The export-kit copy is changed; the root copy still holds the shipped bytes.
    repo = _clean_clone(tmp_path / "b")
    shutil.copyfile(repo / WEIGHTS_REL, repo / "weights_manifest_v11.json")
    (repo / WEIGHTS_REL).write_bytes(_altered_weights(repo))
    assert error_of(repo).startswith(f"{kit_label}: SHA-256")
    # 3. The root copy is changed; the export-kit copy still holds the shipped bytes.
    repo = _clean_clone(tmp_path / "c")
    (repo / "weights_manifest_v11.json").write_bytes(_altered_weights(repo))
    assert error_of(repo).startswith("weights_manifest_v11.json: SHA-256")
    # 4. Both copies are changed in the same way, and the record follows them.
    repo = _clean_clone(tmp_path / "d")
    blob = _altered_weights(repo)
    (repo / WEIGHTS_REL).write_bytes(blob)
    (repo / "weights_manifest_v11.json").write_bytes(blob)
    _sync_provenance(repo, _put(hashlib.sha256(blob).hexdigest(), "external_checkpoints", "manifest_sha256"))
    assert error_of(repo).startswith(f"{kit_label}: SHA-256")
    # 5. The export-kit copy is absent: the root copy alone is not accepted.
    repo = _clean_clone(tmp_path / "e")
    shutil.move(str(repo / WEIGHTS_REL), str(repo / "weights_manifest_v11.json"))
    assert error_of(repo).startswith(f"{kit_label} is missing")
    # 6. A root copy that is a symbolic link, even to the shipped bytes.
    repo = _clean_clone(tmp_path / "f")
    try:
        os.symlink(repo / WEIGHTS_REL, repo / "weights_manifest_v11.json")
    except (OSError, NotImplementedError):
        return
    assert error_of(repo).startswith("weights_manifest_v11.json is pinned but missing")


def test_pinned_digests_equal_the_committed_files():
    replay = _load_replay_module()
    assert replay.ADDENDUM_SHA256 == ADDENDUM_SHA256 == _sha256(REPO_ROOT / REREAD_REL / "notes_addendum_sha256.json")
    assert replay.WEIGHTS_MANIFEST_SHA256 == WEIGHTS_SHA256 == _sha256(REPO_ROOT / WEIGHTS_REL)
    assert replay.BUNDLE_SHA256 == BUNDLE_SHA256 == _sha256(REPO_ROOT / FREEZE_REL)
    assert replay.MAX_DASHBOARD_BYTES == MAX_DASHBOARD_BYTES == 10_485_760
    # The two release scripts pinned by the replay. Neither of them holds the digest of the replay, so no cycle.
    assert replay.DASHBOARD_SCRIPT_SHA256 == _sha256(REPO_ROOT / DASHBOARD_REL)
    assert replay.FETCH_SCRIPT_SHA256 == _sha256(REPO_ROOT / FETCH_REL)
    assert dict(replay.PINNED_SCRIPTS) == {Path(DASHBOARD_REL).name: replay.DASHBOARD_SCRIPT_SHA256,
                                           Path(FETCH_REL).name: replay.FETCH_SCRIPT_SHA256}
    for rel in (DASHBOARD_REL, FETCH_REL):
        assert _sha256(REPLAY) not in (REPO_ROOT / rel).read_text(encoding="utf-8"), rel
    assert tuple(replay.RELEASE_KIT_FILES) == KIT_FILES and tuple(replay.EXECUTION_LAYER) == EXECUTION_LAYER
    assert len(replay.EXCLUDED_LARGE_FILES) == 10 and len(replay.PROTOCOL_AMENDMENTS) == 4
    # The record lists this script, so the script must not pin the record: that would be a hash cycle.
    record = _json(REPO_ROOT / PROVENANCE_REL)
    assert REPLAY_REL in record["release_kit_files"]
    assert _sha256(REPO_ROOT / PROVENANCE_REL) not in REPLAY.read_text(encoding="utf-8")
    assert sorted(record["excluded_large_files"]) == sorted(replay.EXCLUDED_LARGE_FILES)
    assert sorted(record["protocol_amendments"]) == sorted(replay.PROTOCOL_AMENDMENTS)
    assert sorted(record["locked_reread"]) == sorted(replay.LOCKED_REREAD_KEYS)
    assert record["dated"] == replay.RECORD_DATED and record["sealed_test"] == replay.SEALED_TEST
    assert {k: v for k, v in record["git_anchors"].items() if k != "note"} == replay.GIT_ANCHORS
    assert list(record["v0_1_0_library_init_update"]) == [replay.INIT_REL] == [INIT_REL]
    assert record["optional_torch"]["licences_in_wheels"] == replay.TORCH_WHEEL_LICENCES


def test_checks_behind_the_pins_still_hold(tmp_path, monkeypatch):
    """A pinned SHA-256 refuses a changed addendum or weights manifest first. The checks behind it stay in place;
    here each one is reached by moving the pin onto the changed file."""
    replay = _load_replay_module()
    for idx, (change, pin, needle) in enumerate((
            (_tamper_notes_prefix, "ADDENDUM_SHA256", f"the first {ORIGINAL_NOTES_BYTES} bytes"),
            (_tamper_weights, "WEIGHTS_MANIFEST_SHA256", "checkpoint of fold 3"),
            (_weights_in_git, "WEIGHTS_MANIFEST_SHA256", "in_git is not False"))):
        repo = _clean_clone(tmp_path / f"case_{idx}")
        results = repo / RESULTS
        bundle, _ = replay.check_bundle(repo, results)
        replay.check_locked_reread(repo, results, bundle)                    # the untouched copy passes
        change(repo)
        changed = repo / (WEIGHTS_REL if pin.startswith("WEIGHTS") else f"{REREAD_REL}/notes_addendum_sha256.json")
        with pytest.raises(replay.ReplayError, match="SHA-256"):
            replay.check_locked_reread(repo, results, bundle)
        monkeypatch.setattr(replay, pin, _sha256(changed))
        with pytest.raises(replay.ReplayError) as refused:
            replay.check_locked_reread(repo, results, bundle)
        assert needle in str(refused.value), str(refused.value)
        monkeypatch.undo()


def test_torch_is_checked_after_the_explorer_step(tmp_path, monkeypatch):
    replay = _load_replay_module()
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    monkeypatch.setattr(replay, "check_bundle", lambda repo, results: ({}, {"frozen_bundle_sha256": BUNDLE_SHA256}))
    monkeypatch.setattr(replay, "check_locked_reread", lambda repo, results, bundle: {})
    monkeypatch.setattr(replay, "check_synthetic", lambda repo, bundle: {"torch_imported": False})
    skipped = {"dashboard_built": False, "dashboard_bytes": None, "dashboard_sha256": None}

    def quiet(repo, results, out, skip):
        return dict(skipped)

    def noisy(repo, results, out, skip):
        monkeypatch.setitem(sys.modules, "torch", object())                  # what a stray import would leave
        return dict(skipped)

    monkeypatch.setattr(replay, "check_dashboard", quiet)
    receipt = replay.run(tmp_path, tmp_path, tmp_path / "quiet", True)
    assert receipt["torch_imported"] is False and (tmp_path / "quiet" / "v11_replay_receipt.json").is_file()
    monkeypatch.setattr(replay, "check_dashboard", noisy)
    with pytest.raises(replay.ReplayError, match="imported torch"):
        replay.run(tmp_path, tmp_path, tmp_path / "noisy", True)
    assert not (tmp_path / "noisy" / "v11_replay_receipt.json").exists()
    # A process that already held the module before the replay began is not blamed for it.
    receipt = replay.run(tmp_path, tmp_path, tmp_path / "held", True)
    assert receipt["torch_imported"] is True


def _tamper_bundle(repo: Path) -> str:
    path = repo / FREEZE_REL
    path.write_bytes(path.read_bytes() + b"\n")
    return "frozen_bundle.json: SHA-256"


def _tamper_summary(repo: Path) -> str:
    path = repo / REREAD_REL / "locked_reread_summary.json"
    text = path.read_text(encoding="utf-8")
    assert text.count('"maps_won": 6') == 1
    path.write_text(text.replace('"maps_won": 6', '"maps_won": 5'), encoding="utf-8")
    return "locked_reread_summary.json: SHA-256"


def _tamper_notes_prefix(repo: Path) -> str:
    """One byte of the original notes changes, and the addendum is rewritten to match the new final file. The pinned
    SHA-256 of the addendum refuses that; ``test_checks_behind_the_pins_still_hold`` reaches the check of the first
    2959 bytes behind it."""
    path = repo / REREAD_REL / "NOTES.md"
    data = bytearray(path.read_bytes())
    assert hashlib.sha256(bytes(data[:ORIGINAL_NOTES_BYTES])).hexdigest() == ORIGINAL_NOTES_SHA256
    data[100] = ord("#") if data[100] != ord("#") else ord("*")
    path.write_bytes(bytes(data))
    addendum_path = repo / REREAD_REL / "notes_addendum_sha256.json"
    addendum = _json(addendum_path)
    addendum["final_notes_sha256"] = hashlib.sha256(bytes(data)).hexdigest()
    addendum_path.write_text(json.dumps(addendum, indent=2) + "\n", encoding="utf-8")
    return "notes_addendum_sha256.json: SHA-256"


def _tamper_notes_tail(repo: Path) -> str:
    path = repo / REREAD_REL / "NOTES.md"
    path.write_bytes(path.read_bytes() + b"one more line\n")
    return "final_notes_sha256"


def _tamper_code(repo: Path) -> str:
    path = repo / "src/mic_agent/tilebac_1_19/geometry_b1_1.py"
    path.write_text(path.read_text(encoding="utf-8") + "\n# changed\n", encoding="utf-8")
    return "geometry_b1_1.py: SHA-256"


def _remove_library_file(repo: Path) -> str:
    (repo / "src/mic_agent/tilebac_1_19/glrt.py").unlink()
    return "glrt.py is pinned but missing"


def _tamper_amendment(repo: Path) -> str:
    path = repo / AMENDMENT_RELS[1]
    path.write_bytes(path.read_bytes() + b"\n")
    return f"{AMENDMENT_NAME}: SHA-256"


def _remove_amendment(repo: Path) -> str:
    (repo / AMENDMENT_RELS[1]).unlink()
    return f"{AMENDMENT_NAME} is missing"


def _tamper_weights(repo: Path) -> str:
    path = repo / WEIGHTS_REL
    doc = _json(path)
    doc["checkpoints"][3]["sha256"] = doc["checkpoints"][2]["sha256"]
    path.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    return "2026-12-17-1-19-v11-export-kit/weights_manifest_v11.json: SHA-256"


def _weights_in_git(repo: Path) -> str:
    path = repo / WEIGHTS_REL
    doc = _json(path)
    doc["in_git"] = True
    path.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    return "2026-12-17-1-19-v11-export-kit/weights_manifest_v11.json: SHA-256"


def _remove_weights(repo: Path) -> str:
    (repo / WEIGHTS_REL).unlink()
    return "2026-12-17-1-19-v11-export-kit/weights_manifest_v11.json is missing"


def _wrong_large_file(repo: Path) -> str:
    (repo / REREAD_REL / "predictions_index.json").write_text("{}\n", encoding="utf-8")
    return "predictions_index.json: SHA-256"


def _non_finite_addendum(repo: Path) -> str:
    path = repo / REREAD_REL / "notes_addendum_sha256.json"
    text = path.read_text(encoding="utf-8")
    assert '"final_notes_bytes": 10589' in text
    path.write_text(text.replace('"final_notes_bytes": 10589', '"final_notes_bytes": NaN'), encoding="utf-8")
    return "notes_addendum_sha256.json: SHA-256"


def _tamper_addendum(repo: Path) -> str:
    """A digest of a file that a clone leaves out is changed; nothing but the pin of the addendum can see that."""
    path = repo / REREAD_REL / "notes_addendum_sha256.json"
    addendum = _json(path)
    addendum["unchanged_files_sha256"]["predictions_b1_1_c.npz"] = "0" * 64
    path.write_text(json.dumps(addendum, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return "notes_addendum_sha256.json: SHA-256"


def _remove_addendum(repo: Path) -> str:
    (repo / REREAD_REL / "notes_addendum_sha256.json").unlink()
    return "notes_addendum_sha256.json is pinned but missing"


@pytest.mark.parametrize("change", [
    _tamper_bundle, _tamper_summary, _tamper_notes_prefix, _tamper_notes_tail, _tamper_code, _remove_library_file,
    _tamper_amendment, _remove_amendment, _tamper_weights, _weights_in_git, _remove_weights, _wrong_large_file,
    _non_finite_addendum, _tamper_addendum, _remove_addendum], ids=lambda f: f.__name__.lstrip("_"))
def test_replay_fails_closed_on_one_change(tmp_path, change):
    repo, out = _clean_clone(tmp_path), tmp_path / "out"
    needle = change(repo)
    _assert_refused(_replay_clone(repo, out), out, needle)


# ================================================================ static checks of the new files
def test_new_python_files_carry_the_header_and_no_private_word():
    for rel in (REPLAY_REL, TEST_REL):
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert text.replace("#!/usr/bin/env python3\n", "", 1).startswith(HEADER), rel
        assert [w for w in PRIVATE_WORDS if w in text] == [], rel
        assert PLACE not in text.replace("Okayama University", "").lower(), rel
        assert max(len(row) for row in text.splitlines()) <= 120, rel
    tree = ast.parse(REPLAY.read_text(encoding="utf-8"))
    imported, called = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            imported.add((node.module or "").split(".")[0])
        elif isinstance(node, ast.Call):
            called.add(node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", ""))
    assert "torch" not in imported and imported <= {
        "__future__", "argparse", "contextlib", "hashlib", "importlib", "io", "json", "os", "sys", "time", "pathlib",
        "numpy", "scipy", "mic_agent"}, imported
    assert not called & {"import_module", "__import__"}


def test_public_export_scans_are_clean():
    if public_export is None:
        pytest.skip("mic_agent.public_export is not part of this checkout")
    for rel in (REPLAY_REL, TEST_REL):
        out = {"findings": [], "warnings": []}
        public_export._scan_content(rel, (REPO_ROOT / rel).read_bytes(), out)
        assert out["findings"] == [], rel
    out = {"findings": [], "warnings": []}
    public_export._check_python(REPO_ROOT, [REPLAY_REL, TEST_REL], out)
    assert out["findings"] == []


# ================================================================ the release manifest (development checkout only)
def test_release_manifest_lists_existing_files_only():
    if not (REPO_ROOT / MANIFEST_REL).is_file():
        pytest.skip("the release manifest is not part of a public clone")
    manifest, old = _json(REPO_ROOT / MANIFEST_REL), _json(REPO_ROOT / V0_MANIFEST_REL)
    extra = manifest["extra_copied"]
    assert manifest["version"] == "1.1.0" and manifest["challenge_id"] == "1.19"
    assert manifest["base_modules"] == old["base_modules"] and len(manifest["base_modules"]) == 20
    assert extra[:84] == old["extra_copied"] and len(extra) == len(set(extra)) == 140
    assert [rel for rel in extra + manifest["base_modules"] if not (REPO_ROOT / rel).is_file()] == []
    assert not any("*" in rel or rel.endswith(".npz") for rel in extra)
    new_results = [rel for rel in extra if rel.startswith(f"{RESULTS}/2026-12-17-1-19-v11-")]
    assert len(new_results) == 35 and WEIGHTS_REL in new_results and FREEZE_REL in new_results
    assert f"{RESULTS}/2026-12-17-1-19-v11-export-kit/portable_provenance_v11.json" in new_results
    assert {Path(rel).name for rel in new_results} & {
        "autonomous_morphometry.json", "autonomous_contours_index.json", "predictions_morphometry.json",
        "predictions_index.json", "v11_export_receipt.json"} == set()
    assert {f"{REREAD_REL}/{name}" for name in COMPACT_REREAD} <= set(new_results)
    bundle = _json(REPO_ROOT / FREEZE_REL)
    pinned = [rel for group in ("code_hashes", "v0_1_0_library_hashes", "v0_1_0_evaluator_hashes")
              for rel in bundle[group]]
    assert set(pinned) <= set(extra) and len(pinned) == 37
    for rel in (REPLAY_REL, TEST_REL, "scripts/fetch_v11_weights.py", "scripts/tb_1_19_dashboard_v11_release.py"):
        assert rel in extra, rel
    assert "scripts/tb_1_19_v11_export_kit.py" not in extra
    assert manifest["dependencies"] == ["numpy", "scipy", "matplotlib", "jsonschema", "pyyaml"]
    assert manifest["optional_dependencies"] == {"test": ["pytest"]}
    assert manifest["python_smoke_cmd"].endswith("python scripts/tb_1_19_replay_v11.py --out runs/replay_v11")
    assert manifest["include_fetch_artifacts"] is False and manifest["github_topics"] == old["github_topics"]
    assert "\n" not in manifest["description"] and manifest["notes"][-1] == "This field is never exported."
    if public_export is not None:
        loaded = public_export.load_manifest(REPO_ROOT / MANIFEST_REL)
        assert loaded["version"] == "1.1.0" and loaded["repo_slug"] == "z2probe-mic3-tilebac"
