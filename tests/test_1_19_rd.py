# Copyright (c) 2026 Okayama University
# SPDX-License-Identifier: MIT
"""RD19-M0 contract tests for TileBac (Challenge 1.19): SPEC-1.19-RD-02 (M0 part) and SPEC-1.19-RD-04 (M0 part).

The process-wide audit hook is **never** installed in the pytest process: every firewall test (and every test that
imports the audit CLI, which installs the hook on import) runs in a child ``subprocess.run([sys.executable, ...])`` on
synthetic ``tmp_path`` fixtures, so other test modules are unaffected. Tests that need the frozen v1 pilot, the git
history, the audit script, the M0 results or the git-ignored data tree skip cleanly when those are absent (for example
in an exported public clone). Round 1 audit regressions are named ``test_mfNN_*`` / ``test_sfNN_*`` / ``test_mnNN_*``.
"""

from __future__ import annotations

import ast
import csv
import functools
import hashlib
import importlib.util
import io
import itertools
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

import numpy as np
import pytest

from mic_agent.tilebac_1_19 import geometry as geom
from mic_agent.tilebac_1_19 import falsifiers, glrt, isolation, ledger, morphometry, registration, taxonomy
from mic_agent.tilebac_1_19 import pilot_adapters as pa
from mic_agent.tilebac_1_19 import schema as S

pytestmark = pytest.mark.m0

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
M0_DIR = REPO / "bench/results/2026-12-16-1-19-rd-m0"
PROTOCOL = REPO / "knowledge/selection/pilot_protocol_1_19_v2.md"
MANIFEST = REPO / "submission/release_manifests/mic_1_19.json"
DATA = REPO / "data/challenges_2026/1.19"
AUDIT_SCRIPT = REPO / "scripts/tb_1_19_audit.py"
NOTES = M0_DIR / "NOTES.md"


def _git_ok(*args) -> bool:
    if shutil.which("git") is None or not (REPO / ".git").exists():
        return False
    try:
        return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, timeout=60).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


HAS_GIT_HISTORY = all(_git_ok("rev-parse", "--verify", "--quiet", f"{c}^{{commit}}")
                      for c in sorted(set(pa.FROZEN_ANCHOR_COMMIT.values())))
HAS_PILOT = (REPO / "src/mic_agent/pilot_1_19").is_dir()
HAS_DATA = (DATA / "index/split_audit.json").is_file()
HAS_M0 = (M0_DIR / "tune_cell_census.json").is_file() and (M0_DIR / "run_record.json").is_file()

needs_git_pilot = pytest.mark.skipif(not (HAS_GIT_HISTORY and HAS_PILOT),
                                     reason="private frozen pilot or .git history absent (public clone)")
needs_data = pytest.mark.skipif(not HAS_DATA, reason="git-ignored data/challenges_2026/1.19 absent")
needs_m0 = pytest.mark.skipif(not HAS_M0, reason="RD19-M0 result files absent")
HAS_AUDIT_CLI = AUDIT_SCRIPT.is_file() and shutil.which("git") is not None and (REPO / ".git").exists()
needs_audit_cli = pytest.mark.skipif(not HAS_AUDIT_CLI, reason="audit CLI or git checkout absent (public clone)")

# Private words that must not appear in public code; split so this file does not contain them itself.
PRIVATE_WORDS = ["DE" "C-", "CS" "P-", "JA" "D-", "LC" "MD", "member" "1", "member" "2", "work" "bench",
                 "/mnt/" "Public", "/ho" "me/", "nexi" "tia", "ubun" "tu2", "credentials" ".env", "192" ".168.",
                 "AGENTS" ".md", "LLM-" "Wiki"]
OKA = "oka" "yama"


# ====================================================================== constants (SPEC-1.19-RD-02, M0)


def test_reach_registry_sums_to_17():
    assert S.REACH_TOTAL_PX == sum(S.REACH_REGISTRY.values()) == 17
    assert S.MARGIN_B_V2 == 24 and S.FLANK_V2 == 32 and S.MARGIN_B_V2 >= S.REACH_TOTAL_PX


def test_scales_and_144_rows_documented():
    assert S.SCALES_PX == (24, 48, 96, 192)
    assert [S.ROWS_TO_NM[r] for r in S.SCALES_PX] == [51, 102, 204, 408]
    assert all(abs(r * S.PIXEL_NM - S.ROWS_TO_NM[r]) < 1.0 for r in S.ROWS_TO_NM)
    assert S.LENGTHS_NM[306] == 144 and 144 in S.G1A_ROWS and 144 in S.SPLICE_ROWS
    assert 144 not in S.SCALES_PX
    assert S.G1A_ROWS == S.SPLICE_ROWS == (96, 144, 192)
    assert [S.ROWS_TO_NM[r] for r in S.SPLICE_ROWS] == [204, 306, 408]
    assert S.BLOCK_PX == 192 and S.LENGTHS_NM[408] == 192


def test_tune_groups_and_partition_counts():
    assert S.TUNE_GROUPS[1] == ("20250630_202817", "20250630_043322")
    assert len(S.TUNE_IDS) == 10 and len(S.LOCKED_IDS) == 6 and len(S.SEALED_IDS) == 3
    assert len(S.TUNE_IDS | S.LOCKED_IDS | S.SEALED_IDS) == 19
    assert not (S.TUNE_IDS & S.LOCKED_IDS or S.TUNE_IDS & S.SEALED_IDS or S.LOCKED_IDS & S.SEALED_IDS)


# ====================================================================== split (SPEC-1.19-RD-04, M0)


@pytest.mark.parametrize("k", range(5))
def test_primary_roles_disjoint_and_denoiser_subset_fit(k):
    f = S.tune_fold(k)
    roles = {r: set(f[r]) for r in ("fit", "early_stop", "calibration", "eval")}
    roles["locked"], roles["sealed"] = set(S.LOCKED_IDS), set(S.SEALED_IDS)
    for a, b in itertools.combinations(roles, 2):
        assert not roles[a] & roles[b], (a, b)
    assert set(f["denoiser_train"]) <= roles["fit"]
    assert not set(f["denoiser_train"]) & (roles["early_stop"] | roles["calibration"] | roles["eval"])
    assert (len(f["fit"]), len(f["early_stop"]), len(f["calibration"]), len(f["eval"])) == (5, 1, 2, 2)
    assert set().union(*(roles[r] for r in ("fit", "early_stop", "calibration", "eval"))) == S.TUNE_IDS


def test_every_tune_map_evaluated_once_and_bad_fold_rejected():
    evals = sorted(m for k in range(5) for m in S.tune_fold(k)["eval"])
    assert evals == sorted(S.TUNE_IDS)
    with pytest.raises(ValueError):
        S.tune_fold(5)


MOPS = {"20250630_200447", "20250630_202817"}


def _synthetic_split_audit():
    dev = {m: {"media": "MOPSglu" if m in MOPS else "r2a", "dev_fold": 0} for m in S.TUNE_IDS}
    dev.update({m: {"media": "r2a", "dev_fold": 2} for m in S.LOCKED_IDS})
    return {"dev_searchmaps": dev, "reserved_test_searchmaps": sorted(S.SEALED_IDS)}


def test_build_tune_folds_synthetic(tmp_path):
    p = tmp_path / "split_audit.json"
    p.write_text(json.dumps(_synthetic_split_audit()))
    split = pa.build_tune_folds(p)
    assert split["counts"] == {"tune": 10, "locked_dev": 6, "sealed_test": 3, "total": 19}
    assert split["labels"] == {"tune_summary": "selection_biased_tune_oof",
                               "locked_dev": "dev_review_v2_prior_exposed"}
    bad = _synthetic_split_audit()
    bad["dev_searchmaps"]["20250629_005322"]["media"] = "MOPSglu"      # 3 MOPSglu maps
    p.write_text(json.dumps(bad))
    with pytest.raises(AssertionError):
        pa.build_tune_folds(p)


@needs_data
def test_build_tune_folds_real_split_audit():
    split = pa.build_tune_folds(DATA / "index/split_audit.json")
    assert split["counts"]["total"] == 19 and split["sealed_test"] == sorted(S.SEALED_IDS)


# ====================================================================== frozen pilot integrity


def test_frozen_anchor_table():
    assert len(pa.FROZEN_PILOT_SHA256) == 19 and set(pa.FROZEN_ANCHOR_COMMIT) == set(pa.FROZEN_PILOT_SHA256)
    counts = {c: sum(v == c for v in pa.FROZEN_ANCHOR_COMMIT.values()) for c in ("64e1978", "181f98f", "18a2551")}
    assert counts == {"64e1978": 17, "181f98f": 1, "18a2551": 1}
    assert pa.FROZEN_ANCHOR_COMMIT["bench/results/2026-12-15-pilot-1-19-dev/NOTES.md"] == "181f98f"
    assert pa.FROZEN_ANCHOR_COMMIT["scripts/mic_bio_loss_registry.py"] == "18a2551"


@needs_git_pilot
def test_frozen_pilot_hashes_unchanged():
    r = pa.verify_frozen_pilot_integrity(REPO)
    assert r["ok"] and r["n_files"] == 19 and r["git"]["error"] is None
    assert all(r["git"]["anchors_are_ancestors_of_head"].values())
    for rel, f in r["files"].items():
        assert f["working_tree_match"] and f["anchor_blob_match"] and f["git_diff_clean"], rel
        assert f["anchor_commit"] == pa.FROZEN_ANCHOR_COMMIT[rel]


@needs_git_pilot
def test_tampered_pin_fails_against_anchor_blob():
    digests = dict(pa.FROZEN_PILOT_SHA256)
    digests["scripts/mic_1_19_eval.py"] = "0" * 64
    r = pa.verify_frozen_pilot_integrity(REPO, digests=digests)
    assert not r["ok"]
    f = r["files"]["scripts/mic_1_19_eval.py"]
    assert not f["working_tree_match"] and not f["anchor_blob_match"] and not f["match"]


@needs_git_pilot
def test_wrong_anchor_fails():
    anchors = dict(pa.FROZEN_ANCHOR_COMMIT)
    anchors["bench/results/2026-12-15-pilot-1-19-dev/NOTES.md"] = "64e1978"       # an older NOTES blob
    r = pa.verify_frozen_pilot_integrity(REPO, anchors=anchors)
    assert not r["ok"] and r["files"]["bench/results/2026-12-15-pilot-1-19-dev/NOTES.md"]["anchor_blob_match"] is False


def test_tamper_in_tmp_path_fails_closed(tmp_path):
    (tmp_path / "a.txt").write_bytes(b"frozen\n")
    want = S.sha256_file(tmp_path / "a.txt")
    ok = pa.verify_frozen_pilot_integrity(tmp_path, digests={"a.txt": want}, check_git=False)
    assert ok["ok"] and ok["files"]["a.txt"]["working_tree_match"]
    (tmp_path / "a.txt").write_bytes(b"frozen!\n")
    bad = pa.verify_frozen_pilot_integrity(tmp_path, digests={"a.txt": want}, check_git=False)
    assert not bad["ok"] and not bad["files"]["a.txt"]["working_tree_match"]
    missing = pa.verify_frozen_pilot_integrity(tmp_path, digests={"gone.txt": want}, check_git=False)
    assert not missing["ok"] and missing["files"]["gone.txt"]["actual"] is None
    assert not pa.verify_frozen_pilot_integrity(tmp_path, digests={}, check_git=False)["ok"]


@pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")
def test_check_git_outside_repository_fails_closed(tmp_path):
    (tmp_path / "a.txt").write_bytes(b"x")
    r = pa.verify_frozen_pilot_integrity(tmp_path, digests={"a.txt": S.sha256_file(tmp_path / "a.txt")},
                                         anchors={"a.txt": "64e1978"}, check_git=True)
    assert not r["ok"] and r["git"]["error"]


# ====================================================================== IndexData tune-only filter

TUNE_A, TUNE_B = "20250629_005322", "20250630_200447"
LOCKED_A, SEALED_A = sorted(S.LOCKED_IDS)[0], sorted(S.SEALED_IDS)[0]


def _square(x0, y0, size=300):
    return [[x0, y0, x0 + size, y0, x0 + size, y0 + size, x0, y0 + size]]


def _write_index(root: Path, tune_locked_fold=None):
    (root / "index").mkdir(parents=True)
    (root / "aligned").mkdir()
    (root / "annotations").mkdir()
    (root / "index/split_audit.json").write_text(json.dumps(_synthetic_split_audit()))
    maps = [(TUNE_A, 0), (TUNE_B, 1), (LOCKED_A, 2), (SEALED_A, 9)]
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["kind", "searchmap_id", "media", "dev_fold", "tile_stem", "acq_order_idx", "defocus_um",
                "applied_defocus_um"])
    for m, fold in maps:
        if m == TUNE_A and tune_locked_fold is not None:
            fold = tune_locked_fold
        w.writerow(["stitched_montage", m, "r2a", fold, "", 0, -5.0, -5.0])
        w.writerow(["tile", m, "r2a", fold, f"Tile_{m}_1", 1, "", ""])
        w.writerow(["tile", m, "r2a", fold, f"Tile_{m}_2", 2, "", ""])
    (root / "index/mrc_metadata_dev.csv").write_text(buf.getvalue())
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["searchmap_id", "media", "dev_fold", "tile_a", "tile_b"])
    for m, fold in maps:
        w.writerow([m, "r2a", fold, f"Tile_{m}_1", f"Tile_{m}_2"])
    (root / "index/tile_overlaps_dev.csv").write_text(buf.getvalue())
    seam = {"overlap_x0_native": 3890.0, "overlap_y0_native": 0.0, "overlap_x1_native": 4095.0,
            "overlap_y1_native": 4095.0, "seam_mid_x_native": 3993.0, "seam_mid_y_native": 2048.0}
    seams = {m: {"stitched_shape_hw": [8000, 8000], "stitched_px_nm": 4.8,
                 "tiles": {f"Tile_{m}_1": [dict(seam, neighbor_tile=f"Tile_{m}_2")]}} for m, _ in maps}
    (root / "aligned/seam_geometry_dev.json").write_text(json.dumps(seams))
    lines = []
    for m, fold in maps:
        lines.append(json.dumps({"searchmap_id": m, "dev_fold": fold, "tile_stem": f"Tile_{m}_1", "quad_rc": [0, 0],
                                 "source_patch": f"patch_{m}.jpg", "instances": [
                                     {"ann_id": 1, "boundary": "OM", "segmentation_native_xy": _square(500, 500)},
                                     {"ann_id": 2, "boundary": "IM", "segmentation_native_xy": _square(510, 510, 280)}]}))
    (root / "annotations/dev_native_annotations.jsonl").write_text("\n".join(lines) + "\n")


def test_indexdata_filters_locked_and_sealed_rows(tmp_path):
    _write_index(tmp_path)
    d = pa.IndexData(tmp_path, maps=[TUNE_A, TUNE_B])
    forbidden = S.LOCKED_IDS | S.SEALED_IDS
    loaded = d.loaded_searchmaps()
    for name, ids in loaded.items():
        assert not ids & forbidden, name
    assert loaded["order"] == loaded["annotations"] == loaded["seams"] == {TUNE_A, TUNE_B}
    assert {r["searchmap_id"] for r in d.overlap_rows} == {TUNE_A, TUNE_B}
    assert len(d.overlap_rows) == 2 and len(d.order) == 4
    text = json.dumps({"order": [list(k) for k in d.order], "seams": d.seams,
                       "ann": [list(k) for k in d.annotations], "rows": d.overlap_rows})
    assert not any(i in text for i in forbidden)


def test_indexdata_rejects_locked_maps_and_locked_fold(tmp_path):
    _write_index(tmp_path)
    with pytest.raises(PermissionError):
        pa.IndexData(tmp_path, maps=[TUNE_A, LOCKED_A])
    with pytest.raises(PermissionError):
        pa.IndexData(tmp_path, maps=[SEALED_A])
    other = tmp_path / "bad"
    _write_index(other, tune_locked_fold=2)
    with pytest.raises(PermissionError):
        pa.IndexData(other, maps=[TUNE_A, TUNE_B])


def test_indexdata_post_load_assertion(tmp_path):
    _write_index(tmp_path)
    d = pa.IndexData(tmp_path, maps=[TUNE_A, TUNE_B])
    d.order[(LOCKED_A, "Tile_x")] = 1
    with pytest.raises(PermissionError):
        d.assert_tune_only()


def test_indexdata_refuses_sealed_root(tmp_path):
    with pytest.raises(isolation.SealedAccessViolation):
        pa.IndexData(tmp_path / "sealed_test")


# ====================================================================== firewall: pure checks in this process


def test_main_process_never_installs_hook():
    assert isolation.current_mode() is None
    assert not isolation.is_locked()
    assert os.stat is isolation._ORIG_STAT and os.lstat is isolation._ORIG_LSTAT and os.open is isolation._ORIG_OPEN


def test_mf06_violation_is_lexical_first_then_always_resolved(monkeypatch):
    calls = []

    def fake_realpath(path, *a, **k):
        calls.append(path)
        return path
    isolation._cached_realpath.cache_clear()
    monkeypatch.setattr(isolation.os.path, "realpath", fake_realpath)
    try:
        assert isolation.violation("rel/x/sealed_test/y", "TUNE_ONLY") == "sealed_test partition"
        assert isolation.violation(f"/data/{sorted(S.LOCKED_IDS)[0]}.mrc", "TUNE_ONLY") == "locked SearchMap"
        assert calls == []                                  # a lexical match is denied before any resolution
        # No blind prefix exemption: system and interpreter paths are resolved too.
        assert isolation.violation("/usr/lib/python3/os.py", "TUNE_ONLY") is None
        assert isolation.violation(os.path.join(sys.prefix, "lib", "x.py"), "TUNE_ONLY") is None
        assert "/usr/lib/python3/os.py" in calls and os.path.join(sys.prefix, "lib", "x.py") in calls
    finally:
        isolation._cached_realpath.cache_clear()


def test_mf06_symlink_under_interpreter_prefix_is_resolved(tmp_path, monkeypatch):
    fake_prefix = tmp_path / "prefix"
    (fake_prefix / "lib").mkdir(parents=True)
    (tmp_path / "sealed_test").mkdir()
    (fake_prefix / "lib" / "data").symlink_to(tmp_path / "sealed_test")
    monkeypatch.setattr(sys, "prefix", str(fake_prefix))
    monkeypatch.setattr(sys, "base_prefix", str(fake_prefix))
    isolation._cached_realpath.cache_clear()
    assert isolation.violation(fake_prefix / "lib" / "data" / "f.txt", "TUNE_ONLY") == "sealed_test partition"
    assert isolation.violation(fake_prefix / "lib" / "site.py", "TUNE_ONLY") is None
    isolation._cached_realpath.cache_clear()


def test_mf06_relative_path_resolved_against_cwd(tmp_path, monkeypatch):
    (tmp_path / "sealed_test").mkdir()
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "up").symlink_to(tmp_path / "sealed_test")
    monkeypatch.chdir(tmp_path / "sub")
    isolation._cached_realpath.cache_clear()
    assert isolation.violation("up/f.txt", "TUNE_ONLY") == "sealed_test partition"
    assert isolation.violation(b"up/f.txt", "TUNE_ONLY") == "sealed_test partition"
    monkeypatch.chdir(tmp_path)
    assert isolation.violation("sub/ok.txt", "TUNE_ONLY") is None
    isolation._cached_realpath.cache_clear()


def test_mf06_fd_event_rules():
    for event in ("os.listdir", "os.scandir", "os.chdir", "os.fwalk"):
        for mode in isolation.RESTRICTED_MODES:
            assert isolation.fd_event_violation(event, (3,), mode)
        assert isolation.fd_event_violation(event, (3,), "SEALED_AUTHORIZED_ONCE") is None
    assert isolation.fd_event_violation("os.fwalk", (".", True, False, None, 5), "TUNE_ONLY")
    assert isolation.fd_event_violation("os.fwalk", (".", True, False, None, None), "TUNE_ONLY") is None
    assert isolation.fd_event_violation("open", (3, "r", 0), "TUNE_ONLY") is None       # open(int) is allowed
    assert isolation.fd_event_violation("os.listdir", ("/tmp",), "TUNE_ONLY") is None


def test_violation_resolves_symlink_without_hook(tmp_path):
    (tmp_path / "sealed_test").mkdir()
    (tmp_path / "link").symlink_to(tmp_path / "sealed_test")
    assert isolation.violation(tmp_path / "link" / "f.txt", "TUNE_ONLY") == "sealed_test partition"
    assert isolation.violation(tmp_path / "ok.txt", "TUNE_ONLY") is None
    with pytest.raises(ValueError):
        isolation.violation("x", "NO_SUCH_MODE")


TEST_SECRET = "synthetic-unit-test-secret-0123456789"       # test-only HMAC key, never a real sign-off secret
NONCE = "0123456789abcdef0123"


def _auth_repo(root: Path):
    """A synthetic repository with a frozen bundle and a protocol file; returns ``(root, bundle_sha, protocol_sha)``."""
    (root / Path(isolation.PROTOCOL_REL).parent).mkdir(parents=True, exist_ok=True)
    (root / "frozen_bundle.json").write_text('{"bundle": "synthetic"}')
    (root / isolation.PROTOCOL_REL).write_text("synthetic protocol v2\n")
    return root, S.sha256_file(root / "frozen_bundle.json"), S.sha256_file(root / isolation.PROTOCOL_REL)


def _auth(bundle_sha, protocol_sha, secret=TEST_SECRET, **over):
    body = {"gate": "G5", "scope": "detection", "signed_by": "reviewer", "signed_at": "2026-12-18T06:00:00+09:00",
            "frozen_bundle_sha256": bundle_sha, "protocol_sha256": protocol_sha, "human_confirmed": True,
            "confirmation_source": isolation.CONFIRMATION_SOURCE, "nonce": NONCE}
    body.update(over)
    full = {k: body.get(k) for k in isolation.AUTH_KEYS}
    return dict(body, authorization_sha256=S.sha256_json(full), human_hmac=isolation.authorization_hmac(full, secret))


def _auth_kwargs(root, bundle_sha, protocol_sha, scope="detection"):
    return {"repo_root": str(root), "bundle_path": "frozen_bundle.json", "expected_bundle_sha256": bundle_sha,
            "expected_protocol_sha256": protocol_sha, "expected_scope": scope}


def test_mf05_validate_authorization(tmp_path, monkeypatch):
    root, b, p = _auth_repo(tmp_path / "repo")
    kw = _auth_kwargs(root, b, p)
    validate = functools.partial(isolation.validate_authorization, **kw)
    monkeypatch.setenv(isolation.SECRET_ENV, TEST_SECRET)
    validate(_auth(b, p))
    isolation.validate_authorization(_auth(b, p, scope="morphology_only"), **dict(kw, expected_scope="morphology_only"))
    # Round 2 reproduction: fabricated confirmation metadata with matching digests, signed without the human secret.
    forged = _auth(b, p, secret="caller-chosen-key-without-human")
    bad_records = [
        {}, None, forged, {k: v for k, v in _auth(b, p).items() if k != "human_hmac"},
        dict(_auth(b, p), human_hmac="0" * 64), _auth(b, p, signed_by=TEST_SECRET),   # secret stored in the record
        _auth(b, p, signed_by=None, signed_at=None, frozen_bundle_sha256=None, protocol_sha256=None),
        _auth(b, p, signed_by=""), _auth(b, p, signed_by="   "), _auth(b, p, signed_by="agent"),
        _auth(b, p, signed_by="Assistant"), _auth(b, p, signed_by=7), _auth(b, p, signed_at=""),
        _auth(b, p, signed_at="2026-12-18T06:00:00"), _auth(b, p, human_confirmed=False),
        _auth(b, p, human_confirmed=1), _auth(b, p, confirmation_source="in_session_explicit"),
        _auth(b, p, nonce="abc"), _auth(b, p, nonce=None), _auth(b, p, frozen_bundle_sha256="a" * 64),
        _auth(b, p, protocol_sha256="b" * 64), _auth(b, p, gate="G4"), _auth(b, p, scope="morphology_only"),
        dict(_auth(b, p), authorization_sha256="0" * 64),
    ]
    for bad in bad_records:
        with pytest.raises(isolation.SealedAccessViolation):
            validate(bad)
    (tmp_path / "outside.json").write_text('{"bundle": "synthetic"}')
    for override in ({"expected_bundle_sha256": None}, {"expected_protocol_sha256": ""}, {"expected_scope": None},
                     {"expected_bundle_sha256": "a" * 64}, {"repo_root": None}, {"bundle_path": None},
                     {"bundle_path": "missing.json"}, {"bundle_path": str(tmp_path / "outside.json")}):
        with pytest.raises(isolation.SealedAccessViolation):
            isolation.validate_authorization(_auth(b, p), **dict(kw, **override))
    for env in (None, "short"):                                    # no or too-short out-of-band secret
        if env is None:
            monkeypatch.delenv(isolation.SECRET_ENV)
        else:
            monkeypatch.setenv(isolation.SECRET_ENV, env)
        with pytest.raises(isolation.SealedAccessViolation):
            validate(_auth(b, p))


# ====================================================================== firewall: subprocess-only hook tests

CHILD = textwrap.dedent(r"""
    import glob, json, os, sys
    from pathlib import Path
    from mic_agent.tilebac_1_19 import isolation as I
    root = Path(sys.argv[1]); mode = sys.argv[2]
    kwargs = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
    probes = json.loads((root / "probes.json").read_text())       # read before the hook
    root_fd = os.open(root, os.O_RDONLY)                          # opened before the hook (allowed path anyway)
    import mmap
    pre_fd = os.open(root / "pre.dat", os.O_RDONLY)              # a regular file opened before the hook
    I.install_audit_hook(mode, **kwargs)
    out = {"mode": I.current_mode()}

    def rel_files(top):                                           # the .txt payloads (sealed ones must not appear)
        return sorted(os.path.relpath(os.path.join(d, f), root) for d, _, fs in os.walk(top) for f in fs
                      if f.endswith(".txt"))

    for name, (kind, rel) in probes.items():
        p = root / rel
        try:
            if kind == "open":
                open(p, "rb").close()
            elif kind == "os_open":
                os.close(os.open(p, os.O_RDONLY))
            elif kind == "listdir":
                os.listdir(p)
            elif kind == "scandir":
                with os.scandir(p) as it:
                    list(it)
            elif kind == "glob":
                glob.glob(str(p / "*"))
            elif kind == "stat":
                os.stat(p)
            elif kind == "lstat":
                os.lstat(p)
            elif kind == "pathlib_stat":
                p.stat()
            elif kind == "path_exists":
                out[name] = "TRUE" if p.exists() else "FALSE"
                continue
            elif kind == "os_path_exists":
                out[name] = "TRUE" if os.path.exists(p) else "FALSE"
                continue
            elif kind == "relative_open":
                os.chdir(root)
                open(rel, "rb").close()
            elif kind == "stat_dir_fd":                           # relative name against a directory descriptor
                os.stat(rel, dir_fd=root_fd)
            elif kind == "os_open_dir_fd":
                os.close(os.open(rel, os.O_RDONLY, dir_fd=root_fd))
            elif kind == "stat_int_fd":
                fd = os.open(p, os.O_RDONLY)
                try:
                    os.stat(fd)
                finally:
                    os.close(fd)
            elif kind in ("listdir_fd", "scandir_fd", "fchdir"):
                fd = os.open(p, os.O_RDONLY)
                try:
                    if kind == "listdir_fd":
                        os.listdir(fd)
                    elif kind == "scandir_fd":
                        list(os.scandir(fd))
                    else:
                        os.fchdir(fd)
                finally:
                    os.close(fd)
            elif kind == "open_int_fd":                           # wrapping an already checked descriptor
                with open(os.open(p, os.O_RDONLY), "rb") as handle:
                    handle.read(1)
            elif kind == "pre_fd_read":
                os.read(pre_fd, 1)
            elif kind == "pre_fd_pread":
                os.pread(pre_fd, 1, 0)
            elif kind == "pre_fd_sendfile_kw":                    # Round 3 MF-06: keyword source descriptor
                r, w = os.pipe()
                try:
                    os.sendfile(out_fd=w, in_fd=pre_fd, offset=0, count=1)
                finally:
                    os.close(r)
                    os.close(w)
            elif kind == "pre_fd_splice_kw":
                r, w = os.pipe()
                try:
                    os.splice(src=pre_fd, dst=w, count=1, offset_src=0)
                finally:
                    os.close(r)
                    os.close(w)
            elif kind == "pre_fd_open":
                with open(pre_fd, "rb", closefd=False) as handle:
                    handle.read(1)
            elif kind == "pre_fd_dup_read":
                os.read(os.dup(pre_fd), 1)
            elif kind == "pre_fd_mmap":
                mmap.mmap(pre_fd, 0, access=mmap.ACCESS_READ).close()
            elif kind == "new_fd_read":                           # opened (and checked) after the hook
                fd = os.open(p, os.O_RDONLY)
                try:
                    os.read(fd, 1)
                finally:
                    os.close(fd)
            elif kind == "pipe_read":
                r, w = os.pipe()
                os.write(w, b"x")
                os.read(r, 1)
                os.close(r)
                os.close(w)
            elif kind == "env":
                out[name] = "SET" if rel in os.environ else "UNSET"
                continue
            elif kind == "walk_files":
                out[name] = rel_files(p)
                continue
            elif kind == "rglob_files":
                out[name] = sorted(str(q.relative_to(root)) for q in p.rglob("*") if q.name.endswith(".txt"))
                continue
            elif kind == "install":
                I.install_audit_hook(rel)
            elif kind == "lock_then_install":
                I.lock_firewall_permanently()
                I.install_audit_hook(rel)
            out[name] = "ALLOWED"
        except I.SealedAccessViolation:
            out[name] = "DENIED"
        except OSError as exc:
            out[name] = "OSERROR_" + type(exc).__name__
    print(json.dumps(out))
""")


def _fixture(tmp_path: Path) -> Path:
    root = tmp_path / "fx"
    (root / "sealed_test").mkdir(parents=True)
    (root / "sealed_test" / "f.txt").write_text("x")
    (root / "SEALED_TEST_upper").mkdir()
    (root / "SEALED_TEST_upper" / "f.txt").write_text("x")
    (root / "maps").mkdir()
    for ident in (sorted(S.LOCKED_IDS)[0], sorted(S.SEALED_IDS)[0]):
        (root / "maps" / f"{ident}.json").write_text("{}")
    (root / "ok.json").write_text("{}")
    (root / "pre.dat").write_bytes(b"pre-opened")
    (root / "tile.mrc").write_bytes(b"\0")
    (root / "raw" / "uldm_tiles").mkdir(parents=True)
    (root / "raw" / "uldm_tiles" / "t.png").write_bytes(b"\0")
    (root / "allowed").mkdir()
    (root / "allowed" / "a.txt").write_text("x")
    (root / "link").symlink_to(root / "sealed_test")
    return root


def _child_env(extra=None) -> dict:
    env = {k: v for k, v in os.environ.items() if k != isolation.SECRET_ENV}
    return dict(env, PYTHONPATH=str(SRC), **(extra or {}))


def _run_child_raw(root: Path, mode: str, probes: dict, kwargs=None, env=None):
    (root / "probes.json").write_text(json.dumps(probes))
    cmd = [sys.executable, "-c", CHILD, str(root), mode] + ([json.dumps(kwargs)] if kwargs is not None else [])
    return subprocess.run(cmd, capture_output=True, text=True, timeout=180, env=_child_env(env), cwd=str(root))


def _run_child(root: Path, mode: str, probes: dict, kwargs=None, env=None) -> dict:
    out = _run_child_raw(root, mode, probes, kwargs, env)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout.strip().splitlines()[-1])


LOCKED_REL = f"maps/{sorted(S.LOCKED_IDS)[0]}.json"
SEALED_REL = f"maps/{sorted(S.SEALED_IDS)[0]}.json"


def test_tune_only_hook_in_subprocess(tmp_path):
    root = _fixture(tmp_path)
    probes = {
        "open_sealed": ["open", "sealed_test/f.txt"],
        "open_sealed_upper": ["open", "SEALED_TEST_upper/f.txt"],
        "listdir_sealed": ["listdir", "sealed_test"],
        "scandir_sealed": ["scandir", "sealed_test"],
        "glob_sealed": ["glob", "sealed_test"],
        "stat_sealed": ["stat", "sealed_test/f.txt"],
        "lstat_sealed": ["lstat", "sealed_test/f.txt"],
        "path_exists_sealed": ["path_exists", "sealed_test/f.txt"],
        "os_path_exists_sealed": ["os_path_exists", "sealed_test/f.txt"],
        "open_symlink_to_sealed": ["open", "link/f.txt"],
        "relative_symlink_to_sealed": ["relative_open", "link/f.txt"],
        "open_sealed_id": ["open", SEALED_REL],
        "open_locked_id": ["open", LOCKED_REL],
        "open_allowed": ["open", "ok.json"],
        "stat_allowed": ["stat", "ok.json"],
        "open_mrc_tune": ["open", "tile.mrc"],
        "downgrade": ["install", "LOCKED_DEV_ONCE"],
        "same_mode_again": ["install", "TUNE_ONLY"],
        "lock_then_downgrade": ["lock_then_install", "SEALED_AUTHORIZED_ONCE"],
    }
    out = _run_child(root, "TUNE_ONLY", probes)
    assert out["mode"] == "TUNE_ONLY"
    for name in ("open_sealed", "open_sealed_upper", "listdir_sealed", "scandir_sealed", "glob_sealed",
                 "stat_sealed", "lstat_sealed", "path_exists_sealed", "open_symlink_to_sealed",
                 "relative_symlink_to_sealed", "open_sealed_id", "open_locked_id", "downgrade",
                 "lock_then_downgrade"):
        assert out[name] == "DENIED", (name, out[name])
    assert out["os_path_exists_sealed"] == "FALSE"          # file exists; the denial is swallowed by os.path.exists
    for name in ("open_allowed", "stat_allowed", "open_mrc_tune", "same_mode_again"):
        assert out[name] == "ALLOWED", (name, out[name])
    assert isolation.current_mode() is None                 # the parent process is untouched


def test_mf06_access_forms_in_subprocess(tmp_path):
    """open() vs os.open vs os.stat vs Path.stat vs dir_fd vs integer descriptors vs symlink -> sealed_test."""
    root = _fixture(tmp_path)
    probes = {
        # symlink -> sealed_test through every path-taking form
        "open_link": ["open", "link/f.txt"], "os_open_link": ["os_open", "link/f.txt"],
        "stat_link": ["stat", "link/f.txt"], "lstat_link_target": ["lstat", "link/f.txt"],
        "pathlib_stat_link": ["pathlib_stat", "link/f.txt"], "listdir_link": ["listdir", "link"],
        "scandir_link": ["scandir", "link"],
        "os_open_sealed": ["os_open", "sealed_test/f.txt"], "pathlib_stat_sealed": ["pathlib_stat", "sealed_test/f.txt"],
        # directory-descriptor forms are refused in a restricted mode, even for an allowed name
        "stat_dir_fd_allowed": ["stat_dir_fd", "ok.json"], "stat_dir_fd_sealed": ["stat_dir_fd", "sealed_test/f.txt"],
        "os_open_dir_fd_allowed": ["os_open_dir_fd", "ok.json"],
        "os_open_dir_fd_sealed": ["os_open_dir_fd", "sealed_test/f.txt"],
        "stat_int_fd": ["stat_int_fd", "ok.json"], "listdir_fd": ["listdir_fd", "allowed"],
        "scandir_fd": ["scandir_fd", "allowed"], "fchdir": ["fchdir", "allowed"],
        # allowed forms
        "open_int_fd_allowed": ["open_int_fd", "ok.json"], "os_open_allowed": ["os_open", "ok.json"],
        "pathlib_stat_allowed": ["pathlib_stat", "ok.json"], "listdir_allowed": ["listdir", "allowed"],
        # recursive listing from an allowed root never enters a denied folder
        "walk_root": ["walk_files", "."], "rglob_root": ["rglob_files", "."],
    }
    out = _run_child(root, "TUNE_ONLY", probes)
    for name in ("open_link", "os_open_link", "stat_link", "lstat_link_target", "pathlib_stat_link", "listdir_link",
                 "scandir_link", "os_open_sealed", "pathlib_stat_sealed", "stat_dir_fd_allowed", "stat_dir_fd_sealed",
                 "os_open_dir_fd_allowed", "os_open_dir_fd_sealed", "stat_int_fd", "listdir_fd", "scandir_fd",
                 "fchdir"):
        assert out[name] == "DENIED", (name, out[name])
    for name in ("open_int_fd_allowed", "os_open_allowed", "pathlib_stat_allowed", "listdir_allowed"):
        assert out[name] == "ALLOWED", (name, out[name])
    for name in ("walk_root", "rglob_root"):
        assert out[name] == ["allowed/a.txt"], (name, out[name])
    assert isolation.current_mode() is None


@pytest.mark.parametrize("mode", ["LOCKED_DEV_ONCE", "ARTIFACT_REPLAY_ONLY"])
def test_mf06_descriptor_forms_refused_in_every_restricted_mode(tmp_path, mode):
    root = _fixture(tmp_path)
    out = _run_child(root, mode, {"stat_dir_fd": ["stat_dir_fd", "ok.json"],
                                  "os_open_dir_fd": ["os_open_dir_fd", "ok.json"],
                                  "listdir_fd": ["listdir_fd", "allowed"], "open_link": ["open", "link/f.txt"],
                                  "open_allowed": ["open", "ok.json"]})
    assert out["stat_dir_fd"] == out["os_open_dir_fd"] == out["listdir_fd"] == out["open_link"] == "DENIED"
    assert out["open_allowed"] == "ALLOWED"


def test_artifact_replay_only_denies_mrc_in_subprocess(tmp_path):
    root = _fixture(tmp_path)
    out = _run_child(root, "ARTIFACT_REPLAY_ONLY", {
        "open_mrc": ["open", "tile.mrc"], "open_raw_tile": ["open", "raw/uldm_tiles/t.png"],
        "open_locked_id": ["open", LOCKED_REL], "open_sealed": ["open", "sealed_test/f.txt"],
        "open_json": ["open", "ok.json"]})
    assert out["open_mrc"] == out["open_raw_tile"] == out["open_locked_id"] == out["open_sealed"] == "DENIED"
    assert out["open_json"] == "ALLOWED"


def test_locked_dev_once_in_subprocess(tmp_path):
    root = _fixture(tmp_path)
    out = _run_child(root, "LOCKED_DEV_ONCE", {
        "open_locked_id": ["open", LOCKED_REL], "open_sealed_id": ["open", SEALED_REL],
        "open_sealed": ["open", "sealed_test/f.txt"], "upgrade": ["install", "TUNE_ONLY"]})
    assert out["open_locked_id"] == "ALLOWED"
    assert out["open_sealed_id"] == out["open_sealed"] == out["upgrade"] == "DENIED"


def test_mf05_sealed_authorized_needs_record_in_subprocess(tmp_path):
    root, b, p = _auth_repo(_fixture(tmp_path))
    kw = _auth_kwargs(root, b, p)
    secret_env = {isolation.SECRET_ENV: TEST_SECRET}
    refused = [
        (None, secret_env),                                                       # no record at all
        (dict(kw, authorization=_auth(b, p, human_confirmed=False)), secret_env),
        (dict(kw, authorization=_auth(b, p, secret="forged-without-the-human")), secret_env),
        (dict(kw, authorization=_auth(b, p)), None),                              # human secret not provided
        (dict(kw, authorization=_auth(b, p, frozen_bundle_sha256="c" * 64)), secret_env),  # another bundle
        ({"authorization": _auth(b, p)}, secret_env),                             # no disk binding
    ]
    for kwargs, env in refused:
        bad = _run_child_raw(root, "SEALED_AUTHORIZED_ONCE", {}, kwargs, env)
        assert bad.returncode != 0 and "SealedAccessViolation" in bad.stderr, kwargs
    out = _run_child(root, "SEALED_AUTHORIZED_ONCE", {"open_sealed": ["open", "sealed_test/f.txt"],
                                                      "stat_dir_fd": ["stat_dir_fd", "ok.json"],
                                                      "secret_left": ["env", isolation.SECRET_ENV]},
                     dict(kw, expected_scope="morphology_only", authorization=_auth(b, p, scope="morphology_only")),
                     secret_env)
    assert out["mode"] == "SEALED_AUTHORIZED_ONCE" and out["open_sealed"] == "ALLOWED"
    assert out["stat_dir_fd"] == "ALLOWED"                  # descriptor forms are refused only in restricted modes
    assert out["secret_left"] == "UNSET"                    # removed from the environment once verified


@pytest.mark.parametrize("mode", ["TUNE_ONLY", "LOCKED_DEV_ONCE", "ARTIFACT_REPLAY_ONLY"])
def test_mf06_preexisting_regular_descriptor_refused(tmp_path, mode):
    """Round 2 reproduction: a regular-file descriptor opened before the hook was readable after install."""
    root = _fixture(tmp_path)
    out = _run_child(root, mode, {
        "pre_fd_read": ["pre_fd_read", ""], "pre_fd_pread": ["pre_fd_pread", ""],
        "pre_fd_open": ["pre_fd_open", ""], "pre_fd_dup_read": ["pre_fd_dup_read", ""],
        "pre_fd_mmap": ["pre_fd_mmap", ""], "new_fd_read": ["new_fd_read", "ok.json"],
        "open_int_fd_allowed": ["open_int_fd", "ok.json"], "pipe_read": ["pipe_read", ""],
        "pre_fd_sendfile_kw": ["pre_fd_sendfile_kw", ""], "pre_fd_splice_kw": ["pre_fd_splice_kw", ""]})
    for name in ("pre_fd_read", "pre_fd_pread", "pre_fd_open", "pre_fd_dup_read", "pre_fd_mmap",
                 "pre_fd_sendfile_kw", "pre_fd_splice_kw"):
        assert out[name] == "DENIED", (name, out[name])
    for name in ("new_fd_read", "open_int_fd_allowed", "pipe_read"):
        assert out[name] == "ALLOWED", (name, out[name])


# ====================================================================== ledger and irreversible gates


def _cfg(i):
    return {"C": {"i": i}, "P": "glrt", "S": 192, "D": "none", "F": 0, "E": "E1", "R": 119}


def test_exploration_ledger_precommitted(tmp_path):
    path = tmp_path / "exploration_ledger.jsonl"
    keys = ledger.precommit_configs(path, [_cfg(0), _cfg(1)], stage="E1")
    assert len(keys) == 2 and keys[0] == ledger.config_key(_cfg(0))
    with pytest.raises(ledger.LedgerError):
        ledger.precommit_configs(path, [_cfg(0)])
    with pytest.raises(ledger.LedgerError):
        ledger.append_outcome(path, _cfg(9), "PASSED", {}, 1.0)
    with pytest.raises(ledger.LedgerError):
        ledger.select_config(path, keys[0])                   # planned but not passed
    ledger.append_outcome(path, _cfg(0), "PASSED", {"auc": 0.9}, 1.0)
    with pytest.raises(ledger.LedgerError):
        ledger.append_outcome(path, _cfg(0), "FAILED", {}, 1.0)
    with pytest.raises(ValueError):
        ledger.append_outcome(path, _cfg(1), "FAILED", {"x": math.nan}, 1.0)
    with pytest.raises(ledger.LedgerError):
        ledger.append_outcome(path, _cfg(1), "PLANNED", {}, 1.0)
    assert ledger.select_config(path, keys[0]) == _cfg(0)
    with pytest.raises(ledger.LedgerError):
        ledger.config_key({"C": 1})


def test_ledger_chain_integrity(tmp_path):
    path = tmp_path / "l.jsonl"
    ledger.precommit_configs(path, [_cfg(0), _cfg(1), _cfg(2)])
    assert [r["seq"] for r in ledger.read_ledger(path)] == [0, 1, 2]
    digest = ledger.ledger_digest(path)
    lines = path.read_bytes().splitlines()
    rec = json.loads(lines[1])
    rec["stage"] = "tampered"
    lines[1] = S.canonical_json_bytes(rec)
    path.write_bytes(b"\n".join(lines) + b"\n")
    with pytest.raises(ledger.LedgerError):
        ledger.read_ledger(path)
    assert isinstance(digest, str) and len(digest) == 64


def test_mf08_sanitize_export_strict_allowlist(tmp_path):
    path = tmp_path / "l.jsonl"
    excluded_model = "SA" "M3"                     # an excluded Tier-2 model name (kept out of this file's text)
    review_case = {"notes": "local", "weights": "../private/model.pt", "metadata": excluded_model}
    cfg = dict(_cfg(0), C=dict(review_case, lr=3e-4, id="P100", architecture=excluded_model,
                               nested=["C:\\x", "ok"], optimizer="../private/opt.pt", kernel="ctf_informed_h"),
               P={"mode": "fused_T_F", "notes": {"deep": "/tmp/x"}, "seed": 119})
    ledger.precommit_configs(path, [cfg], stage="E1", timestamp="2026-12-16T01:00:00+09:00")
    metrics = dict(review_case, auc=0.9, where="~/x", status="PASS_FULL", label="file:x", branch="a/b",
                   S={"204": 0.6, "999": 0.1, "306": "/tmp/x"}, IM={"auc_102": 0.81, "weights": "w.pt"},
                   mode=excluded_model)
    ledger.append_outcome(path, cfg, "PASSED", metrics, 1.0, stage="E1", notes="secret note")
    out = tmp_path / "export.jsonl"
    assert ledger.sanitize_ledger_for_export(path, out) == 2
    text = out.read_text()
    for bad in ("/tmp/", "~/", "C:\\", "timestamp", "notes", "secret", "prev_sha256", "weights", "metadata",
                "private", "model.pt", ".pt", "nested", "local", excluded_model, "file:", "a/b"):
        assert bad not in text, bad
    rows = [json.loads(line) for line in text.splitlines()]
    assert rows[0]["config"]["C"] == {"lr": 3e-4, "id": "P100", "kernel": "ctf_informed_h"}
    assert rows[0]["config"]["P"] == {"mode": "fused_T_F", "seed": 119}
    assert rows[1]["metrics"] == {"auc": 0.9, "status": "PASS_FULL", "S": {"204": 0.6}, "IM": {"auc_102": 0.81}}
    assert all(set(r) <= set(ledger.EXPORT_FIELDS) for r in rows)


def test_mf08_round2_typed_fields_and_closed_enums(tmp_path):
    path = tmp_path / "l.jsonl"
    # The exact Round 2 reproduction: token-valued metadata and relative file names survived export.
    cfg = dict(_cfg(0), S={"architecture": "private.csv", "seed": "private.txt"})
    ledger.precommit_configs(path, [cfg], stage="E1")
    ledger.append_outcome(path, cfg, "PASSED", {"mode": "private.log"}, 1.0, stage="E1")
    out = tmp_path / "export.jsonl"
    assert ledger.sanitize_ledger_for_export(path, out) == 2
    text = out.read_text()
    for bad in ("private", ".csv", ".txt", ".log"):
        assert bad not in text, bad
    rows = [json.loads(line) for line in text.splitlines()]
    assert rows[0]["config"]["S"] == {} and rows[1]["metrics"] == {}
    # Field-specific types: integers are true ints, numbers finite, flags bool, strings closed enumerations.
    typed = {"seed": 119, "folds": 5, "margin_b_px": 24, "epochs": 12, "lr": 3e-4, "mode": "fused_T_F",
             "whitening": "sigma_u", "kernel": "ctf_inspired_h", "correspondence": "monotone_DP", "subpixel": "parabolic",
             "architecture": "S11_dual_head", "denoiser": "structn2v_interior", "loss": "bce_dice_sdf_order",
             "stage": "E3", "id": "S10"}
    rejected = {"seed": True, "folds": 5.0, "margin_b_px": "24", "epochs": None, "lr": "3e-4", "mode": "fused",
                "whitening": "none.txt", "kernel": "ctf", "correspondence": "dp", "subpixel": "on",
                "architecture": "unet", "denoiser": "n2v", "loss": "bce", "stage": "E9", "id": "p100.pt"}
    cfg2 = dict(_cfg(1), P=typed, D={**rejected})
    metrics = {"auc_102": 0.81, "n_c": 30, "pruned": False, "status": "PASS_FULL", "branch": "BRANCH_A_DUAL",
               "label": "selection_biased_tune_oof", "membrane": "IM",
               "n_shams": "50", "intact_rate": "0.01", "passed": 1, "verdict": "PASS.json", "branch_x": "a",
               "label_y": "observed_screen_only", "S": {"204": 0.6, "306": True}, "OM": {"n_intact": 100.5}}
    path2 = tmp_path / "l2.jsonl"
    ledger.precommit_configs(path2, [cfg2], stage="E1")
    ledger.append_outcome(path2, cfg2, "PASSED", metrics, 1.0, stage="E1")
    out2 = tmp_path / "export2.jsonl"
    ledger.sanitize_ledger_for_export(path2, out2)
    rows = [json.loads(line) for line in out2.read_text().splitlines()]
    assert rows[0]["config"]["P"] == typed and rows[0]["config"]["D"] == {}
    assert rows[1]["metrics"] == {"auc_102": 0.81, "n_c": 30, "pruned": False, "status": "PASS_FULL",
                                  "branch": "BRANCH_A_DUAL", "label": "selection_biased_tune_oof", "membrane": "IM",
                                  "S": {"204": 0.6}, "OM": {}}
    # The serialised scanner refuses any dotted, separated or colon-bearing string, whatever its extension.
    for leak in (b'{"metrics":{"mode":"private.log"}}\n', b'{"x":"a.unknownext"}\n', b'{"x":"C:"}\n',
                 b'{"x.y":1}\n', b'{"x":"a\\\\b"}\n'):
        with pytest.raises(ledger.LedgerError):
            ledger.assert_export_clean(leak)


def test_mf08_export_scanner_refuses_serialised_leaks():
    ledger.assert_export_clean(b'{"metrics":{"status":"PASS_FULL"},"seq":0}\n')
    for leak in (b'{"x":"../private/model.pt"}\n', b'{"x":"/tmp/a"}\n', b'{"x":"' + ("SA" "M3").encode() + b'"}\n',
                 b'{"x":"' + ("LC" "MD").encode() + b'"}\n', b'{"' + ("oka" "yama").encode() + b'":1}\n'):
        with pytest.raises(ledger.LedgerError):
            ledger.assert_export_clean(leak)
    ledger.assert_export_clean(b'{"holder":"Okayama University"}\n')


def _write_chain(path: Path, records: list) -> None:
    """Write ``records`` as a correctly hash-chained ledger (so only the semantic checks can catch them)."""
    prev, lines = ledger.GENESIS, []
    for n, rec in enumerate(records):
        raw = S.canonical_json_bytes(dict(rec, seq=n, prev_sha256=prev))
        prev = hashlib.sha256(raw).hexdigest()
        lines.append(raw + b"\n")
    path.write_bytes(b"".join(lines))


def _plan(cfg, **over):
    rec = {"record": "plan", "config_key": ledger.config_key(cfg), "config": cfg, "stage": "E1", "status": "PLANNED",
           "metrics": {}, "wall_s": 0.0, "gpu_s": 0.0, "timestamp": ""}
    rec.update(over)
    return rec


def _outcome(cfg, status, **over):
    rec = {"record": "outcome", "config_key": ledger.config_key(cfg), "stage": "E1", "status": status, "metrics": {},
           "wall_s": 1.0, "gpu_s": 0.0, "timestamp": "", "notes": ""}
    rec.update(over)
    return rec


def test_mf09_read_ledger_validates_schema_keys_and_transitions(tmp_path):
    p = tmp_path / "l.jsonl"
    _write_chain(p, [_plan(_cfg(0)), _outcome(_cfg(0), "RUNNING"), _outcome(_cfg(0), "PASSED")])
    assert len(ledger.read_ledger(p)) == 3
    bad_chains = {
        "config_key_mismatch": [_plan(_cfg(0), config_key=ledger.config_key(_cfg(1)))],
        "config_edited": [_plan(_cfg(0), config=_cfg(1), config_key=ledger.config_key(_cfg(0)))],
        "unknown_field": [_plan(_cfg(0), weights="w.pt")],
        "missing_field": [{k: v for k, v in _plan(_cfg(0)).items() if k != "gpu_s"}],
        "unplanned_outcome": [_plan(_cfg(0)), _outcome(_cfg(1), "PASSED")],
        "terminal_twice": [_plan(_cfg(0)), _outcome(_cfg(0), "PASSED"), _outcome(_cfg(0), "FAILED")],
        "running_twice": [_plan(_cfg(0)), _outcome(_cfg(0), "RUNNING"), _outcome(_cfg(0), "RUNNING")],
        "planned_twice": [_plan(_cfg(0)), _plan(_cfg(0))],
        "outcome_planned": [_plan(_cfg(0)), _outcome(_cfg(0), "PLANNED")],
        "negative_wall": [_plan(_cfg(0)), _outcome(_cfg(0), "PASSED", wall_s=-1.0)],
        "final_not_last": [_plan(_cfg(0)), {"record": "final", "status": "FINALIZED", "stage": "", "timestamp": "",
                                            "n_records": 1, "n_planned": 1, "n_terminal": 0}, _plan(_cfg(1))],
    }
    for name, records in bad_chains.items():
        _write_chain(p, records)
        with pytest.raises(ledger.LedgerError):
            ledger.read_ledger(p)
            pytest.fail(name)


def test_mf09_final_record_and_truncation_bound_to_frozen_digest(tmp_path):
    p = tmp_path / "l.jsonl"
    ledger.precommit_configs(p, [_cfg(0), _cfg(1)], stage="E1")
    ledger.append_outcome(p, _cfg(0), "PASSED", {"auc": 0.9}, 1.0)
    digest = ledger.finalize_ledger(p, stage="E1")
    assert digest == ledger.ledger_digest(p)
    with pytest.raises(ledger.LedgerError):
        ledger.append_outcome(p, _cfg(1), "FAILED", {}, 1.0)               # nothing after the final record
    gs = ledger.GateState(tmp_path / "gate_state.json")
    with pytest.raises(ledger.GateViolationError):
        gs.record("G3_FROZEN", {"frozen_bundle_sha256": "e" * 64})          # must pin the final ledger digest too
    gs.record("G3_FROZEN", {"frozen_bundle_sha256": "e" * 64, "final_ledger_sha256": digest})
    gs.assert_ledger(p)
    ledger.verify_ledger_digest(p, digest)
    original = p.read_bytes()
    records = ledger.read_ledger(p)
    # (a) Final record edited and re-chained: valid chain, wrong digest.
    _write_chain(p, [{k: v for k, v in r.items() if k not in ("seq", "prev_sha256")} for r in records[:-1]]
                 + [dict({k: v for k, v in records[-1].items() if k not in ("seq", "prev_sha256")},
                         timestamp="later")])
    assert ledger.read_ledger(p)
    with pytest.raises(ledger.GateViolationError):
        gs.assert_ledger(p)
    # (b) Final record dropped (truncation): still a valid ledger, wrong digest.
    p.write_bytes(b"".join(line + b"\n" for line in original.splitlines()[:-1]))
    assert ledger.read_ledger(p)
    with pytest.raises(ledger.LedgerError):
        ledger.verify_ledger_digest(p, digest)
    # (c) Final counts forged: refused on read.
    _write_chain(p, [{k: v for k, v in r.items() if k not in ("seq", "prev_sha256")} for r in records[:-1]]
                 + [dict({k: v for k, v in records[-1].items() if k not in ("seq", "prev_sha256")}, n_terminal=2)])
    with pytest.raises(ledger.LedgerError):
        ledger.read_ledger(p)
    p.unlink()                                                             # (d) whole file removed
    with pytest.raises(ledger.LedgerError):
        ledger.verify_ledger_digest(p, digest)
    with pytest.raises(ledger.LedgerError):
        ledger.verify_ledger_digest(p, "not-a-digest")


RACE_CHILD = textwrap.dedent(r"""
    import json, os, sys, time
    from pathlib import Path
    from mic_agent.tilebac_1_19 import ledger as L
    kind, target, go, idx = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4])
    while not go.exists():
        time.sleep(0.001)
    cfg = {"C": {"i": idx}, "P": "glrt", "S": 192, "D": "none", "F": 0, "E": "E1", "R": 119}
    try:
        if kind == "gate":
            L.GateState(target).consume("G2_CLOSED", {"by": idx})
        elif kind == "plan":
            L.precommit_configs(target, [cfg])
        elif kind == "pass":
            L.append_outcome(target, dict(cfg, C={"i": 0}), "PASSED", {"auc": 0.9}, 1.0)
        print("OK")
    except (L.GateViolationError, L.LedgerError):
        print("REFUSED")
""")


def _race(tmp_path: Path, kind: str, target: Path, n: int = 8) -> list:
    go = tmp_path / f"go_{kind}"
    procs = [subprocess.Popen([sys.executable, "-c", RACE_CHILD, kind, str(target), str(go), str(i)],
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=_child_env())
             for i in range(n)]
    go.write_text("go")
    results = []
    for proc in procs:
        out, err = proc.communicate(timeout=180)
        assert proc.returncode == 0, err
        results.append(out.strip())
    return results


def test_mf09_concurrent_consumers_cross_process(tmp_path):
    results = _race(tmp_path, "gate", tmp_path / "gate_state.json")
    assert results.count("OK") == 1 and results.count("REFUSED") == 7
    assert list(ledger.GateState(tmp_path / "gate_state.json").load()) == ["G2_CLOSED"]
    p = tmp_path / "l.jsonl"
    assert _race(tmp_path, "plan", p).count("OK") == 8
    records = ledger.read_ledger(p)
    assert [r["seq"] for r in records] == list(range(8)) and len(ledger.planned_keys(records)) == 8
    results = _race(tmp_path, "pass", p)                                  # all race for one terminal outcome
    assert results.count("OK") == 1
    assert sum(r["status"] == "PASSED" for r in ledger.read_ledger(p)) == 1
    assert not list(tmp_path.glob("*.tmp"))                                # unique temp files cleaned up


def test_all_five_gates_irreversible(tmp_path):
    gs = ledger.GateState(tmp_path / "gate_state.json")
    pins = {"frozen_bundle_sha256": "e" * 64, "final_ledger_sha256": "9" * 64}
    with pytest.raises(ledger.GateViolationError):
        gs.record("G4_LOCKED_READ")                           # needs G3_FROZEN
    with pytest.raises(ledger.GateViolationError):
        gs.record("G3_FROZEN", {"frozen_bundle_sha256": "nope", "final_ledger_sha256": "9" * 64})
    with pytest.raises(ledger.GateViolationError):
        gs.record("G3_FROZEN", {"frozen_bundle_sha256": "e" * 64})
    with pytest.raises(ledger.GateViolationError):
        gs.record("NOT_A_GATE")
    gs.record("G2_CLOSED")
    gs.record("G3_FROZEN", pins)
    gs.consume("G4_LOCKED_READ")
    gs.record("Q_EVAL_JOINED")
    gs.consume("G5_SEALED_ONCE")
    for gate in ledger.GATES:
        assert gs.is_set(gate)
        with pytest.raises(ledger.GateViolationError):
            gs.record(gate, pins)
        with pytest.raises(ledger.GateViolationError):
            gs.assert_open(gate)
    gs.assert_frozen_bundle("e" * 64)
    with pytest.raises(ledger.GateViolationError):
        gs.assert_frozen_bundle("f" * 64)


# ====================================================================== total decision tree (SPEC-1.19-RD-04)


def test_eval_g0_total_enumeration():
    names = S.G0_CORE_CONDITIONS + S.G0_COMMIT_CONDITIONS
    assert len(names) == 8 and set(names) == set(S.G0_CONDITIONS)
    seen = set()
    for bits in itertools.product((True, False), repeat=len(names)):
        cond = dict(zip(names, bits))
        core_ok = all(cond[n] for n in S.G0_CORE_CONDITIONS)
        commit_ok = all(cond[n] for n in S.G0_COMMIT_CONDITIONS)
        want = "BLOCKED_G0" if not core_ok else ("G0_PENDING_COMMIT" if not commit_ok else "G0_PASS")
        assert S.eval_g0(cond) == want
        seen.add(want)
    assert seen == {"BLOCKED_G0", "G0_PENDING_COMMIT", "G0_PASS"}
    assert S.eval_g0({}) == "BLOCKED_G0"
    only_commit_missing = {n: True for n in S.G0_CORE_CONDITIONS}
    assert S.eval_g0(only_commit_missing) == "G0_PENDING_COMMIT"
    assert S.eval_g0(dict.fromkeys(names, 1)) == "BLOCKED_G0"        # not literally True


@pytest.mark.parametrize("d96,d192,want", [
    (5.0, 2.57, "RETIRED_G1A"), (5.0, math.nan, "RETIRED_G1A"), (None, None, "RETIRED_G1A"),
    (2.57, 3.5, "M2_COARSE"), (math.nan, 3.5, "M2_COARSE"),
    (2.58, 3.27, "M2_MARGINAL"), (2.58, 2.58, "M2_MARGINAL"),
    (2.58, 3.28, "M2_FULL"), (9.0, 9.0, "M2_FULL"),
])
def test_eval_g1a_membrane(d96, d192, want):
    assert S.eval_g1a_membrane(d96, d192) == want


def test_eval_g1_precedence():
    good = {"d_single_96": 3.0, "d_single_192": 3.5, "d_fused_96": 1.0, "d_fused_192": 1.0}
    assert S.eval_g1(False, True, True, good, good)["route"] == "INVALID_EVALUATOR"
    assert S.eval_g1(None, True, True, good, good)["route"] == "INVALID_EVALUATOR"
    assert S.eval_g1(True, False, True, good, good)["route"] == "GREP"
    r = S.eval_g1(True, True, True, good, good)
    assert r["route"] == "M2_PROCEED" and r["membranes"] == {"IM": "M2_FULL", "OM": "M2_FULL"}
    fused_only = {"d_single_96": 1.0, "d_single_192": 1.0, "d_fused_96": 3.0, "d_fused_192": 3.5}
    assert S.eval_g1(True, True, True, fused_only, fused_only)["membranes"]["IM"] == "M2_FULL"
    single = S.eval_g1(True, True, False, fused_only, fused_only)            # rule 3 failed: single view only
    assert single["single_view_only"] and single["route"] == "SKIPP"
    assert S.eval_g1(True, True, True, {}, good)["membranes"]["IM"] == "RETIRED_G1A"
    assert S.eval_g1a_route("RETIRED_G1A", "M2_COARSE") == "M2_PROCEED"


def _g2_metrics(s204, s306, s408, **over):
    m = {"n_env_windows": 100, "n_null_windows": 100, "n_paired": 100, "n_shams": 50, "n_intact": 100,
         "n_maps_by_pop": dict.fromkeys(S.MAP_SUPPORT_POPULATIONS, 3), "nan_fraction": 0.1,
         "injections_per_length": {204: 30, 306: 30, 408: 30}, "auc_102": 0.86, "displaced_null_calibrated": True,
         "splice_noise_within_15pct": True, "mf02_v": 1.15, "intact_rate": 0.01, "sham_rate": 0.02,
         "paired_agreement": 0.40, "stratum_delta_s408_pp": 15.0, "S": {204: s204, 306: s306, 408: s408}}
    m.update(over)
    return m


def test_mf02_replicated_floors_and_mode_awareness():
    f = S.eval_g2_membrane
    # The Round 1 reproduction: IUT with 48 shams and 48 intact controls used to give PASS_FULL.
    assert f("OM", "M2_FULL", _g2_metrics(1, 1, 1, mode="IUT", n_shams=48, n_intact=48), mode="IUT") == "UNRESOLVED"
    for mode in S.DETECTION_MODES:
        ok = _g2_metrics(1, 1, 1, mode=mode)
        assert f("OM", "M2_FULL", ok, mode=mode) == "PASS_FULL"
        assert f("OM", "M2_FULL", dict(ok, n_shams=49), mode=mode) == "UNRESOLVED"
        assert f("OM", "M2_FULL", dict(ok, n_intact=99), mode=mode) == "UNRESOLVED"
        assert f("OM", "M2_FULL", dict(ok, n_intact=100.0), mode=mode) == "UNRESOLVED"     # integer counts only
        assert f("OM", "M2_FULL", dict(ok, n_shams=True), mode=mode) == "UNRESOLVED"
        assert set(S.g2_floor_failures(dict(ok, n_shams=None, n_intact=None), mode)) == {"n_shams", "n_intact"}
    # Replicated modes need counts that declare that mode; pooled single-view counts are not replicated counts.
    undeclared = _g2_metrics(1, 1, 1)
    assert f("OM", "M2_FULL", undeclared, mode="single_view") == "PASS_FULL"
    for mode in S.REPLICATED_MODES:
        assert f("OM", "M2_FULL", undeclared, mode=mode) == "UNRESOLVED"
        assert "mode" in S.g2_floor_failures(undeclared, mode)
    assert f("OM", "M2_FULL", _g2_metrics(1, 1, 1, mode="IUT"), mode="fused_T_F") == "UNRESOLVED"
    assert f("OM", "M2_FULL", _g2_metrics(1, 1, 1, mode="IUT"), mode="single_view") == "UNRESOLVED"
    with pytest.raises(ValueError):
        f("OM", "M2_FULL", undeclared, mode="fused")


def test_mf02_per_population_map_support():
    f = S.eval_g2_membrane
    for pop in S.MAP_SUPPORT_POPULATIONS:
        by_pop = dict.fromkeys(S.MAP_SUPPORT_POPULATIONS, 3)
        by_pop[pop] = 2
        assert f("OM", "M2_FULL", _g2_metrics(1, 1, 1, n_maps_by_pop=by_pop)) == "UNRESOLVED", pop
        assert S.g2_floor_failures(_g2_metrics(1, 1, 1, n_maps_by_pop=by_pop)) == [f"maps_{pop}"]
    # A single aggregate n_maps is no substitute for per-population support.
    scalar = {k: v for k, v in _g2_metrics(1, 1, 1).items() if k != "n_maps_by_pop"}
    assert f("OM", "M2_FULL", dict(scalar, n_maps=10)) == "UNRESOLVED"
    explicit = dict(scalar, **{f"n_maps_{p}": 3 for p in ("intact", "sham", "env", "null", "paired")},
                    n_maps_inj={"204": 3, "306": 3, "408": 3})                   # JSON-style string keys
    assert f("OM", "M2_FULL", explicit) == "PASS_FULL"
    assert f("OM", "M2_FULL", dict(explicit, n_maps_inj={"204": 3, "306": 3})) == "UNRESOLVED"


def test_mf03_g2_missing_or_invalid_measurements_unresolved():
    f = S.eval_g2_membrane
    # The Round 1 reproduction: missing / NaN S(204) with passing S(306/408) gave PASS_COARSE_306_408.
    assert f("OM", "M2_FULL", _g2_metrics(None, 0.6, 0.6)) == "UNRESOLVED"
    assert f("OM", "M2_FULL", _g2_metrics(math.nan, 0.6, 0.6)) == "UNRESOLVED"
    assert f("OM", "M2_FULL", _g2_metrics(0.6, 0.6, 0.6, S={306: 0.6, 408: 0.6})) == "UNRESOLVED"
    for over in ({"S": {204: 1.2, 306: 0.6, 408: 0.6}}, {"S": {204: -0.1, 306: 0.6, 408: 0.6}},
                 {"auc_102": 1.5}, {"auc_102": None}, {"intact_rate": -0.01}, {"sham_rate": math.inf},
                 {"paired_agreement": "0.5"}, {"stratum_delta_s408_pp": -1.0}, {"mf02_v": -1.0},
                 {"nan_fraction": -0.1}, {"S": None}):
        assert f("OM", "M2_FULL", _g2_metrics(0.6, 0.6, 0.6, **over)) == "UNRESOLVED", over
    assert S.g2_domain_failures(_g2_metrics(None, 0.6, 0.6)) == ["S_204"]


def test_eval_g2_membrane_states():
    f = S.eval_g2_membrane
    assert f("OM", "RETIRED_G1A", _g2_metrics(1, 1, 1)) == "SKIPPED_G1A"
    assert f("OM", "M2_FULL", _g2_metrics(1, 1, 1, n_maps_by_pop=dict.fromkeys(S.MAP_SUPPORT_POPULATIONS, 2))) \
        == "UNRESOLVED"
    assert f("OM", "M2_FULL", _g2_metrics(1, 1, 1, nan_fraction=0.11)) == "UNRESOLVED"
    assert f("OM", "M2_FULL", _g2_metrics(1, 1, 1, injections_per_length={204: 30, 306: 29, 408: 30})) == "UNRESOLVED"
    assert f("OM", "M2_FULL", _g2_metrics(1, 1, 1, n_paired=100.0)) == "UNRESOLVED"     # floors are integers
    assert f("OM", "M2_FULL", _g2_metrics(1, 1, 1, auc_102=0.859)) == "FAIL"
    assert f("IM", "M2_FULL", _g2_metrics(1, 1, 1, auc_102=0.80)) == "PASS_FULL"
    assert f("OM", "M2_FULL", _g2_metrics(1, 1, 1, mf02_v=1.16)) == "FAIL"
    assert f("OM", "M2_FULL", _g2_metrics(1, 1, 1, mf02_v=0.85)) == "PASS_FULL"          # exact boundary
    assert f("OM", "M2_FULL", _g2_metrics(1, 1, 1, sham_rate=0.021)) == "FAIL"
    assert f("OM", "M2_FULL", _g2_metrics(1, 1, 0.59)) == "FAIL"
    assert f("OM", "M2_FULL", _g2_metrics(0.6, 0.6, 0.6)) == "PASS_FULL"
    assert f("OM", "M2_FULL", _g2_metrics(0.59, 0.6, 0.6)) == "PASS_COARSE_306_408"
    assert f("OM", "M2_FULL", _g2_metrics(0.1, 0.59, 0.6)) == "EXPLORATORY_408_ONLY"
    assert f("OM", "M2_FULL", _g2_metrics(0.9, 0.5, 0.9)) == "EXPLORATORY_408_ONLY"    # non-monotonic
    with pytest.raises(ValueError):
        f("XM", "M2_FULL", {})


def test_eval_g2_route_total():
    states = ("SKIPPED_G1A", "UNRESOLVED", "FAIL", "PASS_FULL", "PASS_COARSE_306_408", "EXPLORATORY_408_ONLY")
    for im, om in itertools.product(states, repeat=2):
        r = S.eval_g2_route(im, om)
        if im == om == "PASS_FULL":
            assert r == "BRANCH_A_DUAL"
        elif om == "PASS_FULL":
            assert r == "BRANCH_A_SINGLE_OM"
        elif im == "PASS_FULL":
            assert r == "BRANCH_A_SINGLE_IM"
        elif "PASS_COARSE_306_408" in (im, om):
            assert r == "BRANCH_B_COARSE"
        else:
            assert r == "BRANCH_C_D_CLOSED"


OK_S0 = {"bf1_5px": 0.75, "coverage": 0.70, "med_disp_px": 5.0, "ordering_err": 0.02}


def test_eval_g3_trigger_and_admission():
    assert S.eval_g3_track_s_trigger(OK_S0) == (False, [])
    launch, reasons = S.eval_g3_track_s_trigger(dict(OK_S0, coverage=0.69))
    assert launch and reasons == ["coverage<0.70"]
    launch, reasons = S.eval_g3_track_s_trigger({"bf1_5px": 0.5, "coverage": 0.5, "med_disp_px": 9.0,
                                                 "ordering_err": 0.5})
    assert launch and reasons == ["bf1_5px<0.75", "coverage<0.70", "med_disp>5.0", "ordering_err>0.02"]
    s0 = {"bf1_5px": 0.76, "coverage": 0.80, "loc_error_px": 4.0}
    s1 = {"bf1_5px": 0.79, "med_disp_px": 4.0, "coverage": 0.78, "ordering_err": 0.01, "border_closures": 0,
          "repeatability_degradation": 0.05, "loc_error_px": 3.9, "max_metric_regression": 0.0}
    assert S.eval_g3_admission(s1, s0) == (True, [])
    assert "no_win_over_s0" in S.eval_g3_admission(dict(s1, bf1_5px=0.78), s0)[1]
    assert S.eval_g3_admission(dict(s1, bf1_5px=0.77, loc_error_px=3.4), s0)[0]          # 15% error drop
    assert "coverage_loss>5pp" in S.eval_g3_admission(dict(s1, coverage=0.749), s0)[1]
    assert "border_closures!=0" in S.eval_g3_admission(dict(s1, border_closures=True), s0)[1]
    # The Round 2 reproduction: a negative candidate localization error manufactured a 125% error drop.
    s0_r2 = {"bf1_5px": 0.76, "coverage": 0.80, "loc_error_px": 4.0}
    s1_r2 = dict(s1, bf1_5px=0.76, coverage=0.80, loc_error_px=-1.0)
    assert S.eval_g3_admission(s1_r2, s0_r2) == (False, ["invalid_s1_metrics"])
    for bad in (-1.0, math.nan, math.inf, -math.inf, None, "3.0", True):
        admitted, reasons = S.eval_g3_admission(dict(s1, loc_error_px=bad), s0)
        assert not admitted and "invalid_s1_metrics" in reasons, bad
        admitted, reasons = S.eval_g3_admission(s1, dict(s0, loc_error_px=bad))
        assert not admitted and "s0_metrics_incomplete_or_invalid" in reasons, bad
    for key in ("repeatability_degradation", "max_metric_regression"):
        for bad in (-0.01, math.nan, None):
            admitted, reasons = S.eval_g3_admission(dict(s1, **{key: bad}), s0)
            assert not admitted and "invalid_s1_metrics" in reasons, (key, bad)
    for key, bad in (("med_disp_px", -1.0), ("ordering_err", 1.5), ("ordering_err", math.nan),
                     ("bf1_5px", math.inf)):
        admitted, reasons = S.eval_g3_admission(s1, dict(s0, **{key: bad}))
        assert not admitted and "s0_metrics_incomplete_or_invalid" in reasons, (key, bad)
    # The valid comparison still admits after the stricter domain checks.
    assert S.eval_g3_admission(s1, dict(s0, med_disp_px=4.5, ordering_err=0.01)) == (True, [])


def test_mf03_gpu_trigger_needs_measured_s0_failure():
    # The Round 1 reproduction: an empty S0 record used to launch GPU Track S.
    assert S.eval_g3_track_s_trigger({}) == (False, ["s0_metrics_incomplete_or_invalid"])
    for bad in (None, [], {"bf1_5px": 0.5}, dict(OK_S0, bf1_5px=math.nan), dict(OK_S0, coverage=None),
                dict(OK_S0, coverage=1.2), dict(OK_S0, ordering_err=-0.1), dict(OK_S0, med_disp_px=-1.0),
                dict(OK_S0, med_disp_px=math.inf), dict(OK_S0, bf1_5px=True), dict(OK_S0, coverage="0.5")):
        assert S.eval_g3_track_s_trigger(bad) == (False, ["s0_metrics_incomplete_or_invalid"]), bad
        assert not S.s0_metrics_valid(bad)


def test_sf01_g3_boundaries_and_domains():
    s0 = {"bf1_5px": 0.76, "coverage": 0.80, "loc_error_px": 4.0}
    s1 = {"bf1_5px": 0.79, "med_disp_px": 5.0, "coverage": 0.75, "ordering_err": 0.02, "border_closures": 0,
          "repeatability_degradation": 0.10, "loc_error_px": 3.9, "max_metric_regression": 0.02}
    # The Round 1 reproduction: coverage 0.80 -> 0.75 (exactly 5.0 pp) was rejected by binary rounding.
    assert S.eval_g3_admission(s1, s0) == (True, [])
    assert S.eval_g3_admission(dict(s1, bf1_5px=0.789), s0)[1] == ["no_win_over_s0"]   # BF1 gain 0.029
    assert S.eval_g3_admission(dict(s1, bf1_5px=0.77, loc_error_px=3.4), s0) == (True, [])   # exactly 15% drop
    assert S.eval_g3_admission(dict(s1, bf1_5px=0.77, loc_error_px=3.41), s0)[1] == ["no_win_over_s0"]
    assert "coverage_loss>5pp" in S.eval_g3_admission(dict(s1, coverage=0.7499), s0)[1]
    assert "repeatability_degradation>10%" in S.eval_g3_admission(dict(s1, repeatability_degradation=0.1001), s0)[1]
    assert "metric_regression>0.02" in S.eval_g3_admission(dict(s1, max_metric_regression=0.0201), s0)[1]
    # Out-of-domain or missing evidence is refused, never admitted.
    for bad_s1 in (dict(s1, coverage=1.5), dict(s1, bf1_5px=None), {k: v for k, v in s1.items() if k != "ordering_err"}):
        assert "s1_metrics_incomplete_or_invalid" in S.eval_g3_admission(bad_s1, s0)[1]
    for bad_s0 in ({"bf1_5px": 0.76, "loc_error_px": 4.0}, dict(s0, coverage=1.1), dict(s0, bf1_5px=-0.2),
                   dict(s0, loc_error_px=-1.0)):
        admitted, reasons = S.eval_g3_admission(s1, bad_s0)
        assert not admitted and "s0_metrics_incomplete_or_invalid" in reasons, bad_s0
    assert not S.eval_g3_admission(None, None)[0]


def _g4_reference(q, geom, morph, dnq_flag, calib, conc, win, mf04, n_pass):
    if q == "UNSUBMITTED":
        return "AWAITING_HUMAN_LOCK"
    if not geom:
        return "L0"
    dnq = dnq_flag or not calib or n_pass not in (1, 2)
    if dnq or q in ("INSUFFICIENT_PACKET", "HUMAN_REFERENCE_UNRELIABLE"):
        return "L2" if morph else "L1"
    if conc < 4:
        return "L3_VALID_NULL_PE4"
    if not win or mf04:
        return "L3_NO_SUPERIORITY_CLAIM"
    return "L4" if n_pass == 1 else "L5_PROVISIONAL_DEV"


def test_eval_g4_exhaustive_cartesian():
    bools = (True, False)
    seen = set()
    n = 0
    for combo in itertools.product(S.Q_EVAL_STATES, bools, bools, bools, bools, (0, 3, 4, 10), bools, bools,
                                   (0, 1, 2, 3)):
        got = S.eval_g4(*combo)
        assert got == _g4_reference(*combo), combo
        assert got in S.G4_LEVELS
        seen.add(got)
        n += 1
    assert n == 4 * 2 ** 4 * 4 * 2 ** 2 * 4 == 4096
    assert seen == set(S.G4_LEVELS)
    with pytest.raises(ValueError):
        S.eval_g4("BOGUS", True, True, False, True, 4, True, False, 2)
    # Non-integer counts fail closed (never read as a valid-null concordance count).
    assert S.eval_g4("VALID", True, True, False, True, 4.0, True, False, 2) == "L2"
    assert S.eval_g4("VALID", True, False, False, True, 4, True, False, True) == "L1"


def test_mf04_g4_rejects_malformed_evidence():
    g4 = S.eval_g4
    good = ("VALID", True, True, False, True, 4, True, False, 2)
    assert g4(*good) == "L5_PROVISIONAL_DEV"
    # The Round 1 reproductions.
    assert g4("VALID", True, True, None, True, 4, True, None, 2) == "L2"            # was L5_PROVISIONAL_DEV
    assert g4("VALID", True, True, False, True, None, True, False, 2) == "L2"       # was L3_VALID_NULL_PE4
    # Negative flags must be literal False; clearing flags literal True; counts real ints in range.
    malformed = {3: (None, 0, "False", []), 4: (None, 1, "True"), 5: (None, -1, 25, 4.0, True, "4"),
                 6: (None, 1, "True"), 7: (None, 0, "False"), 8: (None, 3, 2.0, True, -1)}
    for idx, values in malformed.items():
        for v in values:
            args = list(good)
            args[idx] = v
            assert g4(*args) == "L2", (idx, v)                                         # morphometry passes -> L2
            args[2] = False
            assert g4(*args) == "L1", (idx, v)
    for geometry in (None, 1, "True"):
        assert g4("VALID", geometry, True, False, True, 4, True, False, 2) == "L0"
    assert g4("VALID", True, "True", True, True, 4, True, False, 2) == "L1"           # morphometry not literally True
    assert g4("VALID", True, True, False, True, 0, False, None, 1) == "L2"           # mf04 flag must be a bool
    assert g4("VALID", True, True, False, True, 0, True, False, 1) == "L3_VALID_NULL_PE4"
    assert g4("VALID", True, True, False, True, 24, True, False, 1) == "L4"
    for q in (None, "", "valid", "L2"):
        with pytest.raises(ValueError):
            g4(q, *good[1:])


def test_mf04_g5_rejects_unknown_states_and_keeps_morphology_exception():
    elig = S.eval_g5_eligibility
    # The Round 1 reproduction: unknown Q_eval used to permit morphology eligibility.
    assert elig("morphology_only", True, 0, True, "L2", None, True) == "DEV_ONLY_READY"
    assert elig("morphology_only", True, 0, True, "L2", "INSUFFICIENT_PACKET", True) == "SEALED_MORPHOLOGY_ELIGIBLE"
    for bad in ({"q": "valid"}, {"level": "L9"}, {"level": None}, {"morph": "yes"}, {"morph": None},
                {"signoff": "yes"}, {"crit": None}, {"crit": True}, {"crit": 0.0}, {"replay": 1}):
        args = {"scope": "morphology_only", "signoff": True, "crit": 0, "replay": True, "level": "L2",
                "q": "INSUFFICIENT_PACKET", "morph": True}
        args.update(bad)
        assert elig(args["scope"], args["signoff"], args["crit"], args["replay"], args["level"], args["q"],
                    args["morph"]) == "DEV_ONLY_READY", bad
    assert elig("detection", True, 0, True, "L4", "VALID") == "SEALED_DETECTION_ELIGIBLE"
    assert elig("detection", True, 0, True, "L4", "VALID", None) == "DEV_ONLY_READY"


def test_eval_g5_eligibility_and_outcome_separated():
    levels = S.G4_LEVELS
    elig_seen, out_seen = set(), set()
    for scope, signoff, crit, replay, level, q, morph in itertools.product(
            ("detection", "morphology_only", "other"), (True, False), (0, 1, None), (True, False), levels,
            S.Q_EVAL_STATES, (True, False)):
        e = S.eval_g5_eligibility(scope, signoff, crit, replay, level, q, morph)
        assert e in S.G5_ELIGIBILITY
        elig_seen.add(e)
        if e == "SEALED_DETECTION_ELIGIBLE":
            assert scope == "detection" and signoff and crit == 0 and replay and q == "VALID"
            assert level in S.DETECTION_SCOPE_LEVELS
        if e == "SEALED_MORPHOLOGY_ELIGIBLE":
            assert scope == "morphology_only" and morph and level in S.MORPHOLOGY_SCOPE_LEVELS
            assert level != "AWAITING_HUMAN_LOCK" and q != "UNSUBMITTED"
        pending = S.eval_g5(scope, signoff, crit, replay, level, q, morph)
        assert not pending.endswith(("_PASS", "_FAIL"))                     # never claims before execution
        assert pending == S.eval_g5_outcome(e)
        out_seen.add(pending)
    assert elig_seen == set(S.G5_ELIGIBILITY)
    assert out_seen == {"DEV_ONLY_READY", "SEALED_DETECTION_AUTHORIZED_PENDING",
                        "SEALED_MORPHOLOGY_AUTHORIZED_PENDING"}
    assert S.eval_g5_eligibility("morphology_only", True, 0, True, "L2", "INSUFFICIENT_PACKET", True) \
        == "SEALED_MORPHOLOGY_ELIGIBLE"
    assert S.eval_g5_eligibility("detection", True, 0, True, "L2", "INSUFFICIENT_PACKET") == "DEV_ONLY_READY"


@pytest.mark.parametrize("elig,executed,met,want", [
    ("DEV_ONLY_READY", False, None, "DEV_ONLY_READY"),
    ("SEALED_DETECTION_ELIGIBLE", False, True, "SEALED_DETECTION_AUTHORIZED_PENDING"),
    ("SEALED_DETECTION_ELIGIBLE", True, True, "SEALED_DETECTION_PASS"),
    ("SEALED_DETECTION_ELIGIBLE", True, False, "SEALED_DETECTION_FAIL"),
    ("SEALED_DETECTION_ELIGIBLE", True, None, "SEALED_DETECTION_FAIL"),
    ("SEALED_MORPHOLOGY_ELIGIBLE", False, None, "SEALED_MORPHOLOGY_AUTHORIZED_PENDING"),
    ("SEALED_MORPHOLOGY_ELIGIBLE", True, True, "SEALED_MORPHOLOGY_PASS"),
    ("SEALED_MORPHOLOGY_ELIGIBLE", True, False, "SEALED_MORPHOLOGY_FAIL"),
])
def test_eval_g5_outcome(elig, executed, met, want):
    assert S.eval_g5_outcome(elig, executed=executed, criteria_met=met) == want
    assert want in S.G5_OUTCOMES


def test_eval_g5_outcome_rejects_bad_input():
    with pytest.raises(ValueError):
        S.eval_g5_outcome("DEV_ONLY_READY", executed=True)
    with pytest.raises(ValueError):
        S.eval_g5_outcome("SEALED_PASS")
    assert S.eval_g5("detection", True, 0, True, "L4", "VALID", executed=True, criteria_met=True) \
        == "SEALED_DETECTION_PASS"


def test_conformal_nc_ge_99_or_unresolved():
    assert S.conformal_status(98)["status"] == "UNRESOLVED"
    r = S.conformal_status(99)
    assert r["status"] == "CONFORMAL_1PCT_RESOLVABLE" and r["alpha_min"] == pytest.approx(0.01)
    assert S.conformal_status(-1)["status"] == S.conformal_status(True)["status"] == "UNRESOLVED"


def test_cp_independent_0_298_vs_0_299_vs_fail():
    pytest.importorskip("scipy")
    a = S.certify_false_call_rate(0, 298, independent=True)
    b = S.certify_false_call_rate(0, 299, independent=True)
    c = S.certify_false_call_rate(5, 299, independent=True)
    d = S.certify_false_call_rate(0, 299, independent=False)
    assert a["label"] == "observed_screen_only"
    assert b["label"] == "certified_1pct" and b["cp_upper_95"] == pytest.approx(0.00997, abs=5e-5)
    assert c["label"] == "FAIL_1PCT_BOUND" and c["cp_upper_95"] > 0.01
    assert d["label"] == "observed_screen_only"
    assert S.certify_false_call_rate(0.0, 299, True)["label"] == "observed_screen_only"


def test_density_step_manifest_rule():
    assert S.mf02_status(1.15, 0.10) == "PASS"
    assert S.mf02_status(0.85, 0.0) == "PASS"
    assert S.mf02_status(1.16, 0.0) == "UNRESOLVED"
    assert S.mf02_status(0.8499, 0.0) == S.mf02_status(1.1501, 0.0) == "UNRESOLVED"
    assert S.mf02_status(1.0, 0.11) == "UNRESOLVED"
    assert S.mf02_status(math.nan, 0.0) == S.mf02_status(None, 0.0) == "UNRESOLVED"


def test_mf03_status_rules_reject_out_of_domain_evidence():
    # The Round 1 reproductions: mf02_status(1, -1) gave PASS and mf04_status(-1) gave COMPARABLE.
    assert S.mf02_status(1, -1) == "UNRESOLVED"
    assert S.mf04_status(-1) == "UNRESOLVED"
    for v, frac in ((1.0, 1.5), (1.0, math.nan), (-1.0, 0.0), (math.inf, 0.0), (True, 0.0), (1.0, True),
                    ("1.0", 0.0), (1.0, "0.0")):
        assert S.mf02_status(v, frac) == "UNRESOLVED", (v, frac)
    for rate in (-0.001, 1.01, math.nan, math.inf, True, "0.0", None):
        assert S.mf04_status(rate) == "UNRESOLVED", rate
    assert S.mf04_status(0.0) == "COMPARABLE"


def test_comparator_gt_1pct_unresolved():
    assert S.mf04_status(0.01) == "COMPARABLE"
    assert S.mf04_status(0.0101) == S.mf04_status(None) == "UNRESOLVED"


def test_exact_futility_final_denom_preserves_coarse():
    n_final = {"intact": 1000, "sham": 1000, "inj_408": 100}
    prune = functools.partial(S.futility_prune, frozen_denominators_verified=True)
    assert prune(10, 20, 0, 40, n_final) == (False, [])                   # boundaries: 1%, 2%, best S(408) = 60/100
    pruned, why = prune(11, 21, 0, 41, n_final)
    assert pruned and why == ["intact_already_exceeds_1pct_of_final", "sham_already_exceeds_2pct_of_final",
                              "best_possible_s408_below_60pct"]
    assert prune(0, 0, 60, 100, n_final) == (False, [])                   # all injections attempted, S(408) = 60%


def test_sf02_futility_refuses_invalid_or_unfrozen_denominators():
    n_final = {"intact": 1000, "sham": 1000, "inj_408": 100}
    for flag in (None, False, 1, "True"):
        with pytest.raises(ValueError):
            S.futility_prune(0, 0, 0, 0, n_final, frozen_denominators_verified=flag)
    prune = functools.partial(S.futility_prune, frozen_denominators_verified=True)
    # The Round 1 reproduction: zero final injections used to return a pruning decision.
    bad_finals = (dict(n_final, inj_408=0), dict(n_final, intact=0), dict(n_final, sham=-1),
                  dict(n_final, inj_408=100.0), dict(n_final, intact=True), {"intact": 1000, "sham": 1000}, None, [])
    for final in bad_finals:
        with pytest.raises(ValueError):
            prune(0, 0, 0, 0, final)
    for counts in ((0, 0, 5, 4), (0, 0, 0, 101), (-1, 0, 0, 0), (0, -1, 0, 0), (0, 0, -1, 0), (0.0, 0, 0, 0),
                   (0, 0, True, 1), (None, 0, 0, 0)):
        with pytest.raises(ValueError):
            prune(*counts, n_final)
    # The Round 2 reproduction: more false calls than final trials used to return a pruning decision.
    small = {"intact": 100, "sham": 50, "inj_408": 30}
    for counts in ((101, 51, 0, 0), (101, 0, 0, 0), (0, 51, 0, 0)):
        with pytest.raises(ValueError):
            prune(*counts, small)
    assert prune(100, 50, 0, 0, small)[0]                                  # every trial a false call: still valid


# ====================================================================== census boundaries and per-mode availability


def test_sf03_ms0_edge_inclusive_boundary():
    hi = S.TILE_PX - 1 - 32                                                  # 4063: 32 px from the far edge
    xy = np.array([[32, 2000], [33, 2000], [2000, 32], [2000, 33], [hi, 2000], [hi - 1, 2000], [2000, hi],
                   [2000, hi - 1], [0, 0]], float)
    assert pa.ms0_edge_mask(xy).tolist() == [True, False, True, False, True, False, True, False, True]
    assert pa.MS0_EDGE_PX == 32 and pa.MS2_SEAM_PX == 64 and pa.MS3_NEIGHBOUR_PX == 20.0


def test_sf03_ms2_seam_band_inclusive_boundary():
    seam = {"overlap_x0_native": 3890.0, "overlap_y0_native": 0.0, "overlap_x1_native": 4095.0,
            "overlap_y1_native": 4095.0, "seam_mid_x_native": 3993.0, "seam_mid_y_native": 2048.0}   # vertical seam
    xy = np.array([[3993 - 64, 1000], [3993 - 64.001, 1000], [3993 + 64, 1000], [3993 + 64.001, 1000],
                   [3993, 4095 + 64], [3993, 4095 + 64.5]], float)
    assert pa.seam_band_mask(xy, seam).tolist() == [True, False, True, False, True, False]


def test_sf03_ms3_neighbour_inclusive_boundary():
    tree = pa.cKDTree(np.array([[0.0, 0.0]]))
    q = np.array([[20.0, 0.0], [12.0, 16.0], [20.000001, 0.0], [0.0, 19.5], [0.0, 21.0]])
    assert pa.within_distance(tree, q, 20.0).tolist() == [True, True, False, True, False]
    assert pa.inclusive_bound(20.0) > 20.0 and pa.inclusive_bound(20.0) - 20.0 < 1e-12


def test_blocks_in_run_and_replicated_minimum():
    assert pa.REPLICATED_MIN_ROWS == 256
    assert pa.blocks_in_run(255) == (0, 0) and pa.blocks_in_run(256) == (1, 1)
    assert pa.blocks_in_run(448) == (2, 1) and pa.blocks_in_run(512) == (2, 2)


def _synthetic_records(n_cells, maps=(TUNE_A,)):
    return [{"searchmap": maps[i % len(maps)], "blocks_packed_excl_ms0123": 1 + (i % 2),
             "blocks_strict_excl_ms0123": 1} for i in range(n_cells)]


def test_mf07_mode_availability_per_membrane_and_mode():
    records = _synthetic_records(120) + [{"searchmap": TUNE_B, "blocks_packed_excl_ms0123": 0,
                                          "blocks_strict_excl_ms0123": 0}]
    arcs = [{"map": TUNE_A, "cell": f"c{i}", "n_rows": 256} for i in range(40)]
    arcs += [{"map": TUNE_A, "cell": "short", "n_rows": 255}, {"map": TUNE_B, "cell": "b0", "n_rows": 512}]
    out = pa.mode_availability(records, arcs, [TUNE_A])
    assert set(out) == set(pa.DETECTION_MODES) == set(S.DETECTION_MODES)
    for mode in pa.DETECTION_MODES:
        assert set(out[mode]) == {"IM", "OM"} and out[mode]["IM"] == out[mode]["OM"]
        for leaf in out[mode].values():
            assert leaf["status"] == "M0_ANNOTATION_UPPER_BOUND_ESTIMATE"
    single = out["single_view"]["OM"]
    assert (single["n_c"], single["cells"], single["blocks_packed"], single["blocks_strict"]) == (120, 120, 180, 120)
    assert single["conformal_status"] == "CONFORMAL_1PCT_RESOLVABLE"
    assert single["intact_floor_100_met"] and single["sham_floor_50_met"]
    for mode in pa.REPLICATED_MODES:
        rep = out[mode]["OM"]
        assert (rep["n_c"], rep["blocks_packed"], rep["overlap_arcs_ge256"]) == (40, 40, 40)   # 255-row arc excluded
        assert rep["conformal_status"] == "UNRESOLVED"
        assert not rep["intact_floor_100_met"] and not rep["sham_floor_50_met"]
    # A replicated cell needs n_c >= 99 AND both control floors before it is resolvable.
    many = [{"map": TUNE_A, "cell": f"c{i}", "n_rows": 256} for i in range(100)]
    assert pa.mode_availability(records, many, [TUNE_A])["IUT"]["IM"]["conformal_status"] == \
        "CONFORMAL_1PCT_RESOLVABLE"
    few_cells = [{"map": TUNE_A, "cell": f"c{i % 50}", "n_rows": 256} for i in range(120)]
    rep = pa.mode_availability(records, few_cells, [TUNE_A])["fused_T_F"]["OM"]
    assert rep["n_c"] == 50 and rep["blocks_packed"] == 120 and rep["conformal_status"] == "UNRESOLVED"
    empty = pa.mode_availability([], [], [TUNE_A])
    assert empty["single_view"]["OM"]["n_c"] == 0 and empty["IUT"]["OM"]["conformal_status"] == "UNRESOLVED"


def test_sf04_shared_file_read_wording():
    doc = pa.__doc__ + pa.IndexData.__doc__
    assert "read and parsed in full" in doc and "retained" in doc
    assert "zero locked" not in doc.lower().replace("zero locked or sealed rows are retained", "")
    if AUDIT_SCRIPT.is_file():
        head = AUDIT_SCRIPT.read_text(encoding="utf-8").split('"""')[1]
        assert "in full" in head and "Only index and annotation files of the 10 tune SearchMaps are read" not in head


# ====================================================================== M0 outputs and release manifest


@needs_m0
def test_mf07_m0_census_per_fold_membrane_mode():
    census = json.loads((M0_DIR / "tune_cell_census.json").read_text())
    bmm = census["by_membrane_by_mode"]
    assert bmm["status"] == "M0_ANNOTATION_UPPER_BOUND_ESTIMATE" and bmm["modes"] == list(S.DETECTION_MODES)
    assert len(bmm["folds"]) == 5
    blocks = [bmm["pooled_10_maps"]] + bmm["folds"]
    for k, block in enumerate(bmm["folds"]):
        assert block["fold"] == k and block["calibration"] == S.tune_fold(k)["calibration"]
        assert block["by_mode"]["single_view"]["OM"]["n_c"] == census["folds"][k]["n_c_calibration"]
    for block in blocks:
        assert block["status"] == "M0_ANNOTATION_UPPER_BOUND_ESTIMATE"
        for mode in S.DETECTION_MODES:
            leaves = block["by_mode"][mode]
            assert set(leaves) == {"IM", "OM"} and leaves["IM"] == leaves["OM"]
            assert leaves["OM"]["status"] == "M0_ANNOTATION_UPPER_BOUND_ESTIMATE"
        for mode in S.REPLICATED_MODES:             # replicated overlap is below the n_c / control floors at M0
            assert block["by_mode"][mode]["OM"]["conformal_status"] == "UNRESOLVED"
    pooled = bmm["pooled_10_maps"]["by_mode"]
    assert pooled["single_view"]["OM"]["n_c"] == census["conformal_audit"]["n_c_pooled_10_maps"]
    assert pooled["IUT"]["OM"]["blocks_packed"] == census["pooled_10_maps"]["overlap_replicated_blocks_packed"]
    assert census["e1_futility_denominators"]["futility_pruning_enabled"] is False
    assert "zero locked_dev or sealed_test rows are retained" in census["scope"]          # SF-04 wording


@needs_m0
def test_m0_census_outputs():
    census = json.loads((M0_DIR / "tune_cell_census.json").read_text())
    assert sorted(census["maps"]) == sorted(S.TUNE_IDS)
    for block in ("e1_futility_denominators", "conformal_audit"):
        assert census[block]["status"] == "M0_ANNOTATION_UPPER_BOUND_ESTIMATE"
        assert "NOT final" in census[block]["note"]
    assert census["e1_futility_denominators"]["futility_pruning_enabled"] is False
    text = (M0_DIR / "tune_cell_census.json").read_text()
    assert not any(i in text for i in S.LOCKED_IDS | S.SEALED_IDS)
    assert len(census["folds"]) == 5
    for f in census["folds"]:
        assert f["in_fold_threshold_label"] == "observed_screen_only" and f["n_c_calibration"] < 99


@needs_m0
def test_m0_run_record_and_digests():
    run = json.loads((M0_DIR / "run_record.json").read_text())
    assert run["g0"]["status"] in ("G0_PENDING_COMMIT", "G0_PASS")
    assert set(run["g0"]["failures"]) <= set(S.G0_COMMIT_CONDITIONS)
    assert run["firewall"]["all_denied"] and run["firewall"]["mode"] == "TUNE_ONLY"
    for name, digest in run["outputs_sha256"].items():
        assert S.sha256_file(M0_DIR / name) == digest, name
    split_sha = (M0_DIR / "split_1_19_v2.sha256").read_text().split()[0]
    assert split_sha == S.sha256_file(M0_DIR / "split_1_19_v2.json")
    auth = json.loads((M0_DIR / "dec42_authorization.json").read_text())
    assert auth["status"] == "RATIFIED_IN_SESSION" and auth["planning_synthesis_exception_ratified"] is True
    assert auth["t0_jst"] == "2026-12-16T00:58:45+09:00" and auth["cpu_workers_cap"] == 24
    assert auth["copyright_holder"] == "Okayama University"
    assert len(run["outputs_sha256"]) == 6
    for doc in (PROTOCOL, NOTES):                    # MN-01: all six hashed artifacts are listed with their digests
        if doc.is_file():
            text = doc.read_text(encoding="utf-8")
            for name, digest in run["outputs_sha256"].items():
                assert digest in text, (doc.name, name)
    if NOTES.is_file():
        assert "five digests" not in NOTES.read_text(encoding="utf-8")


@needs_m0
def test_mn02_run_record_argv_round_trips():
    run = json.loads((M0_DIR / "run_record.json").read_text())
    argv = run["argv"]
    assert isinstance(argv, list) and all(isinstance(a, str) for a in argv)
    assert shlex.split(run["command"]) == ["python", "scripts/tb_1_19_audit.py", *argv]
    assert argv[argv.index("--cpu-workers-cap") + 1] == "24" and "--authorization-recorded" in argv
    assert run["firewall"]["all_denied"] and len(run["firewall"]["probes"]) >= 9
    for probe in ("listdir_dir_fd", "stat_with_dir_fd", "open_with_dir_fd"):
        assert run["firewall"]["probes"][probe] == "DENIED"


@needs_m0
def test_m0_frozen_audit_records_anchors():
    audit = json.loads((M0_DIR / "frozen_pilot_audit.json").read_text())
    assert audit["ok"] and audit["n_files"] == 19
    for rel, f in audit["files"].items():
        assert f["anchor_commit"] == pa.FROZEN_ANCHOR_COMMIT[rel]
        assert f["anchor_blob_match"] and f["working_tree_match"] and f["git_diff_clean"]


def test_release_manifest_excludes_dev_audit_module():
    if not MANIFEST.is_file():
        pytest.skip("release manifest is not in this checkout")
    manifest = json.loads(MANIFEST.read_text())
    listed = manifest.get("extra_copied", []) + manifest.get("base_modules", [])
    assert not any(re.search(r"pilot_1_19|bm_1_11|column_|claim_lint_1_19", p) for p in listed)
    # pilot_adapters.py may ship in M5 solely for the portable 23-file digest checks: it must import no dev module.
    adapters = SRC / "mic_agent/tilebac_1_19/pilot_adapters.py"
    if adapters.is_file():
        imports = [line for line in adapters.read_text(encoding="utf-8").splitlines()
                   if re.match(r"\s*(from|import)\s", line)]
        assert not any(re.search(r"pilot_1_19|bm_1_11|column_", line) for line in imports), imports


def test_mn03_manifest_future_export_names_exclusions():
    if not MANIFEST.is_file():
        pytest.skip("release manifest is not in this checkout")
    notes = " ".join(json.loads(MANIFEST.read_text())["notes"])
    assert "fig3a_cell_overlay.json" in notes and "claim_lint_1_19.py" in notes
    assert "tilebac_1_19/*.py" not in notes                  # no wildcard that would sweep in the dev adapter


# ====================================================================== audit CLI (MF-01), always in a subprocess

AUDIT_CHILD = textwrap.dedent(r"""
    import importlib.util, json, shutil, sys
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("tb_audit_under_test", sys.argv[1])
    A = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(A)                       # installs and locks TUNE_ONLY in this child only
    tmp, m0 = Path(sys.argv[2]), Path(sys.argv[3])
    ceilings = {"gpu_h_target": 18.0, "gpu_h_hard": 22.0, "gpu_h_replay_reserve": 2.5, "rd19_m0_gpu_h": 0.0,
                "cpu_workers_cap": 24}
    good = {"decision_id": A.EXPECTED_DECISION_ID, "status": "RATIFIED_IN_SESSION", "authorization_recorded": True,
            "scope": "Full RD19", "gpu_share": "RTX 3090 <= 18.0 GPU-h target / 22.0 GPU-h hard cap / 2.5 GPU-h "
                                               "replay reserve (shared with active 2.4/1.11)",
            "cpu_workers_cap": 24, "planning_synthesis_exception_ratified": True, "resource_ceilings": ceilings,
            "copyright_holder": "Okayama University", "t0_jst": "2026-12-16T00:58:45+09:00"}
    cases = {"good": good, "none": None, "bad_id": dict(good, decision_id="BAD"),
             # The Round 2 reproductions: a denied scope, a share without a reserve and empty ceilings were accepted.
             "scope_denied": dict(good, scope="Full RD19 denied"), "scope_prefix": dict(good, scope="Full RD19x"),
             "gpu_no_reserve": dict(good, gpu_share="RTX 3090 no reserve"),
             "gpu_negated": dict(good, gpu_share=good["gpu_share"] + "; unlimited override"),
             "gpu_extra_number": dict(good, gpu_share=good["gpu_share"] + " plus 40.0 GPU-h"),
             "gpu_missing_number": dict(good, gpu_share="RTX 3090 <= 18.0 GPU-h target / 2.5 GPU-h replay reserve"),
             # The Round 3 reproduction: the right numbers in swapped roles were accepted.
             "gpu_role_swap": dict(good, gpu_share="RTX 3090 <= 18.0 GPU-h target / 2.5 GPU-h hard cap / "
                                                   "22.0 GPU-h replay reserve"),
             "ceilings_empty": dict(good, resource_ceilings={}), "ceilings_none": dict(good, resource_ceilings=None),
             "ceilings_hard": dict(good, resource_ceilings=dict(ceilings, gpu_h_hard=40.0)),
             "ceilings_int": dict(good, resource_ceilings=dict(ceilings, gpu_h_target=18)),
             "ceilings_m0_gpu": dict(good, resource_ceilings=dict(ceilings, rd19_m0_gpu_h=1.0)),
             "ceilings_cap": dict(good, resource_ceilings=dict(ceilings, cpu_workers_cap=12)),
             "ceilings_bool_cap": dict(good, resource_ceilings=dict(ceilings, cpu_workers_cap=True)),
             "ceilings_extra": dict(good, resource_ceilings=dict(ceilings, gpu_h_bonus=5.0)),
             "id_prefix": dict(good, decision_id=A.EXPECTED_DECISION_ID + "x"),
             "bool_cap": dict(good, cpu_workers_cap=True), "cap_25": dict(good, cpu_workers_cap=25),
             "cap_0": dict(good, cpu_workers_cap=0), "cap_str": dict(good, cpu_workers_cap="24"),
             "scope_any": dict(good, scope="anything"), "gpu_any": dict(good, gpu_share="some GPU"),
             "t0_naive": dict(good, t0_jst="2026-12-16T00:58:45"), "t0_none": dict(good, t0_jst=None),
             "not_recorded": dict(good, authorization_recorded=False), "status": dict(good, status="NOT_RECORDED"),
             "unratified": dict(good, planning_synthesis_exception_ratified=None)}
    out = {"mode": A.isolation.current_mode(),
           "auth": {k: A.authorization_failures(v) for k, v in cases.items()},
           "census_minimal": A.census_failures({"maps": sorted(A.S.TUNE_IDS),
                                                "status": "M0_ANNOTATION_UPPER_BOUND_ESTIMATE"}),
           "census_none": A.census_failures(None),
           "empty_integrity": A.artifact_integrity(tmp / "empty")}
    out["empty_integrity"].pop("actual_sha256")
    cond = A.g0_conditions(tmp / "empty", good, True, True, {"ok": True}, A.artifact_integrity(tmp / "empty"))
    out["empty_g0"] = A.S.eval_g0(cond)
    if (m0 / "run_record.json").is_file():
        real = json.loads((m0 / "tune_cell_census.json").read_text())
        out["real_census"] = A.census_failures(real)
        out["real_integrity_ok"] = A.artifact_integrity(m0)["ok"]
        real_cond = A.g0_conditions(m0, json.loads((m0 / A.AUTH_FILE).read_text()), True, True, {"ok": True},
                                    A.artifact_integrity(m0))
        out["real_core"] = {k: real_cond[k] for k in A.S.G0_CORE_CONDITIONS}
        out["real_no_by_mode"] = A.census_failures({k: v for k, v in real.items() if k != "by_membrane_by_mode"})
        import copy

        def edit(fn):
            c = copy.deepcopy(real)
            fn(c)
            return A.census_failures(c)

        def leaf(c, fold, mode, mem):
            block = c["by_membrane_by_mode"]["pooled_10_maps"] if fold is None else c["by_membrane_by_mode"]["folds"][fold]
            return block["by_mode"][mode][mem]

        out["census_tampered"] = {
            # The Round 2 reproduction: fold 0 IUT IM n_c = 9999 used to pass.
            "iut_nc_9999": edit(lambda c: leaf(c, 0, "IUT", "IM").update(n_c=9999)),
            "sv_cells_plus1": edit(lambda c: [leaf(c, 1, "single_view", m).update(cells=leaf(c, 1, "single_view", m)["cells"] + 1)
                                              for m in ("IM", "OM")]),
            "fused_blocks_150": edit(lambda c: [leaf(c, 2, md, m).update(blocks_packed=150, intact_floor_100_met=True,
                                                                         sham_floor_50_met=True)
                                                for md in ("fused_T_F", "IUT") for m in ("IM", "OM")]),
            "flag_flip": edit(lambda c: [leaf(c, None, "single_view", m).update(conformal_status="UNRESOLVED")
                                         for m in ("IM", "OM")]),
            "alpha_wrong": edit(lambda c: [leaf(c, 3, "IUT", m).update(alpha_min=0.001) for m in ("IM", "OM")]),
            "fold_label": edit(lambda c: c["folds"][4].update(in_fold_threshold_label="conformal_1pct_resolvable")),
            "fold_nc": edit(lambda c: c["folds"][0].update(n_c_calibration=c["folds"][0]["n_c_calibration"] + 1)),
            "per_map_cells": edit(lambda c: c["per_map"][sorted(c["per_map"])[0]].update(cells=0)),
            "pooled_blocks": edit(lambda c: c["pooled_10_maps"].update(blocks_packed_excl_ms0123=1)),
            "cell_dropped": edit(lambda c: c["cells"].pop()),
            "cell_foreign_map": edit(lambda c: c["cells"][0].update(searchmap="20990101_000000")),
            "status_by_mode": edit(lambda c: c["by_membrane_by_mode"].update(status="FINAL")),
            "status_conformal": edit(lambda c: c["conformal_audit"].update(status="FINAL")),
            "status_denominators": edit(lambda c: c["e1_futility_denominators"].update(status="FINAL")),
            "denominator_inflated": edit(lambda c: c["e1_futility_denominators"]["single_view"]["IM"].update(
                N_intact_final=5000)),
            "conformal_pooled": edit(lambda c: c["conformal_audit"].update(n_c_pooled_10_maps=500)),
        }
        tampered = []
        for name in A.HASHED_OUTPUTS:                # every hashed artifact, altered or missing, blocks G0
            for how in ("edit", "remove"):
                copy = tmp / f"m0_{name}_{how}"
                shutil.copytree(m0, copy)
                target = copy / name
                if how == "edit":
                    target.write_bytes(target.read_bytes() + b" ")
                else:
                    target.unlink()
                integ = A.artifact_integrity(copy)
                c = A.g0_conditions(copy, good, True, True, {"ok": True}, integ)
                tampered.append([name, how, integ["ok"], A.S.eval_g0(c)])
        out["tampered"] = tampered
        split = json.loads((m0 / "split_1_19_v2.json").read_text())
        out["split_ok"] = A.split_failures(split)
        split["folds"][0]["eval"], split["folds"][0]["fit"][0] = split["folds"][0]["fit"][0:1], split["folds"][0]["eval"][0]
        out["split_swapped"] = A.split_failures(split)
    print(json.dumps(out))
""")


@needs_audit_cli
def test_mf01_audit_predicates_fail_closed(tmp_path):
    (tmp_path / "empty").mkdir()
    proc = subprocess.run([sys.executable, "-c", AUDIT_CHILD, str(AUDIT_SCRIPT), str(tmp_path), str(M0_DIR)],
                          capture_output=True, text=True, timeout=600, env=_child_env(), cwd=str(tmp_path))
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert out["mode"] == "TUNE_ONLY"
    auth = out["auth"]
    assert auth.pop("good") == [] and auth.pop("none") == ["record_not_a_mapping"]
    expected_field = {"bad_id": "decision_id", "id_prefix": "decision_id",
                      "scope_any": "scope", "gpu_any": "gpu_share", "t0_naive": "t0_jst", "t0_none": "t0_jst",
                      "not_recorded": "authorization_recorded", "status": "status",
                      "unratified": "planning_synthesis_exception_ratified",
                      "scope_denied": "scope", "scope_prefix": "scope", "gpu_no_reserve": "gpu_share",
                      "gpu_negated": "gpu_share", "gpu_extra_number": "gpu_share", "gpu_missing_number": "gpu_share",
                      "gpu_role_swap": "gpu_share"}
    expected_field.update({k: "resource_ceilings" for k in auth if k.startswith("ceilings_")})
    for case, field in expected_field.items():
        assert auth[case] == [field], (case, auth[case])
    # An invalid CPU cap also contradicts the ratified ceilings' cap of 24.
    for case in ("bool_cap", "cap_25", "cap_0", "cap_str"):
        assert auth[case] == ["cpu_workers_cap", "resource_ceilings"], (case, auth[case])
    # The Round 1 reproduction: a census holding only the map list and two status strings used to pass.
    assert {"cells", "per_map", "folds", "conformal_audit", "e1_futility_denominators",
            "by_membrane_by_mode"} <= set(out["census_minimal"])
    assert out["census_none"] == ["not_a_mapping"]
    assert not out["empty_integrity"]["ok"] and len(out["empty_integrity"]["missing"]) == 6
    assert out["empty_g0"] == "BLOCKED_G0"
    if HAS_M0:
        assert out["real_census"] == [] and out["real_integrity_ok"] is True
        assert all(out["real_core"].values()), out["real_core"]
        assert out["real_no_by_mode"] == ["by_membrane_by_mode"]
        for case, fails in out["census_tampered"].items():   # internally contradictory census evidence never passes
            assert fails, case
        iut = out["census_tampered"]["iut_nc_9999"]
        assert "by_membrane_by_mode:fold0/IUT/IM:n_c>calibration_map_cells" in iut
        assert "by_membrane_by_mode:fold0/IUT/IM:need_n_c<=cells<=pooled_cells" in iut
        assert out["census_tampered"]["cell_dropped"][0] == "cells"
        assert len(out["tampered"]) == 12
        for name, how, ok, g0 in out["tampered"]:
            assert ok is False and g0 == "BLOCKED_G0", (name, how)
        assert out["split_ok"] == [] and out["split_swapped"] == ["folds"]


@needs_audit_cli
@pytest.mark.parametrize("change", [
    {"--decision-id": "BAD"}, {"--cpu-workers-cap": "25"}, {"--cpu-workers-cap": "0"},
    {"--t0-jst": None}, {"--authorization-recorded": None}, {"--gpu-share": "any GPU"},
    {"--scope": "Full RD19 denied"}, {"--gpu-share": "RTX 3090 no reserve"},
])
def test_mf01_bootstrap_refuses_before_census_or_write(tmp_path, change):
    # Every other argument is the exact approved allocation, so each refusal is caused by the one change alone.
    if not MANIFEST.is_file():
        pytest.skip("tb_1_19_audit bootstrap reads release manifest")
    args = {"--decision-id": "DEC" "-42", "--t0-jst": "2026-12-16T00:58:45+09:00", "--scope": "Full RD19",
            "--gpu-share": "RTX 3090 <= 18.0 GPU-h target / 22.0 GPU-h hard cap / 2.5 GPU-h replay reserve",
            "--cpu-workers-cap": "24", "--authorization-recorded": ""}
    for key, value in change.items():
        if value is None:
            args.pop(key)
        else:
            args[key] = value
    out_dir = tmp_path / "out"
    argv = [a for k, v in args.items() for a in ((k,) if v == "" else (k, v))]
    proc = subprocess.run([sys.executable, str(AUDIT_SCRIPT), *argv, "--out", str(out_dir)],
                          capture_output=True, text=True, timeout=600, cwd=str(REPO))
    assert proc.returncode == 2, (proc.returncode, proc.stderr)
    assert "refused before any census or write" in proc.stderr
    assert not out_dir.exists()


# ====================================================================== RD19-M1 (SPEC-1.19-RD-01, SPEC-1.19-RD-02)
#
# Synthetic fixtures only (plus one guarded tune-tile smoke test in a child process). Conventions as in the
# modules: a ribbon is ``[rows s, columns u]`` with the membrane on the centre column, and a membrane is darker
# than its surroundings (``RIDGE_POLARITY = -1``).

M1_WIDTH = 2 * S.MARGIN_B_V2 + 1
M1_LENGTHS = (24, 48, 96, 144, 192)


def _m1_ridge(centre, amp, n, width=M1_WIDTH, sigma_u=1.5):
    """Dark Gaussian ridge ``[n, width]`` of depth ``amp`` centred at ``u = centre[s]``."""
    u = np.arange(width) - (width - 1) // 2
    centre = np.broadcast_to(np.asarray(centre, float), (n,))
    return -amp * np.exp(-0.5 * ((u[None, :] - centre[:, None]) / sigma_u) ** 2)


def _m1_noise(rng, shape, phi_s=0.0):
    """Unit-variance noise, AR(1) with coefficient ``phi_s`` along the rows (white across ``u``)."""
    x = rng.standard_normal(shape)
    if phi_s:
        gain = math.sqrt(1.0 - phi_s * phi_s)
        x[1:] *= gain
        for r in range(1, shape[0]):
            x[r] += phi_s * x[r - 1]
    return x


def _m1_ribbon(rng, n=384, width=M1_WIDTH, amp=2.2, phi_s=0.0, centre=0.0):
    return _m1_noise(rng, (n, width), phi_s) + _m1_ridge(centre, amp, n, width)


def _m1_bytes(a) -> bytes:
    return np.ascontiguousarray(a).tobytes()


# ---------------------------------------------------------------------- package exports


@pytest.mark.m1
def test_m1_package_exports_resolve_and_stay_lazy():
    import mic_agent.tilebac_1_19 as pkg
    assert pkg.SUBMODULES == ("schema", "isolation", "ledger", "geometry", "registration", "glrt", "taxonomy",
                              "morphometry", "falsifiers", "scheduler", "denoising", "losses", "unet", "acquisition",
                              "freeze")
    assert len(set(pkg.__all__)) == len(pkg.__all__) and "pilot_adapters" not in pkg.__all__
    for name in pkg.__all__:
        assert getattr(pkg, name) is not None, name
    for name, module in pkg._LAZY_EXPORTS.items():
        assert getattr(pkg, name) is getattr(getattr(pkg, module), name), name
    assert set(pkg._LAZY_EXPORTS) <= set(dir(pkg))
    with pytest.raises(AttributeError):
        pkg.no_such_name
    assert glrt.E0_BASELINES == pkg.E0_BASELINES and len(pkg.E0_BASELINES) == 7
    # A firewall child must be able to install the hook before numpy, scipy or torch are imported.
    code = ("import sys\nimport mic_agent.tilebac_1_19 as p\nfrom mic_agent.tilebac_1_19 import isolation\n"
            "early = [m for m in ('numpy', 'scipy', 'torch') if m in sys.modules]\n"
            "p.dp_cut_ribbon, p.phase_correlate_2d, p.glrt_scan_block\n"
            "print(early, 'numpy' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=180, env=_child_env())
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "[] True"


# ---------------------------------------------------------------------- geometry and LWO (SPEC-1.19-RD-01)


@pytest.mark.m1
@pytest.mark.parametrize("window,closed", [((140, 180), False), ((0, 30), False), ((296, 320), False),
                                           ((300, 330), True)])
def test_m1_dp_cut_bit_identical_outside_hold(window, closed):
    rng = np.random.default_rng(1903)
    n, width = 320, 65
    wander = 4.0 * np.sin(2.0 * np.pi * np.arange(n) / 160.0)
    x = _m1_ribbon(rng, n, width, amp=3.0, centre=wander)
    hold = geom.hold_rows(n, window, S.MARGIN_B_V2, closed)
    rows = np.arange(window[0], window[1]) % n
    assert hold.sum() == min(n, window[1] + 24) - max(0, window[0] - 24) if not closed else hold.sum() == 30 + 48
    assert hold[rows].all()
    ref = geom.dp_cut_ribbon(x, window, closed=closed)
    assert np.array_equal(ref.in_hold, hold) and ref.hold == (window[0] - 24, window[1] + 24)
    assert ref.ribbon.shape == (n, M1_WIDTH) and ref.quality["n_hold_rows"] == hold.sum()
    assert ref.quality["n_solved_rows"] == n - hold.sum() and not ref.quality["dp_failed"]
    assert np.abs(ref.offset - wander)[~hold].max() <= 1.5          # the integer path follows the membrane outside H
    assert np.abs(np.diff(ref.offset)).max() <= 1
    mutations = {
        "huge": lambda b: 1e7 + 1e6 * rng.standard_normal(b.shape),
        "nan": lambda b: np.full(b.shape, np.nan),
        "inf": lambda b: np.where(rng.random(b.shape) < 0.5, np.inf, -np.inf),
        "bright_ridge": lambda b: b - 2.0 * _m1_ridge(-9.0, 50.0, len(b), width),
    }
    for name, mutate in mutations.items():
        y = x.copy()
        y[rows] = mutate(x[rows])
        got = geom.dp_cut_ribbon(y, window, closed=closed)
        assert np.array_equal(got.offset, ref.offset), name          # all rows, the straight line across H included
        assert _m1_bytes(got.ribbon[~hold]) == _m1_bytes(ref.ribbon[~hold]), name
        assert np.array_equal(got.valid[~hold], ref.valid[~hold]), name
    # The whole of H = W (+) 24 is unread, not only W.
    y = x.copy()
    y[hold] = 1e9
    assert np.array_equal(geom.dp_cut_ribbon(y, window, closed=closed).offset, ref.offset)
    # Control: the same mutation is visible to a solve without a window, and a change outside H moves the result.
    y = x.copy()
    y[rows] = mutations["bright_ridge"](x[rows])
    assert not np.array_equal(geom.dp_cut_ribbon(y, closed=closed).offset, geom.dp_cut_ribbon(x, closed=closed).offset)
    outside = np.flatnonzero(~hold)[:12]
    z = x.copy()
    z[outside] += 50.0
    assert _m1_bytes(geom.dp_cut_ribbon(z, window, closed=closed).ribbon[~hold]) != _m1_bytes(ref.ribbon[~hold])


@pytest.mark.m1
def test_m1_dp_cut_closed_ring_wraparound():
    rng = np.random.default_rng(1904)
    n = 240
    s = np.arange(n)
    wander = 3.0 * np.sin(2.0 * np.pi * s / n) + 2.0 * np.cos(4.0 * np.pi * s / n)        # periodic on the ring
    x = _m1_ribbon(rng, n, amp=3.0, centre=wander)
    ring = geom.dp_cut_ribbon(x, closed=True, search_half=8)
    assert abs(int(ring.offset[0]) - int(ring.offset[-1])) <= 1     # the path closes on itself
    assert np.abs(ring.offset - wander).max() <= 1.5 and ring.quality["n_solved_rows"] == n   # integer path
    assert not ring.in_hold.any() and ring.window is None and ring.hold is None
    # A window across the seam wraps: H = rows 206..239 and 0..33.
    hold = geom.hold_rows(n, (230, 250), closed=True)
    assert sorted(np.flatnonzero(hold)) == list(range(0, 34)) + list(range(206, 240))
    assert not geom.hold_rows(n, (230, 250), closed=False)[:34].any()                    # an open curve does not wrap
    with pytest.raises(ValueError):
        geom.hold_rows(n, (10, 10))
    cut = geom.dp_cut_ribbon(x, (230, 250), closed=True, search_half=8)
    assert np.array_equal(cut.in_hold, hold) and cut.quality["n_solved_rows"] == n - 68
    assert np.abs(cut.offset - wander)[~hold].max() <= 1.5
    # Across H the path is the rounded straight line between the two solved neighbours (rows 205 and 34).
    line = np.interp(np.r_[206:240, 240:274], [205, 274], [cut.offset[205], cut.offset[34]])
    assert np.array_equal(cut.offset[np.r_[206:240, 0:34]], np.rint(line).astype(int))
    y = x.copy()
    y[np.arange(230, 250) % n] = -1e8
    got = geom.dp_cut_ribbon(y, (230, 250), closed=True, search_half=8)
    assert np.array_equal(got.offset, cut.offset) and _m1_bytes(got.ribbon[~hold]) == _m1_bytes(cut.ribbon[~hold])
    with pytest.raises(ValueError):
        geom.dp_cut_ribbon(x[:, :48])                               # even width
    with pytest.raises(ValueError):
        geom.dp_cut_ribbon(x, search_half=25)


@pytest.mark.m1
def test_m1_dp_cut_coupled_om_im_keeps_min_separation():
    rng = np.random.default_rng(1905)
    n, sep = 240, 6.0
    # Each prior ribbon also shows the opposite membrane: the IM is the stronger ridge, 6 px inside the OM.
    om = _m1_noise(rng, (n, M1_WIDTH)) + _m1_ridge(0.0, 2.0, n) + _m1_ridge(-sep, 4.0, n)
    im = _m1_noise(rng, (n, M1_WIDTH)) + _m1_ridge(0.0, 4.0, n) + _m1_ridge(+sep, 2.0, n)
    alone_om = geom.dp_cut_ribbon(om, closed=True, search_half=8)
    alone_im = geom.dp_cut_ribbon(im, closed=True, search_half=8)
    assert np.median(sep + alone_om.offset - alone_im.offset) < 3.0  # uncoupled, both paths sit on the IM
    for window in (None, (100, 130), (230, 250)):
        both = geom.dp_cut_ribbon(om, window, closed=True, partner=im, separation=sep, search_half=8)
        dist = sep + both.offset - both.partner_offset
        assert dist.min() >= 3.0 and both.quality["min_separation_px"] == dist.min()
        out = ~both.in_hold
        assert np.abs(both.offset[out]).max() <= 1 and np.abs(both.partner_offset[out]).max() <= 1
        assert abs(int(both.offset[0]) - int(both.offset[-1])) <= 1
        assert both.partner_ribbon.shape == both.ribbon.shape == (n, M1_WIDTH)
        assert both.partner_valid.all() and both.quality["partner_fraction_beyond_ms4"] == 0.0
    # Coupled LWO: pixels of W in either membrane change nothing outside H.
    window = (230, 250)
    ref = geom.dp_cut_ribbon(om, window, closed=True, partner=im, separation=sep, search_half=8)
    om2, im2 = om.copy(), im.copy()
    rows = np.arange(*window) % n
    om2[rows], im2[rows] = 1e6, np.nan
    got = geom.dp_cut_ribbon(om2, window, closed=True, partner=im2, separation=sep, search_half=8)
    out = ~ref.in_hold
    assert np.array_equal(got.offset, ref.offset) and np.array_equal(got.partner_offset, ref.partner_offset)
    assert _m1_bytes(got.ribbon[out]) == _m1_bytes(ref.ribbon[out])
    assert _m1_bytes(got.partner_ribbon[out]) == _m1_bytes(ref.partner_ribbon[out])
    # The hard floor also holds where the prior separation narrows inside H (restored from the priors alone)
    # and where the priors themselves are closer than the soft range.
    narrow = np.full(n, 8.0)
    narrow[geom.hold_rows(n, (100, 130), closed=True)] = 1.0
    pinched = geom.dp_cut_ribbon(_m1_ribbon(rng, n), (100, 130), closed=True, partner=_m1_ribbon(rng, n),
                                 separation=narrow, search_half=8)
    assert (narrow + pinched.offset - pinched.partner_offset).min() >= 3.0
    assert pinched.quality["min_separation_px"] >= 3.0
    tight = geom.dp_cut_ribbon(_m1_ribbon(rng, n), closed=True, partner=_m1_ribbon(rng, n), separation=4.0,
                               search_half=8, min_separation=3.0)
    assert (4.0 + tight.offset - tight.partner_offset).min() >= 3.0
    with pytest.raises(ValueError):
        geom.dp_cut_ribbon(om, partner=im)                           # a partner needs a separation


def _m1_scene(rng, dx=0.0, dy=0.0, noise=1.0, shape=(200, 216), amp=3.0, centre=(108.0, 100.0), radius=62.0,
              gap=9.0):
    """Synthetic cell: a dark OM ring of ``radius`` and a dark IM ring ``gap`` px inside it, displaced by
    ``(dx, dy)`` and rendered analytically (no interpolation), plus white noise."""
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]].astype(float)
    r = np.hypot(xx - dx - centre[0], yy - dy - centre[1])
    image = -amp * np.exp(-0.5 * ((r - radius) / 1.6) ** 2) - 0.7 * amp * np.exp(-0.5 * ((r - radius + gap) / 1.6) ** 2)
    return image - 0.3 * (r < radius - gap) + noise * rng.standard_normal(shape)


def _m1_ring(centre=(108.0, 100.0), radius=62.0):
    theta = np.linspace(0.0, 2.0 * np.pi, 720, endpoint=False)
    xy = geom.resample_closed(np.column_stack((centre[0] + radius * np.cos(theta), centre[1] + radius * np.sin(theta))))
    normal = geom.outward_normals(xy, True)
    assert np.einsum("ij,ij->i", normal, xy - np.asarray(centre)).min() > 0.99 * radius   # normals point outwards
    return xy, normal


@pytest.mark.m1
def test_m1_lwo_crop_stack_mf02_nan_and_valid_row_accounting():
    rng = np.random.default_rng(1906)
    xy, normal = _m1_ring()
    n = len(xy)
    assert np.allclose(np.hypot(*np.diff(xy, axis=0).T), 1.0, atol=0.02)                  # unit arc-length rows
    image = _m1_scene(rng)
    im_offset = np.full(n, -9.0)
    stack = geom.lwo_crop_stack(image, xy, normal, im_offset, half_width=12, extra_margin=4)
    assert stack.om.shape == stack.im.shape == (n, 33) and stack.core("OM").shape == stack.core("IM").shape == (n, 25)
    assert np.array_equal(stack.u, np.arange(-16, 17)) and (stack.half_width, stack.extra_margin) == (12, 4)
    assert np.array_equal(stack.om[:, 4:-4], stack.core("OM"))
    for name in ("OM", "IM"):                                        # each ridge sits on its own centre column
        profile = stack.core(name).mean(axis=0)
        assert int(np.argmin(profile[8:17])) == 4 and profile[12] < profile[[5, 6, 7, 17, 18]].mean() - 1.0, name
        assert stack.quality[name] == {"n_rows": n, "nan_fraction": 0.0, "valid_fraction": 1.0, "nan_ok": True,
                                       "valid_ok": True, "usable": True}
    # The IM ribbon is the OM ribbon read 9 px further in along the same normals: column c of IM = column c - 9 of OM.
    assert np.allclose(stack.im[:, 9:], stack.om[:, :-9], atol=1e-9)
    assert int(np.argmin(stack.core("OM").mean(axis=0))) == 12 and int(np.argmin(stack.core("IM").mean(axis=0))) == 21
    assert geom.lwo_crop_stack(image, xy, normal, im_offset).core("OM").shape == (n, M1_WIDTH)
    # Non-finite pixels and off-image samples are NaN, flagged invalid and counted sample by sample and row by row.
    holed = image.copy()
    holed[:, :60] = np.nan
    bad = geom.lwo_crop_stack(holed, xy, normal, im_offset, half_width=12, extra_margin=4)
    shifted = geom.lwo_crop_stack(image, xy + np.array([0.0, -45.0]), normal, im_offset, half_width=12)
    for case in (bad, shifted):
        assert np.array_equal(case.om_valid, np.isfinite(case.om)) and np.array_equal(case.im_valid, np.isfinite(case.im))
        for name in ("OM", "IM"):
            core, q = case.core(name), case.quality[name]
            assert q["nan_fraction"] == pytest.approx(np.isnan(core).mean(), abs=1e-12) and q["nan_fraction"] > 0.05
            assert q["valid_fraction"] == pytest.approx(np.isfinite(core).all(axis=1).mean(), abs=1e-12)
            assert q["valid_ok"] is False and q["usable"] is False and q["n_rows"] == n
            assert q["nan_ok"] == (q["nan_fraction"] <= S.MF02_MAX_NAN)
    finite_rows = np.isfinite(bad.core("OM")).all(axis=1)
    assert np.array_equal(bad.core("OM")[finite_rows], stack.core("OM")[finite_rows])     # clean rows are untouched
    # MF-02 floors on exact counts: NaN <= 10% of the samples and >= 85% of the rows finite across the width.
    assert (S.MF02_MAX_NAN, geom.MIN_VALID_FRACTION, registration.MIN_VALID_FRACTION) == (0.10, 0.85, 0.85)

    def quality(n_nan_rows, n_nan_per_row, rows=100, width=10):
        block = np.zeros((rows, width))
        block[:n_nan_rows, :n_nan_per_row] = np.nan
        return geom.ribbon_quality(block)

    assert quality(10, 10)["usable"] and quality(10, 10)["valid_fraction"] == 0.9         # 10.0% NaN, 90% rows
    q = quality(11, 10)
    assert (q["nan_ok"], q["valid_ok"], q["usable"]) == (False, True, False)              # 11.0% NaN
    q = quality(15, 1)
    assert (q["nan_ok"], q["valid_ok"], q["usable"]) == (True, True, True)                # 1.5% NaN, 85% rows
    q = quality(16, 1)
    assert (q["nan_ok"], q["valid_ok"], q["usable"]) == (True, False, False)              # 84% rows
    assert geom.ribbon_quality(np.zeros((0, 9)))["usable"] is False
    assert geom.ribbon_quality(bad.core("OM"), rows=finite_rows)["usable"] is True
    with pytest.raises(ValueError):
        geom.sample_ribbon(image, xy, normal, 12, order=2)


# ---------------------------------------------------------------------- registration (SPEC-1.19-RD-01)


@pytest.mark.m1
@pytest.mark.parametrize("dx,dy", [(0.0, 0.0), (1.37, -2.62), (-3.4, 0.55), (0.25, 0.75), (5.5, -4.5)])
def test_m1_phase_correlate_recovers_subpixel_shift(dx, dy):
    rng = np.random.default_rng(1907)
    for _ in range(3):                                               # independent noise in both views
        a, b = _m1_scene(rng, noise=0.6), _m1_scene(rng, dx, dy, noise=0.6)
        pc = registration.phase_correlate_2d(a, b)
        assert abs(pc.dx - dx) <= 0.15 and abs(pc.dy - dy) <= 0.15, (pc.dx - dx, pc.dy - dy)
        assert pc.peak_snr > 10.0 and pc.valid_fraction == 1.0
    back = registration.phase_correlate_2d(b, a)                     # sign convention: b is a displaced by (+dx, +dy)
    assert abs(back.dx + dx) <= 0.15 and abs(back.dy + dy) <= 0.15
    limited = registration.phase_correlate_2d(a, b, max_shift=8.0)
    assert (limited.dx, limited.dy) == (pc.dx, pc.dy)
    # A non-finite corner gets zero weight: the estimate survives and the usable share is reported.
    holed = b.copy()
    holed[:24, :32] = np.nan
    part = registration.phase_correlate_2d(a, holed)
    assert part.valid_fraction == pytest.approx(1.0 - 24 * 32 / a.size)
    assert abs(part.dx - dx) <= 0.3 and abs(part.dy - dy) <= 0.3


@pytest.mark.m1
def test_m1_phase_correlate_degenerate_inputs():
    rng = np.random.default_rng(1908)
    a = _m1_scene(rng)
    with pytest.raises(ValueError):
        registration.phase_correlate_2d(a, a[:, :-1])
    with pytest.raises(ValueError):
        registration.phase_correlate_2d(a, a, upsample_pad=0)
    empty = registration.phase_correlate_2d(a, np.full(a.shape, np.nan))
    assert math.isnan(empty.dx) and math.isnan(empty.dy) and empty.peak_snr == 0.0 and empty.valid_fraction == 0.0
    noise = registration.phase_correlate_2d(rng.standard_normal(a.shape), rng.standard_normal(a.shape))
    assert noise.peak_snr < registration.phase_correlate_2d(a, _m1_scene(rng)).peak_snr / 3.0


@pytest.mark.m1
def test_m1_registration_accepts_clean_and_rejects_nan_corrupted_views():
    rng = np.random.default_rng(1909)
    xy, normal = _m1_ring()
    rows = slice(20, 260)
    arc, arc_normal = xy[rows], normal[rows]
    prior = (-3.0, 4.0)                                              # (dy, dx) from T to F
    true_dy, true_dx = prior[0] + 0.6, prior[1] - 0.45
    img_t, img_f = _m1_scene(rng), _m1_scene(rng, true_dx, true_dy)
    clean = registration.register_overlap_ribbons(img_t, img_f, prior, arc, normal=arc_normal, half_width=16)
    assert clean.accepted and clean.reason == ""
    assert abs(clean.dx_refined - true_dx) <= 0.25 and abs(clean.dy_refined - true_dy) <= 0.25
    assert clean.ncc_after > clean.ncc_before > 0.5 and clean.peak_snr >= 5.0
    assert clean.nan_fraction == 0.0 and clean.valid_fraction == 1.0
    assert clean.residual_px == pytest.approx(math.hypot(clean.dx_refined - prior[1], clean.dy_refined - prior[0]))
    assert tuple(clean[:7]) == (clean.dx_refined, clean.dy_refined, clean.ncc_before, clean.ncc_after,
                                clean.peak_snr, clean.valid_fraction, clean.accepted)
    block = registration.register_block_views(img_t, img_f, prior, xy, normal, rows=rows, half_width=16)
    assert block == clean
    pair = registration.OverlapPair(searchmap=sorted(S.TUNE_IDS)[0], media="", dev_fold=0, tile_a="a", tile_b="b",
                                    earlier_tile="b", later_tile="a", overlap_w_px=200, overlap_h_px=200,
                                    shift_b_to_a_dx=prior[1], shift_b_to_a_dy=prior[0], ncc_montage_init=math.nan,
                                    ncc_refined=math.nan)
    assert pair.shift_t_to_f_yx == prior
    assert registration.register_block_views(img_t, img_f, pair, xy, normal, rows=rows, half_width=16) == clean

    # MF-02 (a): more than 10% of the compared samples are non-finite in the later view.
    in_f = arc + np.array([true_dx, true_dy])
    blocked = img_f.copy()
    patch = in_f[60:120]
    x0, x1 = int(patch[:, 0].min()) - 20, int(patch[:, 0].max()) + 21
    y0, y1 = int(patch[:, 1].min()) - 20, int(patch[:, 1].max()) + 21
    blocked[max(y0, 0):y1, max(x0, 0):x1] = np.nan
    for result in (registration.register_overlap_ribbons(img_t, blocked, prior, arc, normal=arc_normal, half_width=16),
                   registration.register_block_views(img_t, blocked, prior, xy, normal, rows=rows, half_width=16),
                   registration.register_block_views(blocked, img_t, (-prior[0], -prior[1]), in_f, arc_normal,
                                                     half_width=16)):
        assert not result.accepted and result.reason == "MF02_NAN_FRACTION"
        assert result.nan_fraction > S.MF02_MAX_NAN and result.valid_fraction < 0.85
    # MF-02 (b): few samples are lost (< 10%) but they touch more than 15% of the rows.
    striped = img_f.copy()
    pts = np.rint(in_f[40:90] + 12.0 * arc_normal[40:90]).astype(int)
    striped[pts[:, 1], pts[:, 0]] = np.nan
    for result in (registration.register_overlap_ribbons(img_t, striped, prior, arc, normal=arc_normal, half_width=16),
                   registration.register_block_views(img_t, striped, prior, xy, normal, rows=rows, half_width=16)):
        assert not result.accepted and result.reason == "MF02_VALID_ROWS"
        assert result.nan_fraction <= S.MF02_MAX_NAN and result.valid_fraction < 0.85
        assert result.peak_snr >= 5.0 and result.ncc_after > 0.5     # only the MF-02 row floor rejects it
    # The same stripe on fewer than 15% of the rows is accepted.
    light = img_f.copy()
    pts = np.rint(in_f[40:60] + 12.0 * arc_normal[40:60]).astype(int)
    light[pts[:, 1], pts[:, 0]] = np.nan
    ok = registration.register_overlap_ribbons(img_t, light, prior, arc, normal=arc_normal, half_width=16)
    assert ok.accepted and 0.85 <= ok.valid_fraction < 1.0 and 0.0 < ok.nan_fraction <= S.MF02_MAX_NAN
    # Other fail-closed exits.
    # An unrelated (pure noise) later view: no registration peak and no ribbon correlation. The peak statistic of
    # noise is about 5 to 8 robust SD, so only a floor well above that (here 20) refuses it for certain.
    noise_view = rng.standard_normal(img_t.shape)
    unrelated = registration.register_overlap_ribbons(img_t, noise_view, prior, arc, normal=arc_normal, half_width=16)
    assert unrelated.peak_snr < clean.peak_snr / 4.0
    assert not unrelated.ncc_after > 0.3
    strict = registration.register_overlap_ribbons(img_t, noise_view, prior, arc, normal=arc_normal, half_width=16,
                                                   min_peak_snr=20.0)
    assert not strict.accepted and strict.reason == "LOW_PEAK_SNR"
    assert registration.register_overlap_ribbons(img_t, img_f, prior, arc, normal=arc_normal, half_width=16,
                                                 min_peak_snr=20.0) == clean
    far = registration.register_overlap_ribbons(img_t, img_f, (500.0, 500.0), arc, normal=arc_normal, half_width=16)
    assert not far.accepted and far.reason == "NO_COMMON_CROP" and far.valid_fraction == 0.0
    with pytest.raises(ValueError):
        registration.register_overlap_ribbons(img_t, img_f, prior, arc[:4])


@pytest.mark.m1
def test_m1_overlap_table_is_tune_only():
    tune, locked, sealed = sorted(S.TUNE_IDS)[0], sorted(S.LOCKED_IDS)[0], sorted(S.SEALED_IDS)[0]

    def row(searchmap, fold, **over):
        base = {"searchmap_id": searchmap, "media": "x", "dev_fold": str(fold), "tile_a": "A", "tile_b": "B",
                "earlier_tile": "A", "later_tile": "B", "overlap_w_native_px": "300", "overlap_h_native_px": "4096",
                "shift_b_to_a_dx_native_px": "3796.5", "shift_b_to_a_dy_native_px": "-2.25",
                "ncc_montage_init": "0.5", "ncc_refined": ""}
        return dict(base, **over)

    pairs = registration.parse_overlap_rows([row(tune, 0), row(locked, 2), row(sealed, 0), row("other", 0)])
    assert [p.searchmap for p in pairs] == [tune]
    assert pairs[0].shift_t_to_f_yx == (2.25, -3796.5) and math.isnan(pairs[0].ncc_refined)
    assert registration.parse_overlap_rows([row(tune, 1, earlier_tile="B", later_tile="A")])[0].shift_t_to_f_yx == (
        -2.25, 3796.5)
    assert registration.find_pair(pairs, tune, "B", "A") is pairs[0]
    assert registration.find_pair(pairs, tune, "B", "C") is None
    with pytest.raises(PermissionError):
        registration.parse_overlap_rows([row(tune, 2)])              # a tune map row with a locked fold
    with pytest.raises(PermissionError):
        registration.parse_overlap_rows([row(locked, 2)], maps=[locked])
    with pytest.raises(PermissionError):
        registration.parse_overlap_rows([], maps=[sealed])
    with pytest.raises(ValueError):
        registration.parse_overlap_rows([row(tune, 0, earlier_tile="C")])
    with pytest.raises(PermissionError):
        registration.assert_tune_pairs([registration.OverlapPair(locked, "", 2, "A", "B", "A", "B", 1, 1, 0.0, 0.0,
                                                                 0.0, 0.0)])


# ---------------------------------------------------------------------- GLRT, whitening, E0, S(L), G1 / G1a


def _m1_block_pair(rng, broken, amp=2.2, gap=96, sep=8.0):
    """IM and OM block ribbons (32 + 192 + 32 rows) of one cell. Each shows its own membrane on the centre column
    and the opposite one ``sep`` px away; ``broken`` removes both membranes' own ridge over ``gap`` core rows."""
    n = S.BLOCK_PX + 2 * S.FLANK_V2
    keep = np.ones(n)
    if broken:
        start = S.FLANK_V2 + int(rng.integers(0, S.BLOCK_PX - gap + 1))
        keep[start:start + gap] = 0.0
    wobble = 0.5 * np.sin(2.0 * np.pi * np.arange(n) / 128.0 + rng.uniform(0.0, 2.0 * np.pi))
    return {name: (_m1_noise(rng, (n, M1_WIDTH)) + keep[:, None] * _m1_ridge(wobble, amp, n)
                   + 0.6 * _m1_ridge(wobble + side * sep, amp, n))
            for name, side in (("OM", -1.0), ("IM", +1.0))}


@pytest.mark.m1
def test_m1_e0_baselines_run_and_separate_synthetic_breaks():
    assert glrt.E0_BASELINES == ("P00_legacy_5px_snr", "P01_ridge_untuned", "P02_frozen_v1_raw_ncc",
                                 "P03_detrended_local_contrast", "S00_raw_open_polygon", "S01_ridge_snap",
                                 "S02_coupled_dp_b24")
    s00 = "S00_raw_open_polygon"
    rng = np.random.default_rng(1910)
    scores = {False: [], True: []}
    no_raw = {False: [], True: []}
    for _ in range(30):
        for broken in (False, True):
            pair = _m1_block_pair(rng, broken)
            no_raw[broken].append(glrt.score_e0_baselines(pair, separation=8.0))
            # The synthetic contour is its own raw polygon: the raw ribbon is the block ribbon.
            scores[broken].append(glrt.score_e0_baselines(pair, separation=8.0, raw_ribbons=pair))
    for name in ("IM", "OM"):
        for baseline in glrt.E0_BASELINES:
            assert all(tuple(s[name]) == glrt.E0_BASELINES for s in scores[True] + scores[False])
            pos = [s[name][baseline] for s in scores[True]]
            neg = [s[name][baseline] for s in scores[False]]
            assert np.isfinite(pos).all() and np.isfinite(neg).all(), (name, baseline)
            auc = glrt.compute_auc(pos, neg)
            assert auc > 0.70, (name, baseline, auc)
            assert glrt.compute_d_prime(pos, neg) > 0.0, (name, baseline)
        # MF-3: without a raw open-polygon ribbon S00 is NaN on every block (the smoothed prior never stands in),
        # and the six other baselines are unchanged by the raw ribbon.
        for broken in (False, True):
            for bare, full in zip(no_raw[broken], scores[broken]):
                assert math.isnan(bare[name][s00]) and math.isfinite(full[name][s00])
                assert {k: v for k, v in bare[name].items() if k != s00} == {k: v for k, v in full[name].items()
                                                                           if k != s00}
    # Deterministic; one membrane alone and a separate raw-polygon ribbon are accepted; bad input is refused.
    pair = _m1_block_pair(rng, True)
    first = glrt.score_e0_baselines(pair, separation=8.0, raw_ribbons=pair)
    assert first == glrt.score_e0_baselines({k: v.copy() for k, v in pair.items()}, separation=8.0,
                                            raw_ribbons={k: v.copy() for k, v in pair.items()})
    single = glrt.score_e0_baselines({"OM": pair["OM"]}, raw_ribbons={"OM": pair["OM"]})
    assert set(single) == {"OM"} and np.isfinite(list(single["OM"].values())).all()
    for key in glrt.E0_BASELINES[:6]:                                # the six uncoupled baselines do not see the IM
        assert single["OM"][key] == first["OM"][key], key
    # S00 reads the raw ribbon and nothing else: a raw ribbon for one membrane leaves the other at NaN, and a
    # different raw ribbon moves S00 only.
    half = glrt.score_e0_baselines(pair, separation=8.0, raw_ribbons={"OM": pair["OM"]})
    assert half["OM"][s00] == first["OM"][s00] and math.isnan(half["IM"][s00])
    bare = glrt.score_e0_baselines({"OM": pair["OM"]})
    assert math.isnan(bare["OM"][s00]) and all(math.isfinite(v) for k, v in bare["OM"].items() if k != s00)
    shifted = np.roll(pair["OM"], 3, axis=1)                         # a raw polygon 3 px off the membrane
    moved = glrt.score_e0_baselines({"OM": pair["OM"]}, raw_ribbons={"OM": shifted})
    assert moved["OM"][s00] != single["OM"][s00]
    assert {k: v for k, v in moved["OM"].items() if k != s00} == {k: v for k, v in single["OM"].items() if k != s00}
    with pytest.raises(TypeError):
        glrt.score_e0_baselines({"XX": pair["OM"]})
    with pytest.raises(ValueError):
        glrt.score_e0_baselines({"OM": pair["OM"], "IM": pair["IM"][:-1]})
    with pytest.raises(ValueError):
        glrt.score_e0_baselines({"OM": pair["OM"][:60]})
    with pytest.raises(ValueError):                                  # raw ribbon with other rows than the block
        glrt.score_e0_baselines({"OM": pair["OM"]}, raw_ribbons={"OM": pair["OM"][:-1]})
    # A block that is mostly NaN gives NaN scores for the sliding baselines, not a crash.
    dead = np.full(pair["OM"].shape, np.nan)
    dead[:8] = pair["OM"][:8]
    assert math.isnan(glrt.score_e0_baselines({"OM": dead})["OM"]["P01_ridge_untuned"])


@pytest.mark.m1
def test_m1_ar1_whitening_primitives():
    rng = np.random.default_rng(1911)
    phi = 0.5
    x = _m1_noise(rng, (4000, 9), phi)
    assert glrt.estimate_ar1_phi(x, axis=0) == pytest.approx(phi, abs=0.03)
    assert glrt.estimate_ar1_phi(x, axis=1) == pytest.approx(0.0, abs=0.03)
    white = glrt.ar1_whiten(x, phi, axis=0)
    assert white.shape == x.shape and glrt.estimate_ar1_phi(white, axis=0) < 0.03
    assert white.var() == pytest.approx(1.0 - phi * phi, rel=0.05)   # innovation variance (1 - phi^2) sigma^2
    assert np.array_equal(glrt.ar1_whiten(x, 0.0), x)
    assert (glrt.clip_phi(-0.3), glrt.clip_phi(math.nan), glrt.clip_phi(0.99)) == (0.0, 0.0, glrt.PHI_MAX)
    for n, rho in ((1, 0.5), (8, 0.5), (48, 0.3), (192, 0.9)):       # closed form against the defining sum
        direct = 1.0 + 2.0 * sum((1.0 - k / n) * rho ** k for k in range(1, n))
        assert float(glrt.vif_ar1(n, rho)) == pytest.approx(direct, rel=1e-9)
    assert float(glrt.vif_ar1(96, 0.0)) == 1.0
    ribbon = _m1_ribbon(rng, 2000, phi_s=phi)
    model = glrt.estimate_noise_model(ribbon)
    assert model["ok"] and model["phi_s"] == pytest.approx(phi, abs=0.05) and model["phi_u"] < 0.05
    assert model["sigma2"] == pytest.approx(1.0, rel=0.1)
    assert model["innovation_var"] == pytest.approx(1.0 - phi * phi, rel=0.1)
    assert glrt.estimate_noise_model(ribbon, whitening="none")["innovation_var"] == pytest.approx(1.0, rel=0.1)
    assert glrt.estimate_noise_model(np.full((40, M1_WIDTH), np.nan))["ok"] is False
    with pytest.raises(ValueError):
        glrt.estimate_noise_model(ribbon, whitening="both")
    # The projection is exactly 1 on the template and 0 on every nuisance column, for any radial coefficient.
    template = glrt.estimate_template_ctf_informed(21)
    assert template[10] < 0 and abs(template.sum()) < 1e-9 and np.linalg.norm(template) == pytest.approx(1.0)
    weights, eta = glrt.projection_weights(template, [0.0, 0.4], partner_offset=-8.0)
    assert np.allclose(weights @ template, 1.0) and np.allclose(weights @ glrt.nuisance_basis(21, -8.0, template), 0.0,
                                                               atol=1e-9)
    assert ((0.0 < eta) & (eta <= 1.0)).all()
    assert [glrt.eta_status(v) for v in (0.2, 0.3, 0.6, math.nan)] == ["MS5_UNREADABLE_SNR", "WARN", "OK",
                                                                    "MS5_UNREADABLE_SNR"]


@pytest.mark.m1
def test_m1_ar1_whitener_and_vif_control_null_false_alarms():
    """Intact ribbons with AR(1) noise along the membrane (``phi_s = 0.5``): the two-axis whitener and the
    VIF-corrected arms keep ``T`` at unit variance; the naive independent-rows error inflates the false alarms."""
    rng = np.random.default_rng(1912)
    arms = {"sigma_s_x_sigma_u": {"whitening": "sigma_s_x_sigma_u"},
            "sigma_u_vif": {"whitening": "sigma_u", "vif_correction": True},
            "none_vif": {"whitening": "none", "vif_correction": True},
            "none_naive": {"whitening": "none", "vif_correction": False},
            "sigma_u_naive": {"whitening": "sigma_u", "vif_correction": False}}
    t = {name: [] for name in arms}
    rho_s = []
    for _ in range(400):
        x = _m1_ribbon(rng, 384, phi_s=0.5)
        for name, kwargs in arms.items():
            res = glrt.glrt_score_segments(x, [144], [96], **kwargs)
            assert res["ok"][0] and not res["noise_in_band"][0]
            t[name].append(float(res["T"][0]))
        rho_s.append(float(res["rho_s"][0]))
        assert res["n_window"][0] == 96 and res["n_flank"][0] == 384 - 96 - 48           # H = W (+) 24 left out
    assert np.mean(rho_s) == pytest.approx(0.5, abs=0.08)
    z99 = 2.326                                                      # one-sided 1% point of a unit normal
    for name in ("sigma_s_x_sigma_u", "sigma_u_vif", "none_vif"):
        values = np.asarray(t[name])
        assert abs(values.mean()) < 0.2 and 0.75 <= values.var(ddof=1) <= 1.35, (name, values.var(ddof=1))
        assert (values > z99).mean() <= 0.03, name
    for name in ("none_naive", "sigma_u_naive"):
        values = np.asarray(t[name])
        assert values.var(ddof=1) >= 2.2, (name, values.var(ddof=1))                     # about (1 + phi) / (1 - phi) = 3
        assert (values > z99).mean() >= 0.06, name
        assert (values > z99).mean() >= 3.0 * max((np.asarray(t["sigma_s_x_sigma_u"]) > z99).mean(), 0.01)
    # In the two-axis arm VIF := 1, so the switch changes nothing.
    x = _m1_ribbon(rng, 384, phi_s=0.5)
    a = glrt.glrt_score_segments(x, [144], [96], vif_correction=True)["T"]
    b = glrt.glrt_score_segments(x, [144], [96], vif_correction=False)["T"]
    assert np.array_equal(a, b)


@pytest.mark.m1
def test_m1_glrt_window_is_leave_window_out_and_finds_the_gap():
    rng = np.random.default_rng(1913)
    x = _m1_ribbon(rng, 256)
    broken = glrt.inject_synthetic_break(x, 80, 96)
    changed = np.flatnonzero((broken != x).any(axis=1))
    assert changed.min() >= 80 and changed.max() < 176               # only gap rows, only the ridge band
    assert np.array_equal(broken[:, :14], x[:, :14]) and np.array_equal(broken[:, -14:], x[:, -14:])
    assert np.array_equal(glrt.inject_synthetic_break(x, 80, 96, attenuation=0.0), x)
    with pytest.raises(ValueError):
        glrt.inject_synthetic_break(x, 200, 96)
    with pytest.raises(ValueError):
        glrt.inject_synthetic_break(x, 80, 96, attenuation=1.5)
    for whitening in glrt.WHITENING_MODES:
        intact = glrt.glrt_score_segments(x, [80], [96], whitening=whitening)
        gap = glrt.glrt_score_segments(broken, [80], [96], whitening=whitening)
        assert gap["T"][0] > 6.0 > 4.0 > abs(intact["T"][0]), whitening
        assert gap["amplitude_loss"][0] == pytest.approx(1.0, abs=0.25)
        # theta_flank, the noise model and SE come from the rows outside H only: they do not move with the gap.
        for key in ("theta_flank", "se", "rho_u", "rho_s", "d_prime_analytic"):
            assert gap[key][0] == intact[key][0], (whitening, key)
    scan = glrt.glrt_scan_block(broken)
    assert scan["mf02_valid"] and scan["eta_status"] == "OK" and scan["T_scan"] > 6.0
    assert scan["best_length"] == 96 and abs(scan["best_start"] - 80) <= 12
    assert scan["best_start_core"] == scan["best_start"] - S.FLANK_V2
    # MF-2: the scan is the 28 frozen windows of 24 / 48 / 96 / 192 rows; 144 rows is a splice and G1a row count only.
    assert glrt.DEFAULT_SCAN_SCALES == glrt.SCAN_LENGTHS_PX == tuple(S.SCALES_PX) == (24, 48, 96, 192)
    assert 144 not in glrt.DEFAULT_SCAN_SCALES and 144 in glrt.INJECTION_LENGTHS_PX
    assert glrt.DEFAULT_LENGTHS == glrt.INJECTION_LENGTHS_PX == M1_LENGTHS
    assert set(scan["scores_by_length"]) == set(scan["d_prime_analytic_by_length"]) == {24, 48, 96, 192}
    assert scan["n_candidates"] == glrt.N_SCAN_CANDIDATES == 28 and scan["n_scorable"] == 28
    assert glrt.glrt_scan_block(x)["T_scan"] < scan["T_scan"] / 2.0
    assert len(glrt.scan_candidates(192)[0]) == len(glrt.scan_candidates(192)[1]) == 28
    starts, sizes = glrt.scan_candidates(S.BLOCK_PX, S.SCALES_PX)
    assert [int((sizes == length).sum()) for length in S.SCALES_PX] == [15, 7, 5, 1] and len(starts) == 28
    assert starts.min() == S.FLANK_V2 and (starts + sizes).max() == S.FLANK_V2 + S.BLOCK_PX
    assert len(glrt.scan_candidates(96)[0]) == 7 + 3 + 1                                # 192 does not fit: no window
    for bad in ((144,), (24, 48, 96, 144, 192), (100,)):
        with pytest.raises(ValueError):
            glrt.scan_candidates(192, bad)
        with pytest.raises(ValueError):
            glrt.glrt_scan_block(broken, lengths=bad)
    # A 144-row splice is still scored on request, and the analytic G1a table keeps its reported-only 144 column.
    broken144 = glrt.inject_synthetic_break(x, 56, 144)
    seg = glrt.glrt_score_segments(broken144, starts=[56], lengths=[144])
    assert seg["ok"][0] and seg["T"][0] > 6.0 and seg["n_window"][0] == 144 and seg["lengths"].tolist() == [144]
    assert seg["n_flank"][0] == 256 - 144 - 2 * S.MARGIN_B_V2
    assert seg["T"][0] > abs(glrt.glrt_score_segments(x, starts=[56], lengths=[144])["T"][0]) + 4.0
    scan144 = glrt.glrt_scan_block(broken144)                        # found through the 28 windows, never as "144"
    assert scan144["T_scan"] > 6.0 and scan144["best_length"] in (96, 192) and 144 not in scan144["scores_by_length"]
    d_rows = glrt.analytic_d_prime(x)
    assert tuple(d_rows) == tuple(S.G1A_ROWS) == (96, 144, 192) and all(math.isfinite(v) for v in d_rows.values())
    assert d_rows[144] >= S.D_PRIME_SINGLE and d_rows[96] > d_rows[192] > 0.0           # 192 rows: 2 * 8 baseline rows
    w_starts, w_sizes = glrt.diagnostic_windows(S.BLOCK_PX)
    assert [int((w_sizes == r).sum()) for r in (96, 144, 192)] == [5, 3, 1]
    only144 = glrt.analytic_d_prime(x, rows=(144,))
    assert only144 == {144: d_rows[144]}
    # ... and it is leave-window-out: the 144-row value of a window does not move when that window is wrecked.
    wrecked = x.copy()
    wrecked[56:200] = 1e6
    for key in ("theta_flank", "se", "d_prime_analytic"):
        assert (glrt.glrt_score_segments(wrecked, starts=[56], lengths=[144])[key][0]
                == glrt.glrt_score_segments(x, starts=[56], lengths=[144])[key][0]), key
    # MF-02: a core with too many unusable rows is scored but not valid; an unscorable block is NaN.
    holed = broken.copy()
    holed[40:90, 20:30] = np.nan
    assert glrt.glrt_scan_block(holed)["mf02_valid"] is False
    dead = glrt.glrt_scan_block(np.full(x.shape, np.nan))
    assert math.isnan(dead["T_scan"]) and dead["mf02_valid"] is False and dead["n_scorable"] == 0
    with pytest.raises(ValueError):
        glrt.glrt_score_segments(x, [200], [96])
    with pytest.raises(ValueError):
        glrt.glrt_scan_block(x, whitening="both")


@functools.lru_cache(maxsize=None)
def _m1_curve(amp: float, k: int = 200, seed: int = 119) -> dict:
    """``S(L)`` on ``k`` intact synthetic blocks of 96 + 192 + 96 rows. With ``flank = 96`` a 192-row gap keeps
    ``2 * (96 - 24)`` baseline rows outside ``H``, so its baseline is not the short side."""
    rng = np.random.default_rng([1914, int(round(100 * amp))])
    blocks = [_m1_ribbon(rng, S.BLOCK_PX + 2 * 96, amp=amp) for _ in range(k)]
    return glrt.compute_detectability_curve(blocks, lengths=M1_LENGTHS, alpha=0.01, seed=seed, flank=96)


@pytest.mark.m1
@pytest.mark.parametrize("amp", [2.2, 1.0])
def test_m1_detectability_curve_rises_with_length_at_controlled_fpr(amp):
    curve = _m1_curve(amp)
    assert curve["lengths"] == M1_LENGTHS and curve["alpha"] == 0.01 and curve["n_dropped"] == 0
    assert curve["n_calibration"] == curve["n_eval"] == 100
    assert curve["conformal"]["status"] == S.conformal_status(100)["status"] and curve["conformal"]["resolvable"]
    assert curve["conformal"]["rank"] == 100 and math.isfinite(curve["threshold"])
    assert all(curve["n_injections"][length] == 100 for length in M1_LENGTHS)
    assert curve["fpr_sham"] is None and all(v is None for v in curve["auc_vs_sham"].values())
    s = curve["S"]
    jitter = 1.0 / curve["n_eval"]                                   # one evaluation block
    for short, long in ((24, 48), (48, 96), (96, 192)):
        assert s[short] <= s[long] + jitter, (amp, s)
    assert s[144] >= s[96] - jitter
    assert s[192] >= 0.75 > s[24] if amp == 1.0 else s[192] >= 0.99 and s[192] >= s[24]
    assert s[192] >= S.S_MIN
    assert curve["fpr_intact"] <= 0.03, curve["fpr_intact"]         # empirical intact false-call rate at alpha = 1%
    d = curve["d_prime"]
    assert d[24] < d[48] < d[96] and d[192] >= S.D_PRIME_SINGLE and d[192] > d[48]
    assert all(0.5 < curve["auc_vs_intact"][length] <= 1.0 for length in M1_LENGTHS)
    assert curve["auc_vs_intact"][192] >= 0.95


@pytest.mark.m1
def test_m1_detectability_curve_contract_and_shams():
    rng = np.random.default_rng(1915)
    blocks = [_m1_ribbon(rng, S.BLOCK_PX + 2 * 96) for _ in range(24)]
    shams = [_m1_ribbon(rng, S.BLOCK_PX + 2 * 96) for _ in range(6)]
    kwargs = {"lengths": (96, 192, 400), "flank": 96, "sham_ribbons": shams}
    curve = glrt.compute_detectability_curve(blocks, **kwargs)
    assert curve == glrt.compute_detectability_curve(blocks, **kwargs)                    # seeded, deterministic
    assert curve["n_calibration"] == curve["n_eval"] == 12 and curve["n_sham"] == 6
    assert curve["conformal"]["resolvable"] is False and curve["conformal"]["status"] == "UNRESOLVED"
    assert curve["conformal"]["alpha_min"] == pytest.approx(1.0 / 13.0)                   # n_c < 99: observed screen only
    assert 0.0 <= curve["fpr_sham"] <= 1.0 and 0.5 < curve["auc_vs_sham"][192] <= 1.0
    assert curve["n_injections"][400] == 0 and math.isnan(curve["S"][400])                # no room for the gap
    custom = glrt.compute_detectability_curve(blocks, lengths=(96,), flank=96, scorer=lambda r: 0.0)
    assert custom["S"][96] == 0.0 and custom["fpr_intact"] == 0.0 and custom["d_prime"][96] == 0.0
    with pytest.raises(ValueError):
        glrt.compute_detectability_curve(blocks[:3])
    with pytest.raises(ValueError):
        glrt.compute_detectability_curve(blocks, calibration_fraction=1.0)
    thr = glrt.empirical_threshold(np.arange(99.0))
    assert (thr["threshold"], thr["rank"], thr["resolvable"], thr["n_c"]) == (98.0, 99, True, 99)
    assert glrt.empirical_threshold(np.arange(98.0))["resolvable"] is False
    assert glrt.empirical_threshold([])["threshold"] == math.inf
    assert glrt.compute_auc([1.0, 2.0], [0.0, 1.0]) == pytest.approx(0.875) and math.isnan(glrt.compute_auc([], [1.0]))
    assert glrt.compute_d_prime([3.0, 5.0], [0.0, 2.0]) == pytest.approx(3.0 / math.sqrt(2.0))
    assert math.isnan(glrt.compute_d_prime([1.0], [0.0, 1.0])) and glrt.compute_d_prime([2.0, 2.0], [1.0, 1.0]) == 1e3


def _m1_d(d96=4.0, d192=5.0, d144=4.5):
    """Analytic ``D_m(L)`` rows of one membrane."""
    return {96: d96, 144: d144, 192: d192}


M1_INTEGRITY_OK = {"coordinate_roundtrip_max_px": 0.2, "searchmap_leaks": 0, "overlap_leaks": 0, "border_chords": 0,
                   "lwo_invariance": {"n_checked": 12, "n_failed": 0}}
M1_ARC_OK = {"IM": 0.62, "OM": 0.71}
M1_REG_OK = {"withheld_landmarks_measured": True, "residual_median_px": 1.2, "residual_p90_px": 4.0,
             "n_paired_arcs": 30, "n_maps": 4}


def _m1_g1(d_analytic, **over):
    kwargs = {"integrity": M1_INTEGRITY_OK, "arc_retention": M1_ARC_OK}
    kwargs.update(over)
    return glrt.evaluate_g1_g1a(d_analytic, **kwargs)


@pytest.mark.m1
def test_m1_evaluate_g1_g1a_pass_and_skipp():
    """MF-1: the frozen Rules 1-4 in strict order; the decision is one of the four schema routes and hangs on the
    analytic ``D_m(L)`` only."""
    good = {"IM": _m1_d(), "OM": _m1_d()}
    out = _m1_g1(good)
    assert out["decision"] == out["schema_route"] == "M2_PROCEED" and out["failed"] == []
    assert out["membranes_open"] == ["IM", "OM"] and out["claim_floor"] is None
    assert out["membrane_status"] == {"IM": "M2_FULL", "OM": "M2_FULL"}
    assert out["glrt_retuning_allowed"] is True and out["classical_floor_preserved"] is True
    assert out["rule1_integrity"]["ok"] and out["rule2_arc_retention"]["ok"]
    assert out["rule2_arc_retention"]["evaluated"] and out["rule3_registration"]["evaluated"]
    thr = out["thresholds"]
    assert (thr["d_prime_single"], thr["d_prime_scan"]) == (2.58, 3.28) == (S.D_PRIME_SINGLE, S.D_PRIME_SCAN)
    assert (thr["roundtrip_max_px"], thr["arc_retention_min"]) == (0.5, 0.50)
    assert (thr["reg_median_max_px"], thr["reg_p90_max_px"], thr["reg_min_arcs"], thr["reg_min_maps"]) == (2.0, 5.0,
                                                                                                         30, 4)
    assert thr["g1a_rows"] == [96, 144, 192] and thr["conformal_min_n_c_reported_only"] == 99
    assert thr["s_min_reported_only"] == S.S_MIN
    assert set(out) >= {"decision", "rule1_integrity", "rule2_arc_retention", "rule3_registration", "rule4_g1a",
                        "single_view_only", "d_m_source", "diagnostics_not_gating"}
    # The old signature (curves, n_c, require_sham, rule*_ok) is gone: nothing but D_m is positional.
    for call in (lambda: glrt.evaluate_g1_g1a(good, 99), lambda: glrt.evaluate_g1_g1a(good, rule1_ok=True),
                 lambda: glrt.evaluate_g1_g1a(good, require_sham=False), lambda: glrt.evaluate_g1_g1a(good, n_c=99)):
        with pytest.raises(TypeError):
            call()

    # ---- Rule 1 (integrity): every sub-criterion must be measured and met, else INVALID_EVALUATOR.
    out = glrt.evaluate_g1_g1a(good, arc_retention=M1_ARC_OK)                           # nothing measured
    assert out["decision"] == "INVALID_EVALUATOR" and len(out["failed"]) == 5
    assert all(item.startswith("rule1:") for item in out["failed"])
    assert out["rule4_g1a"] is None and out["membrane_status"] is None and out["membranes_open"] == []
    assert out["rule2_arc_retention"]["evaluated"] is False and out["rule3_registration"]["evaluated"] is False
    assert out["glrt_retuning_allowed"] is False and out["classical_floor_preserved"] is False
    assert out["claim_floor"] is None and out["single_view_only"] is None
    rule1_cases = [({"coordinate_roundtrip_max_px": 0.5}, True, None),                  # inclusive at 0.5 px
                   ({"coordinate_roundtrip_max_px": 0.5001}, False, "coordinate_roundtrip_max_px"),
                   ({"coordinate_roundtrip_max_px": math.nan}, False, "coordinate_roundtrip_max_px"),
                   ({"coordinate_roundtrip_max_px": None}, False, "coordinate_roundtrip_max_px"),
                   ({"searchmap_leaks": 1}, False, "searchmap_leaks"), ({"searchmap_leaks": None}, False,
                                                                        "searchmap_leaks"),
                   ({"searchmap_leaks": 0.0}, False, "searchmap_leaks"),                # a count is an int
                   ({"searchmap_leaks": False}, False, "searchmap_leaks"),
                   ({"overlap_leaks": 3}, False, "overlap_leaks"), ({"border_chords": 1}, False, "border_chords"),
                   ({"lwo_invariance": {"n_checked": 0, "n_failed": 0}}, False, "lwo_invariance_bit_identical"),
                   ({"lwo_invariance": {"n_checked": 9, "n_failed": 1}}, False, "lwo_invariance_bit_identical"),
                   ({"lwo_invariance": {"n_checked": 9}}, False, "lwo_invariance_bit_identical"),
                   ({"lwo_invariance": None}, False, "lwo_invariance_bit_identical"),
                   ({"lwo_invariance": {"n_checked": 1, "n_failed": 0}}, True, None)]
    for change, ok, key in rule1_cases:
        gate = glrt.integrity_gate(dict(M1_INTEGRITY_OK, **change))
        assert gate["ok"] is ok, change
        out = _m1_g1(good, integrity=dict(M1_INTEGRITY_OK, **change))
        assert out["decision"] == ("M2_PROCEED" if ok else "INVALID_EVALUATOR"), change
        assert out["failed"] == ([] if ok else [f"rule1:{key}"]), change
    # Rule 1 comes first: a broken evaluator is never reported as GREP or SKIPP, whatever else fails.
    weak = {"IM": _m1_d(d192=2.57), "OM": _m1_d(d192=1.0)}
    out = _m1_g1(weak, integrity=dict(M1_INTEGRITY_OK, border_chords=2), arc_retention={"IM": 0.1, "OM": 0.1})
    assert out["decision"] == "INVALID_EVALUATOR" and out["failed"] == ["rule1:border_chords"]

    # ---- Rule 2 (geometry support): arc-length retention >= 50% on BOTH membranes, else GREP.
    rule2_cases = [({"IM": 0.50, "OM": 0.50}, []), ({"IM": 0.4999, "OM": 0.9}, ["rule2:IM"]),
                   ({"IM": 0.9, "OM": 0.49}, ["rule2:OM"]), ({"IM": 0.2, "OM": 0.3}, ["rule2:IM", "rule2:OM"]),
                   ({"IM": 0.9}, ["rule2:OM"]), ({"IM": math.nan, "OM": 0.9}, ["rule2:IM"]),
                   ({"IM": None, "OM": 0.9}, ["rule2:IM"]), ({"IM": 1.5, "OM": 0.9}, ["rule2:IM"]),   # not a share
                   ({}, ["rule2:IM", "rule2:OM"]), (None, ["rule2:IM", "rule2:OM"])]
    for retention, failed in rule2_cases:
        out = _m1_g1(good, arc_retention=retention)
        assert out["decision"] == ("GREP" if failed else "M2_PROCEED"), retention
        assert out["failed"] == failed, retention
        if failed:
            assert out["rule4_g1a"] is None and out["membranes_open"] == [] and out["claim_floor"] is None
            assert out["rule3_registration"]["evaluated"] is False and out["glrt_retuning_allowed"] is False
    assert _m1_g1(weak, arc_retention={"IM": 0.2, "OM": 0.9})["decision"] == "GREP"     # Rule 2 before Rule 4

    # ---- Rule 3 (registration): a failure is conservative. It never stops the gate; it only keeps single view.
    assert out["rule3_registration"]["status"] == "INCOMPLETE_NO_WITHHELD_LANDMARKS"
    out = _m1_g1(good)
    assert out["single_view_only"] is True and out["rule3_registration"]["ok"] is False
    assert out["rule3_registration"]["status"] == "INCOMPLETE_NO_WITHHELD_LANDMARKS"
    assert out["d_m_source"] == "analytic theta_flank / SE (single view)"
    assert glrt.registration_gate(M1_REG_OK) == dict(glrt.registration_gate(M1_REG_OK), ok=True, status="PASS")
    rule3_cases = [({}, "PASS"), ({"residual_median_px": 2.0, "residual_p90_px": 5.0}, "PASS"),
                   ({"residual_median_px": 2.01}, "FAILED"), ({"residual_p90_px": 5.01}, "FAILED"),
                   ({"n_paired_arcs": 29}, "FAILED"), ({"n_maps": 3}, "FAILED"), ({"n_maps": None}, "FAILED"),
                   ({"residual_median_px": None}, "FAILED"), ({"n_paired_arcs": 30.0}, "FAILED"),
                   ({"withheld_landmarks_measured": False}, "INCOMPLETE_NO_WITHHELD_LANDMARKS"),
                   ({"withheld_landmarks_measured": 1}, "INCOMPLETE_NO_WITHHELD_LANDMARKS")]
    fused_only = {"IM": _m1_d(d96=4.0, d192=5.0), "OM": _m1_d(d96=4.0, d192=5.0)}       # fused view passes ...
    single_weak = {"IM": _m1_d(d192=1.0), "OM": _m1_d(d192=1.0)}                        # ... single view does not
    for change, status in rule3_cases:
        reg = dict(M1_REG_OK, **change)
        assert glrt.registration_gate(reg)["status"] == status, change
        out = _m1_g1(single_weak, registration=reg, d_fused=fused_only)
        assert out["rule3_registration"]["status"] == status and out["single_view_only"] is (status != "PASS")
        # D_m = max(single, fused) only when Rule 3 is met; otherwise the fused score is ignored.
        assert out["decision"] == ("M2_PROCEED" if status == "PASS" else "SKIPP"), change
        want = 5.0 if status == "PASS" else 1.0
        assert out["rule4_g1a"]["IM"]["D_m"][192] == want and out["rule4_g1a"]["OM"]["D_m"][192] == want
    assert _m1_g1(single_weak, registration=M1_REG_OK, d_fused=fused_only)["d_m_source"].endswith("or fused)")
    assert _m1_g1(good, registration=M1_REG_OK, d_fused={"IM": _m1_d(d192=0.1), "OM": _m1_d(d192=0.1)})[
        "membrane_status"] == {"IM": "M2_FULL", "OM": "M2_FULL"}                        # a weak fused view cannot lower D_m

    # ---- Rule 4 (G1a): D_m(192) < 2.58 retires; then D_m(96) < 2.58 coarse; then D_m(192) < 3.28 marginal; else full.
    rule4_cases = [({"d192": 2.58, "d96": 2.58}, "M2_MARGINAL"), ({"d192": 2.5799}, "RETIRED_G1A"),
                   ({"d192": 3.28}, "M2_FULL"), ({"d192": 3.2799}, "M2_MARGINAL"), ({"d96": 2.5799}, "M2_COARSE"),
                   ({"d96": 1.0, "d192": 9.0}, "M2_COARSE"), ({"d192": math.nan}, "RETIRED_G1A"),
                   ({"d192": None}, "RETIRED_G1A"), ({"d192": math.inf}, "RETIRED_G1A"),
                   ({"d96": None}, "M2_COARSE"), ({"d144": 0.0}, "M2_FULL"), ({"d144": None}, "M2_FULL")]
    for change, status in rule4_cases:
        one = _m1_d(**change)
        out = _m1_g1({"IM": one, "OM": one})
        assert out["membrane_status"] == {"IM": status, "OM": status}, change
        assert out["membrane_status"]["IM"] == S.eval_g1a_membrane(S._num(one[96]), S._num(one[192])), change
        assert out["decision"] == ("SKIPP" if status == "RETIRED_G1A" else "M2_PROCEED"), change
    # SKIPP: both membranes retired -> classical floor only, L2 claim, and no GLRT retuning at all.
    out = _m1_g1(weak)
    assert out["decision"] == out["schema_route"] == "SKIPP" and out["claim_floor"] == "L2"
    assert out["failed"] == ["rule4:IM:D_192", "rule4:OM:D_192"] and out["membranes_open"] == []
    assert out["membrane_status"] == {"IM": "RETIRED_G1A", "OM": "RETIRED_G1A"}
    assert out["glrt_retuning_allowed"] is False and out["classical_floor_preserved"] is True
    checks = out["rule4_g1a"]["IM"]["checks"]
    assert set(checks) == {"D_96_ge_2.58", "D_144_ge_2.58", "D_192_ge_2.58", "D_192_ge_3.28"}
    assert checks["D_192_ge_2.58"] == {"value": 2.57, "threshold": 2.58, "rule": ">=", "required": True, "ok": False}
    assert checks["D_144_ge_2.58"]["required"] is False and checks["D_96_ge_2.58"]["ok"] is True   # 144: reported only
    assert out["rule4_g1a"]["OM"]["D_m"] == {96: 4.0, 144: 4.5, 192: 1.0}
    for empty in (None, {}, {"IM": {}}, {"IM": None, "OM": "x"}):
        assert _m1_g1(empty)["decision"] == "SKIPP", empty                             # missing counts as below
    # One open membrane keeps M2 open for that membrane only.
    out = _m1_g1({"IM": _m1_d(d192=1.0), "OM": _m1_d()})
    assert out["decision"] == "M2_PROCEED" and out["membranes_open"] == ["OM"] and out["failed"] == []
    assert out["membrane_status"] == {"IM": "RETIRED_G1A", "OM": "M2_FULL"} and out["glrt_retuning_allowed"] is True
    # The decision is exactly the schema route, for every combination of the three rule outcomes.
    for integ, ret, reg in itertools.product((M1_INTEGRITY_OK, None), (M1_ARC_OK, {"IM": 0.1, "OM": 0.9}),
                                             (M1_REG_OK, None)):
        for d in (good, weak):
            out = glrt.evaluate_g1_g1a(d, integrity=integ, arc_retention=ret, registration=reg)
            metrics = {m: {f"d_single_{r}": d[m][r] for r in (96, 192)} for m in d}
            route = S.eval_g1(integ is not None, ret is M1_ARC_OK, reg is not None, metrics["IM"], metrics["OM"])
            assert out["decision"] == out["schema_route"] == route["route"]
            assert out["decision"] in ("INVALID_EVALUATOR", "GREP", "SKIPP", "M2_PROCEED")
    # Diagnostics (S(L), empirical d', false-call rates, n_c against 99) are copied and never gate.
    hostile = {"IM": {"n_c": 3, "n_c_ge_99": False, "S_oof": {192: 0.0}, "fpr_intact_oof": 1.0, "fpr_sham_oof": 1.0},
               "OM": {"n_c": 0, "d_prime_injected_oof": {192: -9.0}}}
    out = _m1_g1(good, diagnostics=hostile)
    assert out["decision"] == "M2_PROCEED" and out["diagnostics_not_gating"] == hostile
    kind = {"IM": {"n_c": 500, "n_c_ge_99": True, "S_oof": {192: 1.0}, "fpr_intact_oof": 0.0, "fpr_sham_oof": 0.0}}
    out = _m1_g1(weak, diagnostics=kind)
    assert out["decision"] == "SKIPP" and out["diagnostics_not_gating"] == kind
    assert _m1_g1(good, diagnostics="n_c=3")["diagnostics_not_gating"] == {}
    # JSON round trip (string row keys) gives the same decision and the result is serialisable.
    for d, want in ((good, "M2_PROCEED"), (weak, "SKIPP")):
        out = glrt.evaluate_g1_g1a(json.loads(json.dumps(d)), integrity=json.loads(json.dumps(M1_INTEGRITY_OK)),
                                   arc_retention=json.loads(json.dumps(M1_ARC_OK)))
        assert out["decision"] == want and json.loads(json.dumps(out))["decision"] == want
    assert json.loads(json.dumps(_m1_g1(good, integrity=None)))["decision"] == "INVALID_EVALUATOR"


def _m1_analytic_d(amp: float, k: int = 24) -> dict:
    """Median analytic ``D_m(L)`` over ``k`` intact synthetic 32 + 192 + 32 blocks of ridge depth ``amp``."""
    rng = np.random.default_rng([1916, int(round(100 * amp))])
    rows = [glrt.analytic_d_prime(_m1_ribbon(rng, S.BLOCK_PX + 2 * S.FLANK_V2, amp=amp)) for _ in range(k)]
    return {r: float(np.median([row[r] for row in rows])) for r in S.G1A_ROWS}


@pytest.mark.m1
def test_m1_g1_g1a_on_synthetic_detectability_curves():
    """The gate on measured numbers: the analytic ``D_m(L)`` of intact blocks decides, the injected ``S(L)`` curve
    is a diagnostic. A strong membrane proceeds, a faint one is retired, and a perfect injected curve cannot buy a
    faint membrane back (``SKIPP`` with zero GLRT retuning)."""
    strong_curve, faint_curve = _m1_curve(2.2), _m1_curve(1.0)
    strong, faint, absent = _m1_analytic_d(2.2), _m1_analytic_d(1.0), _m1_analytic_d(0.0)
    assert tuple(strong) == (96, 144, 192)
    # The 192-row window of the standard block keeps 2 * 8 baseline rows, so D_m(192) is the smallest of the three.
    assert strong[96] > strong[144] > strong[192] >= S.D_PRIME_SCAN
    assert faint[96] >= S.D_PRIME_SINGLE > faint[192] > 0.0 and abs(absent[192]) < 1.0
    for row in (strong, faint):                                      # analytic value ~ amplitude: 2.2 against 1.0
        assert row is strong or strong[96] / row[96] == pytest.approx(2.2, rel=0.25)
    diag = {m: {"n_c": strong_curve["n_calibration"], "S_oof": strong_curve["S"],
                "d_prime_injected_oof": strong_curve["d_prime"], "fpr_intact_oof": strong_curve["fpr_intact"],
                "fpr_sham_oof": strong_curve["fpr_sham"]} for m in ("IM", "OM")}
    out = _m1_g1({"IM": strong, "OM": strong}, diagnostics=diag)
    assert out["decision"] == "M2_PROCEED" and out["membrane_status"] == {"IM": "M2_FULL", "OM": "M2_FULL"}
    assert all(c["ok"] for c in out["rule4_g1a"]["OM"]["checks"].values()) and out["failed"] == []
    assert out["rule4_g1a"]["IM"]["D_m"] == strong and out["diagnostics_not_gating"] == diag
    # Faint on both membranes: D_m(192) < 2.58 -> SKIPP, although the injected curve of the same amplitude on a
    # long-flank block reaches S(192) >= 0.75 and d'(192) >= 2.58 (the honest power ceiling of the 32-row flank).
    assert faint_curve["S"][192] >= 0.75 and faint_curve["d_prime"][192] >= S.D_PRIME_SINGLE
    out = _m1_g1({"IM": faint, "OM": faint}, diagnostics={"IM": {"S_oof": faint_curve["S"], "n_c": 100}})
    assert out["decision"] == "SKIPP" and out["failed"] == ["rule4:IM:D_192", "rule4:OM:D_192"]
    assert out["glrt_retuning_allowed"] is False and out["claim_floor"] == "L2" and out["membranes_open"] == []
    # ... and a strong diagnostic curve changes nothing, nor does a weak one hurt a strong membrane.
    assert _m1_g1({"IM": faint, "OM": faint}, diagnostics=diag)["decision"] == "SKIPP"
    flat = {m: {"n_c": 8, "S_oof": {192: 0.0}, "fpr_intact_oof": 0.5} for m in ("IM", "OM")}
    assert _m1_g1({"IM": strong, "OM": strong}, diagnostics=flat)["decision"] == "M2_PROCEED"
    mixed = _m1_g1({"IM": absent, "OM": strong})
    assert mixed["decision"] == "M2_PROCEED" and mixed["membranes_open"] == ["OM"]
    assert mixed["membrane_status"]["IM"] == "RETIRED_G1A"
    # The same measured table under a failed Rule 1 or Rule 2 never reaches Rule 4.
    assert _m1_g1({"IM": strong, "OM": strong}, integrity=dict(M1_INTEGRITY_OK, coordinate_roundtrip_max_px=0.51))[
        "decision"] == "INVALID_EVALUATOR"
    assert _m1_g1({"IM": strong, "OM": strong}, arc_retention={"IM": 0.49, "OM": 0.8})["decision"] == "GREP"


# ---------------------------------------------------------------------- MF-4 / MF-5: clutter and injection read no H


@pytest.mark.m1
def test_m1_clutter_and_injection_are_isolated_from_hold_end_to_end():
    """Wrecking every pixel of ``W`` leaves the clutter mask (``hold = H``), every leave-window-out estimate and the
    scores of the windows whose ``H`` avoids it bit-identical; the injection abstains without support outside ``H``."""
    rng = np.random.default_rng(1917)
    n, w0, w1 = S.BLOCK_PX + 2 * S.FLANK_V2, 104, 152
    x = _m1_ribbon(rng, n)
    x[20:30] += 6.0                                                  # clutter outside H (rows 20..29, all columns)
    hold = geom.hold_rows(n, (w0, w1))
    assert hold.sum() == (w1 - w0) + 2 * S.MARGIN_B_V2 and not hold[20:30].any()
    mask = glrt.clutter_rows(x, hold=hold)
    assert mask[20:30].all() and not mask[hold].any() and 10 <= mask.sum() <= 40
    wrecks = []
    for scale, shift in ((1e6, 1e7), (-1e9, 3e8), (0.0, -1e12)):
        y = x.copy()
        y[w0:w1] = scale * rng.standard_normal((w1 - w0, x.shape[1])) + shift          # massive mutation inside W
        wrecks.append(y)
    y = x.copy()
    y[w0:w1] = np.nan
    wrecks.append(y)
    y = x.copy()
    y[w0:w1] = x[w0:w1][rng.permutation(w1 - w0)][:, ::-1] * -7.0 + 1000.0
    wrecks.append(y)
    lwo_keys = ("theta_flank", "se", "rho_u", "rho_s", "d_prime_analytic", "eta", "n_flank", "noise_in_band")
    ref_masks = glrt.lwo_clutter_masks(x, [w0], [w1 - w0])
    assert _m1_bytes(ref_masks[0]) == _m1_bytes(mask)
    ref = glrt.glrt_score_segments(x, [w0], [w1 - w0], row_exclude=ref_masks)
    assert ref["ok"][0] and ref["n_flank"][0] == n - hold.sum() - mask.sum()
    for i, y in enumerate(wrecks):
        assert _m1_bytes(glrt.clutter_rows(y, hold=hold)) == _m1_bytes(mask), i
        assert _m1_bytes(glrt.lwo_clutter_masks(y, [w0], [w1 - w0])) == _m1_bytes(ref_masks), i
        got = glrt.glrt_score_segments(y, [w0], [w1 - w0], row_exclude=glrt.lwo_clutter_masks(y, [w0], [w1 - w0]))
        finite = bool(np.isfinite(y).all())
        for key in lwo_keys:
            if not finite and key in ("se", "d_prime_analytic"):     # SE counts the usable rows of W (none here)
                continue
            assert _m1_bytes(got[key]) == _m1_bytes(ref[key]), (i, key)
        assert got["n_window"][0] == ((w1 - w0) if finite else 0)
        # Without the hold the same pixels do reach the mask: the hold is what isolates it.
        if finite:
            assert glrt.clutter_rows(y)[w0:w1].any() and not np.array_equal(glrt.clutter_rows(y), mask), i
    # End to end through the scan helpers (clutter on): the analytic score of the 192-row core window and the
    # per-window clutter bookkeeping do not move when the whole core is wrecked.
    long = _m1_ribbon(rng, S.BLOCK_PX + 2 * 96)
    long[10:20] += 6.0
    core = (96, 96 + S.BLOCK_PX)
    d_ref = glrt.analytic_d_prime(long, rows=(192,), flank=96)
    assert math.isfinite(d_ref[192]) and d_ref[192] >= S.D_PRIME_SCAN
    assert d_ref != glrt.analytic_d_prime(long, rows=(192,), flank=96, lwo_clutter=False)    # the mask is in use
    core_hold = geom.hold_rows(len(long), core)
    core_mask = glrt.clutter_rows(long, hold=core_hold)
    assert core_mask[10:20].all() and not core_mask[core_hold].any()
    for scale, shift in ((1e6, 1e7), (-1e9, 3e8), (0.0, -1e12)):
        y = long.copy()
        y[core[0]:core[1]] = scale * rng.standard_normal((S.BLOCK_PX, long.shape[1])) + shift
        assert _m1_bytes(glrt.clutter_rows(y, hold=core_hold)) == _m1_bytes(core_mask)
        got = glrt.analytic_d_prime(y, rows=(192,), flank=96)
        assert np.float64(got[192]).tobytes() == np.float64(d_ref[192]).tobytes(), (scale, shift)
        a = glrt.glrt_scan_block(long, lengths=(192,), flank=96, lwo_clutter=True)
        b = glrt.glrt_scan_block(y, lengths=(192,), flank=96, lwo_clutter=True)
        for key in ("theta_flank", "se", "rho_u", "rho_s", "eta", "clutter_fraction", "n_clutter_dropped",
                    "n_scorable", "d_prime_analytic_by_length"):
            assert a[key] == b[key], (scale, key)
        assert a["T_scan"] != b["T_scan"]                            # only the window statistic itself moves
    # Too few usable rows outside H: clutter is not assessable and nothing is flagged (H is never read instead).
    assert glrt.CLUTTER_MIN_ROWS == 36
    short = x[:80].copy()
    short[2:8] += 50.0
    assert not glrt.clutter_rows(short, hold=geom.hold_rows(80, (30, 50))).any()        # 80 - 68 = 12 rows < 36
    assert glrt.clutter_rows(short).any()
    # hold rows are never flagged, even when they are the clutter.
    loud = x.copy()
    loud[w0:w1] += 50.0
    assert not glrt.clutter_rows(loud, hold=hold)[hold].any() and glrt.clutter_rows(loud)[w0:w1].all()

    # ---- MF-5: the injection calibrates its ridge outside H only, and abstains when that support is missing.
    clean_x = _m1_ribbon(rng, n)
    for start, length, flank_rows in ((32, 192, 16), (28, 200, 8)):
        out = glrt.inject_synthetic_break(clean_x, start, length)
        changed = np.flatnonzero((out != clean_x).any(axis=1))
        assert changed.min() >= start and changed.max() < start + length
        assert n - length - 2 * S.MARGIN_B_V2 == flank_rows >= glrt.MIN_FLANK_ROWS
    for start, length in ((27, 201), (24, 208), (0, n), (10, 236)):                     # fewer than 8 rows outside H
        with pytest.raises(ValueError, match="abstain"):
            glrt.inject_synthetic_break(clean_x, start, length)
    holes = clean_x.copy()
    holes[:10, 5] = np.nan                                           # 16 rows outside H, 10 + 2 of them unusable
    holes[-2:, 40] = np.nan
    with pytest.raises(ValueError, match="abstain"):
        glrt.inject_synthetic_break(holes, 32, 192)
    assert np.array_equal(glrt.inject_synthetic_break(holes, 32, 192, attenuation=0.0), holes, equal_nan=True)
    valid = np.ones(clean_x.shape, bool)
    valid[:8] = False                                                # 8 + 8 rows outside H: 7 stay usable
    valid[-1] = False
    with pytest.raises(ValueError, match="abstain"):
        glrt.inject_synthetic_break(clean_x, 32, 192, valid=valid)
    with pytest.raises(ValueError, match="abstain"):
        glrt.inject_synthetic_break(clean_x, 32, 192, min_flank_rows=17)
    # The injected pixels depend on the rows outside H only: wrecking the margin rows of H changes nothing.
    base = glrt.inject_synthetic_break(clean_x, 100, 48)
    margin_wreck = clean_x.copy()
    margin_wreck[76:100] = 1e6
    margin_wreck[148:172] = -1e6
    again = glrt.inject_synthetic_break(margin_wreck, 100, 48)
    assert _m1_bytes(again[100:148]) == _m1_bytes(base[100:148])
    assert _m1_bytes(again[:76]) == _m1_bytes(clean_x[:76]) and _m1_bytes(again[172:]) == _m1_bytes(clean_x[172:])
    # The detectability curve turns an abstention into a dropped trial, never into a score.
    blocks = [_m1_ribbon(rng, n) for _ in range(8)]
    curve = glrt.compute_detectability_curve(blocks, lengths=(96, 224), flank=8)
    assert curve["n_injections"][96] == 4 and curve["n_injections"][224] == 0 and math.isnan(curve["S"][224])
    assert curve["n_dropped"] == 4


# ---------------------------------------------------------------------- one tune tile under the firewall (guarded)

M1_TUNE_MAP = "20250630_200447"
M1_TUNE_CHILD = textwrap.dedent(r"""
    import json, sys
    from pathlib import Path
    from mic_agent.tilebac_1_19 import isolation
    isolation.install_audit_hook("TUNE_ONLY")          # before numpy, scipy or any data path is touched
    isolation.lock_firewall_permanently()
    early = [m for m in ("numpy", "scipy") if m in sys.modules]
    import numpy as np
    from mic_agent.tilebac_1_19 import geometry as G
    from mic_agent.tilebac_1_19 import schema as S
    root, searchmap = Path(sys.argv[1]), sys.argv[2]
    index = G.TuneIndex(root, maps=[searchmap])
    out = {"mode": isolation.current_mode(), "locked": isolation.is_locked(), "early": early,
           "loaded": sorted(set().union(*index.loaded_searchmaps().values()))}
    u = np.arange(-S.MARGIN_B_V2, S.MARGIN_B_V2 + 1)
    side = np.abs(u) >= 12

    def contrast(ribbon):
        # Centre (|u| <= 2) minus shoulders (|u| >= 12) of the mean profile, in standard errors of that difference.
        ok = np.isfinite(ribbon).all(axis=1)
        if ok.sum() < 32:
            return 0.0
        rows = ribbon[ok]
        se = rows[:, side].std(ddof=1) / np.sqrt(len(rows) * 5)
        profile = rows.mean(axis=0)
        return float((profile[np.abs(u) <= 2].mean() - profile[side].mean()) / se)

    done = False
    for tile in sorted(t for m, t in index.annotations if m == searchmap):
        meta = index.tiles[(searchmap, tile)]
        for cell in G.build_cells(index, searchmap, tile):
            x, y = cell.xy[:, 0], cell.xy[:, 1]
            inside = (x > 40) & (x < meta.nx - 40) & (y > 40) & (y < meta.ny - 40)
            spans = G.runs(inside, 256)
            if not spans:
                continue
            rows = np.arange(spans[0][0], spans[0][0] + 256)
            xy, normal, im_offset = cell.xy[rows], cell.normal[rows], cell.im_offset[rows]
            x0, y0 = int(xy[:, 0].min()) - 40, int(xy[:, 1].min()) - 40
            x1, y1 = int(xy[:, 0].max()) + 41, int(xy[:, 1].max()) + 41
            path = index.mrc_path(searchmap, tile)
            header = G.read_mrc_header(path)
            crop = G.read_mrc_crop(path, x0, y0, x1, y1)           # ONE crop of ONE tune tile
            local = xy - np.array([x0, y0], dtype=float)
            window = (104, 152)

            def snap(image, points, normals):
                stack = G.lwo_crop_stack(image, points, normals, im_offset, extra_margin=8)
                return stack, G.dp_cut_ribbon(stack.om, window, search_half=8)

            stack, cut = snap(crop, local, normal)
            profile = np.nanmean(cut.ribbon, axis=0)
            # LWO on real pixels: wreck the window rows, nothing outside H may move.
            wrecked = stack.om.copy()
            wrecked[window[0]:window[1]] = 1e9
            again = G.dp_cut_ribbon(wrecked, window, search_half=8)
            keep = ~cut.in_hold
            out.update({
                "tile": tile, "crop_shape": list(crop.shape), "expect_shape": [y1 - y0, x1 - x0],
                "header": [header.nx, header.ny, header.mode, list(header.map_crs)],
                "meta": [meta.nx, meta.ny, meta.mode], "pixel_nm": header.pixel_nm[0],
                "crop_finite": bool(np.isfinite(crop).all()), "crop_std": float(crop.std()),
                "quality": stack.quality, "cut_quality": cut.quality, "n_hold": int(cut.in_hold.sum()),
                "z_true": contrast(cut.ribbon), "argmin_u": int(u[np.argmin(profile)]),
                "z_controls": {"transposed": contrast(snap(crop, local[:, ::-1], normal[:, ::-1])[1].ribbon),
                               "flip_y": contrast(snap(crop[::-1], local, normal)[1].ribbon),
                               "flip_x": contrast(snap(crop[:, ::-1], local, normal)[1].ribbon)},
                "lwo_offsets_equal": bool(np.array_equal(cut.offset, again.offset)),
                "lwo_bit_identical": cut.ribbon[keep].tobytes() == again.ribbon[keep].tobytes(),
                "im_offset_range": [float(im_offset.min()), float(im_offset.max())],
            })
            done = True
            break
        if done:
            break
    out["done"] = done

    locked = sorted(S.LOCKED_IDS)[0]
    probe = root / "raw" / "uldm_tiles" / locked / "Tile_0.mrc"   # a path that merely names a locked SearchMap
    import os

    def kind(fn):
        try:
            fn()
        except isolation.SealedAccessViolation:
            return "SealedAccessViolation"
        except Exception as exc:
            return type(exc).__name__
        return "ALLOWED"

    out["locked"] = {
        "read_mrc_header": kind(lambda: G.read_mrc_header(probe)),
        "read_mrc_crop": kind(lambda: G.read_mrc_crop(probe, 0, 0, 8, 8)),
        "open": kind(lambda: open(probe, "rb")),
        "os_stat": kind(lambda: os.stat(probe)),
        "path_exists": kind(lambda: probe.exists()),
        "listdir": kind(lambda: os.listdir(probe.parent)),
        "mrc_path": kind(lambda: index.mrc_path(locked, "Tile_0")),
        "tune_index": kind(lambda: G.TuneIndex(root, maps=[locked])),
        "sealed_root": kind(lambda: G.TuneIndex(root / "sealed_test")),
        "downgrade": kind(lambda: isolation.install_audit_hook("LOCKED_DEV_ONCE")),
    }
    print(json.dumps(out))
""")


@needs_data
@pytest.mark.m1
def test_m1_tune_only_real_tile_smoke_in_subprocess():
    assert M1_TUNE_MAP in S.TUNE_IDS and M1_TUNE_MAP == S.TUNE_GROUPS[0][0]
    proc = subprocess.run([sys.executable, "-c", M1_TUNE_CHILD, str(DATA), M1_TUNE_MAP], capture_output=True,
                          text=True, timeout=300, env=_child_env(), cwd=str(REPO))
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert out["mode"] == "TUNE_ONLY" and out["early"] == [] and out["loaded"] == [M1_TUNE_MAP]
    assert out["done"], "no tune cell with 256 interior rows"
    # Native frame: image[y, x], columns = x (fast axis), no flip, 2.13 nm pixels.
    assert out["crop_shape"] == out["expect_shape"] and out["header"][:3] == out["meta"]
    assert out["header"][3] == [1, 2, 3] and out["pixel_nm"] == pytest.approx(S.PIXEL_NM, abs=1e-3)
    assert out["crop_finite"] and out["crop_std"] > 0
    assert out["quality"]["OM"]["usable"] and out["quality"]["OM"]["nan_fraction"] == 0.0
    assert out["cut_quality"]["usable"] and not out["cut_quality"]["dp_failed"]
    assert out["n_hold"] == 48 + 2 * S.MARGIN_B_V2 and out["cut_quality"]["n_solved_rows"] == 256 - out["n_hold"]
    assert out["im_offset_range"][1] < 0                             # the IM prior lies inside the OM (u < 0)
    # Physical dark ridge at u ~ 0 of the snapped OM ribbon ...
    assert out["z_true"] <= -8.0 and abs(out["argmin_u"]) <= 1, (out["z_true"], out["argmin_u"])
    # ... and clearly weaker when the same contour is laid over a transposed or mirrored copy of the crop.
    for name, z in out["z_controls"].items():
        assert out["z_true"] <= z - 5.0, (name, out["z_true"], z)
    assert out["lwo_offsets_equal"] and out["lwo_bit_identical"]
    # Every touch of a locked SearchMap path is refused by the firewall (and by the tune-only index).
    for name in ("read_mrc_header", "read_mrc_crop", "open", "os_stat", "path_exists", "listdir", "sealed_root",
                 "downgrade"):
        assert out["locked"][name] == "SealedAccessViolation", (name, out["locked"][name])
    assert out["locked"]["mrc_path"] == out["locked"]["tune_index"] == "PermissionError"
    assert isolation.current_mode() is None                         # the pytest process itself stays unhooked


def _owned_code_files():
    files = sorted((SRC / "mic_agent/tilebac_1_19").glob("*.py")) + sorted((REPO / "scripts").glob("tb_1_19_*.py"))
    return files + [p for p in (Path(__file__), MANIFEST) if p.is_file()]


def test_no_private_words_in_public_code():
    for path in _owned_code_files():
        text = path.read_text(encoding="utf-8")
        for word in PRIVATE_WORDS:
            assert word not in text, (path.name, word)
        assert OKA not in text.replace("Okayama University", "").lower(), path.name


def test_no_pilot_or_sibling_imports():
    pattern = re.compile(r"(^|\.)(pilot_1_19|bm_1_11|column_\w*)(\.|$)")
    for path in _owned_code_files():
        if path.suffix != ".py":
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""] + [f"{node.module}.{a.name}" for a in node.names]
            assert not any(pattern.search(n) for n in names), (path.name, names)


@pytest.mark.m1
def test_m1_explore_cli_worker_cap_and_smoke(tmp_path):
    """The exploration CLI refuses more than 24 workers and any ``--out`` that already holds something (exit 2,
    nothing touched) and, with the data present, completes the one-map smoke run in a child process (the hook is
    installed on import, so never in this process)."""
    script = REPO / "scripts/tb_1_19_explore.py"
    for bad in ("25", "0"):
        proc = subprocess.run([sys.executable, str(script), "--workers", bad, "--out", str(tmp_path / "refused")],
                              capture_output=True, text=True, timeout=180, env=_child_env())
        assert proc.returncode == 2 and "REFUSED" in proc.stderr, proc.stderr[-400:]
    assert not (tmp_path / "refused").exists()

    def snapshot(folder: Path) -> dict:
        return {str(p.relative_to(folder)): (p.read_bytes(), p.stat().st_mtime_ns) if p.is_file() else None
                for p in sorted(folder.rglob("*"))}

    # MF-6 / B-10: a results folder that already holds files is refused before anything is read or written.
    used = tmp_path / "used"
    (used / "figures_data").mkdir(parents=True)
    (used / "m1_summary.json").write_text('{"kept": true}\n', encoding="utf-8")
    (used / "exploration_ledger.jsonl").write_text('{"seq": 0}\n', encoding="utf-8")
    (used / "figures_data" / "fig1a_tile_hazards.json").write_bytes(b"\x00old\xff")
    hidden = tmp_path / "hidden"
    hidden.mkdir()
    (hidden / ".keep").write_bytes(b"")                              # one empty dot-file is already "not empty"
    nested = tmp_path / "nested"
    (nested / "sub").mkdir(parents=True)                             # so is an empty sub-folder
    a_file = tmp_path / "a_file.json"
    a_file.write_text("{}", encoding="utf-8")
    for target, reason in ((used, "already holds files"), (hidden, "already holds files"),
                           (nested, "already holds files"), (a_file, "not a folder")):
        before = snapshot(target) if target.is_dir() else (target.read_bytes(), target.stat().st_mtime_ns)
        for extra in (["--smoke"], []):
            proc = subprocess.run([sys.executable, str(script), *extra, "--workers", "2", "--out", str(target)],
                                  capture_output=True, text=True, timeout=180, env=_child_env())
            assert proc.returncode == 2, (target.name, proc.returncode, proc.stderr[-400:])
            assert "REFUSED" in proc.stderr and reason in proc.stderr and proc.stdout == "", proc.stderr[-400:]
        after = snapshot(target) if target.is_dir() else (target.read_bytes(), target.stat().st_mtime_ns)
        assert after == before, target.name                         # same names, bytes and mtimes; nothing added
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a_file.json", "hidden", "nested", "used"]
    assert not list(tmp_path.rglob("*.lock"))
    if not (HAS_DATA and HAS_M0):
        return
    out = tmp_path / "smoke"
    out.mkdir()                                                      # an existing EMPTY folder is accepted
    try:
        proc = subprocess.run([sys.executable, str(script), "--smoke", "--workers", "8", "--out", str(out)],
                              capture_output=True, text=True, timeout=900, env=_child_env())
        assert proc.returncode == 0, proc.stderr[-800:]
        summary = json.loads((out / "m1_summary.json").read_text())
        record = json.loads((out / "run_record.json").read_text())
        assert summary["smoke"] and summary["label"] == "selection_biased_tune_oof" and len(summary["maps"]) == 1
        assert summary["schema"] == "tb_1_19_m1_summary_v2"
        # MF-6: only the single-view denominators are frozen at M1; the replicated modes stay UNRESOLVED.
        n_final = summary["n_final"]
        assert set(n_final) == {"label", "primary_mode_for_m2", "single_view", "fused_T_F", "IUT"}
        assert "final_denominators_frozen" not in n_final and n_final["primary_mode_for_m2"] == "single_view"
        assert n_final["single_view"]["frozen"] is True and n_final["single_view"]["status"] == "FROZEN_AT_M1"
        assert [m for m in S.DETECTION_MODES if n_final[m]["frozen"]] == ["single_view"]
        for mode in S.REPLICATED_MODES:
            rep = n_final[mode]
            assert rep["frozen"] is False and rep["status"] == "UNRESOLVED", mode
            assert rep["geometry_only_upper_bound"] is True and "withheld landmarks" in rep["reason"]
            assert rep["pooled"]["N_sham"] is None and rep["pooled"]["N_inj"] is None
            assert set(rep["by_fold"]) == {str(g) for g in range(len(S.TUNE_GROUPS))}
        pooled = n_final["single_view"]["pooled"]
        for m in ("IM", "OM"):
            assert pooled[m]["N_intact"] == summary["survival"][m]["blocks_surviving"] > 0
            assert pooled[m]["n_c"] == summary["survival"][m]["n_c_cells"] and pooled[m]["N_maps"] == 1
            assert set(pooled[m]["N_inj"]) == {"24", "48", "96", "144", "192"}
            assert sum(f[m]["N_intact"] for f in n_final["single_view"]["by_fold"].values()) == pooled[m]["N_intact"]
        # MF-1: the frozen four-route decision, Rule 3 conservative (no withheld landmarks at M1).
        g1 = summary["g1_g1a"]
        assert g1["decision"] == g1["schema_route"] and g1["decision"] in ("INVALID_EVALUATOR", "GREP", "SKIPP",
                                                                          "M2_PROCEED")
        measured = g1["integrity_measured"]
        trip = g1["rule1_integrity"]["checks"]["coordinate_roundtrip_max_px"]
        assert trip["value"] == measured["coordinate_roundtrip_max_px"] and trip["threshold"] == 0.5
        assert trip["ok"] is (trip["value"] <= 0.5)                  # the measured value decides, whatever it is
        assert (g1["decision"] == "INVALID_EVALUATOR") is (not g1["rule1_integrity"]["ok"])
        assert measured["lwo_invariance"]["n_checked"] >= 1 and measured["lwo_invariance"]["n_failed"] == 0
        assert measured["searchmap_leaks"] == measured["overlap_leaks"] == measured["border_chords"] == 0
        # Rule 3 on measured withheld landmarks: one smoke map is below the 4-map floor, so it cannot be met here.
        reg = summary["registration"]
        want = "FAILED" if reg["withheld_landmarks_measured"] else "INCOMPLETE_NO_WITHHELD_LANDMARKS"
        assert g1["rule3_registration"]["status"] == want == reg["rule3_status"] and reg["rule3_ok"] is False
        assert reg["n_maps"] <= 1 and reg["checks"]["n_maps_ge_4"] is False
        assert reg["status"] == ("MEASURED_WITHHELD_LANDMARKS" if reg["withheld_landmarks_measured"] else "INCOMPLETE")
        assert g1["replicated_modes"]["replicated_break_blocks"] == "UNRESOLVED"
        assert g1["fused_d_prime_supplied"] is False and g1["fused_d_prime_used"] is False
        fig4b = json.loads((out / "figures_data" / "fig4b_reg_qc.json").read_text())
        assert fig4b["status"] == reg["status"] and fig4b["paired_exposure_images_included"] is False
        assert fig4b["withheld_landmarks_measured"] is reg["withheld_landmarks_measured"]
        assert fig4b["residual_definition"] == registration.WITHHELD_RESIDUAL_DEFINITION
        assert sum(a["measured"] for a in fig4b["arcs"]) == reg["n_arcs_measured"]
        assert all(a["regions_disjoint"] is True and a["landmarks"] for a in fig4b["arcs"] if a["measured"])
        assert [r["rule"] for r in summary["ordered_rules"]] == [1, 2, 3, 4]
        assert summary["physics_diagnostics"]["gating"] is False
        assert summary["physics_diagnostics"]["glrt_retuned"] is False
        assert g1["single_view_only"] is (True if g1["decision"] in ("SKIPP", "M2_PROCEED") else None)
        assert g1["glrt_retuning_allowed"] is (g1["decision"] == "M2_PROCEED")
        if g1["decision"] in ("SKIPP", "M2_PROCEED"):
            for m in ("IM", "OM"):
                d192 = g1["rule4_g1a"][m]["D_m"]["192"]
                assert (g1["membrane_status"][m] == "RETIRED_G1A") == (d192 is None or d192 < S.D_PRIME_SINGLE)
        # MF-2: 28 scan windows, 144 rows injected and reported but never scanned.
        det = summary["detector"]
        assert det["scan_lengths_rows"] == [24, 48, 96, 192] and det["scan_candidates"] == 28
        assert det["injection_lengths_rows"] == [24, 48, 96, 144, 192] and det["g1a_rows"] == [96, 144, 192]
        for m in summary["glrt"]:
            assert summary["glrt"][m]["uninjected"]["n_candidates"] == {
                "28": summary["survival"][m]["blocks_surviving"]}
            assert "144" not in summary["glrt"][m]["uninjected"]["best_length_rows"]
        # MF-3: seven matched baselines on one trial set, S00 scored on the raw open polygon (finite).
        assert set(summary["e0_baselines"]) == set(glrt.E0_BASELINES)
        for m, row in summary["e0_matched"].items():
            assert row["trial_parity"] is True and set(row["methods"]) == {"GLRT", *glrt.E0_BASELINES}
            s00 = summary["e0_baselines"]["S00_raw_open_polygon"][m]
            assert s00["n_blocks"] == row["n_blocks_matched"] > 0 and s00["uninjected_score"]["n"] == s00["n_blocks"]
        assert record["firewall_selftest"]["all_denied"] and record["gpu_h"] == 0 and record["workers"] == 8
        assert record["firewall_selftest"]["mode"] == "TUNE_ONLY" and record["threads_per_worker"] == 1
        assert not list(out.rglob("*.lock"))
        assert sorted(record["outputs_sha256"]) == sorted(
            str(p.relative_to(out)) for p in out.rglob("*") if p.is_file() and p.name != "run_record.json")
        ledger.assert_export_clean((out / "exploration_ledger_export.jsonl").read_bytes())
        for name in ("fig1a_tile_hazards", "fig1b_naive_calls", "fig1c_normal_profile", "fig1d_noise_acf",
                     "fig4b_reg_qc"):
            panel = json.loads((out / "figures_data" / f"{name}.json").read_text())
            assert panel["split_tag"] == "tune_oof (selection-biased)"
        # A second run into the now non-empty folder fails closed and leaves every file as it was.
        before = snapshot(out)
        proc = subprocess.run([sys.executable, str(script), "--smoke", "--workers", "8", "--out", str(out)],
                              capture_output=True, text=True, timeout=180, env=_child_env())
        assert proc.returncode == 2 and "REFUSED" in proc.stderr and "already holds files" in proc.stderr
        assert snapshot(out) == before
    finally:
        shutil.rmtree(out, ignore_errors=True)


# ---------------------------------------------- M3: SPEC-1.19-RD-05 / -06 / -07 and G3 SF-01 (synthetic fixtures)

M3_PX, M3_SCRIPT = S.PIXEL_NM, REPO / "scripts" / "tb_1_19_morphometry.py"
_M3_A4 = {"dual_exposure": True, "reg_residual_px": 2.0, "iut_passed": True, "readable_A": True, "readable_B": True,
          "flank_ok_A": True, "flank_ok_B": True, "step_retention_A": 0.85, "step_retention_B": 1.15}  # strict MF-06
M3_RECORDS = [                                                          # the id prefix names the expected class
    {"id": "a1", "exclusions": ["MS2_SEAM_BAND", "MS4_DP_OFFSET"]}, {"id": "a1f", "edge": True, "eta": 0.1},
    {"id": "a2", "dp_offset": [1.0, -6.5]}, {"id": "a2c", "exclusions": "MS3_CLUTTER_CONTACT"},
    {"id": "a5", "eta": 0.2}, {"id": "a5n", "eta": math.nan}, {"id": "a5u", "exclusions": ["NEW_CODE"]},
    dict(_M3_A4, id="a4"), dict(_M3_A4, id="a5r", reg_residual_px=2.1),
    {"id": "a3", "single_view": True, "single_view_detectable": True, "called": True},
    {"id": "a3s", "dual_exposure": True, "reg_residual_px": 1.0, "called_one_view": True, "partner_intact": True,
     "dp_offset": 6.0, "exclusions": ["MS6"]}]


@pytest.mark.m3
def test_m3_taxonomy_closed_partition_styles_and_exemplars():
    recs = [dict(r, length_rows=192, split_tag=taxonomy.SPLIT_TAGS[0]) for r in M3_RECORDS]
    full = taxonomy.classify_rows_and_blocks(recs)
    assert {a["id"]: a["class"][:2] for a in full["assignments"]} == {r["id"]: r["id"][:2].upper() for r in recs}
    assert full["exhaustive"] and sum(full["counts"].values()) == len(recs) == full["n"]
    assert full["populated"] == taxonomy.ARTEFACT_CLASSES and len(taxonomy.ARTEFACT_CLASSES) == 5
    geo = taxonomy.classify_rows_and_blocks(recs, geometry_only=True)
    assert set(geo["populated"]) == set(taxonomy.GEOMETRY_ONLY_CLASSES) and sum(geo["counts"].values()) == len(recs)
    okabe_ito = {"#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7", "#000000", "#999999"}
    styles = taxonomy.ARTEFACT_STYLE
    assert tuple(styles) == taxonomy.ARTEFACT_CLASSES and {s["color"] for s in styles.values()} <= okabe_ito
    assert len({s["color"] for s in styles.values()}) == len({s["marker"] for s in styles.values()}) == 5
    atlas = taxonomy.extract_atlas_exemplars(recs[::-1])                # the pick ignores the input order
    assert [e["id"] for e in atlas["exemplars"]] == ["a1", "a2", "a3", "a4", "a5"] and not atlas["missing"]
    assert all(e["length_rows"] == 192 and e["length_nm"] == 408 and e["split_tag"] == taxonomy.SPLIT_TAGS[0]
               and (e["color"], e["marker"]) == tuple(styles[e["class"]].values()) for e in atlas["exemplars"])
    with pytest.raises(ValueError):
        taxonomy.extract_atlas_exemplars([dict(recs[0], split_tag="test")])
    # MF-06 fail-closed: missing, non-boolean, out-of-band or contradictory evidence is never promoted to A3 / A4.
    a3, a3s = ({k: v for k, v in r.items() if k != "id"} for r in M3_RECORDS[-2:])
    assert taxonomy.classify_record(_M3_A4) == ("A4_replicated_candidate",
                                                "registered_both_view_iut_call_with_step_retention")
    unresolved = [{k: v for k, v in _M3_A4.items() if k != "readable_B"}, dict(_M3_A4, step_retention_B=1.16),
                  dict(_M3_A4, step_retention_A=0.84), dict(_M3_A4, step_retention_A=None), dict(_M3_A4, readable_A=1),
                  dict(_M3_A4, flank_ok_B=False), dict(_M3_A4, reg_residual_px=math.nan),
                  {k: v for k, v in _M3_A4.items() if k != "reg_residual_px"},
                  dict(_M3_A4, single_view=True), dict(_M3_A4, partner_intact=True),         # contradictory evidence
                  dict(a3, dual_exposure=True), dict(a3, iut_passed=True), dict(a3, called="yes"),
                  {k: v for k, v in a3.items() if k != "single_view_detectable"},
                  dict(a3s, iut_passed=True), dict(a3s, reg_residual_px=2.1), dict(a3s, partner_intact=None)]
    for bad in unresolved:
        assert taxonomy.classify_record(bad)[0] == "A5_unresolved", bad
    for flag in ("step_loss_detected", "jitter_failed"):                # a segmentation failure outranks an A4 call
        assert taxonomy.classify_record(dict(_M3_A4, **{flag: True})) == ("A2_segmentation", flag)
        assert taxonomy.classify_record(dict(_M3_A4, exclusions=[flag])) == ("A2_segmentation", flag)


@pytest.mark.m3
def test_m3_concentric_contours_recover_d_peri_h_d_and_kappa():
    # Concentric rings: OM fringe 1 px outside its prior (radius 100 px), IM fringe waving +/- 2 px around 14 px.
    n, sep, theta = 628, 12, 2 * math.pi * np.arange(628) / 628
    xy = 300.0 + 100.0 * np.column_stack((np.cos(theta), np.sin(theta)))
    normal, rng, im_centre = geom.outward_normals(xy, True), np.random.default_rng(3), -1.0 + 2.0 * np.sin(3 * theta)
    om = 0.05 * rng.standard_normal((n, M1_WIDTH)) + _m1_ridge(1.0, 4.0, n)
    im = 0.05 * rng.standard_normal((n, M1_WIDTH)) + _m1_ridge(im_centre, 4.0, n)
    truth_nm = (sep + 1.0 - im_centre) * M3_PX
    assert morphometry.CURVATURE_ROWS == {102: 48, 51: 24, 204: 96} and morphometry.CURVATURE_PRIMARY_NM == 102
    for config in ("M21", "M23"):
        m = morphometry.measure_envelope(om, im, xy, normal, -sep, config, closed=True)
        assert m["valid"].all() and m["coverage"] == 1.0 and m["ordering_error_fraction"] == 0.0
        assert m["d_peri_median_nm"] == pytest.approx(14 * M3_PX, abs=0.5)
        assert np.abs(m["d_peri_nm"] - truth_nm).max() < 1.5 * M3_PX
        assert m["H_d"] == pytest.approx(morphometry.relative_heterogeneity(truth_nm), abs=0.02) and m["H_d"] > 0.1
        assert set(m["kappa_per_nm"]) == {102, 51, 204} and m["kappa_sensitivity_nm"] == (51, 204)
        for nm in (102, 51, 204):                                       # 51 / 204 nm only confirm the 102 nm value
            assert np.median(m["kappa_per_nm"][nm]) == pytest.approx(1 / (101.0 * M3_PX), rel=0.05)
    jit = morphometry.jitter_2px_stability(om, im, xy, normal, -sep, "M21", closed=True)
    assert (jit["amplitude_px"], jit["n_jitters"], jit["survival_fraction_25pct"]) == (2, 5, 1.0)
    assert jit["stability_nm"] < 0.5 and jit["d_peri_abs_delta_p90_nm"] < M3_PX and jit["H_d_abs_delta_max"] < 0.02


@pytest.mark.m3
def test_m3_polar_frame_colocalization_anomalies_and_continuity():
    theta = 2 * math.pi * np.arange(720) / 720
    ellipse = np.column_stack((200 * np.cos(theta), 50 * np.sin(theta)))
    frame = morphometry.polar_frame(ellipse, True)
    assert frame["complete"] and frame["polar_fraction"] == pytest.approx(2 * math.acos(0.6) / math.pi, abs=0.01)
    assert set(morphometry.polar_frame(ellipse, False)["region"]) == {"undefined"}
    # Circular-shift null: rows outside MS6 never count, and a shift never moves a call across the pole frame.
    n, row = 400, np.arange(400)
    ms6, region = (row < 150) | (row >= 200), np.where(row < 150, "polar", "lateral")
    im_mask = ((row >= 20) & (row < 60)) | ((row >= 160) & (row < 190))         # rows 160..189 lie outside MS6
    om_mask = (row >= 250) & (row < 300)
    coloc = morphometry.im_om_colocalization
    # SF-03: without a qualified detector the null is not computed and no p-value is given (default call).
    quiet = coloc(im_mask, om_mask, ms6, region=region)
    assert quiet["status"] == "SUPPRESSED_DETECTOR_UNQUALIFIED" and quiet["p_value"] is None
    assert quiet["inferential_suppressed"] is True and quiet["n_shifts"] == 0 and quiet["null_mean"] is None
    assert (quiet["n_support"], quiet["n_im"], quiet["n_om"], quiet["jaccard"]) == (350, 40, 50, 0.0)
    assert coloc(om_mask, om_mask, ms6, region=region, detector_qualified=1)["p_value"] is None      # exactly True
    diag = coloc(im_mask, om_mask, ms6, region=region, diagnostic_mode=True)
    assert diag["status"] == "OK" and diag["p_value"] == 1.0 and diag["p_value_is_diagnostic_only"] is True
    assert diag["inferential_suppressed"] is False and diag["detector_qualified"] is False
    split = coloc(im_mask, om_mask, ms6, region=region, detector_qualified=True)
    assert (split["n_support"], split["n_im"], split["n_om"], split["jaccard"]) == (350, 40, 50, 0.0)
    assert split["null_mean"] == 0.0 and split["p_value"] == 1.0 and split["n_shifts"] == 9999
    assert split["p_value_is_diagnostic_only"] is False and split["inferential_suppressed"] is False
    same = coloc(om_mask, om_mask, ms6, region=region, detector_qualified=True)
    assert same["jaccard"] == 1.0 and same["status"] == "OK" and same["p_value"] == pytest.approx(1 / 200)
    empty = coloc(im_mask & ~ms6, np.zeros(n, bool), ms6, detector_qualified=True)
    assert empty["status"] == "NA_EMPTY_UNION" and empty["jaccard"] is None and empty["p_value"] is None
    # Anomalies: >= 24 consecutive rows above median + 3 MAD; a NaN row ends a run; a closed ring wraps.
    d = 25.0 + 0.1 * (-1.0) ** row
    d[100:130], d[200:220], d[300:323], d[-15:], d[:15], d[311] = 35.0, 35.0, 35.0, 35.0, 35.0, math.nan
    open_run, ring = morphometry.anomaly_segments(d), morphometry.anomaly_segments(d, closed=True)
    assert [(s["start_row"], s["length_rows"]) for s in open_run["segments"]] == [(100, 30)]
    assert sorted((s["start_row"], s["length_rows"]) for s in ring["segments"]) == [(100, 30), (385, 30)]
    # Support-bounded continuity: first match in A1..A5 order, L_A3 = 30, L_A4 = 20, L_A5 = 10 of 400 rows.
    masks = {"A1_tiling_border": row < 10, "A3_unconfirmed_single_view": row < 40,
             "A4_replicated_candidate": (row >= 40) & (row < 60), "A5_unresolved": (row >= 60) & (row < 70)}
    full, cont = np.ones(n, bool), morphometry.support_bounded_continuity
    c = cont(full, masks, detector_executed=True)
    assert (c["C_lo"], c["C_hi"]) == (pytest.approx(1 - 60 / 400), pytest.approx(1 - 20 / 400))
    assert 0.0 <= c["C_lo"] <= c["C_hi"] <= 1.0 and c["L_rows"]["A3_unconfirmed_single_view"] == 30
    assert c["break_count"] is None and c["missing_length_nm"] is None and c["l_min_status"] == "L_min unresolved"
    gap = row % 192 != 191                              # open: the longest MS6 run is 191 rows; closed: 16 + 191
    for none in (cont(gap, masks, detector_executed=True), cont(full, masks, detector_executed=False)):
        assert none["C_lo"] is None and none["C_hi"] is None and none["break_count"] is None and none["reason"]


def _m3_pairs(n=32, n_maps=4, shift=1.0, flips=0):
    return [{"map": f"m{i % n_maps}", "d_peri_T": 20 + 0.3 * i, "d_peri_F": 20 + 0.3 * i + shift,
             "H_d_T": 0.1 + 0.005 * i, "H_d_F": 0.1 + 0.005 * i + 0.001 * (i * 7 % 5),
             "kappa_T": 0.001 * (i % 7), "kappa_F": 0.001 * (i % 7) + 0.0001 * (i * 3 % 4),
             "region_T": "polar" if i % 2 else "lateral", "region_F": "polar" if (i % 2) != (i < flips) else "lateral"}
            for i in range(n)]


@pytest.mark.m3
def test_m3_paired_morphometry_floor_bounds_and_ms4_autopsy():
    ev = morphometry.evaluate_paired_morphometry
    good = ev(_m3_pairs())
    assert good["g3_morphometry_pass"] and good["floor_met"] and set(good["statuses"].values()) == {"PASS"}
    for few in (ev(_m3_pairs(n=29)), ev(_m3_pairs(n=60, n_maps=3)), ev([])):       # < 30 units or < 4 maps
        assert set(few["statuses"].values()) == {"UNRESOLVED_FLOOR"} and not few["g3_morphometry_pass"]
    assert ev(_m3_pairs(n=30, n_maps=5, shift=6.4, flips=3))["g3_morphometry_pass"] is True    # inclusive bounds
    assert ev(_m3_pairs(shift=6.41))["statuses"] == dict(good["statuses"], d_peri="FAIL")
    assert ev(_m3_pairs(n=30, n_maps=5, flips=4))["statuses"] == dict(good["statuses"], polar_lateral="FAIL")
    # SF-04: a unit without a real SearchMap id is rejected; None never becomes a fifth map called "None".
    real = [{"map": f"m{i}", "d_peri_T": 20, "d_peri_F": 20} for i in range(4)]
    odd = ev([{"map": None, "d_peri_T": 20, "d_peri_F": 20}, *real])
    assert (odd["n_units_input"], odd["n_units_rejected_bad_map"], odd["n_paired_units"], odd["n_maps"]) == (5, 1, 4, 4)
    assert odd["biomarkers"]["d_peri"]["n_maps"] == 4 and not odd["floor_met"] and not odd["g3_morphometry_pass"]
    padded = ev(_m3_pairs(n=30, n_maps=3) + [{"map": bad, "d_peri_T": 20, "d_peri_F": 20} for bad in (None, "", " ", 7)])
    assert (padded["n_units_rejected_bad_map"], padded["n_maps"]) == (4, 3)             # the 4-map floor stays unmet
    assert set(padded["statuses"].values()) == {"UNRESOLVED_FLOOR"} and not padded["g3_morphometry_pass"]
    blocks = [{"max_abs_offset": 7.0 if i % 4 == 0 else 6.0, "stratum": "-10um" if i % 2 == 0 else "-5um",
               "eta": 0.2 if i % 4 == 0 else 0.6 + 0.01 * i, "kappa_abs": 0.001 * (i % 5)} for i in range(40)]
    blocks += [{"exclusion": "MS4_DP_OFFSET", "membrane": "IM"}, {"dp_offset": [1.0, -6.5]}, {"membrane": "OM"}]
    out = morphometry.ms4_autopsy(blocks)
    assert (out["n_blocks"], out["n_ms4"], out["n_undetermined"]) == (42, 12, 1)   # exactly 6 px is not MS4
    assert [v["rate"] for v in out["by_factor"]["stratum"].values()] == [0.5, 0.0]          # -10um, -5um
    assert out["covariates"]["eta"]["auc"] == 0.0 and out["ranking"][0] == "eta"


@pytest.mark.m3
def test_m3_g3_sf01_trigger_and_admission_boundaries():
    trig, admit = morphometry.evaluate_s0_trigger, morphometry.evaluate_s1_admission
    edge = {"BF1_5px": 0.75, "coverage": 0.70, "median_disp_px": 5.0, "ordering_error": 0.02, "border_closures": 0}
    on_edge = trig(dict(edge, BF1_5px=0.75 - 1e-13, median_disp_px=5.0 + 1e-13))
    assert not trig(edge)["triggered"] and not on_edge["triggered"] and on_edge["rounded"]["bf1_5px"] == 0.75
    for change, reason in (({"BF1_5px": 0.7499}, "bf1_5px<0.75"), ({"median_disp_px": 5.0001}, "med_disp>5.0")):
        got = trig(dict(edge, **change))
        assert got["reasons"] == [reason] and got["frozen_gate_launch"] and not got["border_closure_only"]
    closure = trig(dict(edge, border_closures=2))
    assert closure["triggered"] and closure["border_closure_only"] and closure["frozen_gate_launch"] is False
    for bad in (None, {k: v for k, v in edge.items() if k != "coverage"}, dict(edge, BF1_5px=math.nan),
                dict(edge, coverage=math.inf), dict(edge, coverage=1.2), dict(edge, median_disp_px=-1.0),
                dict(edge, border_closures=True), dict(edge, border_closures=-1), dict(edge, bf1_5px=0.5)):
        assert trig(bad) == {"valid": False, "triggered": False, "reasons": ["s0_metrics_incomplete_or_invalid"],
                             "frozen_gate_launch": False, "border_closure_only": False, "rounded": None}, bad
    s0 = {"BF1_5px": 0.80, "coverage": 0.80, "median_disp_px": 3.0, "ordering_error": 0.01, "loc_error_px": 4.0}
    s1 = dict(s0, BF1_5px=0.83, coverage=0.75, border_closures=0, repeatability_deg=0.10, max_metric_regression=0.02)
    assert 100.0 * (0.80 - 0.75) > 5.0 and admit(s0, s1) == {"admitted": True, "reasons": []}   # raw float is over
    assert admit(s0, dict(s1, coverage=0.7499)) == {"admitted": False, "reasons": ["coverage_loss>5pp"]}
    assert admit(s0, dict(s1, BF1_5px=0.8299))["reasons"] == ["no_win_over_s0"]
    assert admit(s0, dict(s1, BF1_5px=0.80, loc_error_px=3.4))["admitted"] is True      # -15% error, no BF1 gain
    assert admit(s0, dict(s1, BF1_5px=0.80, loc_error_px=3.401))["reasons"] == ["no_win_over_s0"]
    for bad0, bad1 in ((None, s1), (s0, {k: v for k, v in s1.items() if k != "coverage"}), ({"BF1_5px": 0.8}, s1),
                       (s0, dict(s1, BF1_5px=math.nan)), (s0, dict(s1, coverage=1.5)),
                       (s0, dict(s1, loc_error_px=-1.0)), (dict(s0, coverage=math.inf), s1)):
        got = admit(bad0, bad1)
        assert got["admitted"] is False and got["reasons"] and all("invalid" in r for r in got["reasons"])


def _m3_cohort(defocus_bias=0.0, snr_slope=0.0, seam_boost=0.0, border_boost=0.0, media_shift=0.0, polar_gain=3.0,
               drift=0.0, complete=True, seed=11):
    """Ten tune maps (``20250630_025955`` is the ``-10um`` one, two are ``MOPSglu``), 24 complete cells per map
    with a polar and a lateral unit each. Each keyword injects one confound: ``defocus_bias`` (extra polar gain on
    the ``-10um`` map), ``snr_slope`` (the biomarker follows ``flank_snr`` and polar units have the higher SNR),
    ``seam_boost`` / ``border_boost`` (extra polar gain within 64 px of a seam / tile edge), ``media_shift``."""
    rng, units, pairs = np.random.default_rng(seed), [], []
    for j, m in enumerate(sorted(S.TUNE_IDS)):
        stratum = "-10um" if m == falsifiers.F1_DROP_MAP else "-5um"
        media = "MOPSglu" if j in (2, 7) else "r2a"
        offset = 0.3 * rng.standard_normal() + media_shift * (media == "MOPSglu")
        for cell, polar in itertools.product(range(24), (True, False)):
            seam = rng.uniform(5, 60) if seam_boost and rng.random() < 0.6 else rng.uniform(70, 500)
            edge = rng.uniform(5, 60) if border_boost and rng.random() < 0.6 else rng.uniform(70, 500)
            snr = rng.uniform(2.0, 8.0) + 2.0 * polar * bool(snr_slope)
            d = (25 + offset + polar_gain * polar + defocus_bias * (polar and stratum == "-10um") + snr_slope * snr
                 + seam_boost * (polar and seam <= 64) + border_boost * (polar and edge <= 64))
            units.append({"map": m, "cell": cell, "stratum": stratum, "media": media, "t": rng.random(),
                          "region": "polar" if polar else "lateral", "d_peri_nm": d + rng.normal(0, 0.5),
                          "H_d": 0.10 + 0.02 * polar + rng.normal(0, 0.005),
                          "kappa_abs_102": rng.uniform(0.001, 0.007), "flank_snr": snr, "d_seam_px": seam,
                          "d_edge_px": edge, "d_quadrant_px": rng.uniform(70, 500), "strict_complete": complete})
        pairs += [{"map": m, "d_peri_T": 25.0, "d_peri_F": 25.0 + drift + rng.normal(0, 0.3)} for _ in range(4)]
    return units, pairs


@pytest.mark.m3
def test_m3_falsifiers_pass_unbiased_cohort_and_catch_injected_confounds():
    run, f4 = falsifiers.run_falsifiers, "F4_polygon_offset_jitter"
    assert falsifiers.FALSIFIERS == ("F1_defocus", "F2_dose_snr", "F3_seam_proximity", f4, "F5_border_proximity",
                                     "F6_media_clustering")
    assert (falsifiers.UNRESOLVED, falsifiers.NULL_PRIMARY) == ("unresolved", "not_evaluable_null_primary")
    units, pairs = _m3_cohort()
    bare = run(units, pairs)                                            # F4 can never pass without jitter evidence
    assert tuple(bare["falsifiers"]) == falsifiers.FALSIFIERS and bare["falsifiers"][f4]["status"] == "unresolved"
    assert "jitter_effects_missing" in bare["falsifiers"][f4]["reasons"]
    effect, h_effect = (bare["primary_effects"][b]["effect"] for b in ("d_peri_nm", "H_d"))
    assert effect == pytest.approx(3.0, abs=0.3) and bare["primary_effects"]["d_peri_nm"]["evaluable"]
    base = run(units, pairs, jitter_effects={"d_peri_nm": [effect] * 5, "H_d": [h_effect] * 5})
    assert base["confound_checks"] == [{"id": fid, "status": "pass"} for fid in falsifiers.FALSIFIERS]
    assert (base["n_maps"], base["n_cells"], base["cross_map_pairs"]["n_pairs"]) == (10, 240, 45)
    f2, f6 = base["falsifiers"]["F2_dose_snr"], base["falsifiers"]["F6_media_clustering"]
    assert f6["biomarkers"]["d_peri_nm"]["permutation"]["n_labellings"] == f6["expected_labellings"] == 45
    assert f6["min_p"] == 1 / 45 and f6["mode"] == "tune_exploratory" and f2["equivalence_claimed"] is False
    assert f2["biomarkers"]["d_peri_nm"]["heterogeneity"]["kind"] == "breslow_day_style_cochran_q"
    assert len(f2["quartile_edges"]) == 3 and len(f2["biomarkers"]["d_peri_nm"]["quartile_effects"]) == 4

    def check(fid, jitter=None, strip=(), **inject):
        """``(status, reasons, statuses of the other five)``; the jitter estimates default to the cohort's own
        primary effects, so ``F4`` stays ``pass`` unless a case supplies its own."""
        u, p = _m3_cohort(**inject)
        u = [{k: v for k, v in unit.items() if k not in strip} for unit in u]
        own = run(u, p)["primary_effects"]
        got = run(u, p, jitter_effects=jitter or {b: [own[b]["effect"]] * 5 for b in own})
        return (got["falsifiers"][fid]["status"], got["falsifiers"][fid]["reasons"],
                {c["status"] for c in got["confound_checks"] if c["id"] != fid})

    drop, stay = ["d_peri_nm:rel_change>0.25"], {"pass"}                # each injection trips its own check only
    assert check("F1_defocus", defocus_bias=15.0) == ("confounded", drop, stay)       # effect carried by -10um
    assert check("F2_dose_snr", snr_slope=1.0, polar_gain=0.0) == ("confounded", drop, stay)   # SNR in disguise
    assert check("F3_seam_proximity", seam_boost=6.0) == ("confounded", drop, stay)
    assert check("F5_border_proximity", border_boost=6.0) == ("confounded", drop, stay)
    assert check("F6_media_clustering", media_shift=5.0) == ("confounded", ["d_peri_nm:media_shift"], stay)
    flipped = falsifiers.tolerance_rule({"effect": 3.0, "n_maps": 10, "evaluable": True}, {"effect": -3.0, "n_maps": 9})
    assert flipped["evaluable"] and flipped["same_sign"] is False and flipped["ok"] is False
    # Missing required evidence is "unresolved": it is never "pass" and never "confounded".
    status, reasons, others = check("F2_dose_snr", strip=("flank_snr",))
    assert status == "unresolved" and "flank_snr_column_missing" in reasons and others == stay
    status, reasons, others = check("F5_border_proximity", complete=False)
    assert status == "unresolved" and "strict_complete_missing" in reasons and others == stay
    status, reasons, others = check("F5_border_proximity", strip=("d_quadrant_px",))
    assert status == "unresolved" and "d_quadrant_px_column_missing" in reasons and others == stay
    # F4: at least 4 of 5 jittered estimates must keep the sign and stay within 25% (inclusive).
    assert check(f4, {"d_peri_nm": [1.25 * effect] * 4 + [1.26 * effect], "H_d": [h_effect] * 5}) == ("pass", [], stay)
    assert check(f4, {"d_peri_nm": [effect] * 3 + [1.26 * effect, -effect], "H_d": [h_effect] * 5}) == (
        "confounded", ["d_peri_nm:primary_effect_unstable_under_jitter"], stay)
    assert check(f4, {"d_peri_nm": [effect] * 4 + [math.nan], "H_d": [h_effect] * 5}) == (
        "unresolved", ["d_peri_nm:fewer_than_5_valid_jitter_effects"], stay)
    # No polar / lateral effect in d_peri: F1..F5 have nothing whose survival could be tested and never pass.
    status, reasons, others = check("F6_media_clustering", polar_gain=0.0)
    assert (status, reasons, others) == ("pass", [], {"not_evaluable_null_primary"})
    assert check("F1_defocus", polar_gain=0.0)[1] == ["d_peri_nm:primary_effect_within_2_map_se_of_zero"]
    # Acquisition-order drift is a secondary diagnostic: it is flagged but changes no falsifier status.
    u, p = _m3_cohort(drift=1.0)
    drifted = run(u, p, jitter_effects={"d_peri_nm": [effect] * 5, "H_d": [h_effect] * 5})
    assert drifted["extra_diagnostics"]["acquisition_order"]["biomarkers"]["d_peri"]["flagged"] is True
    assert set(drifted["extra_diagnostics"]) == set(falsifiers.EXTRA_DIAGNOSTICS)
    assert drifted["confound_checks"] == base["confound_checks"]
    assert not base["extra_diagnostics"]["acquisition_order"]["biomarkers"]["d_peri"]["flagged"]
    # F6 post-G4 mode: C(16, 2) = 120 labellings, strictly descriptive; the default mode refuses locked maps.
    wide = units + [dict(unit, map=m, media="r2a", stratum="-5um") for m in sorted(S.LOCKED_IDS) for unit in units[:48]]
    post = falsifiers.f6_media_clustering(wide, allow_post_g4=True, require_tune=False)
    assert (post["status"], post["expected_labellings"], post["mode"]) == ("descriptive_post_g4", 120,
                                                                         "post_g4_descriptive")
    assert post["biomarkers"]["d_peri_nm"]["permutation"]["n_labellings"] == math.comb(16, 2) == 120
    assert falsifiers.f6_media_clustering(units, allow_post_g4=True, require_tune=False)["status"] == "unresolved"
    for kwargs in ({}, {"allow_post_g4": True}, {"require_tune": False}):
        with pytest.raises(PermissionError):
            falsifiers.f6_media_clustering(wide, **kwargs)
    # Frozen floor: fewer than 3 maps or 20 cells is "unresolved" for every check, even with injected confounds.
    (units, pairs), maps = _m3_cohort(defocus_bias=15.0, media_shift=5.0, drift=1.0), sorted(S.TUNE_IDS)
    for keep, why in (([u for u in units if u["map"] in maps[3:5]], "n_maps<3"),
                      ([u for u in units if u["map"] in maps[2:5] and u["cell"] < 6], "n_cells<20")):
        few = run(keep, pairs[:19], jitter_effects={"d_peri_nm": [effect] * 5, "H_d": [h_effect] * 5})
        assert {c["status"] for c in few["confound_checks"]} == {"unresolved"}
        assert all(why in few["falsifiers"][fid]["reasons"] for fid in falsifiers.FALSIFIERS[:5])
        assert few["extra_diagnostics"]["acquisition_order"]["below_floor"] is True


@pytest.mark.m3
def test_m3_mf04_s0_launch_trigger_refuses_without_frozen_gate_launch():
    # MF-04: Track S trains a learned arm only when the pooled classical S0 metrics satisfy the frozen launch rule.
    # The Track S CLI installs the audit hook on import, so the rule is exercised in a child process.
    code = textwrap.dedent("""
        import json, sys
        sys.path.insert(0, sys.argv[1])
        import tb_1_19_track_s as T
        edge = {"BF1_5px": 0.75, "coverage": 0.70, "median_disp_px": 5.0, "ordering_error": 0.02, "border_closures": 0}
        cases = {"valid_not_triggered": {"pooled": {"metrics": edge}},
                 "border_closures_only": {"pooled": {"metrics": dict(edge, border_closures=2)}},
                 "invalid_metrics": {"pooled": {"metrics": dict(edge, coverage=1.2)}},
                 "stored_flag_not_trusted": {"pooled": {"metrics": edge}, "frozen_gate_launch": True,
                                             "trigger": {"frozen_gate_launch": True, "triggered": True}},
                 "no_pooled_metrics": {}, "not_a_mapping": None,
                 "bf1_below_floor": {"pooled": {"metrics": dict(edge, BF1_5px=0.7499)}},
                 "displacement_above_limit": {"pooled": {"metrics": dict(edge, median_disp_px=5.0001)}}}
        out = {}
        for name, s0 in cases.items():
            try:
                trig = T.s0_launch_trigger(s0)
                out[name] = ["launch", trig["frozen_gate_launch"], trig["reasons"]]
            except T.Refusal as exc:
                out[name] = ["refused", str(exc)]
        print(json.dumps(out))
    """)
    proc = subprocess.run([sys.executable, "-c", code, str(REPO / "scripts")], capture_output=True, text=True,
                          timeout=180, env=_child_env(), cwd=str(REPO))
    assert proc.returncode == 0, proc.stderr[-2000:]
    got = json.loads(proc.stdout.strip().splitlines()[-1])
    assert got["bf1_below_floor"] == ["launch", True, ["bf1_5px<0.75"]]
    assert got["displacement_above_limit"] == ["launch", True, ["med_disp>5.0"]]
    refused = {k: v for k, v in got.items() if v[0] == "refused"}
    assert set(refused) == {"valid_not_triggered", "border_closures_only", "invalid_metrics", "stored_flag_not_trusted",
                            "no_pooled_metrics", "not_a_mapping"}
    assert all("Track S is not launched" in v[1] for v in refused.values())
    closure = morphometry.evaluate_s0_trigger({"BF1_5px": 0.75, "coverage": 0.70, "median_disp_px": 5.0,
                                               "ordering_error": 0.02, "border_closures": 2})
    assert closure["triggered"] and closure["border_closure_only"] and closure["frozen_gate_launch"] is False


@pytest.mark.m3
def test_m3_exact_permutation_tune_scope_wording_and_cli_guards(tmp_path):
    values = {f"m{i:02d}": float(i) for i in range(16)}
    tune = falsifiers.exact_label_permutation(dict(list(values.items())[:9], m09=100.0), {"m08", "m09"})
    assert tune["n_labellings"] == math.comb(10, 2) == 45 and tune["p_value"] == tune["min_p"] == 1 / 45
    assert falsifiers.exact_label_permutation(values, {"m00", "m15"})["n_labellings"] == math.comb(16, 2) == 120
    tune_id, unit = sorted(S.TUNE_IDS)[0], {"cell": 0, "region": "polar", "d_peri_nm": 25.0, "H_d": 0.1}
    for protected in (sorted(S.SEALED_IDS)[0], sorted(S.LOCKED_IDS)[0], "synthetic"):
        with pytest.raises(PermissionError):
            falsifiers.check_tune_scope({tune_id, protected})
        with pytest.raises(PermissionError):
            falsifiers.run_falsifiers([dict(unit, map=tune_id), dict(unit, map=protected)])
    # The fringe width is CTF-dominated at 2.13 nm / px: the word "thickness" appears nowhere in Track M.
    for path in (taxonomy.__file__, morphometry.__file__, falsifiers.__file__, M3_SCRIPT):
        assert "thickness" not in Path(path).read_text().lower(), path
    assert morphometry.LABEL_FRINGE_WIDTH == "apparent fringe width (CTF-dominated)"
    # CLI guards: the CPU cap and a non-empty results folder both exit 2 before anything is written.
    held = tmp_path / "held"
    held.mkdir()
    (held / "m3_summary.json").write_text('{"kept": true}')
    before = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in held.iterdir()}
    for args, message in ((["--workers", "25", "--out", str(tmp_path / "fresh")], "--workers must be within 1..24"),
                          (["--workers", "1", "--out", str(held)], "already holds files")):
        proc = subprocess.run([sys.executable, str(M3_SCRIPT), *args], capture_output=True, text=True, timeout=180,
                              env=_child_env())
        assert proc.returncode == 2 and "REFUSED" in proc.stderr and message in proc.stderr
    assert not (tmp_path / "fresh").exists()
    assert {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in held.iterdir()} == before


TRACK_S_SCRIPT = REPO / "scripts" / "tb_1_19_track_s.py"                # M3 step 2b: conditional Track S core


@pytest.mark.m3
def test_m3_scheduler_reserve_admission_and_r1_prune(tmp_path):
    from mic_agent.tilebac_1_19 import scheduler as sch
    assert (sch.REPLAY_RESERVE_GPU_H, sch.HARD_GPU_H, sch.CAP_K_S, sch.MAX_FULL_5FOLD_ARMS) == (2.5, 22.0, 6, 2)
    assert sch.available_pre_replay_budget(0.0) == 19.5 and sch.available_pre_replay_budget(21.0) == 0.0
    for call in (lambda: sch.available_pre_replay_budget(0.0, reserve_gpu_h=2.49),
                 lambda: sch.time_aware_admission(1.0, 0.0, 10.0, reserve_gpu_h=0.0),
                 lambda: sch.time_aware_admission(1.0, 0.0, 10.0, gpu_share=0.0)):
        with pytest.raises(ValueError):
            call()
    ok = sch.time_aware_admission(4.0, 15.5, 8.0, 0.5)                   # exactly at both ceilings (4.0 and 4.0)
    assert ok["admitted"] and ok["reserve_protected"] and ok["ceiling_gpu_h"] == 4.0 and ok["reasons"] == []
    for args, reason in (((4.01, 15.5, 100.0), "pre_replay_budget"), ((4.0, 0.0, 7.9, 0.5), "wall_time_x_gpu_share")):
        assert sch.time_aware_admission(*args)["reasons"] == [f"estimate_exceeds_{reason}"]
    # R1 pruning: a resource heuristic, flagged on a drop of more than 0.05 or on four stalled checks.
    drop = sch.check_r1_heuristic_prune(0.74, 0.80)                      # -0.06
    assert drop["pruned"] and drop["label"] == sch.HEURISTIC_PRUNED == "HEURISTIC_PRUNED"
    assert drop["reasons"] == ["bf1_below_s0_minus_0.05"] and "not a scientific rejection" in drop["note"]
    assert not sch.check_r1_heuristic_prune(0.75, 0.80)["pruned"]        # exactly -0.05 stays
    stall = sch.check_r1_heuristic_prune(0.80, 0.80, [0.2, 0.5, 0.5, 0.49, 0.5])
    assert stall["pruned"] and stall["reasons"] == ["zero_gain_over_4_checks"] and stall["max_gain_last_4_checks"] == 0
    assert not sch.check_r1_heuristic_prune(0.80, 0.80, [0.5, 0.5, 0.5, 0.51])["pruned"]
    # Ledger caps: K_S = 6 configurations, two full 5-fold arms, one OOM retry, the reserve; a refusal changes nothing.
    book = sch.SchedulerLedger(tmp_path / "ledger.json")
    for i in range(sch.CAP_K_S):
        book.record_run(f"cfg{i}", 1.0, full_5fold=i < 2)
    book.record_run("cfg0", 0.5, status=sch.HEURISTIC_PRUNED)            # a known configuration may run again
    before = book.to_json()
    for kwargs in ({"config_id": "cfg6", "gpu_h": 0.1}, {"config_id": "cfg2", "gpu_h": 0.1, "full_5fold": True},
                   {"config_id": "cfg0", "gpu_h": 13.01}):               # K_S, full 5-fold arms, replay reserve
        with pytest.raises(ValueError):
            book.record_run(**kwargs)
    assert book.to_json() == before == (tmp_path / "ledger.json").read_text()
    assert (book.total_configs_run, book.full_5fold_arms, book.spent_gpu_h) == (6, 2, 6.5)
    first, second = book.record_oom("cfg0", 8), book.record_oom("cfg0", 4)
    assert (first["action"], first["batch_size"], second["action"]) == ("RETRY_HALVED_BATCH", 4, "ABORT")
    assert book.state["oom_batch_halving_retries"] == sch.OOM_BATCH_HALVING_RETRIES == 1


@pytest.mark.m3
def test_m3_denoising_guards_g_dn1_to_g_dn5():
    from mic_agent.tilebac_1_19 import denoising as dn
    ids = sorted(S.TUNE_IDS)
    fold = {"fit": ids[:5], "early_stop": ids[5:6], "calibration": ids[6:8], "eval": ids[8:10],
            "denoiser_train": ids[:3]}
    crop = {"searchmap": ids[0], "in_overlap_arc": False, "min_contour_dist_px": 56.0}
    good = dn.check_denoiser_fold_isolation(fold, [crop, dict(crop, searchmap=ids[2], min_contour_dist_px=300)])
    assert good["ok"] and good["guard"] == "G-DN1" and good["required_contour_dist_px"] == 56.0 == 24 + 32
    locked = sorted(S.LOCKED_IDS)[0]
    breaches = [(dict(fold, denoiser_train=[ids[8]]), [dict(crop, searchmap=ids[8])], "overlaps_eval"),
                (dict(fold, denoiser_train=[ids[6]]), [dict(crop, searchmap=ids[6])], "overlaps_calibration"),
                (dict(fold, denoiser_train=[locked]), [dict(crop, searchmap=locked)], "overlaps_locked_dev"),
                (fold, [dict(crop, in_overlap_arc=True)], "in_overlap_arc_not_false"),
                (fold, [dict(crop, min_contour_dist_px=55.9)], "min_contour_dist_px_below_56"),      # RF breach
                (fold, [dict(crop, searchmap=ids[4])], "searchmap_not_in_denoiser_train")]
    for bad_fold, records, reason in breaches:
        result = dn.check_denoiser_fold_isolation(bad_fold, records)
        assert not result["ok"] and any(reason in v for v in result["violations"]), reason
    assert dn.verify_splice_before_denoise(["splice:gap_408nm", "splice", "denoise", "measure"])
    assert not dn.verify_splice_before_denoise(["denoise", "splice:gap_408nm"])                 # G-DN2
    floors = {"intact_call_rate": 0.01, "sham_call_rate": 0.02, "step_retention": 0.85, "flank_abs": 1.0,
              "flank_min": 0.8}
    den_floors = dict(floors, sham_call_rate=0.021)                                        # denoised floor broken
    raw_ok, den_ok = dn.check_flank_floors(**floors)["ok"], dn.check_flank_floors(**den_floors)["ok"]
    assert raw_ok and not den_ok and dn.check_flank_floors(**dict(floors, flank_abs=0.8))["ok"]
    assert dn.check_flank_floors(**dict(floors, flank_abs=0.79))["failing"] == ["flank_above_floor"]
    assert dn.check_flank_floors(**{k: v for k, v in floors.items() if k != "flank_min"})["failing"] == [
        "flank_above_floor"]
    assert len(dn.check_flank_floors()["failing"]) == 4                  # nothing has a passing default
    # Explicit evidence for every guard; each guard alone demotes the denoiser to a display-only watermark.
    sens = {204: 0.4, 306: 0.5, 408: 0.6}
    base = {"g_dn1_fold_ok": True, "g_dn2_splice_before_denoise": True, "raw_floors": floors,
            "denoised_floors": dict(floors), "s_raw": sens, "s_denoised": dict(sens), "intact_raw": 0.01,
            "intact_den": 0.01, "paired_raw": 0.8, "paired_den": 0.8, "bf1_raw": 0.70, "bf1_denoised": 0.72,
            "regression_max_abs": 0.0}
    passed = dn.evaluate_denoising_guards(**base)                        # the exact +0.02 gain passes
    assert passed["admitted"] and passed["fallback_status"] is None and passed["bf1_gain"] == 0.02
    assert passed["failing_guards"] == [] and set(passed["guards"].values()) == {True}
    assert passed["sensitivity_delta"] == {204: 0.0, 306: 0.0, 408: 0.0}
    assert (passed["intact_rate_delta"], passed["paired_agreement_delta"]) == (0.0, 0.0)
    assert dn.evaluate_denoising_guards(**dict(base, regression_max_abs=0.02, s_denoised={"204": 0.4, "306": 0.6,
                                                                                          "408": 0.6}))["admitted"]
    broken = [({"g_dn1_fold_ok": False}, "G-DN1"), ({"g_dn1_fold_ok": 1}, "G-DN1"), ({"g_dn1_fold_ok": None}, "G-DN1"),
              ({"g_dn2_splice_before_denoise": False}, "G-DN2"),
              ({"raw_floors": None}, "G-DN3"), ({"raw_floors": den_floors}, "G-DN3"),
              ({"denoised_floors": den_floors}, "G-DN3"), ({"denoised_floors": None}, "G-DN3"),
              ({"denoised_floors": {k: v for k, v in floors.items() if k != "flank_abs"}}, "G-DN3"),
              ({"s_raw": None}, "G-DN4"), ({"s_denoised": None}, "G-DN4"),                # missing G-DN4 evidence
              ({"s_denoised": {204: 0.4, 306: 0.5}}, "G-DN4"), ({"s_denoised": {**sens, 306: 0.49}}, "G-DN4"),
              ({"intact_den": 0.011}, "G-DN4"), ({"intact_raw": None}, "G-DN4"),          # intact calls rise
              ({"paired_den": 0.79}, "G-DN4"), ({"paired_raw": None}, "G-DN4"),           # paired agreement drops
              ({"bf1_denoised": 0.7199}, "G-DN5"), ({"bf1_denoised": math.nan}, "G-DN5"),
              ({"regression_max_abs": 0.0201}, "G-DN5"), ({"regression_max_abs": None}, "G-DN5"),
              ({"regression_max_abs": -0.01}, "G-DN5")]
    for change, guard in broken:
        result = dn.evaluate_denoising_guards(**dict(base, **change))
        assert not result["admitted"] and result["failing_guards"] == [guard], change
        assert result["fallback_status"] == dn.DISPLAY_ONLY == "DISPLAY_ONLY_WATERMARK" and result["failure_reasons"]
    nothing = dn.evaluate_denoising_guards()
    assert nothing["failing_guards"] == list(dn.GUARDS) == [f"G-DN{i}" for i in range(1, 6)]
    assert nothing["fallback_status"] == "DISPLAY_ONLY_WATERMARK" and not nothing["admitted"]
    for bad in ({"bf1_min_gain": 0.019}, {"regression_allowed": 0.021}):
        with pytest.raises(ValueError):
            dn.evaluate_denoising_guards(**base, **bad)


@pytest.mark.m3
def test_m3_unet_targets_loss_ordering_and_open_contours():
    from mic_agent.tilebac_1_19 import losses, unet
    # Targets: an open arc that leaves through the top border, with its artificial closure chord along row 2.
    t = np.linspace(0.15, np.pi - 0.15, 400)
    om = np.column_stack((64 + 40 * np.cos(t), 2 + 40 * np.sin(t)))
    im = np.column_stack((64 + 30 * np.cos(t), 2 + 30 * np.sin(t)))
    cell = {"xy": om, "im_xy": im, "closed": False, "normal": np.column_stack((np.cos(t), np.sin(t))),
            "border_chords": [((24.0, 2.0), (104.0, 2.0))]}
    sup = unet.build_tile_supervision((128, 128), [cell])
    valid = sup["valid_mask"].astype(bool)
    assert not valid[:5].any() and not valid[-5:].any() and not valid[:, :5].any() and not valid[:, -5:].any()
    assert valid[25:-5, 5:-5].all() and not valid[2:11, 24:105].any() and valid[11, 64]            # chord zone: 8 px
    assert not sup["skel_om"][2, 30:100].any() and sup["skel_om"].sum() > 100
    # Open contours: the frame is stripped, so nothing is traced along the tile border; rings stay open polylines.
    yy, xx = np.mgrid[0:256, 0:256]
    arc = np.abs(np.hypot(xx - 128, yy - 0) - 90) <= 2
    prob = (arc | (np.abs(yy - 3) <= 1) | (np.abs(np.hypot(xx - 128, yy - 190) - 30) <= 2)).astype(np.float32)
    half, small = lines = unet.extract_open_contours(prob)
    assert all(line.shape[1] == 2 and line[:, 1].min() >= 6 for line in lines)
    assert abs(len(half) - np.pi * 90) < 60 and abs(np.hypot(*(half - (128, 0)).T) - 90).max() <= 3
    assert abs(len(small) - 2 * np.pi * 30) < 40 and np.hypot(*(small[0] - small[-1])) <= 3       # ring: ends adjacent
    as_curves = lambda found: [{"pred_xy": line, "ref_xy": np.zeros((0, 2))} for line in found]   # noqa: E731
    assert morphometry.compute_s0_boundary_metrics(as_curves(lines), tile_px=256)["border_closures"] == 0
    assert morphometry.compute_s0_boundary_metrics(as_curves(unet.extract_open_contours(prob, border_strip_px=0)),
                                                   tile_px=256)["border_closures"] >= 1
    # A dense blob above ``max_component_px`` is skipped (never thinned); smaller components are unaffected.
    blob = np.maximum(prob, (abs(yy - 125) < 25) & (abs(xx - 45) < 25))
    kept = unet.extract_open_contours(blob, max_component_px=2000)
    assert len(kept) == 2 and all(np.array_equal(a, b) for a, b in zip(kept, lines))
    assert unet.MAX_COMPONENT_PX == 200_000 and unet.extract_open_contours(np.full((64, 64), np.nan)) == []
    torch = pytest.importorskip("torch")
    batch = {k: torch.from_numpy(np.asarray(v, np.float32))[None, None].repeat(2, 1, 1, 1) for k, v in sup.items()}
    image, heads = torch.randn(2, 1, 128, 128), {"S10": 2, "S11": 6, "S12": 6}
    for arm in unet.ARMS:
        model = unet.build_unet(arm)
        optimiser = torch.optim.SGD(model.parameters(), lr=1e-3)
        outputs = model(image)
        assert len(outputs) == heads[arm] and all(v.shape == image.shape for v in outputs.values()), arm
        loss, metrics = losses.track_s_loss(outputs, batch, arm)
        assert torch.isfinite(loss) and metrics["arm"] == arm and metrics["loss"] == pytest.approx(loss.item())
        assert ("L_order" in metrics) == (arm != "S10") and ("skeleton_cldice_loss" in metrics) == (arm == "S12")
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads) and any(float(g.abs().sum()) > 0 for g in grads)
        optimiser.step()
    om_logits, ones = torch.tensor([[[[4.0, -4.0, 0.0]]]]), torch.ones(1, 1, 1, 3)
    assert float(losses.nested_ordering_loss(om_logits, om_logits - 1.0, ones)) == 0.0           # IM inside OM
    assert float(losses.nested_ordering_loss(om_logits, om_logits + 2.0, ones)) > 0
    skel, mask = batch["skel_om"], batch["valid_mask"]
    hit, hit_m = losses.skeleton_recall_cldice_loss(40.0 * batch["bnd_om"].ge(0.5).float() - 20.0, skel, mask)
    miss, miss_m = losses.skeleton_recall_cldice_loss(torch.full_like(skel, -20.0), skel, mask)
    assert 0.0 <= float(hit) < float(miss) and hit_m["skeleton_recall"] > 0.99 > 0.01 > miss_m["skeleton_recall"]


@pytest.mark.m3
def test_m3_track_s_cli_guards_and_synthetic_smoke(tmp_path):
    held = tmp_path / "held"
    held.mkdir()
    (held / "keep.txt").write_text("x")
    common = ["--cache-dir", str(tmp_path / "no_cache"), "--ledger", str(tmp_path / "ledger.json")]

    def run(*args):
        return subprocess.run([sys.executable, str(TRACK_S_SCRIPT), "--profile", "--allow-cpu", *common, *args],
                              capture_output=True, text=True, timeout=600, env=_child_env(), cwd=str(tmp_path))

    for args, message in ((["--workers", "25", "--out", str(tmp_path / "fresh")], "--workers must be within 1..24"),
                          (["--out", str(held)], "already holds files"), ([], "--out is required")):
        proc = run(*args)
        assert proc.returncode == 2 and "REFUSED" in proc.stderr and message in proc.stderr, proc.stderr
    assert not (tmp_path / "fresh").exists() and [p.name for p in held.iterdir()] == ["keep.txt"]
    assert "num_workers=workers" not in TRACK_S_SCRIPT.read_text()                 # no fork after CUDA / audit hook
    out = tmp_path / "profile"
    proc = run("--arm", "S12", "--batch-size", "1", "--profile-tile-px", "512", "--out", str(out))
    if importlib.util.find_spec("torch") is None:
        assert proc.returncode == 2 and "TORCH_UNAVAILABLE" in proc.stderr and not out.exists()
    else:
        assert proc.returncode == 0, proc.stderr
        record = json.loads((out / "run_record.json").read_text())
        profile = json.loads((out / "profile.json").read_text())
        selftest = record["firewall_selftest"]
        assert (selftest["mode"], selftest["locked"], selftest["all_denied"]) == ("TUNE_ONLY", True, True)
        assert record["banned_term_hits"] == [] and profile["contour_trace_polylines"] == {"IM": 1, "OM": 1}
        assert profile["inference_s_per_4096_tile"] == pytest.approx(
            profile["forward_s_per_4096_tile"] + profile["contour_trace_s_per_4096_tile"])
        assert profile["contour_trace_s_per_4096_tile"] < 60.0 and set(profile["rungs"]) == {"R1", "R2"}
        assert 0 < profile["rungs"]["R1"]["t90_gpu_h"] < profile["rungs"]["R2"]["t90_gpu_h"]
        assert all(r["admission"]["reserve_gpu_h"] == 2.5 for r in profile["rungs"].values())
        assert profile["estimates_valid_for_budget"] is (record["device"] == "cuda")
    assert not list(tmp_path.rglob("*.lock"))
    if importlib.util.find_spec("torch") is not None and record["device"] == "cuda":   # MF-03: CUDA profile is booked
        assert (tmp_path / "ledger.json").exists()
        ledger = json.loads((tmp_path / "ledger.json").read_text())
        entry = next(r for r in ledger["runs"] if r["kind"] == "profile")
        # profile["spent_gpu_h"] is the ledger total read before the booking; the booked spend is in profile["ledger"].
        assert entry["config_id"] == "S12" and entry["gpu_h"] == pytest.approx(profile["gpu_h"])
        assert entry["gpu_h"] == pytest.approx(profile["ledger"]["spent_gpu_h"] - profile["spent_gpu_h"])
    else:
        assert not (tmp_path / "ledger.json").exists()


def _q_blocks(n=120, seed=419):
    rng, maps = np.random.default_rng(seed), sorted(S.TUNE_IDS)
    return [{"id": f"b{i:03d}", "map": maps[i % 10], "cell": f"c{i // 2}", "medium": "MOPSglu" if i % 10 < 2 else "r2a",
             "stratum": "-10um" if i % 10 == 4 else "-5um", "region": "polar" if i % 3 == 0 else "lateral",
             "d_seam_px": float(rng.uniform(0, 600)), "jitter_instability": float(rng.random()),
             "morph_disagreement": float(rng.random()), "d_peri_nm": float(rng.normal(30, 3)),
             "H_d": float(rng.random()), "kappa_102": float(rng.normal()), "t": float(rng.random())} for i in range(n)]


@pytest.mark.m3
def test_m3_q_acquire_scores_scope_quotas_and_prefix_benchmarks():
    from mic_agent.tilebac_1_19 import acquisition as acq
    # Four blocks on a line, ranks by hand; Div is the nearest-neighbour gap in z-space (ranks 1.5, 1.5, 3, 4).
    rows = [(0.0, 0.1, 0.9, 0.0), (1.0, 0.2, 0.1, 0.3), (3.0, 0.3, None, 0.2), (7.0, 0.4, 0.4, None)]
    base = [{"id": f"x{i}", "map": "20250630_200447", "cell": f"c{i}", "feature_vec": [v], "jitter_instability": j,
             "morph_disagreement": m, "overlap_disagreement": o} for i, (v, j, m, o) in enumerate(rows)]
    up, div = np.array([1, 2, 3, 4]), np.array([1.5, 1.5, 3, 4])
    expect = (0.40 * up + 0.35 * np.array([4, 2, 1, 3]) + 0.25 * div) / 4
    assert np.allclose(acq.score_classical(base), expect, atol=1e-12)
    assert acq.rank_normalize([3.0, None, float("nan"), 1.0])[0].tolist() == [1.0, 0.5, 0.5, 0.5]
    with pytest.raises(ValueError, match="classical_zero_gpu"):       # no D_topo over {0.3, 0.5, 0.7}: refused
        acq.score_dual_head(base)
    dual = [dict(c, topo_by_threshold={0.3: t[0], "0.5": t[1], 0.7: t[2]}, D_phys=0.4 - i / 10, Conc=0.9 - i / 10)
            for i, (c, t) in enumerate(zip(base, [(5, 5, 5), (5, 4, 3), (9, 5, 2), (4, 4, 3)]))]
    expect = (0.30 * np.array([1, 3, 4, 2]) + 0.30 * up[::-1] + 0.20 * up + 0.20 * div) / 4
    assert np.allclose(acq.score_dual_head(dual), expect, atol=1e-12)
    for bad, error in ((sorted(S.LOCKED_IDS)[0], PermissionError), (sorted(S.SEALED_IDS)[0], PermissionError),
                       ("20990101_000000", PermissionError), (base[0]["map"], ValueError)):       # last: duplicate id
        with pytest.raises(error):
            acq.select_q_acquire(base + [dict(base[0], map=bad)])
    blocks = _q_blocks()
    q = acq.select_q_acquire(blocks)
    assert q == acq.select_q_acquire(list(reversed(blocks))) and json.dumps(q)       # order-free and JSON-safe
    assert q == acq.select_q_acquire(blocks)                                         # and the same on a repeated run
    # Uniform Monte-Carlo baseline: 1000 seeded draws per prefix, indexed in id order (so the input order is free).
    mc = q["uniform_baseline_mc"]
    assert mc["n_seeds"] == 1000 and mc["seed"] == acq.SEED and set(mc["by_k"]) == {"8", "16", "24"}
    for k, row in mc["by_k"].items():
        assert row["k"] == row["n"] == int(k)
        for name in ("strata_covered_fraction", "quotas_met_fraction", "mean_pairwise_feature_distance",
                     "unique_cells_per_k", "unique_maps_per_k"):
            stat = row[name]
            assert all(math.isfinite(stat[key]) for key in ("mean", "std", "ci95_low", "ci95_high")), (k, name)
            assert stat["ci95_low"] <= stat["mean"] <= stat["ci95_high"], (k, name)
        assert set(row["stratum_counts"]) == set(acq.DEFAULT_QUOTAS)
    shuffled = [blocks[i] for i in np.random.default_rng(5).permutation(len(blocks))]
    assert acq.uniform_baseline_mc(blocks, n_seeds=50) == acq.uniform_baseline_mc(shuffled, n_seeds=50)
    assert acq.uniform_baseline_mc(blocks, n_seeds=50) != acq.uniform_baseline_mc(blocks, n_seeds=50, seed=7)
    with pytest.raises(ValueError):
        acq.uniform_baseline_mc(blocks, n_seeds=0)
    assert "overlap-only by construction" in q["signal_provenance"]["morph_overlap_disagreement"]["note"]
    assert (q["scope"], q["mode"], q["k_filled"], q["gpu_h_scoring"]) == ("TUNE_ONLY", "classical_zero_gpu", 24, 0.0)
    assert q["quotas"] == acq.DEFAULT_QUOTAS == {"MOPSglu": 3, "defocus_m10um": 2, "polar": 6, "seam": 3}
    assert all(q["quotas_met"].values()) and q["shortfalls"] == {} and q["relaxed_cell_cap"] is False
    used = {(e["map"], e["cell"]) for e in q["queue"]}
    assert len(set(q["selected_ids"])) == len(used) == 24 and {e["map"] for e in q["queue"]} <= S.TUNE_IDS
    score = dict(zip((b["id"] for b in blocks), acq.score_classical(blocks)))
    fill = [e["score"] for e in q["queue"] if e["phase"] == "fill"]
    assert fill == sorted(fill, reverse=True)           # fill follows the score; no free-cell block outranks it
    assert all(score[b["id"]] <= fill[-1] for b in blocks if (b["map"], b["cell"]) not in used)
    assert q["claim_limit"].endswith("zero verified learning gain without prospective labels")
    assert set(q["prefix_benchmarks"]) == {"8", "16", "24"}
    for k, table in q["prefix_benchmarks"].items():
        assert set(table) == {"q_acquire", "uniform", "uncertainty_only", "diversity_only"}
        for m in table.values():
            assert m["n"] == m["k"] == int(k) and 0 <= m["quotas_met_fraction"] <= m["strata_covered_fraction"] <= 1
            assert m["mean_pairwise_feature_distance"] > 0 and 0 < m["unique_maps_per_k"] <= m["unique_cells_per_k"]
            assert m["unique_cells_per_k"] <= 1 and not any("gain" in key or "accuracy" in key for key in m)
    full = q["prefix_benchmarks"]["24"]
    assert full["q_acquire"]["quotas_met_fraction"] == 1.0 and full["q_acquire"]["unique_cells_per_k"] == 1.0
    assert full["diversity_only"]["mean_pairwise_feature_distance"] > full["uniform"]["mean_pairwise_feature_distance"]
    few = [dict(b, medium="r2a", **({"map": blocks[0]["map"], "cell": "c0"} if b["region"] == "polar" else {}))
           for b in blocks[:30]]
    short = acq.select_q_acquire(few, k=8)
    assert short["shortfalls"]["MOPSglu"] == 3 and short["quotas_met"]["MOPSglu"] is False
    assert short["relaxed_cell_cap"] is True and short["k_filled"] == 8 and set(short["prefix_benchmarks"]) == {"8"}


@pytest.mark.m3
def test_m3_e4_order_frozen_bundle_reserve_and_tamper_detection():
    from mic_agent.tilebac_1_19 import acquisition as acq
    from mic_agent.tilebac_1_19 import freeze

    def cand(cid, **kw):
        base = dict(safety_ok=True, calibration_ok=True, leakage_ok=True, n_passing_maps=8, worst_map_score=0.6,
                    primary_metric=0.7, n_free_params=4, config_payload={"id": cid})
        return freeze.build_e4_candidate(cid, **dict(base, **kw))

    pick = lambda *cands: freeze.select_e4_winner(list(cands))["selected"]["config_id"]  # noqa: E731
    # An unsafe finalist loses whatever its metrics; each later key decides only on a tie of the earlier ones.
    out = freeze.select_e4_winner([cand("unsafe", leakage_ok=False, n_passing_maps=10, primary_metric=0.99),
                                   cand("a", n_passing_maps=9, worst_map_score=0.1), cand("b", worst_map_score=0.9)])
    assert [c["config_id"] for c in out["ranked"]] == ["a", "b"] and out["n_eligible"] == 2
    assert out["selected"]["config_id"] == "a" and out["rejected"][0]["failed"] == ["leakage_ok"]
    assert pick(cand("a", worst_map_score=0.5, primary_metric=0.9), cand("b", worst_map_score=0.6)) == "b"
    # SF-02 parsimony band: primary metrics within max(0.01, 5% of the best) are equivalent, so fewer parameters win.
    assert pick(cand("a", primary_metric=0.71, n_free_params=9), cand("b")) == "b"      # 0.01 <= 0.0355
    assert pick(cand("a", primary_metric=0.75, n_free_params=9), cand("b")) == "a"      # 0.05 > 0.0375
    band = freeze.select_e4_winner([cand("a", primary_metric=0.71, n_free_params=9), cand("b")])["parsimony"]
    assert band["equivalent_config_ids"] == ["a", "b"] and band["tolerance"] == pytest.approx(0.0355)
    assert pick(cand("a", n_free_params=5), cand("b")) == "b"
    a, b = cand("a"), cand("b")
    assert pick(a, b) == pick(b, a) == min((a, b), key=lambda c: c["config_sha256"])["config_id"]
    for bad in ([dict(cand("x", safety_ok=False), hard_filter_pass=True)], [], [cand(c) for c in "abcd"], [a, a]):
        with pytest.raises(ValueError):
            freeze.select_e4_winner(bad)
    with pytest.raises(ValueError):
        cand("a", calibration_ok=1)
    # G3 bundle on the current state: both learned arms pruned at R1, classical geometry and 0-GPU queue frozen.
    tier = {"floor_met": True, "g3_morphometry_pass": True,                                # recorded flag is wrong
            "statuses": {"d_peri": "PASS", "H_d": "FAIL", "kappa_102nm": "FAIL", "polar_lateral": "UNRESOLVED_FLOOR"}}
    morph = {"e2": {"selection": {"tier": "all_both_view_qc"}}, "paired_census": {
        "selected_config": "M20", "governing_tier": "not chosen by this run", "selected_by_tier": {"all_both_view_qc": tier}}}
    pruned = [{"arm": arm, "rung": "R1", "run_status": "HEURISTIC_PRUNED", "gpu_h": 0.2,
               "g3_admission": {"admitted": False, "reasons": ["bf1_5px<0.75"]}} for arm in ("S10", "S11")]
    q = acq.select_q_acquire(_q_blocks())

    def accounting(total):                              # MF-05: the pre-replay runs must sum to the recorded spend
        return {"gpu_accounting_complete": True, "profiling_gpu_h": 0.03, "runs": [
            {"config_id": "profile", "gpu_h": 0.03, "kind": "profile"}, {"config_id": "S10_R1", "gpu_h": 0.2, "kind": "train"},
            {"config_id": "S11_R1", "gpu_h": round(total - 0.23, 12), "kind": "train"}]}

    def arms(*ran, **override):                         # all five Track S arms; an arm that did not run is "not_run"
        table = {arm: ({"executed": True, "status": "HEURISTIC_PRUNED", "gpu_h": 0.2} if arm.split("_")[0] in ran
                       else {"executed": False, "status": "not_run"}) for arm in freeze.TRACK_S_ARMS}
        return {"arms": dict(table, **override)}

    assert len(freeze.TRACK_S_ARMS) == 5 and freeze.ARM_NOT_RUN == "not_run"
    assert freeze.Q_EVAL_FROZEN["shortage_status"] == freeze.Q_EVAL_SHORTAGE_STATUS == "INSUFFICIENT_PACKET"
    replay = {"entrypoint": freeze.M4_ENTRYPOINT, "mode": freeze.M4_REPLAY_MODE, "sealed_access_on_dev": 0,
              "allowed_paths": ["data/challenges_2026/1.19/locked_dev"],
              "excluded_paths": ["data/challenges_2026/1.19/sealed_test"]}
    baseline = {"s0_geometry": freeze.S0_GEOMETRY, "s0_definition": {"morphometry_config": "M20"},
                "e0_comparators": ["E0_matched_filter", "E0_ridge_threshold"]}
    calibration = {"status": freeze.CALIBRATION_RETIRED, "m1_pooled_n_c": {"OM": 161, "IM": 160}, "screen_audit_n_c": 99}
    manifest = {"required_outputs": list(freeze.M4_REQUIRED_OUTPUTS),
                "display_crop_rule": dict(freeze.M4_DISPLAY_CROP_RULE)}
    s12 = "S12_skeleton_recall_or_cldice_if_fragmenting"
    kw = dict(split_digest="a" * 64, m0_census_digest="b" * 64, m1_summary={"decision": "SKIPP"},
              m3_morph_summary=morph, track_s_records=pruned, q_acquire_summary=q,
              code_hashes={"src/mic_agent/tilebac_1_19/freeze.py": "c" * 64}, gpu_h_spent_pre_replay=0.43,
              gpu_accounting=accounting(0.43), replay_spec=replay, baseline_spec=baseline,
              calibration_record=calibration, q_eval_spec=dict(freeze.Q_EVAL_FROZEN), final_ledger_sha256="d" * 64,
              track_s_reconciliation=arms("S10", "S11"), m4_locked_outputs_manifest=manifest)
    # Fail-closed gate: without a human ratification the bundle is pending and the locked read is not allowed.
    bundle = freeze.build_frozen_bundle(**kw)
    assert bundle == freeze.build_frozen_bundle(**kw, human_ratification=None) and json.loads(json.dumps(bundle)) == bundle
    assert (bundle["status"], bundle["g3_frozen"]) == ("G3_PENDING_HUMAN_RATIFICATION", False)
    levels = bundle["g4_level_derivation"]
    assert (levels["strict_level"], levels["ratified_level"], levels["m4_locked_read_allowed"]) == ("L0", None, False)
    assert levels["blocking_ratifications"] == list(freeze.BLOCKING_RATIFICATIONS) and "human_ratification" not in levels
    assert set(freeze.REQUIRED_KEYS) == set(bundle) and bundle["schema"] == freeze.BUNDLE_SCHEMA
    assert (bundle["geometry_track"], bundle["track_s_outcome"], bundle["al_mode"], bundle["detector_track"]) == (
        "S0_classical_coupled_dp", "R1_HEURISTIC_PRUNED_ALL_ARMS", "classical_zero_gpu", "RETIRED_G1A_SKIPP")
    assert bundle["morphometry_g3_status"]["tier_role"] == "reported" and bundle["morphometry_g3_status"]["status"] == "NOT_PASSED"
    assert bundle["morphometry_config"] == "M20" and bundle["e4"] is None and bundle["gpu_budget"] == {
        "hard_cap_gpu_h": 22.0, "gpu_h_spent_pre_replay": 0.43, "replay_reserve_gpu_h": 2.5, "remaining_gpu_h": 21.57,
        "replay_reserve_intact": True}
    assert bundle["q_eval_spec"] == freeze.Q_EVAL_FROZEN and bundle["final_ledger_sha256"] == "d" * 64
    assert [bundle["track_s_reconciliation"]["arms"][a]["status"] for a in freeze.TRACK_S_ARMS] == [
        "HEURISTIC_PRUNED", "HEURISTIC_PRUNED", "not_run", "not_run", "not_run"]
    core = {k: v for k, v in bundle.items() if k != "bundle_sha256"}
    report = freeze.verify_frozen_bundle(bundle)                        # intact, but still not a frozen G3
    assert report["ok"] and bundle["bundle_sha256"] == report["bundle_sha256_recomputed"] == S.sha256_json(core)
    assert (report["status"], report["g3_frozen"], report["m4_locked_read_allowed"]) == (
        "G3_PENDING_HUMAN_RATIFICATION", False, False)
    ratified = {"status": "RATIFIED_IN_SESSION", "classical_geometry_pass_ratified": True,
                "option1_l1_as_frozen_ratified": True, "mf05_mf06_residuals_acknowledged": True,
                "ratified_at_iso": "2026-12-16T12:00:00+00:00"}
    frozen = freeze.build_frozen_bundle(**kw, human_ratification=ratified)
    levels = frozen["g4_level_derivation"]
    assert (frozen["status"], frozen["g3_frozen"]) == ("G3_FROZEN", True) and levels["human_ratification"] == ratified
    assert (levels["strict_level"], levels["ratified_level"], levels["m4_locked_read_allowed"]) == ("L0", "L1", True)
    report = freeze.verify_frozen_bundle(frozen)
    assert report["ok"] and report["g3_frozen"] is True and report["m4_locked_read_allowed"] is True
    assert {k: v for k, v in frozen.items() if k not in ("status", "g3_frozen", "g4_level_derivation", "bundle_sha256")} \
        == {k: v for k, v in bundle.items() if k not in ("status", "g3_frozen", "g4_level_derivation", "bundle_sha256")}
    for change in ({"status": "RATIFIED"}, {"classical_geometry_pass_ratified": 1}, {"ratified_at_iso": "today"},
                   {"option1_l1_as_frozen_ratified": False}, {"mf05_mf06_residuals_acknowledged": None},
                   {"ratified_at_iso": ""}):
        assert freeze.human_ratification_problems(dict(ratified, **change)), change
        assert freeze.build_frozen_bundle(**kw, human_ratification=dict(ratified, **change)) == bundle, change
    assert freeze.build_frozen_bundle(**dict(kw, gpu_h_spent_pre_replay=19.5, gpu_accounting=accounting(19.5)))[
        "gpu_budget"]["remaining_gpu_h"] == 2.5
    for bad in (dict(gpu_h_spent_pre_replay=19.51), dict(replay_reserve_gpu_h=2.0), dict(hard_cap_gpu_h=2.0),
                dict(gpu_h_spent_pre_replay=float("nan")), dict(split_digest="abc"), dict(code_hashes={}),
                dict(q_acquire_summary=dict(q, mode="dual_head")),
                dict(q_acquire_summary=dict(q, selected_ids=[sorted(S.LOCKED_IDS)[0] + ":b1"])),
                # MF-05 / cycle 7: every frozen section is required and validated; nothing is repaired silently.
                dict(gpu_accounting=accounting(0.5)), dict(gpu_accounting=dict(accounting(0.43), profiling_gpu_h=0.0)),
                dict(gpu_accounting=dict(accounting(0.43), gpu_accounting_complete=False)), dict(gpu_accounting=None),
                dict(gpu_h_spent_pre_replay=0.5), dict(replay_spec=None), dict(replay_spec=dict(replay, sealed_access_on_dev=1)),
                dict(replay_spec=dict(replay, excluded_paths=replay["allowed_paths"])), dict(baseline_spec={}),
                dict(baseline_spec=dict(baseline, s0_geometry="S11")), dict(calibration_record=None),
                dict(calibration_record=dict(calibration, screen_audit_n_c=98)),
                dict(calibration_record={"status": freeze.CALIBRATION_ACTIVE, "conformal_parameters": {"q": 0.9}}),
                dict(q_eval_spec=None), dict(q_eval_spec=dict(freeze.Q_EVAL_FROZEN, n_arcs=23)),
                dict(q_eval_spec=dict(freeze.Q_EVAL_FROZEN, shortage_status="AWAITING_HUMAN_LOCK")),
                dict(q_eval_spec=dict(freeze.Q_EVAL_FROZEN, shortage_rule="AWAITING_HUMAN_LOCK")),
                dict(final_ledger_sha256="abc"), dict(final_ledger_sha256=None), dict(m4_locked_outputs_manifest={}),
                dict(m4_locked_outputs_manifest={"required_outputs": ["x.json"]}),
                dict(track_s_reconciliation=None), dict(track_s_reconciliation=arms("S10")),      # S11 record unmatched
                dict(track_s_reconciliation=arms("S10", "S11", "S12")),                           # S12 has no record
                dict(track_s_reconciliation=arms("S10", "S11", **{s12: {"executed": False, "status": "pruned"}})),
                dict(track_s_reconciliation=arms("S10", "S11", **{s12: {"executed": False, "status": "HEURISTIC_PRUNED"}})),
                dict(track_s_reconciliation={"arms": {a: v for a, v in arms("S10", "S11")["arms"].items() if a != s12}})):
        with pytest.raises(ValueError):
            freeze.build_frozen_bundle(**dict(kw, **bad))
    for name in ("gpu_accounting", "replay_spec", "baseline_spec", "calibration_record", "q_eval_spec",
                 "final_ledger_sha256", "track_s_reconciliation", "m4_locked_outputs_manifest"):
        with pytest.raises(TypeError):                                  # no default: the section cannot be left out
            freeze.build_frozen_bundle(**{k: v for k, v in kw.items() if k != name})
    # A learned geometry is admitted only by a real R2 run over all five folds and the ten tune maps.
    s0 = {"bf1_5px": 0.70, "coverage": 0.80, "med_disp_px": 2.0, "ordering_err": 0.0, "border_closures": 0}
    s1 = dict(s0, bf1_5px=0.85, repeatability_degradation=0.05, max_metric_regression=0.0)
    e4c = freeze.build_e4_candidate("S11", safety_ok=True, calibration_ok=True, leakage_ok=True, n_passing_maps=4,
                                    worst_map_score=0.8, primary_metric=0.85, n_free_params=7, config_payload={})
    won = {"arm": "S11", "smoke": False, "rung": "R2", "folds": [0, 1, 2, 3, 4], "maps_eval": sorted(S.TUNE_IDS),
           "gpu_h": 1.0, "run_status": "PASSED", "g3_admission": {"admitted": True, "reasons": []},
           "g3_inputs": {"s1": s1, "s0": s0}, "e4_candidate": e4c}
    assert freeze.s1_admission_problems(won) == []
    admitted = freeze.build_frozen_bundle(**dict(kw, track_s_records=[pruned[0], won]))
    assert (admitted["geometry_track"], admitted["track_s_outcome"]) == ("S11", "S1_ADMITTED_E4_WINNER")
    assert admitted["status"] == "G3_PENDING_HUMAN_RATIFICATION" and freeze.verify_frozen_bundle(admitted)["ok"]
    no_inputs = {k: v for k, v in won.items() if k != "g3_inputs"}      # the record's own g3_admission is not trusted
    for outcome, record, problem in (
            ("NO_ARM_ADMITTED", dict(won, run_status="HEURISTIC_PRUNED"), "run_status_not_PASSED"),
            ("NO_ARM_ADMITTED", dict(won, g3_inputs={"s1": dict(s1, bf1_5px=0.7), "s0": s0}), "g3_admission_refused"),
            ("NO_ARM_ADMITTED", dict(won, smoke=True), "smoke_not_false"),
            ("NO_ARM_ADMITTED", {k: v for k, v in won.items() if k != "smoke"}, "smoke_not_false"),
            ("NO_ARM_ADMITTED", no_inputs, "g3_inputs_missing"),
            ("NO_ARM_ADMITTED", dict(won, g3_inputs={"s1": s1}), "g3_inputs_missing"),
            ("NO_ARM_ADMITTED", dict(won, folds=[0, 1]), "folds_not_0_to_4"),
            ("NO_ARM_ADMITTED", dict(won, folds=[0, 1, 2, 3, True]), "folds_not_0_to_4"),
            ("NO_ARM_ADMITTED", dict(won, rung="R1"), "rung_not_R2"),
            ("NO_ARM_ADMITTED", dict(won, maps_eval=sorted(S.TUNE_IDS)[:9]), "maps_eval_not_10_distinct_maps"),
            ("S1_ADMITTED_BUT_E4_HARD_FILTER_REJECTED_ALL", dict(won, e4_candidate=dict(e4c, safety_ok=False)), None)):
        out = freeze.build_frozen_bundle(**dict(kw, track_s_records=[record], track_s_reconciliation=arms("S11")))
        assert (out["geometry_track"], out["track_s_outcome"]) == ("S0_classical_coupled_dp", outcome), record
        found = out["track_s_arms"][0]["admission_problems"]
        assert (found == [] and out["track_s_arms"][0]["g3_admitted"]) if problem is None else (
            len(found) == 1 and found[0].startswith(problem) and not out["track_s_arms"][0]["g3_admitted"]), record
    idle = freeze.build_frozen_bundle(**dict(kw, track_s_records=[], track_s_reconciliation=arms()))
    assert (idle["geometry_track"], idle["track_s_outcome"]) == ("S0_classical_coupled_dp", "TRACK_S_NOT_RUN")
    with pytest.raises(ValueError):                                     # records without an executed entry
        freeze.build_frozen_bundle(**dict(kw, track_s_reconciliation=arms()))
    # Tamper detection: an edit without a new digest, and re-hashed forgeries of single sections.
    assert freeze.verify_frozen_bundle(dict(bundle, geometry_track="S11"))["problems"] == ["bundle_sha256"]
    unrun_pruned = arms("S10", "S11", **{s12: {"executed": False, "status": "HEURISTIC_PRUNED"}})
    for change, problems in (
            ({"q_acquire": dict(q, selected_ids=[sorted(S.SEALED_IDS)[0]])}, ["q_acquire_tune_only"]),
            ({"gpu_budget": dict(bundle["gpu_budget"], gpu_h_spent_pre_replay=21.0)},
             ["replay_reserve_intact", "gpu_accounting"]),
            ({"gpu_accounting": accounting(0.5)}, ["gpu_accounting"]),
            ({"q_eval_spec": dict(freeze.Q_EVAL_FROZEN, shortage_status="AWAITING_HUMAN_LOCK")}, ["q_eval_spec"]),
            ({"calibration_record": dict(calibration, m1_pooled_n_c={"OM": 161, "IM": 161})}, ["calibration_record"]),
            ({"track_s_reconciliation": unrun_pruned}, ["track_s_reconciliation"]),
            ({"final_ledger_sha256": "D" * 64}, ["final_ledger_sha256"]),
            ({"m4_locked_outputs_manifest": {}}, ["m4_locked_outputs_manifest"]),
            ({"status": "G3_FROZEN", "g3_frozen": True}, ["g4_level_derivation"]),       # no recorded ratification
            ({"g3_frozen": True}, ["g3_frozen", "g4_level_derivation"]),
            ({"g4_level_derivation": dict(bundle["g4_level_derivation"], m4_locked_read_allowed=True)},
             ["g4_level_derivation"]),
            ({"g4_level_derivation": dict(frozen["g4_level_derivation"], ratified_level="L2")}, ["g4_level_derivation"])):
        forged = dict(core, **change)
        report = freeze.verify_frozen_bundle(dict(forged, bundle_sha256=S.sha256_json(forged)))
        assert report["problems"] == problems, change
        assert not report["ok"] and report["g3_frozen"] is False and report["m4_locked_read_allowed"] is False
    # MF-R2-01: a re-hashed incomplete / substituted M4 manifest, or an altered replay entrypoint / mode / crop
    # rule, is refused on the pending bundle and on the ratified G3_FROZEN bundle (it cannot unlock the read).
    frozen_core = {k: v for k, v in frozen.items() if k != "bundle_sha256"}
    outputs = freeze.M4_REQUIRED_OUTPUTS
    assert len(outputs) == len(set(outputs)) == 14
    for change, problems, detail in (
            ({"m4_locked_outputs_manifest": dict(manifest, required_outputs=list(outputs[:-1]))},
             ["m4_locked_outputs_manifest"], ["required_outputs_missing"]),
            ({"m4_locked_outputs_manifest": dict(manifest, required_outputs=["other.json", *outputs[1:]])},
             ["m4_locked_outputs_manifest"], ["required_outputs_missing", "required_outputs_extra"]),
            ({"m4_locked_outputs_manifest": dict(manifest, required_outputs=[*outputs, "extra.json"])},
             ["m4_locked_outputs_manifest"], ["required_outputs_extra"]),
            ({"m4_locked_outputs_manifest": dict(
                manifest, display_crop_rule=dict(freeze.M4_DISPLAY_CROP_RULE, size_px=[64, 64]))},
             ["m4_locked_outputs_manifest"], ["display_crop_rule_mismatch"]),
            ({"m4_locked_outputs_manifest": dict(manifest, display_crop_rule="fixed 192-row crops")},
             ["m4_locked_outputs_manifest"], ["display_crop_rule_missing"]),
            ({"replay_spec": dict(replay, entrypoint="scripts/other.py")},
             ["replay_spec"], [f"entrypoint_not_{freeze.M4_ENTRYPOINT}"]),
            ({"replay_spec": dict(replay, mode="TUNE_ONLY")}, ["replay_spec"], [f"mode_not_{freeze.M4_REPLAY_MODE}"])):
        (name, value), = change.items()
        validator = (freeze.replay_spec_problems if name == "replay_spec"
                     else freeze.m4_locked_outputs_manifest_problems)
        assert validator(value) == detail, change
        with pytest.raises(ValueError):                                 # the builder refuses it too
            freeze.build_frozen_bundle(**dict(kw, **change))
        for base in (core, frozen_core):                                # forged = pending, forged_frozen = G3_FROZEN
            forged = dict(base, **change)
            report = freeze.verify_frozen_bundle(dict(forged, bundle_sha256=S.sha256_json(forged)))
            assert report["problems"] == problems, change
            assert report["ok"] is False and report["g3_frozen"] is False, change
            assert report["m4_locked_read_allowed"] is False, change
    assert freeze.replay_spec_problems(replay) == [] and freeze.m4_locked_outputs_manifest_problems(manifest) == []


FREEZE_SCRIPT = REPO / "scripts" / "tb_1_19_freeze.py"                   # M3 step 4b: 0 GPU-h tune freeze CLI
FREEZE_ARTIFACT = ("README.md", "artefact_atlas_a1_a5.json", "leak_free_split_summary.json", "s_of_l_curve.json")
FREEZE_FIGURES = ("fig1e_atlas_exemplars", "fig2a_sl_curves", "fig2b_baselines", "fig2c_repeatability",
                  "fig3a_cell_overlay", "fig3d_outcome_panel", "fig4a_al_queue")
FREEZE_BANNED = ("thick" "ness", "rup" "ture", "les" "ion", "ly" "sis", "tur" "gor", "hoop" " stress")


def _run_freeze(*args, timeout=600):
    env = _child_env({k: "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                                       "NUMBA_NUM_THREADS")})
    env.setdefault("NUMBA_CACHE_DIR", "/tmp/numba_cache_1_19_rd")
    return subprocess.run([sys.executable, str(FREEZE_SCRIPT), *map(str, args)], capture_output=True, text=True,
                          timeout=timeout, env=env, cwd=str(REPO))


@pytest.mark.m3
def test_m3_freeze_cli_guards(tmp_path):
    fresh = tmp_path / "fresh"
    proc = _run_freeze("--workers", 25, "--out", fresh)                  # above the 24-worker CPU cap
    assert proc.returncode == 2 and "--workers" in proc.stderr and not fresh.exists()
    used = tmp_path / "used"
    (used / "sub").mkdir(parents=True)
    (used / "keep.json").write_text('{"keep": 1}\n')
    (used / "sub/old.txt").write_text("old\n")
    before = {str(p.relative_to(used)): (p.read_bytes(), p.stat().st_mtime_ns) for p in used.rglob("*") if p.is_file()}
    proc = _run_freeze("--smoke", "--workers", 4, "--out", used)
    assert proc.returncode == 2 and "REFUSED" in proc.stderr and proc.stdout.strip() == ""
    after = {str(p.relative_to(used)): (p.read_bytes(), p.stat().st_mtime_ns) for p in used.rglob("*") if p.is_file()}
    assert after == before and sorted(p.name for p in used.iterdir()) == ["keep.json", "sub"]


M3_DIAG_SCRIPT = REPO / "scripts" / "tb_1_19_m3_diagnostics.py"          # M3 diagnostics CLI (0 GPU-h, tune only)
FREEZE_MORPH = tuple(REPO / f"bench/results/2026-12-16-1-19-rd-{name}/m3_morph_summary.json"
                     for name in ("m3-morph-v2", "m3-morph"))           # the v2 summary first, else the first run
FREEZE_LEDGER = REPO / "runs/1_19_rd/gpu_budget_ledger.json"


@pytest.mark.m3
def test_m3_diagnostics_cli_guards(tmp_path):
    # The CPU cap and a non-empty results folder both exit 2 before any SearchMap is read or any file is written.
    held = tmp_path / "held"
    (held / "sub").mkdir(parents=True)
    (held / "m3_diagnostics_summary.json").write_text('{"kept": true}\n')
    (held / "sub/old.txt").write_text("old\n")
    snapshot = lambda: {str(p.relative_to(held)): (p.read_bytes(), p.stat().st_mtime_ns)  # noqa: E731
                        for p in held.rglob("*") if p.is_file()}
    before = snapshot()
    for args, message in ((["--workers", "25", "--out", str(tmp_path / "fresh")], "--workers must be within 1..24"),
                          (["--smoke", "--workers", "1", "--out", str(held)], "already holds files")):
        proc = subprocess.run([sys.executable, str(M3_DIAG_SCRIPT), *args], capture_output=True, text=True,
                              timeout=180, env=_child_env(), cwd=str(REPO))
        assert proc.returncode == 2 and "REFUSED" in proc.stderr and message in proc.stderr, proc.stderr[-2000:]
        assert proc.stdout.strip() == ""
    assert not (tmp_path / "fresh").exists() and snapshot() == before
    assert sorted(p.name for p in held.iterdir()) == ["m3_diagnostics_summary.json", "sub"]


@needs_data
@pytest.mark.m3
def test_m3_freeze_smoke_creates_valid_bundle_and_artifact(tmp_path):
    from mic_agent.tilebac_1_19 import freeze

    # Clean-clone safe: the M3 morphometry summary and the GPU ledger are run outputs, absent from a fresh checkout.
    morph_path = next((path for path in FREEZE_MORPH if path.exists()), None)
    if morph_path is None or not FREEZE_LEDGER.exists():
        pytest.skip("M3 morphometry summary or runs/1_19_rd/gpu_budget_ledger.json absent (clean clone)")
    # The frozen freeze CLI needs fig3 panel D of figure_specs.json to carry variant_L0 / variant_L1. After the locked
    # read the panel is bound to the locked data instead (status BOUND_M4_LOCKED), so a re-freeze must refuse.
    specs = json.loads((REPO / "submission/challenge_1_19/figure_specs.json").read_text("utf-8"))
    panels_d = [p for fig in specs.get("figures", []) if fig.get("id") == "fig3" for p in fig.get("panels", [])
                if p.get("id") == "D"]
    has_variants = len(panels_d) == 1 and all(isinstance(panels_d[0].get(k), str)
                                              for k in ("variant_L0", "variant_L1"))
    if not has_variants:
        if not (len(panels_d) == 1 and panels_d[0].get("status") == "BOUND_M4_LOCKED"):
            pytest.fail(f"Unexpected fig3 panel D state in figure_specs.json: {panels_d!r}")
        alias = Path(tempfile.mkdtemp(prefix="tb119_freeze_"))
        (alias / "t").symlink_to(tmp_path, target_is_directory=True)
        try:
            proc = _run_freeze("--smoke", "--workers", 4, "--out", alias / "t" / "out",
                               "--morph-summary", morph_path.relative_to(REPO))
        finally:
            (alias / "t").unlink()
            alias.rmdir()
        # Fail-closed: the post-lock panel has no variants, so the freeze refuses and writes nothing.
        assert proc.returncode == 2, proc.stderr[-2000:]
        assert "has no fig3 panel D with variant_L0 and variant_L1" in proc.stderr
        assert not (tmp_path / "out").exists()
        # The committed M3 freeze (made before the locked read) stays the valid, ratified artifact.
        frozen_dir = REPO / "bench/results/2026-12-16-1-19-rd-m3-freeze-v4"
        load = lambda rel: json.loads((frozen_dir / rel).read_text("utf-8"))  # noqa: E731
        bundle, q = load("frozen_bundle.json"), load("q_acquire_summary.json")
        report = freeze.verify_frozen_bundle(bundle)
        assert report["ok"] is True and report["problems"] == []
        assert bundle["status"] == "G3_FROZEN" and bundle["g3_frozen"] is True
        levels = bundle["g4_level_derivation"]
        assert levels["m4_locked_read_allowed"] is True
        assert (levels["strict_level"], levels["ratified_level"]) == ("L0", "L1")
        assert q["scope"] == "TUNE_ONLY" and q["mode"] == "classical_zero_gpu"
        assert q["uniform_baseline_mc"]["n_seeds"] == 1000
        assert q["selected_ids"] and all(i.split(":")[0] in S.TUNE_IDS for i in q["selected_ids"])
        art = frozen_dir / "benchmark_artifact"
        assert tuple(sorted(p.name for p in art.iterdir())) == FREEZE_ARTIFACT
        for name in FREEZE_ARTIFACT[1:]:
            assert load(f"benchmark_artifact/{name}")
        panel = load("figures_data/fig3d_outcome_panel.json")
        assert all(isinstance(panel.get(k), str) and panel[k] for k in ("variant_L0", "variant_L1"))
        return
    # NOTES.md records the command verbatim and is linted for private paths, so the run uses the repo-relative
    # default --data-root and reaches tmp_path (which carries the user name) through a neutral symlink.
    alias = Path(tempfile.mkdtemp(prefix="tb119_freeze_"))
    (alias / "t").symlink_to(tmp_path, target_is_directory=True)
    try:
        proc = _run_freeze("--smoke", "--workers", 4, "--out", alias / "t" / "out",
                           "--morph-summary", morph_path.relative_to(REPO))
    finally:
        (alias / "t").unlink()
        alias.rmdir()
    out = tmp_path / "out"
    assert proc.returncode == 0, proc.stderr[-2000:]
    printed = json.loads(proc.stdout.strip().splitlines()[-1])
    load = lambda rel: json.loads((out / rel).read_text("utf-8"))  # noqa: E731
    bundle, q, record = load("frozen_bundle.json"), load("q_acquire_summary.json"), load("run_record.json")
    report = freeze.verify_frozen_bundle(bundle)
    assert report["ok"] and report["problems"] == [] and printed["verification_ok"] is True
    assert printed["bundle_sha256"] == bundle["bundle_sha256"] == record["bundle_sha256"]
    # Fail-closed: no ratification record was passed, so the bundle is pending and the locked read is not allowed.
    assert bundle["status"] == "G3_PENDING_HUMAN_RATIFICATION" and bundle["g3_frozen"] is False
    assert bundle["g4_level_derivation"]["m4_locked_read_allowed"] is False
    assert (bundle["g4_level_derivation"]["strict_level"], bundle["g4_level_derivation"]["ratified_level"]) == ("L0", None)
    assert report["g3_frozen"] is False and report["m4_locked_read_allowed"] is False
    assert q["uniform_baseline_mc"]["n_seeds"] == 1000
    assert "overlap-only" in q["signal_provenance"]["morph_overlap_disagreement"]["note"]
    assert bundle["q_acquire"] == q and q["scope"] == "TUNE_ONLY" and q["mode"] == "classical_zero_gpu"
    assert q["selected_ids"] and all(i.split(":")[0] in S.TUNE_IDS for i in q["selected_ids"])
    assert record["smoke"] is True and record["gpu_h"] == 0 and set(record["maps_scanned"]) <= set(S.TUNE_IDS)
    assert record["firewall_selftest"]["all_denied"] is True
    art = out / "benchmark_artifact"
    assert tuple(sorted(p.name for p in art.iterdir())) == FREEZE_ARTIFACT
    for name in FREEZE_ARTIFACT[1:]:
        assert load(f"benchmark_artifact/{name}")
    assert sorted(p.name for p in (out / "figures_data").iterdir()) == [f"{n}.json" for n in FREEZE_FIGURES]
    for name in FREEZE_FIGURES:
        assert load(f"figures_data/{name}.json")["split_tag"] == "tune_oof (selection-biased)", name
    files = sorted(p for p in out.rglob("*") if p.is_file())
    banned = re.compile(r"\b(?:" + "|".join(re.escape(w) for w in FREEZE_BANNED) + r")\b", re.IGNORECASE)
    assert [f"{p.name}:{m.group(0)}" for p in files for m in banned.finditer(p.read_text("utf-8"))] == []
    assert record["banned_term_hits"] == [] and record["lock_files"] == [] and not list(out.rglob("*.lock"))
    for rel, digest in record["outputs_sha256"].items():
        assert S.sha256_file(out / rel) == digest, rel
    lint = subprocess.run([sys.executable, str(REPO / "scripts/claim_lint_1_19.py"), "--no-budgets", "--json",
                           str(art / "README.md")], capture_output=True, text=True, timeout=300, cwd=str(REPO))
    verdict = json.loads(lint.stdout)
    assert lint.returncode == 0 and verdict["status"] == "pass" and verdict["n_findings"] == 0, verdict["findings"]
    assert record["lint"]["benchmark_artifact/README.md"]["findings_by_rule"] == {}        # 0 findings in total
    assert record["lint"]["benchmark_artifact/README.md"] == {"ran": True, "findings_by_rule": {},
                                                              "claim_or_export_findings": 0}
    # Ratified sub-case: a valid in-session ratification record gives G3_FROZEN and the protocol section 10 notes.
    rat_file = tmp_path / "ratification.json"
    rat_file.write_text(json.dumps({
        "schema": "tb_1_19_human_ratification_v1", "status": "RATIFIED_IN_SESSION", "ratified_by": "member" "2",
        "ratified_at_iso": "2026-12-16T10:20:47+09:00", "classical_geometry_pass_ratified": True,
        "option1_l1_as_frozen_ratified": True, "mf05_mf06_residuals_acknowledged": True,
        "null_primary_2se_convention_ratified": True, "sealed_test_unlocked": False,
        "protocol_s10_clauses": {
            "classical_geometry_pass": "Classical S0 geometry ratified as the geometry_pass input; no criterion changed.",
            "null_primary_2se_reporting_convention": "F1..F5 are reported as not_evaluable_null_primary within 2 map SE.",
            "option1_l1_as_frozen": "Option 1 ratified: L1-as-frozen; sealed_test/ stays locked.",
            "mf05_mf06_residuals": "Residual trust-boundary limits acknowledged for disclosure."}}))
    out_ratified = tmp_path / "out_ratified"
    alias = Path(tempfile.mkdtemp(prefix="tb119_freeze_"))
    (alias / "t").symlink_to(tmp_path, target_is_directory=True)
    try:
        proc = _run_freeze("--smoke", "--workers", 4, "--out", alias / "t" / "out_ratified",
                           "--morph-summary", morph_path.relative_to(REPO),
                           "--ratification-json", alias / "t" / "ratification.json")
    finally:
        (alias / "t").unlink()
        alias.rmdir()
    assert proc.returncode == 0, proc.stderr[-2000:]
    rat_bundle = json.loads((out_ratified / "frozen_bundle.json").read_text("utf-8"))
    rat_record = json.loads((out_ratified / "run_record.json").read_text("utf-8"))
    rat_levels = rat_bundle["g4_level_derivation"]
    assert rat_bundle["status"] == "G3_FROZEN" and rat_bundle["g3_frozen"] is True
    assert rat_bundle["replay_spec"]["entrypoint"] == "scripts/tb_1_19_evaluate_locked.py"
    assert (rat_levels["strict_level"], rat_levels["ratified_level"]) == ("L0", "L1")
    assert rat_levels["m4_locked_read_allowed"] is True
    assert len(rat_bundle["m4_locked_outputs_manifest"]["required_outputs"]) == 14
    assert set(rat_bundle["m4_locked_outputs_manifest"]["required_outputs"]) == set(freeze.M4_REQUIRED_OUTPUTS)
    assert rat_bundle["m4_locked_outputs_manifest"]["display_crop_rule"] == freeze.M4_DISPLAY_CROP_RULE
    rat_report = freeze.verify_frozen_bundle(rat_bundle)
    assert rat_report["ok"] is True and rat_report["g3_frozen"] is True and rat_report["m4_locked_read_allowed"] is True
    rat_notes = (out_ratified / "NOTES.md").read_text("utf-8")
    assert "## Protocol section 10 human ratification" in rat_notes and "ratification candidate" not in rat_notes
    assert all(text in rat_notes for text in rat_levels["human_ratification"]["protocol_s10_clauses"].values())
    assert rat_record["banned_term_hits"] == [] and banned.findall(rat_notes) == []
    assert all(v["claim_or_export_findings"] == 0 for v in rat_record["lint"].values())
    assert rat_record["lint"]["benchmark_artifact/README.md"]["findings_by_rule"] == {}


# ====================================================================== M4: single locked-dev read (SPEC-1.19-RD-08)
# Fragment: spliced into tests/test_1_19_rd.py right before test_main_process_still_unhooked_at_end().
# It relies on names that file already defines (REPO, S, LOCKED_A, _write_index, json, os, subprocess, sys, pytest).

from mic_agent.tilebac_1_19 import locked_eval  # noqa: E402

M4_CLI = REPO / "scripts" / "tb_1_19_evaluate_locked.py"
M4_REAL_BUNDLE = REPO / "bench/results/2026-12-16-1-19-rd-m3-freeze-v4/frozen_bundle.json"


def _m4_env():
    env = {k: os.environ[k] for k in ("PATH", "LANG", "LD_LIBRARY_PATH", "VIRTUAL_ENV", "TMPDIR") if k in os.environ}
    env.update(PYTHONPATH=str(REPO / "src"), PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="0")
    return env


def _m4_rehash(bundle):
    core = {k: v for k, v in bundle.items() if k != "bundle_sha256"}
    return dict(core, bundle_sha256=S.sha256_json(core))


@pytest.mark.m4
def test_m4_frozen_code_hashes_23_exact_and_tamper_refused(tmp_path):
    fake = tmp_path / "repo"
    files = {"src/pkg/a.py": b"A = 1\n", "scripts/b.py": b"print('b')\n", "c.txt": b"plain text\n"}
    for rel, data in files.items():
        (fake / rel).parent.mkdir(parents=True, exist_ok=True)
        (fake / rel).write_bytes(data)
    hashes = {rel: hashlib.sha256(data).hexdigest() for rel, data in files.items()}
    good = locked_eval.verify_frozen_code_hashes({"code_hashes": hashes}, fake)
    assert good == {"ok": True, "n_expected": 3, "n_checked": 3, "mismatches": [], "missing": []}

    # Fail closed: no code_hashes, an empty mapping, a non-mapping value or a non-mapping bundle never verifies.
    for bad in ({}, {"code_hashes": {}}, {"code_hashes": None}, {"code_hashes": sorted(hashes)}, None, []):
        report = locked_eval.verify_frozen_code_hashes(bad, fake)
        assert report["ok"] is False and report["n_expected"] == 0 and report["n_checked"] == 0, bad

    # A single changed byte is a mismatch of exactly that file.
    rel = "src/pkg/a.py"
    (fake / rel).write_bytes(b"A = 2\n")
    report = locked_eval.verify_frozen_code_hashes({"code_hashes": hashes}, fake)
    assert report["ok"] is False and report["mismatches"] == [rel] and report["missing"] == []
    assert (report["n_expected"], report["n_checked"]) == (3, 3)
    (fake / rel).write_bytes(files[rel])

    # A malformed digest (upper case, short) is a mismatch even if it names the right content.
    for digest in (hashes[rel].upper(), hashes[rel][:63], 7):
        report = locked_eval.verify_frozen_code_hashes({"code_hashes": dict(hashes, **{rel: digest})}, fake)
        assert report["ok"] is False and report["mismatches"] == [rel] and report["missing"] == [], digest

    # A deleted file is missing.
    (fake / "c.txt").unlink()
    report = locked_eval.verify_frozen_code_hashes({"code_hashes": hashes}, fake)
    assert report["ok"] is False and report["missing"] == ["c.txt"] and report["mismatches"] == []
    assert (report["n_expected"], report["n_checked"]) == (3, 2)
    (fake / "c.txt").write_bytes(files["c.txt"])
    assert locked_eval.verify_frozen_code_hashes({"code_hashes": hashes}, fake)["ok"] is True

    # A symbolic link (file or directory on the way) is never hashed, even with the digest of its target.
    (fake / "link.py").symlink_to(fake / rel)
    (fake / "lnk").symlink_to(fake / "src", target_is_directory=True)
    for via in ("link.py", "lnk/pkg/a.py"):
        report = locked_eval.verify_frozen_code_hashes({"code_hashes": dict(hashes, **{via: hashes[rel]})}, fake)
        assert report["ok"] is False and report["missing"] == [via] and report["mismatches"] == [], via
        assert (report["n_expected"], report["n_checked"]) == (4, 3)

    # A path that leaves the repository root (relative or absolute) is never hashed.
    outside = tmp_path / "escape.txt"
    outside.write_bytes(b"outside\n")
    digest = hashlib.sha256(b"outside\n").hexdigest()
    for esc in ("../escape.txt", "src/../../escape.txt", str(outside), "src\\pkg\\a.py", ""):
        report = locked_eval.verify_frozen_code_hashes({"code_hashes": dict(hashes, **{esc: digest})}, fake)
        assert report["ok"] is False and report["missing"] == [esc] and report["mismatches"] == [], esc
        assert (report["n_expected"], report["n_checked"]) == (4, 3)

    # Development checkout only: the real frozen bundle pins exactly 23 files.  22 of them still verify on disk as
    # frozen.  The package __init__.py was restated after the lock for the static export, so it is pinned by the
    # portable provenance record (pre- and post-export digest) when that record is present, and by the bundle
    # otherwise.  With git history, all 23 still verify at the lock commit, so the M4 provenance is never lost.
    if M4_REAL_BUNDLE.is_file() and (REPO / "scripts/tb_1_19_audit.py").is_file():
        real = json.loads(M4_REAL_BUNDLE.read_text("utf-8"))
        assert len(real["code_hashes"]) == 23
        init_rel = "src/mic_agent/tilebac_1_19/__init__.py"
        assert init_rel in real["code_hashes"]
        unchanged = {rel: digest for rel, digest in real["code_hashes"].items() if rel != init_rel}
        report = locked_eval.verify_frozen_code_hashes({"code_hashes": unchanged}, REPO)
        assert report["ok"] is True and report["n_checked"] == report["n_expected"] == 22
        assert report["mismatches"] == [] and report["missing"] == []

        init_sha = hashlib.sha256((REPO / init_rel).read_bytes()).hexdigest()
        prov_path = REPO / "bench/results/2026-12-16-1-19-rd-m5-export-dryrun/portable_provenance.json"
        if prov_path.is_file():
            prov = json.loads(prov_path.read_text("utf-8"))
            update = prov["m5_static_export_updates"][init_rel]
            assert update["pre_m5_m4_sha256"] == real["code_hashes"][init_rel]
            assert init_sha == update["post_m5_sha256"]
        else:
            assert init_sha == real["code_hashes"][init_rel]

        if _git_ok("cat-file", "-e", "4d57361^{commit}"):
            for rel, digest in sorted(real["code_hashes"].items()):
                shown = subprocess.run(["git", "-C", str(REPO), "show", f"4d57361:{rel}"],
                                       capture_output=True, timeout=60)
                assert shown.returncode == 0, rel
                assert hashlib.sha256(shown.stdout).hexdigest() == digest, rel


_M4_FIREWALL_CHILD = r"""
import json, sys
from pathlib import Path
from mic_agent.tilebac_1_19 import geometry, isolation, locked_eval
from mic_agent.tilebac_1_19 import schema as S
mode, case, root, repo = sys.argv[1], sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4])
if mode != "NONE":
    isolation.install_audit_hook(mode, repo_root=repo)
tune, sealed, locked = sorted(S.TUNE_IDS), sorted(S.SEALED_IDS), sorted(S.LOCKED_IDS)
cases = {
    "index": lambda: locked_eval.LockedDevIndex(root),
    "index_tune_ids": lambda: locked_eval.LockedDevIndex(root, maps=tune[:1]),
    "index_sealed_ids": lambda: locked_eval.LockedDevIndex(root, maps=sealed[:1]),
    "index_mixed_ids": lambda: locked_eval.LockedDevIndex(root, maps=locked + tune[:1]),
    "index_no_ids": lambda: locked_eval.LockedDevIndex(root, maps=[]),
    "overlaps": lambda: locked_eval.load_locked_overlaps(root),
    "overlaps_tune_index": lambda: locked_eval.load_locked_overlaps(object.__new__(geometry.TuneIndex)),
    "overlaps_tune_ids": lambda: locked_eval.load_locked_overlaps(root, maps=tune[:1]),
    "overlaps_sealed_ids": lambda: locked_eval.load_locked_overlaps(root, maps=sealed[:1]),
    "tune_index": lambda: geometry.TuneIndex(root),
}
try:
    cases[case]()
    print(json.dumps({"outcome": "ALLOWED", "mro": []}))
except BaseException as exc:
    print(json.dumps({"outcome": type(exc).__name__, "mro": [c.__name__ for c in type(exc).__mro__]}))
"""


def _m4_probe(mode, case, root):
    proc = subprocess.run([sys.executable, "-c", _M4_FIREWALL_CHILD, mode, case, str(root), str(REPO)],
                          env=_m4_env(), capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr[-2000:]
    return json.loads(proc.stdout.strip().splitlines()[-1])


def _m4_cli(*args, cwd):
    return subprocess.run([sys.executable, str(M4_CLI), *[str(a) for a in args]], env=_m4_env(), cwd=str(cwd),
                          capture_output=True, text=True, timeout=600)


@pytest.mark.m4
def test_locked_eval_firewall_and_preflight_refusals(tmp_path):
    root = tmp_path / "idx"
    _write_index(root)
    locked_mode = locked_eval.LOCKED_MODE
    assert locked_mode == "LOCKED_DEV_ONCE"

    # ---- library firewall (one fresh interpreter per probe; the main test process stays unhooked)
    refused = [("NONE", "index"), ("TUNE_ONLY", "index"), (locked_mode, "index_tune_ids"),
               (locked_mode, "index_sealed_ids"), (locked_mode, "index_mixed_ids"), (locked_mode, "index_no_ids"),
               ("NONE", "overlaps"), ("TUNE_ONLY", "overlaps"), (locked_mode, "overlaps_tune_index"),
               (locked_mode, "overlaps_tune_ids"), (locked_mode, "overlaps_sealed_ids")]
    for mode, case in refused:
        got = _m4_probe(mode, case, root)
        assert "PermissionError" in got["mro"], (mode, case, got)
    assert _m4_probe(locked_mode, "tune_index", root)["outcome"] != "ALLOWED"

    # ---- command-line preflight: every refusal exits 2, says REFUSED, creates no --out and leaves the gate file alone
    assert M4_CLI.is_file()
    gate = tmp_path / "gate_state.json"
    gate.write_text(json.dumps({}))
    gate_before = gate.read_bytes()
    ledger_file = tmp_path / "gpu_budget_ledger.json"
    ledger_file.write_text(json.dumps({"runs": []}))
    not_json = tmp_path / "not_a_bundle.json"
    not_json.write_text("not json")
    nonempty = tmp_path / "out_nonempty"
    nonempty.mkdir()
    (nonempty / "keep.txt").write_text("x")
    inside_results = REPO / "bench" / "results" / "_tmp_refuse"
    assert not inside_results.exists()

    def common(bundle, out, ledger_path=ledger_file):
        return ["--bundle", bundle, "--ledger", ledger_path, "--data-root", root, "--out", out, "--seed", 119]

    def out_of(name):
        return tmp_path / f"out_{name}"

    cases = {
        "workers_25": (common(not_json, out_of("workers_25")) + ["--gate-state", gate, "--workers", 25],
                       "--workers must satisfy"),
        "workers_0": (common(not_json, out_of("workers_0")) + ["--gate-state", gate, "--workers", 0],
                      "--workers must satisfy"),
        "nonempty": (common(not_json, nonempty) + ["--gate-state", gate, "--workers", 2], "--out exists and is not empty"),
        "tune_with_gate": (common(not_json, out_of("tune_with_gate")) + ["--tune-dry-run", "--gate-state", gate],
                           "--gate-state must not be given"),
        "tune_in_results": (common(not_json, inside_results) + ["--tune-dry-run"], "must not be inside bench/results"),
        "no_gate_arg": (common(not_json, out_of("no_gate_arg")) + ["--workers", 2], "--gate-state must be an existing file"),
        "gate_absent": (common(not_json, out_of("gate_absent")) + ["--gate-state", tmp_path / "absent.json"],
                        "--gate-state refused"),
        "bundle_not_json": (common(not_json, out_of("bundle_not_json")) + ["--gate-state", gate, "--workers", 2],
                            "--bundle is not readable JSON"),
    }
    if M4_REAL_BUNDLE.is_file() and (REPO / "scripts/tb_1_19_audit.py").is_file():
        real = json.loads(M4_REAL_BUNDLE.read_text("utf-8"))
        assert real["status"] == "G3_FROZEN" and real["bundle_sha256"] == _m4_rehash(real)["bundle_sha256"]
        # Post-M5 the on-disk __init__.py differs from the frozen hash: re-point it so ledger checks are reached.
        init_key = "src/mic_agent/tilebac_1_19/__init__.py"
        prov_path = REPO / "bench/results/2026-12-16-1-19-rd-m5-export-dryrun/portable_provenance.json"
        if prov_path.is_file():
            post_sha = json.loads(prov_path.read_text("utf-8"))["m5_static_export_updates"][init_key]["post_m5_sha256"]
            real_disk = _m4_rehash(dict(real, code_hashes=dict(real["code_hashes"], **{init_key: post_sha})))
        else:
            real_disk = real
        variants = {
            "real": real_disk,
            "pending": _m4_rehash(dict(real_disk, status="G3_PENDING_HUMAN_RATIFICATION", g3_frozen=False)),
            "bad_sha": dict(real_disk, bundle_sha256="0" * 64),
            "bad_code": _m4_rehash(dict(real_disk, code_hashes=dict(
                real_disk["code_hashes"], **{"src/mic_agent/tilebac_1_19/schema.py": "0" * 64}))),
        }
        paths = {}
        for name, obj in variants.items():
            paths[name] = tmp_path / f"bundle_{name}.json"
            paths[name].write_text(json.dumps(obj))

        def locked(name, bundle_name, ledger_path=ledger_file):
            return common(paths[bundle_name], out_of(name), ledger_path) + ["--gate-state", gate, "--workers", 2]

        cases.update({
            "pending_bundle": (locked("pending_bundle", "pending"), "bundle"),
            "tampered_bundle_sha": (locked("tampered_bundle_sha", "bad_sha"), "bundle does not verify as frozen"),
            "tampered_code_hashes": (locked("tampered_code_hashes", "bad_code"), "frozen code hashes do not verify"),
            "wrong_ledger": (locked("wrong_ledger", "real"), "ledger sha256 differs"),
            "ledger_absent": (locked("ledger_absent", "real", tmp_path / "no_ledger.json"), "--ledger refused"),
        })

    for name, (argv, needle) in cases.items():
        proc = _m4_cli(*argv, cwd=tmp_path)
        assert proc.returncode == 2, (name, proc.returncode, proc.stderr[-1500:])
        assert "REFUSED:" in proc.stderr and needle in proc.stderr, (name, proc.stderr[-1500:])
        assert not proc.stdout.startswith("OK:"), name
        out = Path(argv[argv.index("--out") + 1])
        if name == "nonempty":
            assert sorted(p.name for p in out.iterdir()) == ["keep.txt"]
        else:
            assert not out.exists(), name
        assert gate.read_bytes() == gate_before and b"G4_LOCKED_READ" not in gate.read_bytes(), name
    assert not inside_results.exists()
    assert sorted(p.name for p in tmp_path.iterdir() if p.name.startswith("out_")) == ["out_nonempty"]


# ---------------------------------------------------------------- M4 tests, part 2 (staged block)
# Staged fragment: meant to be appended after m4_tests_block.py inside tests/test_1_19_rd.py. It relies on the
# names already defined there: REPO, S, isolation, ledger, freeze, locked_eval, _q_blocks, _m4_env, _m4_rehash,
# _m4_cli, M4_CLI, M4_REAL_BUNDLE.
#
# ASSUMED (not read while staging; adjust here only, the tests below use these names and nothing else):
#   * the command-line flag names in _P2_FLAGS,
#   * the gate-state layout written by _p2_gate_state,
#   * the candidate / manifest key names in _P2_KEYS,
#   * the ledger digest rule in _p2_ledger (sha256 of the file bytes),
#   * the overlap-table columns and the annotation "boundary" label in _p2_write_index.
# ASSUMED by the R2 regression tests at the end of this block (also not read while staging):
#   * ``--tune-morph-summary`` is the file whose ``map_medians`` field is validated by the preflight,
#   * the record shapes handed to ``locked_runner.s0_summary`` / ``cell_units`` / ``sanitize_d_peri``
#     (see _P2_R2_CELL and the comments in test_m4_r2_isolation_completeness_runner_and_lint),
#   * ``predictions_sha256.json`` carries the ``q_eval_candidates_sha256`` key somewhere inside it,
#   * the failure-record file name ``m4_failure_record.json``.
import copy
import os
import struct


from mic_agent.tilebac_1_19 import acquisition as acq
from mic_agent.tilebac_1_19 import blind_review
from mic_agent.tilebac_1_19 import freeze
from mic_agent.tilebac_1_19 import geometry as _p2_geometry
from mic_agent.tilebac_1_19 import locked_outputs as _p2_outputs
from mic_agent.tilebac_1_19 import locked_runner as _p2_runner

_P2_FLAGS = {"data": "--data-root", "bundle": "--bundle", "ledger": "--ledger", "gate": "--gate-state",
             "out": "--out", "workers": "--workers", "seed": "--seed"}
_P2_KEYS = {"items": "selected_items", "repeats": "hidden_repeats", "calibration": "calibration_strip",
            "length": "length_nm", "status": "status", "n": "n_selected"}
_P2_STRATA = {"paired_loss": 6, "cross_view_disagreement": 4, "geometry_anomaly": 4, "seam_edge": 4, "intact": 6}
_P2_PIXEL_NM = 2.12815
_P2_TILE = 4096
_P2_CENTRE = (1200.0, 1200.0)
_P2_R_OM, _P2_R_IM = 190.0, 174.0
_P2_SHIFT_X = 950                       # tile-2 x + 950 == tile-1 x (overlap x 950..1450 on tile 1, 0..500 on tile 2)


# ---------------------------------------------------------------- shared helpers
def _p2_sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


_P2_NEEDS_23 = "requires full development checkout with 23 frozen M3 files"


def _has_all_23_frozen_files() -> bool:
    paths = tuple(locked_eval.FROZEN_M3_PATHS)
    return len(paths) == 23 and all((REPO / p).is_file() for p in paths)


def _p2_code_hashes() -> dict:
    """Exactly the 23 pinned M3 files, or ``{}`` on a clone that does not hold all of them."""
    if not _has_all_23_frozen_files():
        return {}
    return {p: _p2_sha(REPO / p) for p in locked_eval.FROZEN_M3_PATHS}


def _p2_not_true(fn) -> bool:
    """True when ``fn()`` refuses: it raises or returns anything other than ``True``."""
    try:
        return fn() is not True
    except Exception:
        return True


def _p2_pool(skip=()) -> list:
    """30 arcs, 5 per locked map, one cell per arc: 7 / 5 / 5 / 5 / 8 over the five strata."""
    maps = sorted(S.LOCKED_IDS)
    counts = {"paired_loss": 7, "cross_view_disagreement": 5, "geometry_anomaly": 5, "seam_edge": 5, "intact": 8}
    strata = [s for s in sorted(counts) for _ in range(counts[s])]
    strata = [strata[(i * 7) % len(strata)] for i in range(len(strata))]          # 7 is coprime to 30: a permutation
    pool = [{"id": f"arc{i:02d}", "physical_arc_id": f"phys{i:02d}", "map": maps[i % len(maps)], "cell": f"cell{i:02d}",
             "tile": "t1", "stratum": s, "readable": True, "length_nm": 306.0 + 12.0 * i}
            for i, s in enumerate(strata)]
    return [c for c in pool if c["stratum"] not in skip]


def _p2_keys_deep(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield k
            yield from _p2_keys_deep(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _p2_keys_deep(v)


def _p2_values_of(obj, key):
    """Every value stored under ``key`` at any depth of ``obj``."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == key:
                yield v
            yield from _p2_values_of(v, key)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _p2_values_of(v, key)


def _p2_first_items(obj):
    """First list of dicts carrying both ``id`` and ``map`` anywhere inside ``obj`` (depth first, key order)."""
    if isinstance(obj, list) and obj and all(isinstance(v, dict) and "id" in v and "map" in v for v in obj):
        return obj
    for v in (obj.values() if isinstance(obj, dict) else obj if isinstance(obj, list) else ()):
        hit = _p2_first_items(v)
        if hit is not None:
            return hit
    return None


def _p2_ratification() -> dict:
    return {"status": "RATIFIED_IN_SESSION", "classical_geometry_pass_ratified": True,
            "option1_l1_as_frozen_ratified": True, "mf05_mf06_residuals_acknowledged": True,
            "ratified_at_iso": "2026-12-16T12:00:00+00:00", "ratified_by": "human_reviewer"}


def _p2_frozen_bundle(ledger_sha: str, code_hashes=None) -> dict:
    tier = {"floor_met": True, "g3_morphometry_pass": False,
            "statuses": {"d_peri": "UNRESOLVED", "H_d": "FAIL", "kappa_102nm": "FAIL",
                         "polar_lateral": "UNRESOLVED_FLOOR"}}
    morph = {"e2": {"selection": {"tier": "all_both_view_qc"}}, "paired_census": {
        "selected_config": "M20", "governing_tier": "not chosen by this run",
        "selected_by_tier": {"all_both_view_qc": tier}}}
    pruned = [{"arm": arm, "rung": "R1", "run_status": "HEURISTIC_PRUNED", "gpu_h": 0.2,
               "g3_admission": {"admitted": False, "reasons": ["bf1_5px<0.75"]}} for arm in ("S10", "S11")]
    accounting = {"gpu_accounting_complete": True, "profiling_gpu_h": 0.03, "runs": [
        {"config_id": "profile", "gpu_h": 0.03, "kind": "profile"},
        {"config_id": "S10_R1", "gpu_h": 0.2, "kind": "train"},
        {"config_id": "S11_R1", "gpu_h": 0.2, "kind": "train"}]}
    arms = {"arms": {arm: ({"executed": True, "status": "HEURISTIC_PRUNED", "gpu_h": 0.2}
                           if arm.split("_")[0] in ("S10", "S11") else {"executed": False, "status": "not_run"})
                     for arm in freeze.TRACK_S_ARMS}}
    replay = {"entrypoint": freeze.M4_ENTRYPOINT, "mode": freeze.M4_REPLAY_MODE, "sealed_access_on_dev": 0,
              "allowed_paths": ["data/challenges_2026/1.19/locked_dev"],
              "excluded_paths": ["data/challenges_2026/1.19/sealed_test"]}
    baseline = {"s0_geometry": freeze.S0_GEOMETRY, "s0_definition": {"morphometry_config": "M20"},
                "e0_comparators": ["E0_matched_filter", "E0_ridge_threshold"]}
    calibration = {"status": freeze.CALIBRATION_RETIRED, "m1_pooled_n_c": {"OM": 161, "IM": 160},
                   "screen_audit_n_c": 99}
    manifest = {"required_outputs": list(freeze.M4_REQUIRED_OUTPUTS),
                "display_crop_rule": dict(freeze.M4_DISPLAY_CROP_RULE)}
    bundle = freeze.build_frozen_bundle(
        split_digest="a" * 64, m0_census_digest="b" * 64, m1_summary={"decision": "SKIPP"},
        m3_morph_summary=morph, track_s_records=pruned, q_acquire_summary=acq.select_q_acquire(_q_blocks()),
        code_hashes=_p2_code_hashes() if code_hashes is None else dict(code_hashes), gpu_h_spent_pre_replay=0.43, gpu_accounting=accounting, replay_spec=replay,
        baseline_spec=baseline, calibration_record=calibration, q_eval_spec=dict(freeze.Q_EVAL_FROZEN),
        final_ledger_sha256=ledger_sha, track_s_reconciliation=arms, m4_locked_outputs_manifest=manifest,
        human_ratification=_p2_ratification())
    if code_hashes is None:                 # a caller-supplied inventory may be refused by the freeze itself
        assert (bundle["status"], bundle["g3_frozen"]) == ("G3_FROZEN", True)
        assert freeze.verify_frozen_bundle(bundle)["ok"]
    return bundle


def _p2_ledger(path: Path) -> str:
    path.write_text(json.dumps({"schema": "tb_1_19_ledger_v1", "entries": []}, sort_keys=True), encoding="utf-8")
    return _p2_sha(path)


def _p2_gate_state(path: Path, bundle_sha: str, ledger_sha: str = "a" * 64,
                   gates=("G2_CLOSED", "G3_FROZEN")) -> bytes:
    """Flat ``ledger.GateState`` file: one key per recorded gate, gate names from ``ledger.GATES`` only."""
    state = {}
    for name in gates:
        assert name in ledger.GATES, name
        if name == "G3_FROZEN":
            state[name] = {"frozen_bundle_sha256": bundle_sha, "final_ledger_sha256": ledger_sha}
        elif name == "G4_LOCKED_READ":
            state[name] = {"bundle_sha256": bundle_sha, "final_ledger_sha256": ledger_sha}
        else:
            state[name] = {}
    path.write_text(json.dumps(state, sort_keys=True, indent=1), encoding="utf-8")
    return path.read_bytes()


def _p2_run(base: Path, data: Path, bundle: Path, ledger_path: Path, gate: Path, out: Path, seed="119", extra=(),
            script=None):
    cmd = [sys.executable, str(M4_CLI if script is None else script), _P2_FLAGS["data"], str(data),
           _P2_FLAGS["bundle"], str(bundle), _P2_FLAGS["ledger"], str(ledger_path), _P2_FLAGS["gate"], str(gate),
           _P2_FLAGS["out"], str(out), _P2_FLAGS["workers"], "2", _P2_FLAGS["seed"], str(seed), *extra]
    return subprocess.run(cmd, cwd=str(base), env=_m4_env(), capture_output=True, text=True, timeout=3600)


def _p2_lock_of(gate: Path) -> Path:
    return gate.with_name(gate.name + ".lock")


# ---------------------------------------------------------------- synthetic data root
def _p2_ring_tile(shift_x: float, seed: int, corrupt_im: bool) -> np.ndarray:
    """Noise floor (std 40) with two dark Gaussian fringes (-400 counts): OM at r=190, IM at r=174."""
    rng = np.random.default_rng(seed)
    image = rng.normal(0.0, 40.0, (_P2_TILE, _P2_TILE)).astype(np.float32)
    cx, cy = _P2_CENTRE[0] - shift_x, _P2_CENTRE[1]
    half = int(_P2_R_OM) + 40
    x0, x1 = max(0, int(cx) - half), min(_P2_TILE, int(cx) + half + 1)
    y0, y1 = max(0, int(cy) - half), min(_P2_TILE, int(cy) + half + 1)
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    r = np.hypot(xx - cx, yy - cy)
    window = image[y0:y1, x0:x1]
    window += -400.0 * np.exp(-0.5 * ((r - _P2_R_OM) / 2.0) ** 2)
    if not corrupt_im:
        window += -400.0 * np.exp(-0.5 * ((r - _P2_R_IM) / 2.0) ** 2)
    else:                                   # no IM fringe: the IM ribbon is pure noise, the OM flanks stay untouched
        band = np.abs(r - _P2_R_IM) <= 4.0
        window[band] = rng.normal(0.0, 40.0, int(band.sum())).astype(np.float32)
    return np.clip(np.rint(image), -32768, 32767).astype("<i2")


def _p2_write_mrc(path: Path, data: np.ndarray) -> dict:
    ny, nx = data.shape
    header = bytearray(1024)
    struct.pack_into("<4i", header, 0, nx, ny, 1, 1)                               # nx, ny, nz, mode 1 (int16)
    struct.pack_into("<3i", header, 28, nx, ny, 1)                                 # mx, my, mz
    struct.pack_into("<3f", header, 40, nx * _P2_PIXEL_NM * 10, ny * _P2_PIXEL_NM * 10, 10.0)      # cella, angstrom
    struct.pack_into("<3f", header, 52, 90.0, 90.0, 90.0)
    struct.pack_into("<3i", header, 64, 1, 2, 3)
    stats = {"dmin": float(data.min()), "dmax": float(data.max()), "dmean": float(data.mean())}
    struct.pack_into("<3f", header, 76, stats["dmin"], stats["dmax"], stats["dmean"])
    struct.pack_into("<2i", header, 88, 0, 0)                                      # ispg, nsymbt
    struct.pack_into("<i", header, 108, 20140)
    header[208:212] = b"MAP "
    header[212:216] = bytes([0x44, 0x44, 0x00, 0x00])                              # little-endian machine stamp
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as handle:
        handle.write(bytes(header))
        handle.write(np.ascontiguousarray(data, dtype="<i2").tobytes())
    return stats


def _p2_tile_path(root: Path, m: str, t: str) -> Path:
    return root / f"raw/uldm_tiles/{m}/shared_{t}.mrc"


def _p2_write_tiles(root: Path, corrupt_im: bool) -> dict:
    """Canonical per-map tile paths: real arrays are written once below the first locked map and hard-linked
    (plain copy if the file system refuses links) below the other maps. No symbolic link is created."""
    locked = sorted(S.LOCKED_IDS)
    stats = {}
    for t, shift, seed in (("t1", 0.0, 11), ("t2", _P2_SHIFT_X, 12)):
        for m in locked:                    # never write through an inode that another tree may share
            if os.path.lexists(_p2_tile_path(root, m, t)):
                os.unlink(_p2_tile_path(root, m, t))
        src = _p2_tile_path(root, locked[0], t)
        stats[t] = _p2_write_mrc(src, _p2_ring_tile(shift, seed, corrupt_im))
        for m in locked[1:]:
            dst = _p2_tile_path(root, m, t)
            dst.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(src, dst)
            except OSError:
                shutil.copyfile(src, dst)
            assert dst.is_file() and not dst.is_symlink()
    return stats


def _p2_write_placeholder_tiles(root: Path) -> None:
    """1-byte regular files at every canonical tile path (enough for the lstat-only tile check)."""
    for m in sorted(S.LOCKED_IDS):
        for t in ("t1", "t2"):
            path = _p2_tile_path(root, m, t)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"x")


def _p2_ring_xy(shift_x: float, radius: float) -> list:
    t = np.linspace(0.0, 2.0 * np.pi, 240, endpoint=False)
    return [[round(float(_P2_CENTRE[0] - shift_x + radius * np.cos(a)), 3),
             round(float(_P2_CENTRE[1] + radius * np.sin(a)), 3)] for a in t]


def _p2_write_index(root: Path, stats: dict) -> None:
    locked = sorted(S.LOCKED_IDS)
    decoy = sorted(S.TUNE_IDS)[0]
    files = {k: root / v for k, v in _p2_geometry.INDEX_FILES.items()}
    for p in files.values():
        p.parent.mkdir(parents=True, exist_ok=True)
    split = {m: {"media": "r2a", "dev_fold": 2 if i < len(locked) // 2 else 3} for i, m in enumerate(locked)}
    split[decoy] = {"media": "r2a", "dev_fold": 0}
    files["split"].write_text(json.dumps({"dev_searchmaps": split}, sort_keys=True), encoding="utf-8")

    def fold_of(m):
        return split[m]["dev_fold"]

    columns = ["searchmap_id", "kind", "media", "dev_fold", "tile_stem", "acq_order_idx", "mrc_rel", "nx", "ny",
               "mode", "nsymbt", "mrc_pixel_size_nm_x", "dmin", "dmax", "dmean", "defocus_um", "applied_defocus_um",
               "dose_e_per_A2"]
    rows = [",".join(columns)]
    for m in locked + [decoy]:
        for i, t in enumerate(("t1", "t2")):
            rel = f"raw/uldm_tiles/{m}/shared_{t}.mrc" if m != decoy else "raw/uldm_tiles/decoy_absent.mrc"
            s = stats[t]
            rows.append(",".join(map(str, [m, "tile", "r2a", fold_of(m), t, i, rel, _P2_TILE, _P2_TILE, 1, 0,
                                           _P2_PIXEL_NM, s["dmin"], s["dmax"], s["dmean"], -5.0, -5.0, 1.0])))
        rows.append(",".join(map(str, [m, "stitched_montage", "r2a", fold_of(m), "", 0, "", 2 * _P2_TILE - 500,
                                       _P2_TILE, 1, 0, _P2_PIXEL_NM, 0.0, 0.0, 0.0, -5.0, -5.0, 1.0])))
    files["metadata"].write_text("\n".join(rows) + "\n", encoding="utf-8")

    def seam(neighbor, x0, x1, seam_mid_x):
        return {"neighbor_tile": neighbor, "overlap_x0_native": x0, "overlap_x1_native": x1, "overlap_y0_native": 0,
                "overlap_y1_native": _P2_TILE, "seam_mid_x_native": seam_mid_x,
                "seam_mid_y_native": _P2_TILE / 2.0}

    pair = {"t1": [seam("t2", _P2_SHIFT_X, _P2_SHIFT_X + 500, seam_mid_x=float(_P2_SHIFT_X + 300))],
            "t2": [seam("t1", 0, 500, seam_mid_x=300.0)]}
    files["seams"].write_text(json.dumps({m: {"tiles": pair} for m in locked + [decoy]}, sort_keys=True),
                              encoding="utf-8")
    overlap_columns = ["searchmap_id", "media", "dev_fold", "tile_a", "tile_b", "earlier_tile", "later_tile",
                       "overlap_w_native_px", "overlap_h_native_px", "shift_b_to_a_dx_native_px",
                       "shift_b_to_a_dy_native_px", "ncc_montage_init", "ncc_refined"]
    overlap = [",".join(overlap_columns)]
    overlap += [",".join(map(str, [m, "r2a", fold_of(m), "t1", "t2", "t1", "t2", 500, 4096, float(_P2_SHIFT_X), 0.0,
                                   0.85, 0.90])) for m in locked + [decoy]]
    files["overlaps"].write_text("\n".join(overlap) + "\n", encoding="utf-8")

    lines = []
    for m in locked + [decoy]:
        for t, shift in (("t1", 0.0), ("t2", float(_P2_SHIFT_X))):
            lines.append(json.dumps({
                "searchmap_id": m, "dev_fold": fold_of(m), "tile_stem": t, "quad_rc": [0, 0],
                "source_patch": f"{m}_{t}_q00",
                "instances": [{"ann_id": 1, "boundary": "OM",
                               "segmentation_native_xy": [_p2_ring_xy(shift, _P2_R_OM)]},
                              {"ann_id": 2, "boundary": "IM",
                               "segmentation_native_xy": [_p2_ring_xy(shift, _P2_R_IM)]}]}, sort_keys=True))
    files["annotations"].write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- 1. blind packet
@pytest.mark.m4
def test_qeval_24_distinct_or_insufficient_packet():
    K = _P2_KEYS
    q = acq.select_q_acquire(_q_blocks())
    pool = _p2_pool()
    assert len(pool) >= 30 and len({c["cell"] for c in pool}) == len(pool)
    per_map = {m: sum(c["map"] == m for c in pool) for m in S.LOCKED_IDS}
    assert max(per_map.values()) <= 5
    for stratum, need in _P2_STRATA.items():
        assert sum(c["stratum"] == stratum for c in pool) >= need
    duplicate = dict(pool[0], id="arc00_exposure2", exposure=1)                    # same physical arc, second exposure
    candidates = pool + [duplicate]

    manifest = blind_review.build_q_eval_packet(candidates, q_acquire_summary=q, seed=119)
    items = manifest[K["items"]]
    assert len(items) == 24 and len({i["id"] for i in items}) == 24
    assert len({i["physical_arc_id"] for i in items}) == 24                        # the duplicate counts once
    assert {s: sum(i["stratum"] == s for i in items) for s in _P2_STRATA} == _P2_STRATA
    cells = [(i["map"], i["cell"]) for i in items]
    assert max(cells.count(c) for c in cells) == 1                                 # max_per_cell == 1
    assert max(sum(i["map"] == m for i in items) for m in S.LOCKED_IDS) <= 5       # max_per_map <= 5
    assert not ({"arc00", "arc00_exposure2"} <= {i["id"] for i in items})

    flipped = blind_review.build_q_eval_packet(list(reversed(candidates)), q_acquire_summary=q, seed=119)
    assert flipped[K["items"]] == items
    public = blind_review.public_manifest(manifest)
    assert public == blind_review.public_manifest(flipped) and json.loads(json.dumps(public)) == public
    assert not set(_p2_keys_deep(public)) & set(blind_review.PRIVATE_KEYS)
    assert len(manifest[K["repeats"]]) == 6
    calibration = manifest[K["calibration"]]
    assert len(calibration) == 4 and all(float(c[K["length"]]) >= 306.0 for c in calibration)

    pred = "e" * 64
    commit = blind_review.commit_q_eval_packet(manifest, pred)
    assert blind_review.verify_q_eval_commit(commit, manifest, pred) is True
    tampered_manifest = copy.deepcopy(manifest)
    tampered_manifest[K["items"]] = list(tampered_manifest[K["items"]][1:])
    assert _p2_not_true(lambda: blind_review.verify_q_eval_commit(commit, tampered_manifest, pred))
    assert _p2_not_true(lambda: blind_review.verify_q_eval_commit(commit, manifest, "f" * 64))
    for key in ("salt_hex", "commit_sha256"):
        bad = dict(commit, **{key: "0" * len(str(commit[key]))})
        assert bad[key] != commit[key]
        assert _p2_not_true(lambda bad=bad: blind_review.verify_q_eval_commit(bad, manifest, pred))

    base_kw = dict(geometry_pass=True, morphometry_pass=True, detector_unqualified=False, calib_reg_pass=True,
                   mf04_unresolved=False, n_membranes_passing=1)

    def judge(submission, target=manifest, **override):
        return blind_review.evaluate_q_eval_submission(target, submission, **dict(base_kw, **override))

    waiting = judge(None, baseline_win=False)
    assert waiting["q_eval_status"] == "UNSUBMITTED" and waiting["awaiting_human_lock"] is True
    assert "AWAITING_HUMAN_LOCK" in json.dumps(waiting)

    good = {"n_readable": 20, "repeat_agreed": 5, "calibration_passed": True, "n_concordant_a4": 4}
    no_win = judge(good, baseline_win=False)
    assert no_win["g4_level"] == "L3_NO_SUPERIORITY_CLAIM" and no_win["g4_level"] != "L4"
    assert no_win["awaiting_human_lock"] is False
    assert judge(good, baseline_win=True, n_membranes_passing=1)["g4_level"] == "L4"
    assert judge(good, baseline_win=True, n_membranes_passing=2)["g4_level"] == "L5_PROVISIONAL_DEV"
    for change in ({"n_readable": 15}, {"repeat_agreed": 4}, {"calibration_passed": False}):
        for geometry_pass, level in ((True, "L1"), (False, "L0")):
            r = judge(dict(good, **change), baseline_win=True, geometry_pass=geometry_pass, morphometry_pass=False)
            assert r["q_eval_status"] == "HUMAN_REFERENCE_UNRELIABLE" and r["g4_level"] == level, (change, r)
    assert judge(dict(good, n_readable=15), baseline_win=True, geometry_pass=True,
                 morphometry_pass=True)["g4_level"] == "L2"
    assert judge(dict(good, n_concordant_a4=3), baseline_win=True)["g4_level"] == "L3_VALID_NULL_PE4"

    # Infeasible pool: no paired_loss arc at all. The shortage is a status, never a redraw.
    short = _p2_pool(skip=("paired_loss",))
    empty = blind_review.build_q_eval_packet(short, q_acquire_summary=q, seed=119)
    assert empty == blind_review.build_q_eval_packet(short, q_acquire_summary=q, seed=119)
    assert empty == blind_review.build_q_eval_packet(list(reversed(short)), q_acquire_summary=q, seed=119)
    assert empty[K["status"]] == "INSUFFICIENT_PACKET" == freeze.Q_EVAL_SHORTAGE_STATUS
    assert empty["redraw_prohibited"] is True and empty["c4_l4_l5_blocked"] is True and empty[K["n"]] == 0
    assert not empty.get(K["items"])
    for geometry_pass, level in ((True, "L1"), (False, "L0")):
        for submission in (None, good):
            r = judge(submission, target=empty, baseline_win=True, geometry_pass=geometry_pass,
                      morphometry_pass=False, n_membranes_passing=2)
            assert r["awaiting_human_lock"] is False and r["g4_level"] == level
            assert r["q_eval_status"] == "INSUFFICIENT_PACKET" and r["c4_l4_l5_blocked"] is True
    assert judge(None, target=empty, baseline_win=True, geometry_pass=True, morphometry_pass=True,
                 n_membranes_passing=2)["g4_level"] == "L2"


# ---------------------------------------------------------------- 2. packet vs acquisition queue
@pytest.mark.m4
def test_qeval_qacquire_cell_arc_disjoint():
    pool = _p2_pool()
    locked = sorted(S.LOCKED_IDS)
    # A queue summary whose first entry is rewritten to sit on a locked map, so that every collision below is a
    # pure disjointness error and not a partition error.
    q = copy.deepcopy(acq.select_q_acquire(_q_blocks()))
    queue = _p2_first_items(q)
    assert queue, "the acquisition summary lists no queue items"
    queue[0].update(id="queue_arc", physical_arc_id="queue_phys", map=locked[0], cell="queue_cell")
    clean = [c for c in pool if c["map"] != locked[0]]
    blind_review.build_q_eval_packet(clean, q_acquire_summary=q, seed=119)         # disjoint: no error

    other = locked[1]
    collisions = {
        "id": dict(clean[0], id="queue_arc"),
        "physical_arc_id": dict(clean[0], physical_arc_id="queue_phys"),
        "map_cell": dict(clean[0], id="fresh_a", physical_arc_id="fresh_pa", map=locked[0], cell="queue_cell"),
        "map": dict(clean[0], id="fresh_b", physical_arc_id="fresh_pb", map=locked[0], cell="another_cell"),
    }
    assert collisions["id"]["map"] == other or collisions["id"]["map"] in locked[1:]
    for name, bad in collisions.items():
        with pytest.raises(ValueError):
            blind_review.build_q_eval_packet(clean[1:] + [bad], q_acquire_summary=q, seed=119)
        with pytest.raises(ValueError):                                            # order of the list is irrelevant
            blind_review.build_q_eval_packet([bad] + clean[1:], q_acquire_summary=q, seed=119)

    plain = acq.select_q_acquire(_q_blocks())
    for forbidden in (sorted(S.TUNE_IDS)[0], sorted(S.TUNE_IDS)[-1], sorted(S.SEALED_IDS)[0], sorted(S.SEALED_IDS)[-1]):
        bad = dict(pool[0], id="outside", physical_arc_id="outside_phys", map=forbidden, cell="outside_cell")
        # ``q`` holds a queue entry on locked[0], so it is paired with the pool that excludes that map: the
        # refusal must come from the forbidden partition and not from a disjointness collision.
        for summary, base_pool in ((plain, pool), (q, clean)):
            with pytest.raises(PermissionError):
                blind_review.build_q_eval_packet(base_pool[1:] + [bad], q_acquire_summary=summary, seed=119)


# ---------------------------------------------------------------- 3. gate-state refusals
@pytest.mark.m4
def test_locked_eval_gate_state_refusals(tmp_path):
    if not _has_all_23_frozen_files():
        pytest.skip("requires full development checkout with 23 frozen M3 files")
    base =Path(tempfile.mkdtemp(prefix="tb119_m4_"))
    try:
        ledger_path = base / "ledger.json"
        ledger_sha = _p2_ledger(ledger_path)
        bundle = _p2_frozen_bundle(ledger_sha)
        bundle_path = base / "bundle.json"
        bundle_path.write_text(json.dumps(bundle, sort_keys=True), encoding="utf-8")
        sha = bundle["bundle_sha256"]
        # Metadata-only data root (no .mrc file): checks 5 and 7 pass, so check 8 is the one that refuses.
        data = base / "data"
        flat = {"dmin": -500.0, "dmax": 500.0, "dmean": 0.0}
        _p2_write_index(data, {"t1": dict(flat), "t2": dict(flat)})
        _p2_write_placeholder_tiles(data)
        assert len(list(data.rglob("*.mrc"))) == 2 * len(S.LOCKED_IDS)

        no_g3 = ("G3",)
        cases = {}
        empty = base / "gate_empty.json"
        empty.write_text("{}", encoding="utf-8")
        cases["missing_G3_FROZEN_empty"] = (empty, empty.read_bytes(), no_g3)
        for name, gates, used_sha, expected in (
                ("missing_G3_FROZEN_after_G2", ("G2_CLOSED",), sha, no_g3),
                ("wrong_G3_FROZEN_bundle_sha256", ("G2_CLOSED", "G3_FROZEN"), "0" * 64,
                 ("bundle does not match the frozen G3 bundle",)),
                ("already_consumed_G4_LOCKED_READ", ("G2_CLOSED", "G3_FROZEN", "G4_LOCKED_READ"), sha,
                 ("G4_LOCKED_READ is already recorded",))):
            path = base / f"gate_{name}.json"
            cases[name] = (path, _p2_gate_state(path, used_sha, ledger_sha, gates), expected)
        assert "0" * 64 != sha

        for name, (gate, before, expected) in cases.items():
            out = base / f"out_{name}"
            run = _p2_run(base, data, bundle_path, ledger_path, gate, out)
            assert run.returncode == 2, (name, run.returncode, run.stderr[-2000:])
            assert "REFUSED:" in run.stderr, (name, run.stderr[-2000:])
            for text in expected:
                assert text in run.stderr, (name, text, run.stderr[-2000:])
            assert not out.exists(), name
            assert gate.read_bytes() == before, name
            assert not _p2_lock_of(gate).exists(), name                            # MN-03: read-only gate check
    finally:
        shutil.rmtree(base, ignore_errors=True)


# ---------------------------------------------------------------- 4. synthetic end-to-end L1 and L0
@pytest.mark.m4
def test_m4_evaluate_locked_synthetic_l1_and_l0_end_to_end():
    if not _has_all_23_frozen_files():
        pytest.skip("requires full development checkout with 23 frozen M3 files")
    base =Path(tempfile.mkdtemp(prefix="tb119_m4_"))
    try:
        # Case A data: clean OM and IM fringes in both tiles.
        data = base / "data"
        stats = _p2_write_tiles(data, corrupt_im=False)
        _p2_write_index(data, stats)
        t1_locked = _p2_tile_path(data, sorted(S.LOCKED_IDS)[0], "t1")
        with pytest.raises(isolation.SealedAccessViolation):
            _p2_geometry.read_mrc_header(t1_locked)
        with open(t1_locked, "rb") as _fh:
            _hdr = _fh.read(1024)
        nx, ny, nz, mode = struct.unpack_from("<4i", _hdr, 0)
        (nsymbt,) = struct.unpack_from("<i", _hdr, 92)
        assert (nx, ny, nz, mode, nsymbt) == (_P2_TILE, _P2_TILE, 1, 1, 0)
        assert len(list((data / "raw/uldm_tiles" / sorted(S.LOCKED_IDS)[0]).glob("*.mrc"))) == 2
        # Case B data: same index, IM ribbon destroyed on both tiles while OM stays clean.
        data_l0 = base / "data_l0"
        shutil.copytree(data, data_l0)
        _p2_write_index(data_l0, _p2_write_tiles(data_l0, corrupt_im=True))

        ledger_path = base / "ledger.json"
        bundle = _p2_frozen_bundle(_p2_ledger(ledger_path))
        ledger_sha = _p2_sha(ledger_path)
        assert bundle["final_ledger_sha256"] == ledger_sha
        assert bundle["g4_level_derivation"]["m4_locked_read_allowed"] is True
        bundle_path = base / "bundle.json"
        bundle_path.write_text(json.dumps(bundle, sort_keys=True), encoding="utf-8")
        gate, gate_l0 = base / "gate_state.json", base / "gate_state_l0.json"
        _p2_gate_state(gate, bundle["bundle_sha256"], ledger_sha)
        _p2_gate_state(gate_l0, bundle["bundle_sha256"], ledger_sha)
        out, out_dup, out_l0 = base / "out", base / "out_dup", base / "out_l0"

        # ---- Case A: one locked read
        run = _p2_run(base, data, bundle_path, ledger_path, gate, out)
        assert run.returncode == 0, run.stderr[-4000:]
        for name in freeze.M4_REQUIRED_OUTPUTS:
            assert (out / name).exists(), name
        assert len(freeze.M4_REQUIRED_OUTPUTS) == 14
        assert (out / "figures_data/fig1e_atlas_exemplars.json").is_file()
        assert (out / "figures_data/fig2a_sl_curves.json").is_file()
        qm = json.loads((out / "q_eval_blind_manifest.json").read_text(encoding="utf-8"))
        qc = json.loads((out / "locked_display_crops.json").read_text(encoding="utf-8"))
        for doc in (qm, qc):
            assert doc["packet_role"] == "descriptive_visual_qc_packet"
            assert doc["distinct_from_qualifying_q_eval"] is True
            assert doc["redraw_prohibited"] is True
        assert "G4_LOCKED_READ" in gate.read_text(encoding="utf-8")

        lock = json.loads((out / "g4_claim_lock.json").read_text(encoding="utf-8"))
        assert (lock["strict_level"], lock["ratified_level"]) == ("L0", "L1")
        assert lock["locked_classical_geometry_pass"] is True
        assert lock["q_eval_status"] == "INSUFFICIENT_PACKET" and lock["awaiting_human_lock"] is False
        assert lock["g5_eligibility"] == "DEV_ONLY_READY" or "DEV_ONLY_READY" in json.dumps(lock["g5_eligibility"])
        assert lock["v0_2_0_blocked"] is True and lock["sealed_access_on_dev"] == 0
        assert lock["firewall_runtime_evidence"]["locked"] is True
        assert lock["firewall_runtime_evidence"]["all_probes_blocked"] is True

        summary = json.loads((out / "locked_read_summary.json").read_text(encoding="utf-8"))
        slots = summary["table1_slots"]
        for key in ("RD_auc", "RD_S204", "RD_S408", "RD_intact", "RD_agree"):
            assert slots[key]["value"] is None and slots[key]["status"] == "not_executed_g1a_skipp", key
        assert "n_maps" in slots["dperi_pair_mae_nm"] and "n_partition_maps" in slots["dperi_pair_mae_nm"]
        audit = slots["geom_strict_audit"]
        assert audit["locked_classical_geometry_pass"] is True and audit["rule1_ok"]
        assert audit["rule2_om"] >= 0.5 and audit["rule2_im"] >= 0.5
        d_peri_pass = re.compile(r'"d_peri[^"]*"\s*:\s*(?:"PASS"|\{[^{}]*"status"\s*:\s*"PASS")')
        for path in sorted(out.rglob("*")):
            if path.is_file() and path.suffix in (".json", ".md", ".csv", ".txt"):
                assert not d_peri_pass.search(path.read_text(encoding="utf-8", errors="replace")), path.name

        record = json.loads((out / "run_record.json").read_text(encoding="utf-8"))
        assert record["self_check_ok"] is True and record["banned_term_hits"] == {}
        assert record["lock_files"] == []
        assert record["run_record_self_clean"] is True and record["private_word_hits"] == {}
        for v in record["args_meta"].values():
            if isinstance(v, str):
                assert "/" not in v and str(base) not in v, v
        run_record_text = (out / "run_record.json").read_text(encoding="utf-8")
        assert [w for w in PRIVATE_WORDS if w in run_record_text] == []
        if record["lint"].get("executed"):                                         # the linter is absent on clean clones
            assert record["lint"]["n_findings"] == 0
        hashes = record["outputs_sha256"]
        assert hashes and all(re.fullmatch(r"[0-9a-f]{64}", v) for v in hashes.values())
        for name, value in hashes.items():
            if (out / name).is_file() and name != "run_record.json":
                assert _p2_sha(out / name) == value, name

        # ---- the same gate state cannot be read twice
        consumed = gate.read_bytes()
        again = _p2_run(base, data, bundle_path, ledger_path, gate, out_dup)
        assert again.returncode == 2 and "REFUSED:" in again.stderr, again.stderr[-2000:]
        assert not out_dup.exists() and gate.read_bytes() == consumed

        # ---- Case B: IM fails Rule 2, so the fallback level is L0 on both readings
        run = _p2_run(base, data_l0, bundle_path, ledger_path, gate_l0, out_l0)
        assert run.returncode == 0, run.stderr[-4000:]
        lock = json.loads((out_l0 / "g4_claim_lock.json").read_text(encoding="utf-8"))
        assert lock["locked_classical_geometry_pass"] is False
        assert (lock["strict_level"], lock["ratified_level"]) == ("L0", "L0")
        audit = json.loads((out_l0 / "locked_read_summary.json").read_text(encoding="utf-8"))["table1_slots"][
            "geom_strict_audit"]
        assert audit["rule2_om"] >= 0.5 and audit["rule2_im"] < 0.5
        panel = sorted(out_l0.rglob("fig3d_outcome_panel*.json"))
        assert panel, "fig3d_outcome_panel json is missing"
        assert json.loads(panel[0].read_text(encoding="utf-8"))["variant_selected"] == "L0"

        # ---- every written JSON file is strict RFC 8259: no NaN / Infinity literal anywhere
        def _reject_constant(token):
            raise ValueError(f"non-finite JSON literal: {token}")

        for root in (out, out_l0):
            json_files = sorted(root.rglob("*.json"))
            assert json_files, root.name
            for path in json_files:
                try:
                    json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_constant)
                except ValueError as exc:
                    raise AssertionError(f"{root.name}/{path.relative_to(root).as_posix()}: {exc}") from exc
    finally:
        shutil.rmtree(base, ignore_errors=True)


# ---------------------------------------------------------------- M4 R2 regression tests (staged block)
# Staged fragment: meant to be appended right after m4_r2_tests_block.py inside tests/test_1_19_rd.py. It defines
# three tests and no helper; every name it uses is already in scope there (REPO, S, ledger, freeze, locked_eval,
# M4_CLI, PRIVATE_WORDS, the _p2_* helpers, _has_all_23_frozen_files, _p2_geometry and the standard library).


# ---------------------------------------------------------------- R2-1. pinned 23-file inventory (MF-01, MN-02)
@pytest.mark.m4
def test_m4_r2_frozen_23_inventory_and_canonical_paths():
    base = Path(tempfile.mkdtemp(prefix="tb119_m4_r2_"))
    try:
        # ---- unit: verify_frozen_code_hashes against a tiny three-file root
        root = base / "mini_repo"
        expected = ("src/pkg/a.py", "src/pkg/b.py", "c.txt")
        for i, rel in enumerate(expected):
            path = root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"content {i}\n", encoding="utf-8")
        (root / "extra.py").write_text("extra\n", encoding="utf-8")
        good = {rel: _p2_sha(root / rel) for rel in expected}

        res = locked_eval.verify_frozen_code_hashes({"code_hashes": dict(good)}, root, expected_paths=expected)
        assert res["ok"] is True and res["n_checked"] == 3 and res["n_expected"] == 3, res
        assert res["missing_from_bundle"] == [] and res["extra_in_bundle"] == [], res

        dropped = {k: v for k, v in good.items() if k != "c.txt"}
        res = locked_eval.verify_frozen_code_hashes({"code_hashes": dropped}, root, expected_paths=expected)
        assert res["ok"] is False and "c.txt" in res["missing_from_bundle"], res

        swapped = dict(dropped, **{"extra.py": _p2_sha(root / "extra.py")})
        res = locked_eval.verify_frozen_code_hashes({"code_hashes": swapped}, root, expected_paths=expected)
        assert res["ok"] is False and "extra.py" in res["extra_in_bundle"], res
        assert "c.txt" in res["missing_from_bundle"], res

        for canonical, spelled in (("src/pkg/a.py", "src//pkg/a.py"), ("c.txt", "./c.txt")):
            odd = {k: v for k, v in good.items() if k != canonical}
            odd[spelled] = good[canonical]
            res = locked_eval.verify_frozen_code_hashes({"code_hashes": odd}, root, expected_paths=expected)
            assert res["ok"] is False, (spelled, res)
            assert spelled in res["missing"] and canonical in res["missing_from_bundle"], (spelled, res)
            # the non-canonical spelling is refused even without a pinned inventory
            assert locked_eval.verify_frozen_code_hashes({"code_hashes": odd}, root)["ok"] is False, spelled

        # ---- command line: a bundle that pins 22 of the 23 files is refused before anything is consumed
        if _has_all_23_frozen_files():
            ledger_path = base / "ledger.json"
            ledger_sha = _p2_ledger(ledger_path)
            hashes = _p2_code_hashes()
            assert len(hashes) == 23
            del hashes[sorted(hashes)[0]]
            bundle = _p2_frozen_bundle(ledger_sha, code_hashes=hashes)
            assert len(bundle["code_hashes"]) == 22
            bundle_path = base / "bundle.json"
            bundle_path.write_text(json.dumps(bundle, sort_keys=True), encoding="utf-8")
            data = base / "data"
            flat = {"dmin": -500.0, "dmax": 500.0, "dmean": 0.0}
            _p2_write_index(data, {"t1": dict(flat), "t2": dict(flat)})
            _p2_write_placeholder_tiles(data)
            gate = base / "gate_state.json"
            before = _p2_gate_state(gate, str(bundle.get("bundle_sha256") or "0" * 64), ledger_sha)
            out = base / "out_22"
            run = _p2_run(base, data, bundle_path, ledger_path, gate, out)
            assert run.returncode == 2, (run.returncode, run.stderr[-2000:])
            assert "REFUSED:" in run.stderr, run.stderr[-2000:]
            assert not out.exists()
            assert gate.read_bytes() == before
            assert not _p2_lock_of(gate).exists()
    finally:
        shutil.rmtree(base, ignore_errors=True)


# ---------------------------------------------------------------- R2-2. gate, storage and failure record
@pytest.mark.m4
def test_m4_r2_gate_symlink_ledger_storage_and_failure_record():
    # MF-02, MF-03, MF-12-01, SF-01, MN-01, MN-03
    if not _has_all_23_frozen_files():
        pytest.skip("requires full dev checkout with 23 frozen M3 files")
    base = Path(tempfile.mkdtemp(prefix="tb119_m4_r2_"))
    ro_parent = base / "ro_parent"
    try:
        ledger_path = base / "ledger.json"
        ledger_sha = _p2_ledger(ledger_path)
        bundle = _p2_frozen_bundle(ledger_sha)
        sha = bundle["bundle_sha256"]
        bundle_path = base / "bundle.json"
        bundle_path.write_text(json.dumps(bundle, sort_keys=True), encoding="utf-8")
        data = base / "data"
        flat = {"dmin": -500.0, "dmax": 500.0, "dmean": 0.0}
        _p2_write_index(data, {"t1": dict(flat), "t2": dict(flat)})
        _p2_write_placeholder_tiles(data)
        for m in sorted(S.LOCKED_IDS):                      # canonical per-map tile paths, all regular files
            for t in ("t1", "t2"):
                assert _p2_tile_path(data, m, t).is_file() and not _p2_tile_path(data, m, t).is_symlink()
        metadata = (data / _p2_geometry.INDEX_FILES["metadata"]).read_text(encoding="utf-8")
        assert f"raw/uldm_tiles/{sorted(S.LOCKED_IDS)[0]}/shared_t1.mrc" in metadata

        gate = base / "gate_state.json"
        before = _p2_gate_state(gate, sha, ledger_sha)

        def real_locks():
            return sorted(p.name for p in base.rglob("*.lock") if not p.is_symlink())

        def refused(name, *, gate_arg=None, gate_bytes=None, out=None, seed="119", extra=()):
            gate_arg = gate if gate_arg is None else gate_arg
            out = base / f"out_{name}" if out is None else out
            run = _p2_run(base, data, bundle_path, ledger_path, gate_arg, out, seed=seed, extra=extra)
            assert run.returncode == 2, (name, run.returncode, run.stderr[-2000:])
            assert "REFUSED:" in run.stderr, (name, run.stderr[-2000:])
            assert not os.path.lexists(out), name
            assert gate.read_bytes() == before, name
            if gate_bytes is not None:
                assert Path(gate_arg).read_bytes() == gate_bytes, name
            assert "G4_LOCKED_READ" not in Path(gate_arg).read_text(encoding="utf-8"), name
            assert real_locks() == [], (name, real_locks())                        # MN-03: no lock file is created
            return run

        # (a) --gate-state is a symbolic link to the real gate file
        gate_link = base / "gate_link.json"
        os.symlink(gate, gate_link)
        refused("gate_symlink", gate_arg=gate_link)
        assert gate_link.is_symlink() and not os.path.lexists(_p2_lock_of(gate_link))

        # (b) the lock file beside --gate-state is a symbolic link
        gate_b = base / "gate_locklink.json"
        gate_b_bytes = _p2_gate_state(gate_b, sha, ledger_sha)
        dummy = base / "dummy_lock_target"
        dummy.write_bytes(b"dummy")
        os.symlink(dummy, _p2_lock_of(gate_b))
        refused("lock_symlink", gate_arg=gate_b, gate_bytes=gate_b_bytes)
        assert _p2_lock_of(gate_b).is_symlink() and dummy.read_bytes() == b"dummy"
        os.unlink(_p2_lock_of(gate_b))

        # (c) G3_FROZEN pins another ledger digest than the ledger that is passed
        gate_c = base / "gate_other_ledger.json"
        other = "b" * 64
        assert other != ledger_sha
        gate_c_bytes = _p2_gate_state(gate_c, sha, other)
        run = refused("ledger_mismatch", gate_arg=gate_c, gate_bytes=gate_c_bytes)
        assert "final_ledger_sha256" in run.stderr, run.stderr[-2000:]

        # (d) negative seed
        refused("seed_negative", seed="-1")

        # (e) --out below an existing regular file
        plain = base / "plain_file"
        plain.write_bytes(b"plain")
        refused("out_below_file", out=plain / "sub")
        assert plain.read_bytes() == b"plain"

        # (f) malformed map_medians in --tune-morph-summary (a boolean is not a number)
        bad_summary = base / "tune_morph_bad.json"
        bad_summary.write_text(json.dumps({"map_medians": {"m1": {"media": "r2a", "d_peri_nm": True, "H_d": 1.0}}}),
                               encoding="utf-8")
        refused("bad_map_medians", extra=("--tune-morph-summary", str(bad_summary)))

        # (g) unknown command-line flag
        refused("unknown_flag", extra=("--no-such-flag",))

        # (h) check 8b: the parent of --out is read-only, so the storage probe fails before the gate is consumed
        ro_parent.mkdir()
        ro_parent.chmod(0o555)
        if not os.access(ro_parent, os.W_OK):               # a privileged user ignores the mode bits
            out = ro_parent / "sub_out"
            run = _p2_run(base, data, bundle_path, ledger_path, gate, out)
            assert run.returncode == 2, (run.returncode, run.stderr[-2000:])
            assert "REFUSED:" in run.stderr, run.stderr[-2000:]
            assert not out.exists()
            assert "G4_LOCKED_READ" not in gate.read_text(encoding="utf-8")
            assert gate.read_bytes() == before
            assert list(ro_parent.iterdir()) == []
        os.chmod(ro_parent, 0o755)
        assert real_locks() == [], real_locks()

        # (i) MF-R2-01: an --out name holding a banned term is refused before the gate can be consumed
        banned_out = base / "thickness"
        run = refused("banned_out_name", out=banned_out)
        assert run.returncode == 2 and "REFUSED:" in run.stderr, (run.returncode, run.stderr[-2000:])
        assert not banned_out.exists()
        assert gate.read_bytes() == before
        assert "G4_LOCKED_READ" not in gate.read_text(encoding="utf-8")

        # ---- unit: the single-use key is consumed once and cannot be consumed again
        gate_u = base / "gate_unit.json"
        _p2_gate_state(gate_u, sha, ledger_sha)
        payload = {"bundle_sha256": sha, "final_ledger_sha256": ledger_sha, "out_name": "out_unit", "seed": 119}
        record = locked_eval.consume_g4_locked_read_atomic(gate_u, bundle_sha=sha, ledger_sha=ledger_sha,
                                                           payload=payload)
        assert record == payload
        state = json.loads(gate_u.read_text(encoding="utf-8"))
        assert state["G4_LOCKED_READ"] == payload and state["G3_FROZEN"]["frozen_bundle_sha256"] == sha
        # ledger._file_lock keeps its flock sidecar after release (it is not deleted): it must be a plain file
        lock_u = _p2_lock_of(gate_u)
        assert not lock_u.is_symlink() and (not lock_u.exists() or lock_u.is_file())
        assert sorted(p.name for p in base.iterdir() if p.name.startswith(gate_u.name)) in (
            [gate_u.name], [gate_u.name, lock_u.name])                             # no temporary file is left
        consumed = gate_u.read_bytes()
        with pytest.raises(ledger.GateViolationError):
            locked_eval.consume_g4_locked_read_atomic(gate_u, bundle_sha=sha, ledger_sha=ledger_sha, payload=payload)
        assert gate_u.read_bytes() == consumed
        with pytest.raises(ledger.GateViolationError):
            locked_eval.preflight_gate_state_readonly(gate_u, bundle_sha=sha, ledger_sha=ledger_sha)

        # ---- MF-12-01: a failure after the gate step leaves a clean, strict-JSON failure record
        dirty = "nexit" + "ia"
        message_parts = ["boom from /private", "/sub/", "nexit", "ia_item"]
        driver = base / "driver_fail.py"
        driver.write_text("\n".join([
            "import sys",
            f"sys.path.insert(0, {str(REPO / 'src')!r})",
            f"sys.path.insert(0, {str(REPO / 'scripts')!r})",
            "import tb_1_19_evaluate_locked as cli",
            "from mic_agent.tilebac_1_19 import locked_runner",
            f"PARTS = {message_parts!r}",
            "def boom(*args, **kwargs):",
            "    raise RuntimeError(''.join(PARTS) + ' ' + PARTS[2] + PARTS[3])",
            "assert cli.locked_runner is locked_runner",
            "locked_runner.evaluate_partition = boom",
            "sys.exit(cli.main(sys.argv[1:]))", ""]), encoding="utf-8")
        gate_f = base / "gate_failure.json"
        _p2_gate_state(gate_f, sha, ledger_sha)
        out = base / "out_failure"
        run = _p2_run(base, data, bundle_path, ledger_path, gate_f, out, script=driver)
        assert run.returncode == 1, (run.returncode, run.stderr[-4000:])
        assert "G4_LOCKED_READ has been consumed and is not reopened" in run.stderr, run.stderr[-4000:]
        record_path = out / "m4_failure_record.json"
        assert record_path.is_file()
        text = record_path.read_text(encoding="utf-8")

        def no_constant(token):
            raise ValueError(f"not RFC 8259 JSON: {token}")

        failure = json.loads(text, parse_constant=no_constant)
        assert failure["gate_consumed"] is True and failure["gate_reopened"] is False
        assert failure["mode"] == "LOCKED_DEV_ONCE"
        assert "summary withheld by the hygiene self-check" in failure["summary"], failure["summary"]
        assert dirty not in text and "/private" not in text and str(base) not in text
        if hasattr(PRIVATE_WORDS, "search"):
            assert PRIVATE_WORDS.search(text) is None
        else:
            assert [w for w in PRIVATE_WORDS if w in text] == []
        assert "G4_LOCKED_READ" in json.loads(gate_f.read_text(encoding="utf-8"))
        assert sorted(p.name for p in out.iterdir()) == ["m4_failure_record.json"]
        # the consumed key is not reusable: a second run is refused and leaves the failure record alone
        again = _p2_run(base, data, bundle_path, ledger_path, gate_f, base / "out_failure_again")
        assert again.returncode == 2 and "REFUSED:" in again.stderr, (again.returncode, again.stderr[-2000:])
        assert not (base / "out_failure_again").exists() and record_path.read_text(encoding="utf-8") == text

        # ---- MF-R2-02: the failure-record writer replaces atomically, syncs the folder and leaves no .tmp
        import subprocess as _sp
        import sys as _sys
        atomic_dir = base / "atomic_dir"
        atomic_dir.mkdir()
        driver_atomic = base / "driver_atomic.py"
        driver_atomic.write_text("\n".join([
            "import os, stat, sys",
            "from pathlib import Path",
            f"sys.path.insert(0, {str(REPO / 'src')!r})",
            f"sys.path.insert(0, {str(REPO / 'scripts')!r})",
            "import tb_1_19_evaluate_locked as cli",
            "target = Path(sys.argv[1]) / 'record.json'",
            "synced = []",
            "real_fsync = os.fsync",
            "def spy(fd):",
            "    synced.append(stat.S_ISDIR(os.fstat(fd).st_mode))",
            "    return real_fsync(fd)",
            "os.fsync = spy",
            "cli._atomic_write_text(target, 'first')",
            "cli._atomic_write_text(target, 'second')",
            "os.fsync = real_fsync",
            "assert target.read_text(encoding='utf-8') == 'second'",
            "assert sorted(p.name for p in target.parent.iterdir()) == ['record.json']",
            "assert synced == [False, True, False, True], synced    # per write: the file, then its folder",
            "try:",
            "    cli._atomic_write_text(target / 'below_a_file.json', 'x')",
            "except OSError:",
            "    pass",
            "else:",
            "    raise AssertionError('a write below a regular file must raise')",
            "assert target.read_text(encoding='utf-8') == 'second'",
            "assert sorted(p.name for p in target.parent.iterdir()) == ['record.json']",
            "print('ATOMIC_OK')", ""]), encoding="utf-8")
        atomic = _sp.run([_sys.executable, str(driver_atomic), str(atomic_dir)], capture_output=True, text=True,
                         timeout=300)
        assert atomic.returncode == 0 and "ATOMIC_OK" in atomic.stdout, (atomic.returncode, atomic.stderr[-2000:])
        assert sorted(p.name for p in atomic_dir.iterdir()) == ["record.json"]
        assert list(base.rglob("*.tmp")) == []
    finally:
        if os.path.lexists(ro_parent):
            os.chmod(ro_parent, 0o755)
        shutil.rmtree(base, ignore_errors=True)


# ---------------------------------------------------------------- R2-3. index completeness, runner and lint
@pytest.mark.m4
def test_m4_r2_isolation_completeness_runner_and_lint():
    # MF-04, MF-05, MF-07, SF-04, SF-06
    import csv as _csv
    from mic_agent.tilebac_1_19 import locked_outputs, locked_runner

    base = Path(tempfile.mkdtemp(prefix="tb119_m4_r2_"))
    try:
        locked = sorted(S.LOCKED_IDS)
        assert len(locked) == 6
        first, last = locked[0], locked[-1]
        tune_id, sealed_id = sorted(S.TUNE_IDS)[0], sorted(S.SEALED_IDS)[0]
        flat = {"dmin": -500.0, "dmax": 500.0, "dmean": 0.0}

        def edit_csv(root, key, change):
            path = root / _p2_geometry.INDEX_FILES[key]
            with open(path, "r", encoding="utf-8", newline="") as handle:
                reader = _csv.DictReader(handle)
                columns, rows = list(reader.fieldnames), list(reader)
            rows = change(rows)
            with open(path, "w", encoding="utf-8", newline="") as handle:
                writer = _csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)

        def set_rel(rel):
            def change(rows):
                hit = [r for r in rows if r["searchmap_id"] == first and r["kind"] == "tile" and r["tile_stem"] == "t1"]
                assert len(hit) == 1
                hit[0]["mrc_rel"] = rel
                return rows
            return change

        def set_overlap(**fields):
            def change(rows):
                hit = [r for r in rows if r["searchmap_id"] == first]
                assert len(hit) == 1
                hit[0].update(fields)
                return rows
            return change

        def symlink_tile(root):
            tile = _p2_tile_path(root, first, "t1")
            target = root / "raw" / "plain_target.mrc"
            target.write_bytes(b"x")
            os.unlink(tile)
            os.symlink(target, tile)
            assert tile.is_symlink()

        variants = {
            "control": lambda root: None,
            "symlinked_tile": symlink_tile,
            "rel_without_searchmap": lambda root: edit_csv(root, "metadata", set_rel("raw/uldm_tiles/shared_t1.mrc")),
            "rel_names_tune_map": lambda root: edit_csv(
                root, "metadata", set_rel(f"raw/uldm_tiles/{first}/{tune_id}_t1.mrc")),
            "rel_names_sealed_map": lambda root: edit_csv(
                root, "metadata", set_rel(f"raw/uldm_tiles/{first}/{sealed_id}_t1.mrc")),
            "metadata_lacks_one_map": lambda root: edit_csv(
                root, "metadata", lambda rows: [r for r in rows if r["searchmap_id"] != last]),
            "overlap_names_absent_tile": lambda root: edit_csv(
                root, "overlaps", set_overlap(tile_b="t9", later_tile="t9")),
            "overlap_self_pair": lambda root: edit_csv(
                root, "overlaps", set_overlap(tile_a="t1", tile_b="t1", earlier_tile="t1", later_tile="t1")),
        }
        roots = {}
        for name, mutate in variants.items():
            root = base / f"data_{name}"
            _p2_write_index(root, {"t1": dict(flat), "t2": dict(flat)})
            _p2_write_placeholder_tiles(root)
            mutate(root)
            roots[name] = str(root)

        # LockedDevIndex needs the firewall mode, which is never installed in the pytest process: use a child.
        driver = base / "driver_index.py"
        driver.write_text("\n".join([
            "import json, sys",
            f"sys.path.insert(0, {str(REPO / 'src')!r})",
            "from mic_agent.tilebac_1_19 import isolation, locked_eval",
            f"isolation.install_audit_hook('LOCKED_DEV_ONCE', repo_root={str(REPO)!r})",
            "roots = json.loads(sys.argv[1])",
            "out = {}",
            "for name in sorted(roots):",
            "    try:",
            "        index = locked_eval.LockedDevIndex(roots[name])",
            "        index.verify_tile_files()",
            "        pairs = locked_eval.load_locked_overlaps(index)",
            "        out[name] = {'ok': True, 'n_maps': len(index.maps), 'n_pairs': len(pairs)}",
            "    except BaseException as exc:",
            "        out[name] = {'ok': False, 'type': type(exc).__name__,",
            "                     'permission_error': isinstance(exc, PermissionError)}",
            "print('RESULT ' + json.dumps(out, sort_keys=True))", ""]), encoding="utf-8")
        env = {k: os.environ[k] for k in ("PATH", "LANG", "LD_LIBRARY_PATH", "VIRTUAL_ENV", "TMPDIR")
               if k in os.environ}
        env.update(PYTHONPATH=str(REPO / "src"), PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="0")
        run = subprocess.run([sys.executable, str(driver), json.dumps(roots)], cwd=str(base), env=env,
                             capture_output=True, text=True, timeout=600)
        assert run.returncode == 0, run.stderr[-4000:]
        lines = [line for line in run.stdout.splitlines() if line.startswith("RESULT ")]
        assert len(lines) == 1, run.stdout[-2000:]
        results = json.loads(lines[0][len("RESULT "):])
        assert set(results) == set(variants)
        assert results["control"] == {"ok": True, "n_maps": 6, "n_pairs": 6}, results["control"]
        for name in variants:
            if name != "control":
                assert results[name]["ok"] is False, (name, results[name])
                assert results[name]["permission_error"] is True, (name, results[name])

        # ---- s0_summary: an expected map without any cell stays in per_map (no silent denominator loss)
        def curve(y):
            xy = [[100.0 + i, y] for i in range(10)]
            return {"pred": [list(p) for p in xy], "ref": [list(p) for p in xy], "sep": [16.0] * 10}

        cells = [{"map": m, "s0": {"OM": curve(100.0), "IM": curve(116.0)}} for m in locked[:5]]
        summary = locked_runner.s0_summary(cells, maps=locked)
        assert sorted(summary["per_map"]) == locked
        assert summary["per_map"][last]["zero_eligible"] is True
        assert summary["per_map"][last]["has_cells"] is False
        assert summary["per_map"][last]["pooled"]["n_eligible_rows"] == 0
        for m in locked[:5]:
            assert summary["per_map"][m]["zero_eligible"] is False and summary["per_map"][m]["has_cells"] is True
            assert summary["per_map"][m]["pooled"]["n_eligible_rows"] == 20
        assert summary["expected_maps"] == locked and summary["missing_maps"] == [last]
        assert summary["zero_eligible_maps"] == [last] and summary["maps_with_cells"] == locked[:5]
        assert summary["pooled"]["metrics"]["n_eligible_rows"] == 100              # pooled values ignore ``maps``
        assert last not in locked_runner.s0_summary(cells)["per_map"]              # the old silent omission

        # ---- cell_units: both weighted means of a biomarker pair use one shared finite mask (T and F)
        def arc_unit(n_rows, d_t, d_f):
            return {"map": first, "cell": "cell00", "n_rows": n_rows, "region_T": "body", "region_F": "body",
                    "d_peri_T": d_t, "d_peri_F": d_f, "H_d_T": 1.0, "H_d_F": 1.0, "kappa_T": 0.01, "kappa_F": 0.01}

        units = locked_runner.cell_units([arc_unit(10, 30.0, float("nan")), arc_unit(10, 40.0, 42.0)])
        assert len(units) == 1
        unit = units[0]
        assert (unit["map"], unit["cell"], unit["n_rows"]) == (first, "cell00", 20)
        assert (unit["d_peri_T"], unit["d_peri_F"]) == (40.0, 42.0), unit        # not (35.0, 42.0)
        assert (unit["H_d_T"], unit["H_d_F"]) == (1.0, 1.0)
        nan_only = locked_runner.cell_units([arc_unit(10, 30.0, float("nan"))])[0]
        assert np.isnan(nan_only["d_peri_T"]) and np.isnan(nan_only["d_peri_F"])

        # ---- rule 3: PASS anywhere inside a d_peri entry is detected, and the status is scrubbed
        node = {"tiers": [{"biomarkers": {"d_peri": {"status": "PASS", "mae_nm": 1.5}, "H_d": {"status": "PASS"}},
                           "statuses": {"d_peri": "PASS", "H_d": "PASS"},
                           "g3_morphometry_pass": True, "l2_morphometry_pass": True}]}
        assert locked_outputs._d_peri_pass_hits(node) == 2
        assert locked_runner.sanitize_d_peri(node) == 2
        tier = node["tiers"][0]
        assert tier["biomarkers"]["d_peri"]["status"] == "UNRESOLVED"
        assert tier["biomarkers"]["d_peri"]["mae_nm"] == 1.5                       # every other field is kept
        assert tier["biomarkers"]["d_peri"]["suppressed_under_rule3"] is True
        assert tier["statuses"] == {"d_peri": "UNRESOLVED", "H_d": "PASS"}
        assert tier["biomarkers"]["H_d"] == {"status": "PASS"}
        assert tier["g3_morphometry_pass"] is False and tier["l2_morphometry_pass"] is False
        assert locked_outputs._d_peri_pass_hits(node) == 0
        assert locked_runner.sanitize_d_peri(node) == 0
        assert "PASS" not in json.dumps([tier["biomarkers"]["d_peri"], tier["statuses"]["d_peri"]])
        # a PASS stored in a field other than the status is still a hit of the output check
        assert locked_outputs._d_peri_pass_hits({"x": [{"d_peri": {"status": "UNRESOLVED", "verdict": "PASS"}}]}) == 1
        assert locked_outputs._d_peri_pass_hits({"d_peri": {"status": "UNRESOLVED"}, "H_d": {"status": "PASS"}}) == 0

        # ---- MF-R2-03: a flat d_peri / d_peri_status PASS is detected and scrubbed by both checks
        for flat_key in ("d_peri", "d_peri_status"):
            flat_unit = {flat_key: "PASS", "H_d_status": "PASS", "g3_morphometry_pass": True,
                         "l2_morphometry_pass": True}
            assert locked_outputs._d_peri_pass_hits(flat_unit) == 1, flat_key
            assert locked_outputs._d_peri_pass_hits(locked_outputs._sanitized(flat_unit)) == 0, flat_key
            assert locked_runner.sanitize_d_peri(flat_unit) == 1, flat_key
            assert flat_unit == {flat_key: "UNRESOLVED", "H_d_status": "PASS", "g3_morphometry_pass": False,
                                 "l2_morphometry_pass": False}, flat_unit
            assert locked_outputs._d_peri_pass_hits(flat_unit) == 0 and locked_runner.sanitize_d_peri(flat_unit) == 0
        nested = {"x": [{"d_peri_status": "PASS"}]}
        assert locked_outputs._d_peri_pass_hits(nested) == 1
        forced = {"x": [{"d_peri_status": "PASS"}], "y": {"d_peri": "PASS"}}
        locked_outputs._force_unresolved(forced)
        assert forced == {"x": [{"d_peri_status": "UNRESOLVED"}], "y": {"d_peri": "UNRESOLVED"}}
        assert locked_runner.sanitize_d_peri(nested) == 1
        assert nested == {"x": [{"d_peri_status": "UNRESOLVED"}]}
        assert locked_outputs._d_peri_pass_hits(nested) == 0
        # a flat PASS inside ``biomarkers`` still fails the unit that holds it
        flat_bio = {"biomarkers": {"d_peri": "PASS", "H_d": "PASS"}, "g3_morphometry_pass": True}
        assert locked_runner.sanitize_d_peri(flat_bio) == 1
        assert flat_bio == {"biomarkers": {"d_peri": "UNRESOLVED", "H_d": "PASS"}, "g3_morphometry_pass": False}
        # unrelated biomarkers are neither counted nor rewritten
        other = {"H_d": {"status": "PASS"}, "H_d_status": "PASS", "statuses": {"H_d": "PASS"},
                 "g3_morphometry_pass": True, "l2_morphometry_pass": True}
        kept = json.loads(json.dumps(other))
        assert locked_outputs._d_peri_pass_hits(other) == 0
        assert locked_runner.sanitize_d_peri(other) == 0 and other == kept
        locked_outputs._force_unresolved(other)
        assert other == kept

        # ---- lint: a clone without the lint script reports "unavailable", never a pass
        clone = base / "clean_clone"
        clone.mkdir()
        notes = clone / "notes.md"
        notes.write_text("# notes\n", encoding="utf-8")
        assert not (clone / "scripts" / "claim_lint_1_19.py").exists()
        lint = locked_outputs._run_lint(clone, notes)
        assert lint["status"] == "unavailable_clean_clone"
        assert lint["ok"] is False and lint["lint_available"] is False and lint["executed"] is False
    finally:
        shutil.rmtree(base, ignore_errors=True)


# ====================================================================== RD19-M5: replay, dashboard, release manifest
M5_MAX_BYTES = 20_000_000
M5_MAX_FILE_BYTES = 10_485_760                         # 10 MiB per listed file
M5_M4_DIR = "2026-12-16-1-19-rd-m4-locked"
M5_M3_DIR = "2026-12-16-1-19-rd-m3-freeze-v4"
M5_M5_DIR = "2026-12-16-1-19-rd-m5-export-dryrun"
M5_CROP_NAMES = ("A1", "A2", "A5", "lateral", "polar")
M5_EXCLUDED = ("tb_1_19_m0", "m0/NOTES.md", "dec42_authorization.json", "g0_verdict.json", "tracks-r1-s10",
               "tracks-r1-s11", "m4-locked/figures_data/fig3a_cell_overlay.json",
               "m4-locked/figures_data/fig1e_atlas_exemplars.json", "m4-locked/locked_display_crops.json",
               "claim_lint_1_19.py", "pilot_1_19",
               # MF-01: the raw M3 freeze files that carry the verbatim directive, a team-role word or runs/ paths
               "m3-freeze-v4/NOTES.md", "m3-freeze-v4/frozen_bundle.json", "m3-freeze-v4/run_record.json",
               "m3-freeze-v4/figures_data/fig3d_outcome_panel.json")
M5_PROVENANCE = "portable_provenance.json"
M5_SANITIZED = ("frozen_bundle_m3_public.json", "fig3d_outcome_panel_m3_public.json")
M5_DIRECTIVE_KEY = "user_verbatim_" "directive"
M5_LEAK_TEXT = ("Fix claude" "_router", "go ahead with all " "of your", "member" "2", "runs/" "1_19_rd")
M5_M4_LOCK_FILES = ("locked_read_summary.json", "g4_claim_lock.json", "predictions_sha256.json",
                    "q_eval_blind_manifest.json", "q_eval_commit.json")


def _m5_strict_json(text):
    """RFC 8259 only: no NaN or Infinity, no duplicate keys."""
    def unique(pairs):
        keys = [k for k, _ in pairs]
        assert len(set(keys)) == len(keys), "duplicate JSON key"
        return dict(pairs)

    def constant(token):
        raise AssertionError(f"non-finite JSON constant {token}")

    return json.loads(text, object_pairs_hook=unique, parse_constant=constant)


def _m5_load_script(name):
    import importlib.util
    path = REPO / "scripts" / f"{name}.py"
    if not path.is_file():
        pytest.skip(f"scripts/{name}.py is not in this checkout")
    spec = importlib.util.spec_from_file_location(f"_m5_{name}", path)
    module = importlib.util.module_from_spec(spec)
    was = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = was
    return module


def _m5_run_replay(*flags):
    import os
    script = REPO / "scripts" / "tb_1_19_replay.py"
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    return subprocess.run([sys.executable, str(script), *[str(f) for f in flags]], cwd=str(REPO), env=env,
                          capture_output=True, text=True, timeout=900)


def _m5_receipt(out, expect_dashboard):
    receipt = _m5_strict_json((out / "replay_receipt.json").read_text(encoding="utf-8"))
    assert receipt["ok"] is True and receipt["seed"] == 119
    assert receipt["synthetic_deterministic"] is True
    assert receipt["q_acquire_selected"] == 24
    assert re.fullmatch(r"[0-9a-f]{64}", receipt["q_acquire_digest"])
    aucs = receipt["synthetic_replay_aucs"]
    assert set(aucs) == {"24", "48", "96", "192"} and all(0.0 <= float(v) <= 1.0 for v in aucs.values())
    if expect_dashboard:
        assert receipt["dashboard_built"] is True
        page = out / "review.html"
        assert page.is_file() and 0 < page.stat().st_size < M5_MAX_BYTES
        assert receipt["dashboard_bytes"] == page.stat().st_size
    return receipt


def _m5_page_report(report):
    """(problems, good) out of whatever shape the page check returns."""
    if isinstance(report, dict) and "problems" in report:
        return report["problems"], report.get("good")
    if isinstance(report, (tuple, list)):
        problems = next((x for x in report if isinstance(x, dict)), None)
        good = next((x for x in report if isinstance(x, int) and not isinstance(x, bool)), None)
        return problems, good
    return getattr(report, "problems", None), getattr(report, "good", None)


@pytest.mark.m5
def test_m5_replay_cli_offline_determinism_and_error_handling():
    if not (REPO / "scripts" / "tb_1_19_replay.py").is_file():
        pytest.skip("scripts/tb_1_19_replay.py is not in this checkout")
    has_dashboard = (REPO / "scripts" / "tb_1_19_dashboard.py").is_file()
    base = Path(tempfile.mkdtemp(prefix="tb119_m5_"))
    try:
        empty = base / "empty_results"
        empty.mkdir()

        # mode A: an explicit, existing and empty results root -> nothing committed to verify, replay still passes
        receipts = []
        for name in ("out1", "out2"):
            done = _m5_run_replay("--seed", 119, "--out", base / name, "--results-root", empty)
            assert done.returncode == 0, done.stderr[-2000:]
            receipt = _m5_receipt(base / name, has_dashboard)
            assert receipt["committed_results_present"] is False
            assert receipt["mode"] == "synthetic_only_unverified"
            assert receipt["portable_provenance_verified"] is False
            assert receipt["verified_sanitized_derivatives"] == 0 and receipt["verified_m4_lock_files"] == 0
            receipts.append(receipt)
        assert receipts[0]["q_acquire_digest"] == receipts[1]["q_acquire_digest"]
        assert receipts[0]["synthetic_replay_aucs"] == receipts[1]["synthetic_replay_aucs"]

        # --synthetic-only on the default checkout: the committed results are skipped, and the receipt says so
        done = _m5_run_replay("--seed", 119, "--out", base / "out_syn", "--synthetic-only", "--skip-dashboard")
        assert done.returncode == 0, done.stderr[-2000:]
        syn = _m5_receipt(base / "out_syn", False)
        assert syn["mode"] == "synthetic_only_unverified"
        assert syn["committed_results_present"] is False and syn["committed_results_verified"] is False
        assert syn["portable_provenance_verified"] is False
        assert syn["q_acquire_digest"] == receipts[0]["q_acquire_digest"]

        # mode B: the default results root. The provenance record and the committed results are required
        # (MF-02): this never passes with portable_provenance_verified false.
        results = REPO / "bench" / "results"
        assert (results / M5_M5_DIR / M5_PROVENANCE).is_file()
        done = _m5_run_replay("--seed", 119, "--out", base / "out3")
        assert done.returncode == 0, done.stderr[-2000:]
        full = _m5_receipt(base / "out3", has_dashboard)
        assert full["committed_results_present"] is True and full["committed_results_verified"] is True
        assert full["q_acquire_digest"] == receipts[0]["q_acquire_digest"]
        assert full["synthetic_replay_aucs"] == receipts[0]["synthetic_replay_aucs"]
        assert full["portable_provenance_verified"] is True
        assert full["mode"] == "verified_committed_provenance"
        assert full["verified_sanitized_derivatives"] == 2
        assert full["verified_m4_lock_files"] in (5, 6)
        assert full["verified_m4_lock_files"] == (6 if (results / M5_M3_DIR / "frozen_bundle.json").is_file() else 5)
        assert full["verified_frozen_unchanged"] == 22
        assert full["verified_m5_refactored"] == 1
        assert full["verified_execution_layer"] == 5
        assert full["verified_governance_files"] == 2
        assert full["sealed_test_touched"] is False

        # bad arguments -> exit code 2 and no receipt
        bad_seed = _m5_run_replay("--seed", -1, "--out", base / "bad1", "--results-root", empty)
        assert bad_seed.returncode == 2
        assert not (base / "bad1" / "replay_receipt.json").exists()
        bad_root = _m5_run_replay("--seed", 119, "--out", base / "bad2", "--results-root", base / "absent_results")
        assert bad_root.returncode == 2
        assert not (base / "bad2" / "replay_receipt.json").exists()
    finally:
        shutil.rmtree(base, ignore_errors=True)


def _m5_tree_sources():
    """Bytes of the compact committed files a replay needs, keyed by path under the results root."""
    results = REPO / "bench" / "results"
    names = [(M5_M4_DIR, name) for name in (*M5_M4_LOCK_FILES, "run_record.json", "NOTES.md")]
    names += [(M5_M5_DIR, name) for name in (M5_PROVENANCE, "gpu_budget_ledger_public.json",
                                             "ratification_public.json", *M5_SANITIZED)]
    return {f"{folder}/{name}": (results / folder / name).read_bytes() for folder, name in names}


def _m5_sha(data):
    return hashlib.sha256(data).hexdigest()


@pytest.mark.m5
def test_m5_provenance_and_summary_fail_closed_adversarial(tmp_path):
    """MF-01..MF-03: on a minimal results tree, in the development topology (raw frozen bundle present) and in the
    public-clone topology (raw bundle absent), the untouched tree passes and every tamper fails closed."""
    results = REPO / "bench" / "results"
    if not (results / M5_M4_DIR / "locked_read_summary.json").is_file():
        pytest.skip("the compact M4 locked-read files are not in this checkout")
    replay = _m5_load_script("tb_1_19_replay")
    mods = replay._import_package(REPO)
    sources = _m5_tree_sources()
    raw_bundle = results / M5_M3_DIR / "frozen_bundle.json"
    topologies = [("public", None)] + ([("dev", raw_bundle.read_bytes())] if raw_bundle.is_file() else [])
    prov_rel, summary_rel = f"{M5_M5_DIR}/{M5_PROVENANCE}", f"{M5_M4_DIR}/locked_read_summary.json"
    lock_rel, bundle_rel = f"{M5_M4_DIR}/g4_claim_lock.json", f"{M5_M5_DIR}/{M5_SANITIZED[0]}"
    counter = itertools.count()

    def build(raw, edit=None):
        files = dict(sources)
        if raw is not None:
            files[f"{M5_M3_DIR}/frozen_bundle.json"] = raw
        if edit is not None:
            edit(files)
        root = tmp_path / f"tree{next(counter)}" / "bench" / "results"
        for rel, data in files.items():
            target = root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        return root

    def verify(root):
        provenance = replay.check_portable_provenance(root, REPO, explicit_root=True)   # the order main() uses
        committed = replay.check_committed_results(root, mods)
        return provenance, committed

    def on_prov(change):
        def edit(files):
            prov = json.loads(files[prov_rel])
            change(prov)
            files[prov_rel] = (json.dumps(prov, indent=2) + "\n").encode("utf-8")
        return edit

    def drop(*keys):
        def change(prov):
            node = prov
            for key in keys[:-1]:
                node = node[key]
            del node[keys[-1]]
        return on_prov(change)

    def put(value, *keys):
        def change(prov):
            node = prov
            for key in keys[:-1]:
                node = node[key]
            node[keys[-1]] = value
        return on_prov(change)

    def remove(rel):
        return lambda files: files.pop(rel)

    def swap(rel, old, new):
        def edit(files):
            assert files[rel].count(old) >= 1, (rel, old)
            files[rel] = files[rel].replace(old, new, 1)
        return edit

    def rehashed(rel, key, change):
        """Change a sanitized derivative and re-register its digest, so only the content checks can catch it."""
        def edit(files):
            doc = json.loads(files[rel])
            change(doc)
            files[rel] = (json.dumps(doc, indent=2) + "\n").encode("utf-8")
            on_prov(lambda prov: prov["sanitized_public_derivatives"][key].__setitem__(
                "public_sha256", _m5_sha(files[rel])))(files)
        return edit

    def ratification(doc):
        return doc["g4_level_derivation"]["human_ratification"]

    excluded = "m4_excluded_oversize_or_crop_files"
    crops_key = f"bench/results/{M5_M4_DIR}/locked_display_crops.json"
    tampers = [
        ("01 provenance record missing", remove(prov_rel), "is missing"),
        ("02a m4_anchor_commit removed", drop("m4_anchor_commit"), "m4_anchor_commit"),
        ("02b m4_anchor_commit wrong", put("0000000", "m4_anchor_commit"), "m4_anchor_commit"),
        ("02c m3_freeze_commit wrong", put("4d57361", "m3_freeze_commit"), "m3_freeze_commit"),
        ("03a private ratification digest removed",
         drop("portable_governance_files", "ratification_original_private_sha256"), "ratification_original_private"),
        ("03b private ratification digest differs from the public receipt",
         put("0" * 64, "portable_governance_files", "ratification_original_private_sha256"),
         "original_private_receipt_sha256"),
        ("04 predictions digest removed", drop("m4_lock_digests", "predictions_sha256.json", "predictions_sha256"),
         "predictions_sha256"),
        ("05a excluded-file section removed", drop(excluded), excluded),
        ("05b excluded-file entry removed", drop(excluded, crops_key), excluded),
        ("05c excluded-file size not an integer", put("4538717", excluded, crops_key, "size_bytes"), "size_bytes"),
        ("06a upstream_annotations removed", drop("upstream_annotations"), "upstream_annotations"),
        ("06b upstream digest malformed",
         put("0862e341", "upstream_annotations", "primary_upstream_coco_train", "sha256"), "upstream_annotations"),
        ("06c primary upstream entry removed", drop("upstream_annotations", "primary_upstream_coco_train"),
         "upstream_annotations"),
        ("07a v0_2_0_blocked removed", drop("v0_2_0_blocked"), "v0_2_0_blocked"),
        ("07b v0_2_0_blocked false", put(False, "v0_2_0_blocked"), "v0_2_0_blocked"),
        ("07c v0_2_0_blocked is 1, not true", put(1, "v0_2_0_blocked"), "v0_2_0_blocked"),
        ("08 sealed_test_status contradicts", put("NOT UNTOUCHED", "sealed_test_status"), "sealed_test_status"),
        ("08b admitted_neural_weights 1", put(1, "train_hardware_and_hours", "admitted_neural_weights"),
         "admitted_neural_weights"),
        ("09a predictions_sha256.json missing", remove(f"{M5_M4_DIR}/predictions_sha256.json"), "missing"),
        ("09b g4_claim_lock.json missing", remove(lock_rel), "missing"),
        ("09c locked_read_summary.json missing", remove(summary_rel), "missing"),
        ("09d lock digest of the summary not recorded", drop("m4_lock_digests", "locked_read_summary.json"),
         "locked_read_summary.json"),
        ("10 locked_read_summary n_cells 105 -> 999", swap(summary_rel, b'"n_cells": 105', b'"n_cells": 999'),
         "SHA-256"),
        ("11a g4_claim_lock strict_level L0 -> L1",
         swap(lock_rel, b'"strict_level": "L0"', b'"strict_level": "L1"'), "SHA-256"),
        ("11b g4_claim_lock trailing whitespace",
         lambda files: files.__setitem__(lock_rel, files[lock_rel] + b" \n"), "SHA-256"),
        ("12a sanitized bundle edited", swap(bundle_rel, b'"ratified_level": "L1"', b'"ratified_level": "L2"'),
         "SHA-256"),
        ("12b directive injected into the sanitized bundle, digest re-registered",
         rehashed(bundle_rel, "frozen_bundle_m3_public",
                  lambda doc: ratification(doc).__setitem__(M5_DIRECTIVE_KEY, "x")), M5_DIRECTIVE_KEY),
        ("12c team-role word restored in the sanitized bundle, digest re-registered",
         rehashed(bundle_rel, "frozen_bundle_m3_public",
                  lambda doc: ratification(doc).__setitem__("ratified_by", M5_LEAK_TEXT[2])), "private token"),
        ("12d sanitization_metadata dropped, digest re-registered",
         rehashed(bundle_rel, "frozen_bundle_m3_public", lambda doc: doc.pop("sanitization_metadata")),
         "sanitization_metadata"),
        ("12e sanitized bundle missing", remove(bundle_rel), "missing"),
        ("12f sanitized-derivative section removed", drop("sanitized_public_derivatives"),
         "sanitized_public_derivatives"),
        ("12g sanitized bundle status changed, digest re-registered",
         rehashed(bundle_rel, "frozen_bundle_m3_public", lambda doc: doc.__setitem__("status", "PENDING")),
         "G3_FROZEN"),
    ]
    assert json.loads(sources[summary_rel]) != json.loads(
        sources[summary_rel].replace(b'"n_cells": 105', b'"n_cells": 999', 1))

    for topology, raw in topologies:
        # the untouched tree passes; the public-clone topology has no raw frozen bundle at all
        root = build(raw)
        assert (root / M5_M3_DIR / "frozen_bundle.json").is_file() == (raw is not None)
        provenance, committed = verify(root)
        assert provenance["mode"] == "verified_committed_provenance", topology
        assert provenance["portable_provenance_verified"] is True
        assert provenance["verified_sanitized_derivatives"] == 2
        assert provenance["verified_m4_lock_files"] == (5 if raw is None else 6), topology
        assert committed["committed_results_verified"] is True
        assert committed["m4_levels"] == {"strict_level": "L0", "ratified_level": "L1",
                                          "q_eval_status": "INSUFFICIENT_PACKET"}
        for label, edit, match in tampers:
            with pytest.raises(replay.ReplayError, match=re.escape(match)):
                verify(build(raw, edit))
                pytest.fail(f"{topology}: tamper passed: {label}")

    # MF-03: the n_cells edit is invisible to the semantic checks alone, so only its SHA-256 catches it
    edited = build(None, swap(summary_rel, b'"n_cells": 105', b'"n_cells": 999'))
    assert replay.check_committed_results(edited, mods)["committed_results_verified"] is True
    with pytest.raises(replay.ReplayError, match="SHA-256"):
        replay.check_portable_provenance(edited, REPO, explicit_root=True)

    # MF-02: no silent downgrade. A default root, or a partial tree, without the record fails; only an explicit
    # root holding none of the result folders (or --synthetic-only) is the declared unverified mode.
    hollow = tmp_path / "hollow"
    hollow.mkdir()
    with pytest.raises(replay.ReplayError, match="is missing"):
        replay.check_portable_provenance(hollow, REPO)
    assert replay.check_portable_provenance(hollow, REPO, explicit_root=True) == \
        replay.check_portable_provenance(build(None), REPO, synthetic_only=True)
    assert replay.check_portable_provenance(hollow, REPO, explicit_root=True)["mode"] == "synthetic_only_unverified"
    partial = build(None, lambda files: [files.pop(rel) for rel in list(files) if rel.startswith(M5_M4_DIR)])
    with pytest.raises(replay.ReplayError):
        verify(partial)
    if raw_bundle.is_file():                             # the raw bundle, when present, is authenticated too
        with pytest.raises(replay.ReplayError, match="SHA-256"):
            verify(build(raw_bundle.read_bytes() + b"\n"))

    # the same through the CLI: exit 0 with a verified receipt, exit 1 and no receipt after a tamper
    done = _m5_run_replay("--out", tmp_path / "cli_ok", "--results-root", build(None), "--skip-dashboard")
    assert done.returncode == 0, done.stderr[-2000:]
    receipt = _m5_receipt(tmp_path / "cli_ok", False)
    assert receipt["mode"] == "verified_committed_provenance" and receipt["portable_provenance_verified"] is True
    assert receipt["verified_m4_lock_files"] == 5 and receipt["verified_sanitized_derivatives"] == 2
    assert receipt["committed_results_verified"] is True
    for name, edit in (("cli_noprov", remove(prov_rel)),
                       ("cli_summary", swap(summary_rel, b'"n_cells": 105', b'"n_cells": 999')),
                       ("cli_sealed", put("NOT UNTOUCHED", "sealed_test_status"))):
        done = _m5_run_replay("--out", tmp_path / name, "--results-root", build(None, edit), "--skip-dashboard")
        assert done.returncode == 1 and "FAIL" in done.stderr, name
        assert not (tmp_path / name / "replay_receipt.json").exists()


@pytest.mark.m5
def test_m5_dashboard_stdlib_png_and_check_page_contract():
    import base64
    dash = _m5_load_script("tb_1_19_dashboard")
    base = Path(tempfile.mkdtemp(prefix="tb119_m5_"))
    try:
        empty = base / "empty_results"
        empty.mkdir()

        # stdlib PNG encoder and verifier on a synthetic 16x16 array (gray and RGB)
        gray = [[(17 * r + 5 * c) % 256 for c in range(16)] for r in range(16)]
        png = dash._encode_png_gray_or_rgb(gray)
        clean, width, height, dropped = dash._clean_png(png)
        assert clean == png and (width, height) == (16, 16) and not dropped
        rgb = dash._encode_png_gray_or_rgb([[(v, 255 - v, (v * 3) % 256) for v in row] for row in gray])
        assert dash._clean_png(rgb)[0] == rgb and dash._clean_png(rgb)[1:3] == (16, 16)
        with pytest.raises(ValueError):
            dash._encode_png_gray_or_rgb([])
        with pytest.raises(ValueError):
            dash._encode_png_gray_or_rgb([[0, 1], [2]])
        with pytest.raises(ValueError):
            dash._clean_png(b"not a png" + png)

        # synthetic display crops in the on-disk schema of the crop file: five distinct 16x16 numeric arrays
        arrays = {name: [[float((r * 17 + c * 5 + 31 * (i + 1)) % 256) for c in range(16)] for r in range(16)]
                  for i, name in enumerate(M5_CROP_NAMES)}
        assert all(max(map(max, a)) - min(map(min, a)) >= 128 for a in arrays.values())
        assert len({json.dumps(a) for a in arrays.values()}) == 5
        crops_json = base / "locked_display_crops.json"
        crops_json.write_text(json.dumps({
            "crops": {name: {"image": arrays[name], "map": "synth", "cell": 0, "tile": 0, "size_px": 16,
                             "nm_per_px": 2.13} for name in M5_CROP_NAMES},
        }, allow_nan=False), encoding="utf-8")

        full = base / "dash.html"
        code = dash.main(["--results-root", str(empty), "--out", str(full), "--no-pngs",
                          "--locked-crops-json", str(crops_json)])
        assert code in (None, 0) and full.is_file()
        raw = full.read_bytes()
        assert 0 < len(raw) < M5_MAX_BYTES
        html_text = raw.decode("utf-8")
        assert dash.self_check(html_text) == []
        blocks = re.findall(r'<script type="application/json" id="review-data">(.*?)</script>', html_text, re.S)
        assert len(blocks) == 1
        review = _m5_strict_json(blocks[0])
        assert review["image_names"] == list(M5_CROP_NAMES)
        assert len(review["images"]) == 5 and len(set(review["images"])) == 5
        for payload in review["images"]:
            data = base64.b64decode(payload, validate=True)
            clean, width, height, dropped = dash._clean_png(data)
            assert clean == data and (width, height) == (16, 16) and not dropped

        try:
            from mic_agent import public_export
        except ImportError:
            public_export = None                       # a clean clone without the exporter: self_check above stands
        if public_export is not None:
            try:
                report = public_export.check_page(raw)
            except TypeError:
                report = public_export.check_page(html_text)
            problems, good = _m5_page_report(report)
            assert problems == {}
            assert good == 10  # 5 inline <img> crops + 5 review-data JSON images

        # lean build: no crops file, no figure PNGs
        lean = base / "lean.html"
        code = dash.main(["--results-root", str(empty), "--out", str(lean), "--no-pngs"])
        assert code in (None, 0) and lean.is_file()
        lean_raw = lean.read_bytes()
        assert 0 < len(lean_raw) < M5_MAX_BYTES
        lean_text = lean_raw.decode("utf-8")
        assert dash.self_check(lean_text) == []
        assert "not provided in this bundle" in lean_text.lower()
        lean_review = _m5_strict_json(re.findall(
            r'<script type="application/json" id="review-data">(.*?)</script>', lean_text, re.S)[0])
        assert lean_review["images"] == [] and lean_review["image_names"] == []
    finally:
        shutil.rmtree(base, ignore_errors=True)


@pytest.mark.m5
def test_m5_release_manifest_clean_and_exclusions():
    path = REPO / "submission" / "release_manifests" / "mic_1_19.json"
    if not path.is_file():
        pytest.skip("submission/release_manifests/mic_1_19.json is not in this checkout")
    man = _m5_strict_json(path.read_text(encoding="utf-8"))
    assert man["repo_slug"] == "z2probe-mic3-tilebac"
    base_modules, extra = man["base_modules"], man.get("extra_copied", [])
    assert isinstance(base_modules, list) and base_modules and isinstance(extra, list)
    listed = [str(rel) for rel in [*base_modules, *extra]]
    assert all(isinstance(rel, str) for rel in [*base_modules, *extra])
    assert len(set(listed)) == len(listed)
    assert "pyyaml" in man["dependencies"]             # scripts/tb_1_19_audit.py imports yaml
    assert man.get("include_fetch_artifacts") is False  # 0 model weights are shipped

    for rel in extra:
        norm = rel.replace("\\", "/")
        hits = [token for token in M5_EXCLUDED if token in norm]
        assert not hits, f"extra_copied lists an excluded item: {hits}"

    for rel in listed:
        target = REPO / rel
        assert target.exists(), f"manifest target missing: {rel}"          # SF-02
        files = [target] if target.is_file() else [p for p in target.rglob("*") if p.is_file()] \
            if target.is_dir() else []
        for item in files:
            assert item.stat().st_size < M5_MAX_FILE_BYTES, f"{rel} holds a file of 10 MiB or more"

    # MF-01: no exported result file carries the verbatim directive, the team-role word or a runs/ path. The key
    # name may appear only as a string inside a scrubbed_fields list, never as a key.
    def items_of(obj):
        if isinstance(obj, dict):
            for key, value in obj.items():
                yield key, value
                yield from items_of(value)
        elif isinstance(obj, list):
            for value in obj:
                yield from items_of(value)

    exported_results = [rel for rel in extra if rel.replace("\\", "/").startswith("bench/results/")]
    assert all(f"bench/results/{M5_M5_DIR}/{name}" in exported_results for name in M5_SANITIZED)
    for rel in exported_results:
        text = (REPO / rel).read_text(encoding="utf-8")
        hits = [token for token in M5_LEAK_TEXT if token in text]
        assert not hits, f"{rel} holds private text: {hits}"
        assert not re.search(r'"%s"\s*:' % M5_DIRECTIVE_KEY, text), f"{rel} holds the directive key"
        if rel.endswith(".json"):
            doc = _m5_strict_json(text)
            pairs = list(items_of(doc))
            assert M5_DIRECTIVE_KEY not in {key for key, _ in pairs}, f"{rel} holds the directive key"
            listed_fields = [f for key, value in pairs if key == "scrubbed_fields" for f in value]
            assert text.count(M5_DIRECTIVE_KEY) == sum(M5_DIRECTIVE_KEY in f for f in listed_fields), \
                f"{rel} names the directive outside a scrubbed_fields list"

    # the sanitized derivatives equal their originals except for the scrubbed fields (checked where the originals are)
    for name, original in zip(M5_SANITIZED, ("frozen_bundle.json", "figures_data/fig3d_outcome_panel.json")):
        source = REPO / "bench" / "results" / M5_M3_DIR / original
        public = _m5_strict_json((REPO / "bench" / "results" / M5_M5_DIR / name).read_text(encoding="utf-8"))
        meta = public.pop("sanitization_metadata")
        assert meta["original_path"] == f"bench/results/{M5_M3_DIR}/{original}"
        if not source.is_file():
            continue
        assert meta["original_file_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
        expected = _m5_strict_json(source.read_text(encoding="utf-8"))
        ratification = expected["g4_level_derivation"]["human_ratification"]
        ratification["ratified_by"] = "project_maintainer"
        del ratification[M5_DIRECTIVE_KEY]
        if "gpu_accounting.ledger.path" in meta["scrubbed_fields"]:
            expected["gpu_accounting"]["ledger"]["path"] = \
                f"bench/results/{M5_M5_DIR}/gpu_budget_ledger_public.json"
        assert public == expected, f"{name} differs from its original beyond the scrubbed fields"

    try:
        from mic_agent import public_export
    except ImportError:
        return                                         # a clean clone without the exporter
    try:
        loaded = public_export.load_manifest(path)
    except public_export.ExportError as exc:
        pytest.fail(f"load_manifest refused the 1.19 manifest: {exc}")
    assert loaded["repo_slug"] == "z2probe-mic3-tilebac"
    assert not [rel for rel in loaded["extra_copied"] if any(t in rel.replace("\\", "/") for t in M5_EXCLUDED)]

def test_main_process_still_unhooked_at_end():
    assert isolation.current_mode() is None
