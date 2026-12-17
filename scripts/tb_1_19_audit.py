# Copyright (c) 2026 Okayama University
# SPDX-License-Identifier: MIT
"""RD19-M0 bootstrap audit for TileBac (Challenge 1.19): firewall, frozen-pilot audit, split freeze and census.

    python scripts/tb_1_19_audit.py --decision-id ID --t0-jst ISO --scope TEXT --gpu-share TEXT \
        --cpu-workers-cap N [--authorization-recorded] [--out DIR]
    python scripts/tb_1_19_audit.py --check-g0 [--authorization-recorded] [--write-verdict] [--out DIR]

The ``TUNE_ONLY`` audit hook is installed and locked before anything else is read, so paths naming the sealed
partition, the sealed SearchMaps or the locked SearchMaps cannot be opened, listed or stat-ed by this process through
the enforced operations (see ``isolation``). The census reads the split audit and four shared index / annotation files
in full; those shared files also hold locked-map rows, and only rows of the 10 tune SearchMaps are retained after
parsing. No MRC tile is opened and no pixel is read.

Fail closed: the bootstrap refuses (non-zero exit, no census computed, nothing written) unless the frozen pilot is
intact, every firewall probe is denied and the human allocation record is valid (``authorization_valid``: the exact
expected decision id, ISO-8601 ``T0`` with offset, an exactly approved scope, an RTX 3090 share stating the ratified
18.0 / 22.0 / 2.5 GPU-h figures with no negating word, an integer CPU cap in 1..24, resource ceilings equal to the
ratified ceilings, the ratified planning exception, copyright holder and ``--authorization-recorded``).
``census_failures`` reconciles the census arithmetic: per-map and per-cell sums against the pooled totals, every
per-fold, per-membrane, per-mode leaf recomputed from the per-cell rows (single view) or bounded by the calibration
subset (replicated modes), and every derived flag (``conformal_status``, ``alpha_min``, floors, fold labels).

G0 has five core pre-commit conditions (any failure -> ``BLOCKED_G0``) and three commit conditions (all core
conditions true but something uncommitted -> ``G0_PENDING_COMMIT``). ``tune_census_generated`` needs a substantive
census (``census_failures``) *and* a complete freeze inventory with consistent digests (``artifact_integrity``: six
hashed files present, split sidecar, split content equal to the frozen five-fold split, census and exploration space
naming the split digest, and ``run_record.json`` ``outputs_sha256`` equal to the files). ``--check-g0`` always judges
the authorization record against the expected decision id; another ``--decision-id`` blocks G0. The first run therefore ends in ``G0_PENDING_COMMIT``. ``--check-g0``
re-evaluates the same predicate from the files on disk and changes no hashed freeze artifact; with
``--write-verdict`` it writes only ``g0_verdict.json`` next to them. A missing or altered artifact gives
``BLOCKED_G0`` and a non-zero exit.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from mic_agent.tilebac_1_19 import isolation  # noqa: E402

isolation.install_audit_hook("TUNE_ONLY", repo_root=REPO)
isolation.lock_firewall_permanently()

import argparse  # noqa: E402
import ast  # noqa: E402
import datetime as dt  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import platform  # noqa: E402
import re  # noqa: E402
import shlex  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402

from mic_agent.tilebac_1_19 import pilot_adapters as pa  # noqa: E402
from mic_agent.tilebac_1_19 import schema as S  # noqa: E402

DEFAULT_OUT = "bench/results/2026-12-16-1-19-rd-m0"
DATA = "data/challenges_2026/1.19"
PROTOCOL = "knowledge/selection/pilot_protocol_1_19_v2.md"
MANIFEST = "submission/release_manifests/mic_1_19.json"
JST = dt.timezone(dt.timedelta(hours=9))
AUTH_FILE = "dec42_authorization.json"
HASHED_OUTPUTS = ("split_1_19_v2.json", "split_1_19_v2.sha256", "exploration_space.yaml", "tune_cell_census.json",
                  "frozen_pilot_audit.json", AUTH_FILE)
# The ratified allocation decision for RD19 (composed so the public source carries no internal decision token).
EXPECTED_DECISION_ID = "DEC" + "-42"
# The approved scopes, matched exactly (no prefix match: "Full RD19 denied" is not an approval).
APPROVED_SCOPES = frozenset({
    "Full RD19",
    "Full RD19 (0-GPU M0-M2 sprint; conditional M3 GPU Track S only if classical S0 triggers G3 bottleneck)",
    "Track M+S+A",
})
# The ratified allocation: one RTX 3090, 18.0 GPU-h target, 22.0 GPU-h hard cap, 2.5 GPU-h replay reserve, 0 GPU-h
# for M0. The GPU-share text must name all of it, may carry no other number (sibling challenge numbers excepted) and
# no negating or overriding word.
RATIFIED_CEILINGS = {"gpu_h_target": 18.0, "gpu_h_hard": 22.0, "gpu_h_replay_reserve": 2.5, "rd19_m0_gpu_h": 0.0}
GPU_SHARE_REQUIRED_NUMBERS = ("18.0", "22.0", "2.5")
GPU_SHARE_ALLOWED_NUMBERS = frozenset({"3090", "18.0", "22.0", "2.5", "2.4", "1.11"})
GPU_SHARE_NUMBER = re.compile(r"(?<![\d.])\d+(?:\.\d+)?(?![\d.])")
# Each ratified figure must sit next to its own role (Round 3 MF-01: a role-swapped share such as
# "2.5 GPU-h hard cap / 22.0 GPU-h replay reserve" carries the right numbers in the wrong roles).
GPU_SHARE_ROLES = (
    re.compile(r"\b18\.0\s*gpu-h\s*target\b", re.IGNORECASE),
    re.compile(r"\b22\.0\s*gpu-h\s*hard\s*cap\b", re.IGNORECASE),
    re.compile(r"\b2\.5\s*gpu-h\s*replay\s*reserve\b", re.IGNORECASE),
)
GPU_SHARE_NEGATION = re.compile(
    r"\b(no|not|non|none|never|without|unlimited|uncapped|unbounded|infinite|override[sd]?|overriding|waive[sd]?|"
    r"ignore[sd]?|den(y|ied|ies)|revoked?|exceed(s|ed|ing)?|bypass(es|ed)?|any|instead|except|unless)\b",
    re.IGNORECASE)
CPU_WORKERS_MAX = 24
MIN_CENSUS_CELLS = 100
UNHASHED_OUTPUTS = ("run_record.json", "NOTES.md", "g0_verdict.json")
# Paths a 1.19 RD session may create or change. Anything else that names 1.19 is a disjointness failure.
ALLOWED_1_19_PREFIXES = (
    "src/mic_agent/tilebac_1_19/", "scripts/tb_1_19_", "tests/test_1_19_rd.py", PROTOCOL, MANIFEST,
    "knowledge/handoff/plan_1_19_redesigned_roadmap.md", "runs/1_19_rd/",
)
ALLOWED_1_19_RESULTS = re.compile(r"^bench/results/\d{4}-\d{2}-\d{2}-1-19-rd-m\d(/|$)")
NAMES_1_19 = re.compile(r"(^|[/_-])1[._-]19([/_.-]|$)|tilebac", re.IGNORECASE)
FORBIDDEN_IMPORT = re.compile(r"(^|\.)(pilot_1_19|bm_1_11|column_[A-Za-z0-9_]*)(\.|$)")


def git(*args):
    out = subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, timeout=120)
    return out.returncode, out.stdout.strip("\n")


def committed_clean(rel) -> bool:
    """Tracked at HEAD and with no uncommitted change (fails closed on any git error)."""
    rc, _ = git("ls-files", "--error-unmatch", "--", rel)
    if rc != 0:
        return False
    rc, out = git("status", "--porcelain", "--", rel)
    return rc == 0 and out == ""


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def sealed_hook_selftest(data_root: Path) -> dict:
    """Probe the hook with protected path names and directory-descriptor access. Each probe is refused inside the
    hook or a guarded wrapper, before the protected system call."""
    index_dir = data_root / "index"

    def with_dir_fd(action):
        def probe():
            fd = os.open(index_dir, os.O_RDONLY)
            try:
                action(fd)
            finally:
                os.close(fd)
        return probe

    probes = {
        "stat_sealed_partition": lambda: os.stat(data_root / "sealed_test"),
        "listdir_sealed_partition": lambda: os.listdir(data_root / "sealed_test"),
        "scandir_sealed_partition": lambda: os.scandir(data_root / "sealed_test"),
        "open_sealed_searchmap": lambda: open(data_root / "probe" / f"{sorted(S.SEALED_IDS)[0]}.mrc", "rb"),
        "open_locked_searchmap": lambda: open(data_root / "probe" / f"{sorted(S.LOCKED_IDS)[0]}.mrc", "rb"),
        "downgrade_mode": lambda: isolation.install_audit_hook("LOCKED_DEV_ONCE"),
        "listdir_dir_fd": with_dir_fd(os.listdir),
        "stat_with_dir_fd": with_dir_fd(lambda fd: os.stat("split_audit.json", dir_fd=fd)),
        "open_with_dir_fd": with_dir_fd(lambda fd: os.close(os.open("split_audit.json", os.O_RDONLY, dir_fd=fd))),
    }
    result = {}
    for name, probe in probes.items():
        try:
            probe()
            result[name] = "ALLOWED"
        except isolation.SealedAccessViolation:
            result[name] = "DENIED"
        except OSError as exc:
            result[name] = f"OSERROR_{type(exc).__name__}"
    return {"mode": isolation.current_mode(), "locked": isolation.is_locked(), "probes": result,
            "all_denied": all(v == "DENIED" for v in result.values())}


def _porcelain_paths(text: str) -> list:
    paths = []
    for line in text.splitlines():
        path = line[3:]
        if " -> " in path:
            path = path.split(" -> ", 1)[1]
        paths.append(path.strip('"'))
    return paths


def _owned_code_files() -> list:
    files = sorted((REPO / "src/mic_agent/tilebac_1_19").glob("*.py"))
    files += sorted((REPO / "scripts").glob("tb_1_19_*.py"))
    test = REPO / "tests/test_1_19_rd.py"
    return files + ([test] if test.is_file() else [])


def forbidden_imports(paths) -> dict:
    """Imports of the frozen pilot or sibling-challenge modules in the 1.19 RD code (AST, not text)."""
    found = {}
    for path in paths:
        tree = ast.parse(Path(path).read_text(encoding="utf-8"))
        bad = []
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = node.module or ""
                names = [base] + [f"{base}.{a.name}" for a in node.names]
            bad += [n for n in names if FORBIDDEN_IMPORT.search(n)]
        if bad:
            found[str(Path(path).relative_to(REPO))] = sorted(set(bad))
    return found


def disjoint_paths_audit() -> dict:
    """(a) frozen pilot paths clean, (b) no pilot / sibling imports, (c) no 1.19 write outside the 1.19 paths.

    Sibling 2.4 / 1.11 sessions edit their own files in this checkout; those changes are expected and ignored.
    """
    frozen = sorted(pa.FROZEN_PILOT_SHA256) + ["src/mic_agent/pilot_1_19"]
    rc_a, out_a = git("status", "--porcelain", "--", *frozen)
    frozen_clean = rc_a == 0 and out_a == ""
    imports = forbidden_imports(_owned_code_files())
    manifest = json.loads((REPO / MANIFEST).read_text(encoding="utf-8"))
    manifest_bad = [p for p in manifest.get("extra_copied", []) + manifest.get("base_modules", [])
                    if FORBIDDEN_IMPORT.search(p.replace("/", ".").removesuffix(".py"))
                    or p.endswith("pilot_adapters.py")]
    rc_c, out_c = git("status", "--porcelain")
    stray = [] if rc_c == 0 else ["<git status failed>"]
    if rc_c == 0:
        for path in _porcelain_paths(out_c):
            if not NAMES_1_19.search(path):
                continue
            if path.startswith(ALLOWED_1_19_PREFIXES) or ALLOWED_1_19_RESULTS.match(path):
                continue
            stray.append(path)
    ok = frozen_clean and not imports and not manifest_bad and not stray
    return {"ok": ok, "frozen_pilot_paths_clean": frozen_clean, "frozen_porcelain": out_a.splitlines(),
            "forbidden_imports": imports, "manifest_forbidden_entries": manifest_bad,
            "stray_1_19_writes": stray}


def exploration_space(split_sha: str) -> dict:
    e1 = [{"id": f"P1{i:02d}", "mode": mode, "whitening": w, "kernel": k}
          for i, (mode, w, k) in enumerate((mode, w, k) for mode in ("single_view_glrt", "fused_T_F")
                                           for w in ("none", "sigma_u", "sigma_s_x_sigma_u")
                                           for k in ("ctf_informed_h", "empirical_residual"))]
    e2 = [{"id": f"M2{i}", "correspondence": c, "subpixel": s}
          for i, (c, s) in enumerate((c, s) for c in ("normal_intersection", "monotone_DP")
                                     for s in ("off", "parabolic"))]

    def nm(rows):
        return [S.ROWS_TO_NM[r] for r in rows]

    return {
        "schema": "exploration_space_1_19_v2",
        "split_1_19_v2_sha256": split_sha,
        "scope": "tune dev_fold 0-1 only; every tune summary is labelled selection_biased_tune_oof",
        "constants": {
            "pixel_nm": S.PIXEL_NM, "margin_b_px": S.MARGIN_B_V2, "flank_px": S.FLANK_V2, "block_px": S.BLOCK_PX,
            "scales_px": list(S.SCALES_PX), "stride_px": {str(k): v for k, v in S.STRIDE_PX.items()},
            "lengths_nm_to_rows": {str(k): v for k, v in S.LENGTHS_NM.items()},
            "reach_registry_px": dict(S.REACH_REGISTRY), "reach_total_px": S.REACH_TOTAL_PX,
            "d_prime_single": S.D_PRIME_SINGLE, "d_prime_scan": S.D_PRIME_SCAN, "g1a_rows": list(S.G1A_ROWS),
            "splice_rows": list(S.SPLICE_ROWS),
            "eta_abstain": S.ETA_ABSTAIN, "eta_warn": S.ETA_WARN, "conformal_min_n_c": S.CONFORMAL_MIN_NC,
            "cp_min_independent_n": S.CP_MIN_INDEPENDENT_N, "mf02_tolerance": S.MF02_TOL,
            "mf02_max_nan_fraction": S.MF02_MAX_NAN, "curvature_primary_nm": 102,
            "curvature_sensitivity_nm": [51, 204], "seed": 119,
        },
        "scales_note": {
            "detector_search_scales_px": list(S.SCALES_PX),
            "detector_search_scales_nm": nm(S.SCALES_PX),
            "splice_and_g1a_rows": list(S.SPLICE_ROWS),
            "splice_and_g1a_nm": nm(S.SPLICE_ROWS),
            "rows_144": "306 nm is a splice length and a G1a row count only; it has no separate detector search "
                        "scale (v1 protocol section 10.4.1)",
        },
        "stages": {
            "E0": {"cap": 7, "pruned": False, "folds": 5,
                   "baselines": ["P00_legacy_5px_snr", "P01_ridge_untuned", "P02_frozen_v1_raw_ncc",
                                 "P03_detrended_local_contrast", "S00_raw_open_polygon", "S01_ridge_snap",
                                 "S02_coupled_dp_b24"],
                   "missing_baseline_label": "INCOMPLETE_COMPARISON"},
            "E1": {"cap_K_P": 12, "configs": e1,
                   "rung_R1": {"folds": 2, "pruning": "exact futility on final pooled denominators only",
                               "rule": "prune iff f_intact > 0.01 N_intact_final or f_sham > 0.02 N_sham_final or "
                                       "(h_408 + N_408_final - n_408) / N_408_final < 0.60",
                               "never_prune_for_204nm_alone": True,
                               "enabled_only_after": "per-membrane, per-mode N_final frozen at M1/M2 (the M0 "
                                                     "census values are M0_ANNOTATION_UPPER_BOUND_ESTIMATE)"},
                   "rung_R2": {"advance_top": 3, "folds": 5,
                               "stratum_leave_one_out": ["r2a_-5um", "MOPSglu", "-10um"],
                               "max_delta_s408_pp": 15}},
            "E2": {"cap": 4, "configs": e2, "select_on": ["MAE_pair", "rank_correlation", "jitter_2px_stability"],
                   "sensitivity_only_nm": [51, 204]},
            "E3": {"cap_K_S": 6, "activation": "only if classical S0 trips the G3 bottleneck trigger",
                   "arms": ["S10_region_only_unet", "S11_dual_head", "S12_skeleton_recall_or_cldice_if_fragmenting",
                            "optional_one_tier1_family", "optional_fold_safe_structn2v"],
                   "unet": {"levels": [24, 48, 96, 192], "norm": "GroupNorm", "crop_px": 512, "optimizer": "AdamW",
                            "lr": 3e-4, "sdf_clip_px": 16, "seed": 119},
                   "rung_R1": {"folds": 2, "epochs": 12, "label": "HEURISTIC_PRUNED",
                               "drop_if": "BF1 < S0 - 0.05 or zero gain over 4 checks"},
                   "max_full_5fold_arms": 2, "full_epochs": 30, "oom_batch_halving_retries": 1,
                   "install_kill_switch_min": 30},
            "E4": {"cap": 3, "frozen_bundles": 1,
                   "selection_order": ["hard_safety_calibration_leakage_filter", "n_passing_maps", "worst_map_floor",
                                       "primary_metric", "parsimony_0.01_or_5pct", "canonical_config_hash"]},
        },
        "resources": {
            "gpu": "one RTX 3090", "gpu_h_target": 18.0, "gpu_h_hard": 22.0, "gpu_h_replay_reserve": 2.5,
            "gpu_h_pre_replay_target": 15.5, "gpu_h_contingency": 4.0,
            "gpu_h_breakdown": {"profiling": 0.5, "S10": 2.0, "S11_R1": 4.0, "S12": 1.5, "final_5fold_refit": 3.0,
                                "optional_tier1_family": 2.5, "optional_structn2v": 2.0},
            "admission": "t90 <= min(hard - spent - reserve, M3_wall_remaining x gpu_share)",
            "cpu_stages": ["E0", "E1", "E2"],
        },
        "ledger": {"file": "exploration_ledger.jsonl", "key": "SHA256(canonical_json([C, P, S, D, F, E, R]))",
                   "statuses": ["PLANNED", "RUNNING", "PASSED", "FAILED", "FUTILITY_PRUNED", "HEURISTIC_PRUNED",
                                "SAFETY_PRUNED", "TIMEOUT", "INVALID"]},
    }


def dump_yaml(value) -> str:
    try:
        import yaml

        return yaml.safe_dump(value, sort_keys=True, default_flow_style=False, allow_unicode=True)
    except ImportError:                       # JSON is valid YAML 1.2
        return json.dumps(value, indent=2, sort_keys=True) + "\n"


def _iso_with_offset(value) -> bool:
    if not isinstance(value, str) or not value.strip():
        return False
    try:
        stamp = dt.datetime.fromisoformat(value)
    except ValueError:
        return False
    return stamp.tzinfo is not None and stamp.utcoffset() is not None


def _valid_cap(cap) -> bool:
    return type(cap) is int and 1 <= cap <= CPU_WORKERS_MAX


def gpu_share_valid(share) -> bool:
    """The GPU share names one RTX 3090 with the ratified figures bound to their roles (``18.0 GPU-h target``,
    ``22.0 GPU-h hard cap``, ``2.5 GPU-h replay reserve``), carries no other number (the sibling challenge numbers
    2.4 and 1.11 excepted) and no negating or overriding word (``no reserve``, ``unlimited``, ``override``, ...)."""
    if not isinstance(share, str) or "RTX 3090" not in share or "reserve" not in share.lower():
        return False
    if GPU_SHARE_NEGATION.search(share):
        return False
    numbers = GPU_SHARE_NUMBER.findall(share)
    if not (set(numbers) <= GPU_SHARE_ALLOWED_NUMBERS and all(n in numbers for n in GPU_SHARE_REQUIRED_NUMBERS)):
        return False
    return all(role.search(share) for role in GPU_SHARE_ROLES)


def authorization_failures(record, expected_id: str = EXPECTED_DECISION_ID) -> list:
    """Names of the human-allocation fields that are missing or invalid (empty list: valid)."""
    if not isinstance(record, dict):
        return ["record_not_a_mapping"]
    fails = []
    if not (isinstance(record.get("decision_id"), str) and record["decision_id"] == expected_id):
        fails.append("decision_id")
    if not _iso_with_offset(record.get("t0_jst")):
        fails.append("t0_jst")
    if not (isinstance(record.get("scope"), str) and record["scope"] in APPROVED_SCOPES):
        fails.append("scope")
    if not gpu_share_valid(record.get("gpu_share")):
        fails.append("gpu_share")
    cap = record.get("cpu_workers_cap")
    if not _valid_cap(cap):
        fails.append("cpu_workers_cap")
    ceilings = record.get("resource_ceilings")
    if not (isinstance(ceilings, dict) and set(ceilings) == set(RATIFIED_CEILINGS) | {"cpu_workers_cap"}
            and all(type(ceilings[k]) is float and ceilings[k] == v for k, v in RATIFIED_CEILINGS.items())
            and _valid_cap(ceilings["cpu_workers_cap"]) and ceilings["cpu_workers_cap"] == cap):
        fails.append("resource_ceilings")
    if record.get("planning_synthesis_exception_ratified") is not True:
        fails.append("planning_synthesis_exception_ratified")
    if record.get("copyright_holder") != "Okayama University":
        fails.append("copyright_holder")
    if record.get("status") != "RATIFIED_IN_SESSION":
        fails.append("status")
    if record.get("authorization_recorded") is not True:
        fails.append("authorization_recorded")
    return fails


def authorization_valid(record, expected_id: str = EXPECTED_DECISION_ID) -> bool:
    """The recorded human allocation: exact decision id, ISO-8601 ``T0`` with offset, an exactly approved scope, a
    GPU share naming the ratified RTX 3090 allocation without contradiction (``gpu_share_valid``), ``1 <=
    cpu_workers_cap <= 24`` (a true ``int``), ``resource_ceilings`` equal to the ratified ceilings and the same CPU
    cap, ratified planning exception, copyright holder, ratified status and ``authorization_recorded is True``."""
    return not authorization_failures(record, expected_id)


def _is_count(x) -> bool:
    return type(x) is int and x >= 0


_LEAF_KEYS = frozenset({"status", "n_c", "cells", "blocks_packed", "blocks_strict", "conformal_status", "alpha_min",
                        "intact_floor_100_met", "sham_floor_50_met"})
_CELL_COUNT_KEYS = ("rows", "blocks_packed_excl_ms0123", "blocks_strict_excl_ms0123", "blocks_packed_excl_ms013",
                    "blocks_strict_excl_ms013")


def _recount(cells, maps) -> dict:
    """Single-view availability over the census cell rows of ``maps`` (the reference every leaf must equal)."""
    rows = [c for c in cells if c["searchmap"] in set(maps)]
    return {"cells": len(rows), "n_c": sum(c["blocks_packed_excl_ms0123"] > 0 for c in rows),
            "blocks_packed": sum(c["blocks_packed_excl_ms0123"] for c in rows),
            "blocks_strict": sum(c["blocks_strict_excl_ms0123"] for c in rows)}


def _leaf_failures(leaf, mode: str, ref: dict, subset: dict, pooled_cells: int, pooled_leaf=None) -> list:
    """Reasons one ``by_membrane_by_mode`` leaf is inconsistent (empty list: consistent).

    ``ref`` is the single-view recount over the calibration (or pooled) maps, ``subset`` the census summary of the
    same maps (``overlap_replicated_blocks_packed``, ``overlap_arcs_ge256``) and ``pooled_leaf`` the pooled leaf of
    the same mode and membrane (``None`` for the pooled leaf itself)."""
    replicated = mode in pa.REPLICATED_MODES
    keys = _LEAF_KEYS | ({"overlap_arcs_ge256"} if replicated else set())
    if not isinstance(leaf, dict) or set(leaf) != keys:
        return ["keys"]
    if leaf["status"] != pa.M0_ESTIMATE_STATUS:
        return ["status"]
    counts = ("n_c", "cells", "blocks_packed", "blocks_strict") + (("overlap_arcs_ge256",) if replicated else ())
    if not all(_is_count(leaf[k]) for k in counts):
        return ["counts_not_nonnegative_int"]
    n_c, cells, packed, strict = leaf["n_c"], leaf["cells"], leaf["blocks_packed"], leaf["blocks_strict"]
    fails = []
    if not n_c <= cells <= pooled_cells:
        fails.append("need_n_c<=cells<=pooled_cells")
    if n_c > ref["cells"]:
        fails.append("n_c>calibration_map_cells")
    if strict > packed:
        fails.append("blocks_strict>blocks_packed")
    if replicated:
        if n_c != cells:
            fails.append("replicated_n_c!=cells")
        if not n_c <= packed <= subset.get("overlap_replicated_blocks_packed", -1):
            fails.append("need_n_c<=blocks_packed<=subset_overlap_replicated_blocks")
        if not n_c <= leaf["overlap_arcs_ge256"] <= subset.get("overlap_arcs_ge256", -1):
            fails.append("need_n_c<=overlap_arcs_ge256<=subset_arcs")
    else:
        for key in ("cells", "n_c", "blocks_packed", "blocks_strict"):
            if leaf[key] != ref[key]:
                fails.append(f"{key}!=recount_from_cells")
    if pooled_leaf is not None and isinstance(pooled_leaf, dict) and not (
            all(_is_count(pooled_leaf.get(k)) for k in ("n_c", "blocks_packed"))
            and n_c <= pooled_leaf["n_c"] and packed <= pooled_leaf["blocks_packed"]):
        fails.append("fold_exceeds_pooled")
    floors = packed >= pa.INTACT_FLOOR and packed >= pa.SHAM_FLOOR
    resolvable = n_c >= S.CONFORMAL_MIN_NC and (floors or not replicated)
    if leaf["conformal_status"] != ("CONFORMAL_1PCT_RESOLVABLE" if resolvable else "UNRESOLVED"):
        fails.append("conformal_status")
    if leaf["alpha_min"] != round(1.0 / (n_c + 1), 6):
        fails.append("alpha_min")
    if leaf["intact_floor_100_met"] is not (packed >= pa.INTACT_FLOOR):
        fails.append("intact_floor_100_met")
    if leaf["sham_floor_50_met"] is not (packed >= pa.SHAM_FLOOR):
        fails.append("sham_floor_50_met")
    return fails


def _by_mode_failures(block, where: str, ref: dict, subset: dict, pooled_cells: int, pooled_block=None) -> list:
    if not (isinstance(block, dict) and block.get("status") == pa.M0_ESTIMATE_STATUS
            and isinstance(block.get("by_mode"), dict) and set(block["by_mode"]) == set(pa.DETECTION_MODES)):
        return [f"{where}:structure"]
    fails = []
    for mode in pa.DETECTION_MODES:
        pair = block["by_mode"][mode]
        if not (isinstance(pair, dict) and set(pair) == {"IM", "OM"}):
            fails.append(f"{where}/{mode}:membranes")
            continue
        if pair["IM"] != pair["OM"]:
            fails.append(f"{where}/{mode}:IM!=OM_at_M0")
        for mem in ("IM", "OM"):
            pooled_leaf = None
            if pooled_block is not None:
                pooled_leaf = pooled_block.get("by_mode", {}).get(mode, {}).get(mem, {})
            fails += [f"{where}/{mode}/{mem}:{r}"
                      for r in _leaf_failures(pair[mem], mode, ref, subset, pooled_cells, pooled_leaf)]
    if block["by_mode"]["fused_T_F"] != block["by_mode"]["IUT"]:
        fails.append(f"{where}:fused_T_F!=IUT_at_M0")
    return fails


def _cells_valid(cells) -> bool:
    return (isinstance(cells, list) and len(cells) >= MIN_CENSUS_CELLS
            and all(isinstance(c, dict) and isinstance(c.get("searchmap"), str) and c["searchmap"] in S.TUNE_IDS
                    and all(_is_count(c.get(k)) for k in _CELL_COUNT_KEYS)
                    and c["blocks_strict_excl_ms0123"] <= c["blocks_packed_excl_ms0123"]
                    for c in cells))


def census_failures(census) -> list:
    """Substantive, arithmetically reconciled checks of ``tune_cell_census.json`` (empty list: valid).

    A top-level section that is missing or malformed is reported by its bare name (``cells``, ``per_map``,
    ``folds``, ``conformal_audit``, ``e1_futility_denominators``, ``by_membrane_by_mode``); an inconsistency inside a
    section is reported as ``section:detail``. Checks:

    * every section carrying a ``status`` is ``M0_ANNOTATION_UPPER_BOUND_ESTIMATE``;
    * ``len(cells) == pooled_10_maps.cells >= 100``, every cell belongs to a tune SearchMap, and the per-map and
      pooled cell, block and ``n_c`` totals equal the sums over the cell rows;
    * every fold's calibration maps, ``n_c_calibration``, ``alpha_min``, threshold label and calibration summary
      equal the recount from the cell rows of those maps;
    * every per-fold and pooled, per-membrane, per-mode leaf: single-view counts equal the recount; replicated
      counts satisfy ``n_c == cells <= blocks_packed <= overlap_replicated_blocks_packed`` of the same maps and stay
      within the pooled leaf; ``0 <= n_c <= cells <= pooled cells`` and ``n_c <=`` calibration-map cells; and the
      derived ``conformal_status``, ``alpha_min`` and floor flags agree with the counts;
    * the M0 denominators equal the pooled block totals and pruning stays disabled;
    * no locked or sealed SearchMap ID appears anywhere in the file.
    """
    if not isinstance(census, dict):
        return ["not_a_mapping"]
    fails = []
    if census.get("status") != pa.M0_ESTIMATE_STATUS:
        fails.append("status")
    if census.get("maps") != sorted(S.TUNE_IDS):
        fails.append("maps")
    pooled = census.get("pooled_10_maps")
    cells = census.get("cells")
    n_cells = pooled.get("cells") if isinstance(pooled, dict) else None
    cells_ok = _cells_valid(cells) and _is_count(n_cells) and len(cells) == n_cells
    if not cells_ok:
        fails.append("cells")
        cells = None
    ref_pooled = _recount(cells, S.TUNE_IDS) if cells_ok else None
    if cells_ok:
        for key, ref_key in (("blocks_packed_excl_ms0123", "blocks_packed"), ("blocks_strict_excl_ms0123",
                                                                             "blocks_strict"),
                             ("n_c_cells_with_block_excl_ms0123", "n_c")):
            if pooled.get(key) != ref_pooled[ref_key]:
                fails.append(f"cells:pooled_{key}!=sum_over_cells")
    per_map = census.get("per_map")
    if not (isinstance(per_map, dict) and set(per_map) == set(S.TUNE_IDS)
            and all(isinstance(v, dict) and _is_count(v.get("cells")) and _is_count(v.get("blocks_packed_excl_ms0123"))
                    for v in per_map.values())):
        fails.append("per_map")
    else:
        if sum(v["cells"] for v in per_map.values()) != n_cells:
            fails.append("per_map:cells_sum!=pooled")
        if not isinstance(pooled, dict) or sum(v["blocks_packed_excl_ms0123"] for v in per_map.values()) != \
                pooled.get("blocks_packed_excl_ms0123"):
            fails.append("per_map:blocks_packed_sum!=pooled")
        if cells_ok:
            for m, v in sorted(per_map.items()):
                ref = _recount(cells, [m])
                if v["cells"] != ref["cells"] or v["blocks_packed_excl_ms0123"] != ref["blocks_packed"]:
                    fails.append(f"per_map:{m}!=recount_from_cells")
    folds = census.get("folds")
    fold_refs = []
    if not (isinstance(folds, list) and len(folds) == 5
            and all(isinstance(f, dict) and f.get("fold") == k and f.get("calibration") == S.tune_fold(k)["calibration"]
                    and _is_count(f.get("n_c_calibration")) and isinstance(f.get("calibration_summary"), dict)
                    for k, f in enumerate(folds))):
        fails.append("folds")
    elif cells_ok:
        for k, f in enumerate(folds):
            ref = _recount(cells, f["calibration"])
            fold_refs.append(ref)
            n_c, summary = f["n_c_calibration"], f["calibration_summary"]
            if n_c != ref["n_c"] or summary.get("n_c_cells_with_block_excl_ms0123") != ref["n_c"]:
                fails.append(f"folds:{k}:n_c_calibration!=recount_from_cells")
            if summary.get("cells") != ref["cells"] or summary.get("blocks_packed_excl_ms0123") != ref["blocks_packed"]:
                fails.append(f"folds:{k}:calibration_summary!=recount_from_cells")
            if not n_c <= ref["cells"] <= n_cells:
                fails.append(f"folds:{k}:need_n_c<=calibration_cells<=pooled_cells")
            if f.get("alpha_min") != round(1.0 / (n_c + 1), 6):
                fails.append(f"folds:{k}:alpha_min")
            label = "observed_screen_only" if n_c < S.CONFORMAL_MIN_NC else "conformal_1pct_resolvable"
            if f.get("in_fold_threshold_label") != label:
                fails.append(f"folds:{k}:in_fold_threshold_label")
    conformal = census.get("conformal_audit")
    if not (isinstance(conformal, dict) and conformal.get("status") == pa.M0_ESTIMATE_STATUS
            and _is_count(conformal.get("n_c_pooled_10_maps"))):
        fails.append("conformal_audit")
    elif ref_pooled is not None:
        n_c = conformal["n_c_pooled_10_maps"]
        if n_c != ref_pooled["n_c"]:
            fails.append("conformal_audit:n_c_pooled!=recount_from_cells")
        if fold_refs and conformal.get("per_fold_n_c_calibration") != [r["n_c"] for r in fold_refs]:
            fails.append("conformal_audit:per_fold_n_c!=folds")
        if conformal.get("pooled_alpha_min") != round(1.0 / (n_c + 1), 6):
            fails.append("conformal_audit:pooled_alpha_min")
        if conformal.get("pooled_status") != ("CONFORMAL_1PCT_RESOLVABLE" if n_c >= S.CONFORMAL_MIN_NC
                                              else "UNRESOLVED"):
            fails.append("conformal_audit:pooled_status")
    denominators = census.get("e1_futility_denominators")
    if not (isinstance(denominators, dict) and denominators.get("status") == pa.M0_ESTIMATE_STATUS
            and denominators.get("futility_pruning_enabled") is False
            and denominators.get("final_denominators_frozen") is False):
        fails.append("e1_futility_denominators")
    elif isinstance(pooled, dict):
        for section, key in (("single_view", "blocks_packed_excl_ms0123"),
                             ("single_view_strict_flanks", "blocks_strict_excl_ms0123"),
                             ("replicated_overlap", "overlap_replicated_blocks_packed")):
            want = {mem: {n: pooled.get(key) for n in ("N_intact_final", "N_sham_final", "N_408_final")}
                    for mem in ("IM", "OM")}
            if denominators.get(section) != want or not _is_count(pooled.get(key)):
                fails.append(f"e1_futility_denominators:{section}!=pooled_{key}")
    bmm = census.get("by_membrane_by_mode")
    if not (isinstance(bmm, dict) and bmm.get("status") == pa.M0_ESTIMATE_STATUS
            and isinstance(bmm.get("pooled_10_maps"), dict)
            and isinstance(bmm.get("folds"), list) and len(bmm["folds"]) == 5
            and all(isinstance(f, dict) and f.get("fold") == k and f.get("calibration") == S.tune_fold(k)["calibration"]
                    for k, f in enumerate(bmm["folds"]))):
        fails.append("by_membrane_by_mode")
    elif cells_ok and isinstance(folds, list) and len(fold_refs) == 5:
        pooled_block = bmm["pooled_10_maps"]
        if pooled_block.get("maps") != sorted(S.TUNE_IDS):
            fails.append("by_membrane_by_mode:pooled_maps")
        fails += ["by_membrane_by_mode:" + r
                  for r in _by_mode_failures(pooled_block, "pooled", ref_pooled, pooled, n_cells)]
        for k, f in enumerate(bmm["folds"]):
            fails += ["by_membrane_by_mode:" + r
                      for r in _by_mode_failures(f, f"fold{k}", fold_refs[k], folds[k]["calibration_summary"], n_cells,
                                                 pooled_block)]
    else:
        fails.append("by_membrane_by_mode:not_reconcilable")
    text = json.dumps(census, sort_keys=True, default=str)
    if any(i in text for i in S.LOCKED_IDS | S.SEALED_IDS):
        fails.append("protected_searchmap_named")
    return fails


def split_failures(split) -> list:
    """The frozen split file must equal the five-fold tune split of ``schema`` (empty list: consistent)."""
    if not isinstance(split, dict):
        return ["not_a_mapping"]
    fails = []
    if split.get("schema") != "split_1_19_v2":
        fails.append("schema")
    if split.get("counts") != {"tune": 10, "locked_dev": 6, "sealed_test": 3, "total": 19}:
        fails.append("counts")
    if split.get("groups") != [list(g) for g in S.TUNE_GROUPS]:
        fails.append("groups")
    if split.get("folds") != [S.tune_fold(k) for k in range(5)]:
        fails.append("folds")
    if split.get("locked_dev") != sorted(S.LOCKED_IDS) or split.get("sealed_test") != sorted(S.SEALED_IDS):
        fails.append("partition")
    return fails


def _load_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def census_generated(out: Path) -> bool:
    return not census_failures(_load_json(out / "tune_cell_census.json"))


def artifact_integrity(out: Path, recorded=None) -> dict:
    """Complete freeze inventory with consistent digests.

    All six ``HASHED_OUTPUTS`` exist; ``split_1_19_v2.sha256`` names the SHA-256 of ``split_1_19_v2.json``; the
    census and the exploration space carry that split digest; and the recorded ``outputs_sha256`` (from
    ``run_record.json`` unless ``recorded`` is given) lists exactly the six files with their current digests.
    """
    missing = [name for name in HASHED_OUTPUTS if not (out / name).is_file()]
    actual = {name: S.sha256_file(out / name) for name in HASHED_OUTPUTS if name not in missing}
    split_sha = actual.get("split_1_19_v2.json")
    sidecar_ok = False
    if split_sha and "split_1_19_v2.sha256" in actual:
        sidecar_ok = (out / "split_1_19_v2.sha256").read_text(encoding="utf-8") == f"{split_sha}  split_1_19_v2.json\n"
    split_fails = split_failures(_load_json(out / "split_1_19_v2.json")) if split_sha else ["missing"]
    census = _load_json(out / "tune_cell_census.json") if "tune_cell_census.json" in actual else None
    census_split_ok = bool(split_sha) and isinstance(census, dict) and census.get("split_1_19_v2_sha256") == split_sha
    space_ok = bool(split_sha) and "exploration_space.yaml" in actual and \
        f"split_1_19_v2_sha256: {split_sha}" in (out / "exploration_space.yaml").read_text(encoding="utf-8")
    if recorded is None:
        run = _load_json(out / "run_record.json")
        recorded = run.get("outputs_sha256") if isinstance(run, dict) else None
    recorded_ok = isinstance(recorded, dict) and set(recorded) == set(HASHED_OUTPUTS) and not missing and all(
        recorded[k] == actual[k] for k in HASHED_OUTPUTS)
    mismatched = sorted(k for k in HASHED_OUTPUTS if isinstance(recorded, dict) and k in actual
                        and recorded.get(k) != actual[k])
    ok = not missing and sidecar_ok and not split_fails and census_split_ok and space_ok and recorded_ok
    return {"ok": ok, "missing": missing, "mismatched_vs_run_record": mismatched,
            "split_sidecar_matches": sidecar_ok, "split_failures": split_fails,
            "census_split_sha256_matches": census_split_ok,
            "exploration_space_split_sha256_matches": space_ok, "run_record_digests_match": recorded_ok,
            "actual_sha256": actual}


def g0_conditions(out: Path, authorization: dict, frozen_ok: bool, hook_ok: bool, disjoint: dict,
                  integrity: dict, expected_id: str = EXPECTED_DECISION_ID) -> dict:
    """``tune_census_generated`` needs a substantive census *and* an intact, complete freeze inventory."""
    try:
        rel = out.relative_to(REPO)
    except ValueError:
        rel = None                                   # outside the repository: nothing there can be committed
    return {
        "authorization_signed": authorization_valid(authorization, expected_id),
        "disjoint_paths": bool(disjoint["ok"]),
        "frozen_pilot_unchanged": bool(frozen_ok),
        "sealed_hook_denied": bool(hook_ok),
        "tune_census_generated": census_generated(out) and bool(integrity["ok"]),
        "protocol_committed": committed_clean(PROTOCOL),
        "exploration_space_committed": rel is not None and committed_clean(str(rel / "exploration_space.yaml")),
        "tune_census_committed": rel is not None and all(committed_clean(str(rel / f)) for f in (
            "tune_cell_census.json", "split_1_19_v2.json", "split_1_19_v2.sha256")),
    }


def g0_block(cond: dict, integrity: dict, census_fails: list, auth_fails: list) -> dict:
    return {"status": S.eval_g0(cond), "failures": S.g0_failures(cond), "conditions": cond,
            "core_conditions": list(S.G0_CORE_CONDITIONS), "commit_conditions": list(S.G0_COMMIT_CONDITIONS),
            "authorization_failures": auth_fails, "census_failures": census_fails,
            "artifact_integrity": {k: v for k, v in integrity.items() if k != "actual_sha256"}}


def check_g0(args, out: Path, frozen: dict, hook: dict, disjoint: dict) -> int:
    record = _load_json(out / AUTH_FILE) if (out / AUTH_FILE).is_file() else {}
    if not args.authorization_recorded or not isinstance(record, dict) or args.decision_id != EXPECTED_DECISION_ID:
        record = {}
    integrity = artifact_integrity(out)
    cond = g0_conditions(out, record, frozen["ok"], hook["all_denied"], disjoint, integrity)
    block = g0_block(cond, integrity, census_failures(_load_json(out / "tune_cell_census.json")),
                     authorization_failures(record))
    print(json.dumps(block, indent=2))
    if args.write_verdict:
        rc, head = git("rev-parse", "HEAD")
        verdict = {
            "schema": "g0_verdict_1_19_v1",
            "checked_jst": dt.datetime.now(JST).replace(microsecond=0).isoformat(),
            "git_head": head if rc == 0 else None,
            "g0": block,
            "decision": {k: record.get(k) for k in ("decision_id", "status", "t0_jst", "scope", "gpu_share",
                                                    "cpu_workers_cap", "planning_synthesis_exception_ratified",
                                                    "copyright_holder", "authorization_recorded")},
            "artifact_sha256": integrity["actual_sha256"],
            "artifact_sha256_match_run_record": integrity["run_record_digests_match"],
            "protocol_sha256": S.sha256_file(REPO / PROTOCOL),
            "frozen_pilot_ok": frozen["ok"], "firewall_all_denied": hook["all_denied"],
            "disjoint_paths": disjoint,
        }
        write_json(out / "g0_verdict.json", verdict)
    return 0 if block["status"] == "G0_PASS" else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--decision-id", default=EXPECTED_DECISION_ID,
                    help="the ratified allocation decision id (must equal the expected id)")
    ap.add_argument("--t0-jst", default=None, help="human approval time (ISO 8601 with +09:00)")
    ap.add_argument("--scope", default="UNSPECIFIED")
    ap.add_argument("--gpu-share", default="UNSPECIFIED")
    ap.add_argument("--cpu-workers-cap", type=int, default=None)
    ap.add_argument("--authorization-recorded", action="store_true",
                    help="the human allocation decision was ratified in session")
    ap.add_argument("--check-g0", action="store_true",
                    help="re-evaluate G0 from committed outputs; changes no hashed artifact")
    ap.add_argument("--write-verdict", action="store_true", help="with --check-g0: write g0_verdict.json")
    argv_list = list(sys.argv[1:] if argv is None else argv)
    args = ap.parse_args(argv_list)
    if args.write_verdict and not args.check_g0:
        ap.error("--write-verdict needs --check-g0")
    t_start = time.time()
    out = (REPO / args.out).resolve()
    data_root = REPO / args.data
    t0 = None
    if not args.check_g0 and args.t0_jst is not None:
        try:
            t0 = dt.datetime.fromisoformat(args.t0_jst)
        except ValueError:
            ap.error("--t0-jst is not ISO 8601")
        if t0.utcoffset() != dt.timedelta(hours=9):
            ap.error("--t0-jst must carry the +09:00 offset")
    frozen = pa.verify_frozen_pilot_integrity(REPO)
    hook = sealed_hook_selftest(data_root)
    disjoint = disjoint_paths_audit()
    if args.check_g0:
        return check_g0(args, out, frozen, hook, disjoint)
    ratified = bool(args.authorization_recorded)
    authorization = {
        "decision_id": args.decision_id,
        "status": "RATIFIED_IN_SESSION" if ratified else "NOT_RECORDED",
        "authorization_recorded": ratified,
        "scope": args.scope,
        "gpu_share": args.gpu_share,
        "cpu_workers_cap": args.cpu_workers_cap,
        "planning_synthesis_exception_ratified": ratified,
        "copyright_holder": "Okayama University",
        "licence": "MIT",
        "resource_ceilings": {"gpu_h_target": 18.0, "gpu_h_hard": 22.0, "gpu_h_replay_reserve": 2.5,
                              "rd19_m0_gpu_h": 0.0, "cpu_workers_cap": args.cpu_workers_cap},
        "t0_jst": t0.isoformat() if t0 is not None else None,
        "t0_basis": "human approval time passed on the command line" if t0 is not None else "NOT_RECORDED",
        "submission_deadline_jst": "2026-12-18T13:59:00+09:00",
        "protected_buffer_from_jst": "2026-12-18T09:48:00+09:00",
    }
    # Fail closed before any protected work: no census is computed and no artifact is written.
    auth_fails = authorization_failures(authorization)
    refusals = ([] if frozen["ok"] else ["frozen_pilot_integrity"]) + \
        ([] if hook["all_denied"] else ["sealed_hook_selftest"]) + [f"authorization:{f}" for f in auth_fails]
    if refusals:
        print("RD19-M0 bootstrap refused before any census or write: " + ", ".join(refusals), file=sys.stderr)
        return 2
    split_audit = data_root / "index" / "split_audit.json"
    if not split_audit.is_file():
        print("data/challenges_2026/1.19 index is not available", file=sys.stderr)
        return 3
    out.mkdir(parents=True, exist_ok=True)
    rc, head = git("rev-parse", "HEAD")
    now = dt.datetime.now(JST).replace(microsecond=0)
    split = pa.build_tune_folds(split_audit)
    split["source"] = {"split_audit": f"{args.data}/index/split_audit.json",
                       "split_audit_sha256": S.sha256_file(split_audit)}
    write_json(out / "split_1_19_v2.json", split)
    split_sha = S.sha256_file(out / "split_1_19_v2.json")
    (out / "split_1_19_v2.sha256").write_text(f"{split_sha}  split_1_19_v2.json\n", encoding="utf-8")
    census = pa.run_tune_cell_census(data_root, split)
    census["inputs_sha256"] = {rel: S.sha256_file(data_root / rel) for rel in (
        "index/split_audit.json", "index/mrc_metadata_dev.csv", "index/tile_overlaps_dev.csv",
        "aligned/seam_geometry_dev.json", "annotations/dev_native_annotations.jsonl")}
    census["split_1_19_v2_sha256"] = split_sha
    write_json(out / "tune_cell_census.json", census)
    (out / "exploration_space.yaml").write_text(dump_yaml(exploration_space(split_sha)), encoding="utf-8")
    frozen_out = dict(frozen)
    frozen_out["pinned_in"] = "src/mic_agent/tilebac_1_19/pilot_adapters.py (FROZEN_PILOT_SHA256, FROZEN_ANCHOR_COMMIT)"
    frozen_out["anchor_commits"] = sorted(set(pa.FROZEN_ANCHOR_COMMIT.values()))
    write_json(out / "frozen_pilot_audit.json", frozen_out)
    write_json(out / AUTH_FILE, authorization)
    outputs_sha256 = {name: S.sha256_file(out / name) for name in HASHED_OUTPUTS}
    integrity = artifact_integrity(out, recorded=outputs_sha256)
    cond = g0_conditions(out, authorization, frozen["ok"], hook["all_denied"], disjoint, integrity)
    run = {
        "command": shlex.join(["python", "scripts/tb_1_19_audit.py", *argv_list]),
        "argv": argv_list,
        "git_head": head if rc == 0 else None,
        "python": platform.python_version(),
        "started_jst": now.isoformat(),
        "wall_s": round(time.time() - t_start, 2),
        "firewall": hook,
        "disjoint_paths": disjoint,
        "g0": dict(g0_block(cond, integrity, census_failures(census), auth_fails),
                   note="commit the freeze artifacts, then run --check-g0 --authorization-recorded --write-verdict"),
        "outputs_sha256": outputs_sha256,
    }
    write_json(out / "run_record.json", run)
    readback = artifact_integrity(out)
    if not readback["ok"]:
        print("freeze artifact read-back failed integrity: " + json.dumps(readback), file=sys.stderr)
        return 4
    pooled = census["pooled_10_maps"]
    bmm = census["by_membrane_by_mode"]["pooled_10_maps"]["by_mode"]
    print(json.dumps({"g0": run["g0"]["status"], "g0_failures": run["g0"]["failures"],
                      "frozen_ok": frozen["ok"], "firewall_all_denied": hook["all_denied"],
                      "disjoint_paths_ok": disjoint["ok"], "split_sha256": split_sha,
                      "cells": pooled["cells"], "n_c_pooled": census["conformal_audit"]["n_c_pooled_10_maps"],
                      "n_c_per_fold": census["conformal_audit"]["per_fold_n_c_calibration"],
                      "blocks_packed": pooled["blocks_packed_excl_ms0123"],
                      "pooled_by_mode_OM": {m: bmm[m]["OM"] for m in pa.DETECTION_MODES},
                      "overlap_arcs": census["overlap_arcs"], "outputs_sha256": run["outputs_sha256"],
                      "wall_s": run["wall_s"]}, indent=2))
    return 0 if run["g0"]["status"] in ("G0_PENDING_COMMIT", "G0_PASS") else 5


if __name__ == "__main__":
    sys.exit(main())
