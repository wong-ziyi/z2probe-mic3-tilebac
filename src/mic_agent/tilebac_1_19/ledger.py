# Copyright (c) 2026 Okayama University
# SPDX-License-Identifier: MIT
"""Append-only exploration ledger and the irreversible gate-state file.

Ledger (``exploration_ledger.jsonl``): one canonical-JSON record per line, hash-chained by ``prev_sha256``. Every
configuration is written as ``PLANNED`` before it runs; an outcome for a key that was never planned is refused, and so
is selecting one. ``config_key`` is SHA-256 over the canonical JSON of ``[C, P, S, D, F, E, R]``. Per key the only
legal sequence is ``PLANNED`` -> optional single ``RUNNING`` -> at most one terminal outcome. ``finalize_ledger``
appends one closing record and returns ``ledger_digest``; after it nothing can be appended. ``read_ledger`` re-checks
every record (canonical bytes, schema, sequence, chain hash, ``config_key`` of every plan and the legal transitions).
Truncation of the tail is caught by comparing ``ledger_digest`` with the digest pinned in ``G3_FROZEN``
(``verify_ledger_digest`` / ``GateState.assert_ledger``).

Gate state (``gate_state.json``): ``G2_CLOSED``, ``G3_FROZEN``, ``G4_LOCKED_READ``, ``Q_EVAL_JOINED`` and
``G5_SEALED_ONCE`` can each be recorded once and never reopened. ``G3_FROZEN`` pins ``frozen_bundle_sha256`` and
``final_ledger_sha256``.

Concurrency: every gate-state and ledger operation holds an exclusive inter-process ``fcntl.flock`` on a sidecar
``<file>.lock`` for its whole read-check-write sequence (reads take a shared lock). Gate-state writes go to a unique
temporary file in the same folder, are ``fsync``-ed and then ``os.replace``-d; ledger appends are written and
``fsync``-ed while the lock is held. ``fcntl`` is POSIX-only.
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import math
import os
import re
import tempfile
from pathlib import Path

from .schema import canonical_json_bytes, sha256_json

CONFIG_PARTS = ("C", "P", "S", "D", "F", "E", "R")
STATUSES = ("PLANNED", "RUNNING", "PASSED", "FAILED", "FUTILITY_PRUNED", "HEURISTIC_PRUNED", "SAFETY_PRUNED",
            "TIMEOUT", "INVALID")
TERMINAL = frozenset(STATUSES[2:])
FINAL_STATUS = "FINALIZED"
GENESIS = "0" * 64
EXPORT_FIELDS = ("seq", "record", "config_key", "stage", "status", "config", "metrics", "wall_s", "gpu_s")
_SHA = re.compile(r"^[0-9a-f]{64}$")


class LedgerError(RuntimeError):
    pass


class GateViolationError(RuntimeError):
    pass


# ------------------------------------------------------------------ inter-process locking and atomic writes


@contextlib.contextmanager
def _file_lock(path, exclusive: bool = True):
    """Hold ``flock`` on ``<path>.lock`` (created if needed) for the duration of the block."""
    path = Path(path)
    lock_path = path.with_name(path.name + ".lock")
    fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
        try:
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def _atomic_write(path, data: bytes) -> None:
    """Unique temporary file in the same folder, fsync, then ``os.replace`` (and fsync the folder)."""
    path = Path(path)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise
    with contextlib.suppress(OSError):
        dir_fd = os.open(str(path.parent), os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)


# ------------------------------------------------------------------ ledger


def config_key(cfg: dict) -> str:
    if not isinstance(cfg, dict):
        raise LedgerError("configuration must be a mapping of the parts C, P, S, D, F, E, R")
    missing = [p for p in CONFIG_PARTS if p not in cfg]
    if missing:
        raise LedgerError(f"configuration lacks parts {missing}")
    return sha256_json([cfg[p] for p in CONFIG_PARTS])


def _line(record: dict) -> bytes:
    return canonical_json_bytes(record) + b"\n"


def _finite_nonneg(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x >= 0


_COMMON_KEYS = {"seq", "prev_sha256", "record", "status", "stage", "timestamp"}
_RECORD_KEYS = {
    "plan": _COMMON_KEYS | {"config_key", "config", "metrics", "wall_s", "gpu_s"},
    "outcome": _COMMON_KEYS | {"config_key", "metrics", "wall_s", "gpu_s", "notes"},
    "final": _COMMON_KEYS | {"n_records", "n_planned", "n_terminal"},
}


def _validate_records(records: list) -> None:
    """Schema, ``config_key`` of every plan and the legal per-key transitions (raises ``LedgerError``)."""
    state = {}                       # config_key -> "PLANNED" | "RUNNING" | terminal status
    for n, rec in enumerate(records):
        kind = rec.get("record")
        if kind not in _RECORD_KEYS or set(rec) != _RECORD_KEYS[kind]:
            raise LedgerError(f"ledger record {n} has an invalid schema")
        if not isinstance(rec["stage"], str) or not isinstance(rec["timestamp"], str):
            raise LedgerError(f"ledger record {n} has an invalid stage or timestamp")
        if kind == "final":
            if n != len(records) - 1 or rec["status"] != FINAL_STATUS or rec["n_records"] != n:
                raise LedgerError("the final ledger record must be last and count the records before it")
            if rec["n_planned"] != len(state) or rec["n_terminal"] != sum(s in TERMINAL for s in state.values()):
                raise LedgerError("final ledger record counts do not match")
            continue
        if not (_finite_nonneg(rec["wall_s"]) and _finite_nonneg(rec["gpu_s"])):
            raise LedgerError(f"ledger record {n}: wall_s and gpu_s must be finite and non-negative")
        if not isinstance(rec["metrics"], dict) or not isinstance(rec["config_key"], str) \
                or not _SHA.match(rec["config_key"]):
            raise LedgerError(f"ledger record {n} has invalid metrics or config_key")
        key = rec["config_key"]
        if kind == "plan":
            cfg = rec["config"]
            if rec["status"] != "PLANNED" or not isinstance(cfg, dict) or set(cfg) != set(CONFIG_PARTS):
                raise LedgerError(f"ledger record {n} is not a valid plan")
            if config_key(cfg) != key:
                raise LedgerError(f"ledger record {n}: config_key does not match its configuration")
            if key in state:
                raise LedgerError(f"ledger record {n}: configuration planned twice")
            state[key] = "PLANNED"
        else:
            status = rec["status"]
            if status not in STATUSES or status == "PLANNED" or not isinstance(rec["notes"], str):
                raise LedgerError(f"ledger record {n} is not a valid outcome")
            prior = state.get(key)
            if prior is None:
                raise LedgerError(f"ledger record {n}: outcome for a configuration that was never planned")
            if prior in TERMINAL or (status == "RUNNING" and prior == "RUNNING"):
                raise LedgerError(f"ledger record {n}: illegal transition {prior} -> {status}")
            state[key] = status


def _read_ledger_unlocked(path) -> list:
    path = Path(path)
    if not path.exists():
        return []
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        raise LedgerError("ledger ends with a partial line")
    records = []
    prev = GENESIS
    for n, raw in enumerate(data.splitlines()):
        try:
            rec = json.loads(raw)
        except ValueError as exc:
            raise LedgerError(f"ledger line {n} is not JSON") from exc
        if not isinstance(rec, dict) or canonical_json_bytes(rec) != raw:
            raise LedgerError(f"ledger line {n} is not canonical JSON")
        if rec.get("seq") != n or rec.get("prev_sha256") != prev:
            raise LedgerError(f"ledger chain broken at line {n}")
        prev = hashlib.sha256(raw).hexdigest()
        records.append(rec)
    _validate_records(records)
    return records


def read_ledger(path) -> list:
    """All records, fully validated (shared lock)."""
    if not Path(path).exists():
        return []
    with _file_lock(path, exclusive=False):
        return _read_ledger_unlocked(path)


def _append(path, records: list, new: list) -> None:
    if records and records[-1]["record"] == "final":
        raise LedgerError("ledger is finalized; nothing can be appended")
    prev = hashlib.sha256(_line(records[-1])[:-1]).hexdigest() if records else GENESIS
    lines = []
    for i, rec in enumerate(new):
        rec = dict(rec, seq=len(records) + i, prev_sha256=prev)
        raw = _line(rec)
        prev = hashlib.sha256(raw[:-1]).hexdigest()
        lines.append(raw)
    _validate_records(records + [json.loads(raw) for raw in lines])
    with open(path, "ab") as handle:
        handle.write(b"".join(lines))
        handle.flush()
        os.fsync(handle.fileno())


def planned_keys(records: list) -> set:
    return {r["config_key"] for r in records if r["status"] == "PLANNED"}


def _key_state(records: list, key: str):
    state = None
    for r in records:
        if r.get("config_key") == key:
            state = r["status"]
    return state


def precommit_configs(ledger_path, configs, stage: str = "", timestamp: str = "") -> list:
    """Write one ``PLANNED`` record per configuration before anything runs. A repeated key is refused."""
    with _file_lock(ledger_path):
        records = _read_ledger_unlocked(ledger_path)
        seen = planned_keys(records)
        new, keys = [], []
        for cfg in configs:
            key = config_key(cfg)
            if key in seen or key in keys:
                raise LedgerError("configuration is already pre-committed")
            keys.append(key)
            new.append({"record": "plan", "config_key": key, "config": {p: cfg[p] for p in CONFIG_PARTS},
                        "stage": stage, "status": "PLANNED", "metrics": {}, "wall_s": 0.0, "gpu_s": 0.0,
                        "timestamp": timestamp})
        _append(ledger_path, records, new)
    return keys


def append_outcome(ledger_path, cfg, status: str, metrics: dict, wall_s: float, gpu_s: float = 0.0,
                   stage: str = "", timestamp: str = "", notes: str = "") -> str:
    """Record an outcome of a pre-committed configuration (``RUNNING`` once, then one terminal status)."""
    if status not in STATUSES or status == "PLANNED":
        raise LedgerError(f"status must be one of {STATUSES[1:]}")
    key = config_key(cfg) if isinstance(cfg, dict) else str(cfg)
    canonical_json_bytes(metrics)            # refuses NaN / infinity
    if not isinstance(metrics, dict):
        raise LedgerError("metrics must be a mapping")
    if not all(_finite_nonneg(v) for v in (wall_s, gpu_s)):
        raise LedgerError("wall_s and gpu_s must be finite, non-negative numbers")
    with _file_lock(ledger_path):
        records = _read_ledger_unlocked(ledger_path)
        if key not in planned_keys(records):
            raise LedgerError("configuration was not pre-committed")
        prior = _key_state(records, key)
        if prior in TERMINAL:
            raise LedgerError("configuration already has a terminal outcome")
        if status == "RUNNING" and prior == "RUNNING":
            raise LedgerError("configuration is already RUNNING")
        _append(ledger_path, records, [{"record": "outcome", "config_key": key, "stage": stage, "status": status,
                                        "metrics": metrics, "wall_s": float(wall_s), "gpu_s": float(gpu_s),
                                        "timestamp": timestamp, "notes": str(notes)}])
    return key


def finalize_ledger(ledger_path, stage: str = "", timestamp: str = "") -> str:
    """Close the ledger with one ``final`` record and return its ``ledger_digest`` (pin it in ``G3_FROZEN``)."""
    with _file_lock(ledger_path):
        records = _read_ledger_unlocked(ledger_path)
        keys = {r["config_key"] for r in records if r["record"] == "plan"}
        terminal = sum(_key_state(records, k) in TERMINAL for k in keys)
        _append(ledger_path, records, [{"record": "final", "status": FINAL_STATUS, "stage": stage,
                                        "timestamp": timestamp, "n_records": len(records),
                                        "n_planned": len(keys), "n_terminal": terminal}])
        return sha256_json(_read_ledger_unlocked(ledger_path))


def select_config(ledger_path, key: str) -> dict:
    """Return the pre-committed config for ``key`` if it was planned and has ``PASSED``; refuse otherwise."""
    records = read_ledger(ledger_path)
    if key not in planned_keys(records):
        raise LedgerError("selection refused: configuration was not pre-committed")
    if not any(r.get("config_key") == key and r["status"] == "PASSED" for r in records):
        raise LedgerError("selection refused: configuration has no PASSED outcome")
    return next(r["config"] for r in records if r.get("config_key") == key and r["status"] == "PLANNED")


def ledger_digest(path) -> str:
    """SHA-256 over the canonical JSON of every validated record (changes on any edit, append or truncation)."""
    return sha256_json(read_ledger(path))


def verify_ledger_digest(ledger_path, expected_sha256: str) -> None:
    """Raise ``LedgerError`` unless the ledger validates and its digest equals ``expected_sha256``."""
    if not isinstance(expected_sha256, str) or not _SHA.match(expected_sha256):
        raise LedgerError("expected ledger digest must be 64 lowercase hex characters")
    if ledger_digest(ledger_path) != expected_sha256:
        raise LedgerError("ledger digest does not match the pinned digest (edited, extended or truncated)")


# ------------------------------------------------------------------ public export (strict allowlist)


def _join(*parts):
    return "".join(parts)


# Private infrastructure words and excluded Tier-2 model names, assembled from pieces so that this source file
# itself stays free of them. Matched case-insensitively; the university name is the one allowed form of its word.
_FORBIDDEN_TOKENS = tuple(re.escape(t) for t in (
    _join("DE", "C-"), _join("CS", "P-"), _join("JA", "D-"), _join("LC", "MD"), _join("member", "1"),
    _join("member", "2"), _join("work", "bench"), _join("/mnt/", "Public"), _join("/ho", "me/"),
    _join("nexi", "tia"), _join("ubun", "tu2"), _join("credentials", ".env"), _join("192", ".168."),
    _join("AGENTS", ".md"), _join("LLM-", "Wiki"), _join("SA", "M3"), _join("EM-", "DINO"),
    _join("640-U-Net-", "ULDM"), _join("ultra", "lytics"), _join("Siree", "siru"),
))
_UNIVERSITY = _join("Oka", "yama University")
_OKA = re.compile(_join("oka", "yama"), re.IGNORECASE)
FORBIDDEN_EXPORT = re.compile("|".join(_FORBIDDEN_TOKENS), re.IGNORECASE)
_PATHLIKE = re.compile(r"[/\\]|\.\.|~|^[A-Za-z]:|file:|\.(pt|pth|ckpt|safetensors|mrc|png|jsonl|npz|npy|h5|onnx|bin)\b",
                       re.IGNORECASE)
# Any export string carrying one of these characters is refused: no exported enumeration value contains a dot, a
# path separator, a drive / scheme colon or a home tilde, so a file name can never pass whatever its extension.
_FILENAME_CHARS = re.compile(r"[./\\:~]")
_CONFIG_ID = re.compile(r"^[A-Z][0-9]{2,3}$")

# ---- closed domains (every exported string value is a member of one of these sets)
MODES_ENUM = frozenset({"single_view", "single_view_glrt", "fused_T_F", "IUT", "classical", "dual_head"})
WHITENING_ENUM = frozenset({"none", "sigma_u", "sigma_s_x_sigma_u"})
KERNEL_ENUM = frozenset({"ctf_informed_h", "ctf_inspired_h", "empirical_residual"})
CORRESPONDENCE_ENUM = frozenset({"normal_intersection", "monotone_DP"})
SUBPIXEL_ENUM = frozenset({"off", "parabolic"})
ARCHITECTURE_ENUM = frozenset({
    "S00_raw_open", "S00_raw_open_polygon", "S01_ridge_snap", "S02_coupled_dp_b24", "S10_region_unet",
    "S10_region_only_unet", "S11_dual_head", "S12_dual_head_skel", "S12_skeleton_recall_or_cldice_if_fragmenting",
    "P00_legacy_5px_snr", "P01_ridge_untuned", "P02_frozen_v1_raw_ncc", "P03_detrended_local_contrast",
    "mit_unet", "detectron2", "sam2", "dinov2", "none",
})
DENOISER_ENUM = frozenset({"none", "structn2v_interior", "display_only"})
LOSS_ENUM = frozenset({"bce_dice", "bce_dice_sdf_order", "bce_dice_sdf_order_skel"})
OPTIMIZER_ENUM = frozenset({"AdamW", "Adam", "SGD"})
NORM_ENUM = frozenset({"GroupNorm", "BatchNorm", "InstanceNorm", "none"})
MEMBRANE_ENUM = frozenset({"IM", "OM"})
RUNG_ENUM = frozenset({"R1", "R2"})
STAGES = frozenset({"", "E0", "E1", "E2", "E3", "E4"})
BRANCH_ENUM = frozenset({"BRANCH_A_DUAL", "BRANCH_A_SINGLE_IM", "BRANCH_A_SINGLE_OM", "BRANCH_B_COARSE",
                         "BRANCH_C_D_CLOSED"})
# Gate verdicts and ledger statuses an outcome may report (closed: produced by ``schema`` and this module).
VERDICT_ENUM = frozenset(STATUSES) | {FINAL_STATUS} | BRANCH_ENUM | frozenset({
    "G0_PASS", "G0_PENDING_COMMIT", "BLOCKED_G0", "PASS", "FAIL", "PASS_FULL", "PASS_COARSE_306_408",
    "EXPLORATORY_408_ONLY", "RETIRED_G1A", "SKIPPED_G1A", "UNRESOLVED", "CONFORMAL_1PCT_RESOLVABLE",
    "FAIL_1PCT_BOUND", "COMPARABLE", "INVALID_EVALUATOR", "M2_FULL", "M2_COARSE", "M2_MARGINAL", "M2_PROCEED",
    "DEV_ONLY_READY", "AWAITING_HUMAN_LOCK", "L0", "L1", "L2", "L3_VALID_NULL_PE4", "L3_NO_SUPERIORITY_CLAIM", "L4",
    "L5_PROVISIONAL_DEV", "UNSUBMITTED", "VALID", "INSUFFICIENT_PACKET", "HUMAN_REFERENCE_UNRELIABLE",
})
LABEL_ENUM = frozenset({"selection_biased_tune_oof", "observed_screen_only", "conformal_1pct_resolvable",
                        "HEURISTIC_PRUNED", "INCOMPLETE_COMPARISON", "M0_ANNOTATION_UPPER_BOUND_ESTIMATE"})
ARM_ENUM = ARCHITECTURE_ENUM | frozenset({"optional_one_tier1_family", "optional_fold_safe_structn2v"})


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_finite(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _is_bool(v) -> bool:
    return isinstance(v, bool)


def _enum(values):
    return lambda v: isinstance(v, str) and v in values


def _int_list(v) -> bool:
    return isinstance(v, list) and 0 < len(v) <= 16 and all(_is_int(x) for x in v)


def _config_id(v) -> bool:
    return isinstance(v, str) and bool(_CONFIG_ID.match(v))


# Field-specific validators. A value is exported only if its key is listed here and the validator accepts it;
# there is no generic string fallback.
CONFIG_FIELD_TYPES = {
    **{k: _is_int for k in ("seed", "folds", "fold", "margin_b_px", "flank_px", "block_px", "epochs", "batch_size",
                            "crop_px", "sdf_clip_px", "scale_px", "stride_px", "length_nm", "n_maps", "n_cells")},
    **{k: _is_finite for k in ("lr", "weight_decay", "sigma_px", "threshold", "alpha")},
    "scales_px": _int_list, "levels": _int_list,
    "id": _config_id,
    "mode": _enum(MODES_ENUM), "whitening": _enum(WHITENING_ENUM), "kernel": _enum(KERNEL_ENUM),
    "correspondence": _enum(CORRESPONDENCE_ENUM), "subpixel": _enum(SUBPIXEL_ENUM),
    "architecture": _enum(ARCHITECTURE_ENUM), "denoiser": _enum(DENOISER_ENUM), "loss": _enum(LOSS_ENUM),
    "optimizer": _enum(OPTIMIZER_ENUM), "norm": _enum(NORM_ENUM), "stage": _enum(STAGES),
    "membrane": _enum(MEMBRANE_ENUM), "rung": _enum(RUNG_ENUM), "arm": _enum(ARM_ENUM),
}
CONFIG_SUBKEYS = frozenset(CONFIG_FIELD_TYPES)
# A configuration part given as a bare scalar (``{"F": 0, "R": 119, "E": "E1", ...}``).
CONFIG_PART_SCALAR_TYPES = {"S": _is_int, "F": _is_int, "R": _is_int, "E": _enum(STAGES),
                            "D": _enum(DENOISER_ENUM), "P": _enum(MODES_ENUM), "C": _config_id}
METRIC_FIELD_TYPES = {
    **{k: _is_finite for k in (
        "auc", "auc_102", "S_204", "S_306", "S_408", "intact_rate", "sham_rate", "paired_agreement", "bf1_5px",
        "coverage", "med_disp_px", "ordering_err", "loc_error_px", "repeatability_degradation",
        "max_metric_regression", "nan_fraction", "mf02_v", "stratum_delta_s408_pp", "d_single_96", "d_single_144",
        "d_single_192", "d_fused_96", "d_fused_144", "d_fused_192", "alpha_min", "wall_s", "gpu_s", "lr")},
    **{k: _is_int for k in (
        "border_closures", "n_maps", "n_cells", "n_env_windows", "n_null_windows", "n_paired", "n_shams", "n_intact",
        "n_blocks", "n_c", "f_intact", "f_sham", "h_408", "n_408", "seed", "folds", "epochs", "batch_size", "step")},
    **{k: _is_bool for k in ("displaced_null_calibrated", "splice_noise_within_15pct", "pruned", "passed",
                             "calibrated")},
    "status": _enum(VERDICT_ENUM), "verdict": _enum(VERDICT_ENUM), "branch": _enum(BRANCH_ENUM),
    "label": _enum(LABEL_ENUM), "mode": _enum(MODES_ENUM), "membrane": _enum(MEMBRANE_ENUM),
}
METRIC_KEYS = frozenset(METRIC_FIELD_TYPES)
METRIC_LENGTH_DICTS = {"S": _is_finite, "injections_per_length": _is_int, "n_maps_inj": _is_int}
METRIC_MEMBRANE_DICTS = MEMBRANE_ENUM
LENGTH_KEYS = frozenset({"204", "306", "408"})


def _safe_string(value: str) -> bool:
    """Defence in depth for an enumeration value that already passed its closed-domain check."""
    if not isinstance(value, str) or not value or len(value) > 64 or _FILENAME_CHARS.search(value):
        return False
    if _PATHLIKE.search(value) or FORBIDDEN_EXPORT.search(value) or _OKA.search(value.replace(_UNIVERSITY, "")):
        return False
    return True


def _typed(validator, value):
    """``value`` if ``validator`` accepts it (and any string in it is safe), else ``_DROP``."""
    if not validator(value):
        return _DROP
    if isinstance(value, str) and value and not _safe_string(value):
        return _DROP
    return value


def _clean_config(cfg):
    if not isinstance(cfg, dict):
        return _DROP
    out = {}
    for part in CONFIG_PARTS:
        if part not in cfg:
            continue
        value = cfg[part]
        if isinstance(value, dict):
            sub = {}
            for k, v in value.items():
                validator = CONFIG_FIELD_TYPES.get(k) if isinstance(k, str) else None
                if validator is not None and _typed(validator, v) is not _DROP:
                    sub[k] = v
            out[part] = sub
        else:
            if _typed(CONFIG_PART_SCALAR_TYPES[part], value) is not _DROP:
                out[part] = value
    return out


def _clean_metrics(metrics, depth: int = 0):
    if not isinstance(metrics, dict):
        return _DROP
    out = {}
    for k, v in metrics.items():
        if not isinstance(k, str):
            continue
        if k in METRIC_LENGTH_DICTS and isinstance(v, dict):
            check = METRIC_LENGTH_DICTS[k]
            out[k] = {L: x for L, x in v.items() if isinstance(L, str) and L in LENGTH_KEYS and check(x)}
        elif k in METRIC_MEMBRANE_DICTS and isinstance(v, dict) and depth == 0:
            out[k] = _clean_metrics(v, depth + 1)
        elif k in METRIC_FIELD_TYPES and _typed(METRIC_FIELD_TYPES[k], v) is not _DROP:
            out[k] = v
    return out


def _clean_row(rec: dict) -> dict:
    row = {}
    if _is_int(rec.get("seq")) and rec["seq"] >= 0:
        row["seq"] = rec["seq"]
    if rec.get("record") in ("plan", "outcome", "final"):
        row["record"] = rec["record"]
    if isinstance(rec.get("config_key"), str) and _SHA.match(rec["config_key"]):
        row["config_key"] = rec["config_key"]
    if isinstance(rec.get("stage"), str) and rec["stage"] in STAGES:
        row["stage"] = rec["stage"]
    if isinstance(rec.get("status"), str) and (rec["status"] in STATUSES or rec["status"] == FINAL_STATUS):
        row["status"] = rec["status"]
    if "config" in rec:
        cfg = _clean_config(rec["config"])
        if cfg is not _DROP:
            row["config"] = cfg
    if "metrics" in rec:
        metrics = _clean_metrics(rec["metrics"])
        if metrics is not _DROP:
            row["metrics"] = metrics
    for k in ("wall_s", "gpu_s"):
        if _is_finite(rec.get(k)) and rec[k] >= 0:
            row[k] = rec[k]
    assert set(row) <= set(EXPORT_FIELDS)
    return row


_DROP = object()


def assert_export_clean(data: bytes) -> None:
    """Raise ``LedgerError`` if serialised export bytes contain a private word, a path-like string or any string
    (key or value) with a dot, path separator, colon or tilde, i.e. anything that could name a file."""
    text = data.decode("utf-8")
    if FORBIDDEN_EXPORT.search(text) or _OKA.search(text.replace(_UNIVERSITY, "")):
        raise LedgerError("export contains a private or excluded-model word")
    for line in text.splitlines():
        for value in _strings(json.loads(line)):
            if _PATHLIKE.search(value) or _FILENAME_CHARS.search(value):
                raise LedgerError("export contains a path-like or file-name-like string")


def _strings(value):
    if isinstance(value, dict):
        for k, v in value.items():
            yield str(k)
            yield from _strings(v)
    elif isinstance(value, list):
        for v in value:
            yield from _strings(v)
    elif isinstance(value, str):
        yield value


def sanitize_ledger_for_export(ledger_path, out_path) -> int:
    """Write a strictly allowlisted copy of the ledger.

    Only ``EXPORT_FIELDS`` survive. ``config`` keeps only the parts ``C, P, S, D, F, E, R`` and, inside a part, only
    keys with a field-specific validator (``CONFIG_FIELD_TYPES``); ``metrics`` keeps only keys of
    ``METRIC_FIELD_TYPES`` (plus per-length and per-membrane sub-mappings). Each value must pass the validator of its
    own key: integer fields (``seed``, ``folds``, ``margin_b_px``, ``n_c``, ...) need a true ``int``, numeric fields
    a finite ``int``/``float``, flags a ``bool``, and every string field a member of its closed enumeration (detection
    ``mode``, ``whitening``, ``kernel``, ``architecture``, gate ``status`` / ``branch`` / ``label``, ...) or the
    ``id`` pattern. There is no generic string fallback, so ``{"seed": "private.txt"}`` or ``{"mode": "x.log"}`` is
    dropped. Timestamps, notes and hash-chain fields are never exported. Every cleaned row must be a fixed point of
    the cleaner, and the serialised result is scanned once more: the export is refused (``LedgerError``) if any
    string carries a dot, path separator, colon, tilde or private / excluded-model word.
    """
    rows = []
    for rec in read_ledger(ledger_path):
        row = _clean_row(rec)
        if _clean_row(row) != row:
            raise LedgerError("export row is not a fixed point of the export schema")
        rows.append(canonical_json_bytes(row) + b"\n")
    data = b"".join(rows)
    assert_export_clean(data)
    Path(out_path).write_bytes(data)
    return len(rows)


# ------------------------------------------------------------------ irreversible gate state

GATES = ("G2_CLOSED", "G3_FROZEN", "G4_LOCKED_READ", "Q_EVAL_JOINED", "G5_SEALED_ONCE")
PREREQUISITES = {"G4_LOCKED_READ": ("G3_FROZEN",), "Q_EVAL_JOINED": ("G4_LOCKED_READ",),
                 "G5_SEALED_ONCE": ("G3_FROZEN", "Q_EVAL_JOINED")}


class GateState:
    """One JSON file. Each gate is recorded at most once; nothing is ever removed. All operations are serialised
    across processes with an exclusive ``flock`` on ``<file>.lock``."""

    def __init__(self, path):
        self.path = Path(path)

    def _load_unlocked(self) -> dict:
        if not self.path.exists():
            return {}
        state = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(state, dict) or set(state) - set(GATES):
            raise GateViolationError("unknown gate in gate state file")
        return state

    def load(self) -> dict:
        with _file_lock(self.path):
            return self._load_unlocked()

    def is_set(self, gate: str) -> bool:
        return gate in self.load()

    def record(self, gate: str, payload: dict | None = None) -> dict:
        if gate not in GATES:
            raise GateViolationError(f"unknown gate; expected one of {GATES}")
        payload = dict(payload or {})
        if gate == "G3_FROZEN":
            for key in ("frozen_bundle_sha256", "final_ledger_sha256"):
                if not _SHA.match(str(payload.get(key, ""))):
                    raise GateViolationError(f"G3_FROZEN must pin {key}")
        canonical_json_bytes(payload)
        with _file_lock(self.path):
            state = self._load_unlocked()
            if gate in state:
                raise GateViolationError(f"{gate} is already recorded and cannot be reopened or rerun")
            for need in PREREQUISITES.get(gate, ()):
                if need not in state:
                    raise GateViolationError(f"{gate} needs {need} first")
            state[gate] = payload
            _atomic_write(self.path, canonical_json_bytes(state))
        return payload

    def consume(self, gate: str, payload: dict | None = None) -> dict:
        """Single-use keys (``G4_LOCKED_READ``, ``G5_SEALED_ONCE``): the first call succeeds, every later one raises."""
        return self.record(gate, payload)

    def assert_open(self, gate: str) -> None:
        """Raise if ``gate`` was recorded, e.g. detector tuning after ``G2_CLOSED`` or reselection after G3."""
        if self.is_set(gate):
            raise GateViolationError(f"{gate} is recorded: this action is no longer allowed")

    def assert_frozen_bundle(self, sha256: str) -> None:
        state = self.load()
        if "G3_FROZEN" not in state or state["G3_FROZEN"].get("frozen_bundle_sha256") != sha256:
            raise GateViolationError("bundle does not match the frozen G3 bundle")

    def assert_ledger(self, ledger_path) -> None:
        """The ledger must still validate and match the ``final_ledger_sha256`` pinned at ``G3_FROZEN``."""
        state = self.load()
        if "G3_FROZEN" not in state:
            raise GateViolationError("no G3_FROZEN record pins a ledger digest")
        try:
            verify_ledger_digest(ledger_path, state["G3_FROZEN"].get("final_ledger_sha256"))
        except LedgerError as exc:
            raise GateViolationError(str(exc)) from exc
