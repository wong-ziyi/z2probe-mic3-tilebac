# Copyright (c) 2026 Okayama University
# SPDX-License-Identifier: MIT
"""Single locked-dev falsification re-read of the frozen v1.1.0 geometry (Protocol Amendment 3c). Dry run by default.

The run is refused unless ``--confirm-human-reread-authorization`` is passed; ``--dry-run`` verifies every frozen
input and opens no file below ``--data-root``. Both need ``--bundle-sha256``, the SHA-256 of the authorized
frozen bundle: the bytes of ``--frozen-bundle`` are compared with it before the bundle is parsed. This module has
no import side effect: ``main`` installs and locks the ``LOCKED_DEV_ONCE`` firewall before numpy, scipy or torch
load and before any data path is touched.

Fail-closed checks, all before anything is written: the frozen bundle, the frozen split file, the amendment text,
the ``v0.1.0`` locked summary, every pinned code hash (v1.1.0 code, the ``v0.1.0`` library modules and the
``v0.1.0`` evaluator module ``locked_eval.py``), and the five pinned fp32 Stage-1 checkpoints (byte length
and SHA-256 against both the bundle and ``geometry_b1_1.FROZEN_B1_CKPT_SHA256``; float32 storage only). A path,
argument or index row that names the sealed partition, a sealed SearchMap or a tune SearchMap is refused, and
``--out`` must not exist.

A live run has two phases.

1. Autonomous prediction. The tiles of the six locked-dev SearchMaps are listed from ``index/split_audit.json``
   and ``index/mrc_metadata_dev.csv`` only. Per tile: the 4x features, the equal-weight mean (1/5) of the
   inverse-TTA-4 probability maps of the five checkpoints, ``geometry_b1_1.stage1_contours`` and
   ``geometry_b1_1.snap_b1_1_c`` at the fixed thresholds ``t_int = 0.50``, ``t_bnd = 0.35`` (optionally
   ``snap_b1_1_b`` as an ablation row), and the annotation-free ``M23`` morphometry of the paired runs. The
   annotation file cannot be opened in this phase: an audit hook refuses it until the predictions and
   ``predictions_sha256.json`` are on disk.
2. Evaluator scoring. The digests of the prediction files are re-verified, and only then is the locked-dev
   annotation index opened. The contours that are scored are the bytes that were hashed. The official metric is
   ``morphometry.compute_s0_boundary_metrics`` on the curve collection of the tune run, with the supplementary
   strict point-wise values beside it. The result is compared with the untouched ``v0.1.0`` locked read and the
   falsification bar of the amendment is evaluated.

Every output carries the label ``prior_exposed_reread (falsification comparison vs v0.1.0 4d57361)``.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import io
import json
import math
import os
import pickletools
import re
import stat
import subprocess
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from mic_agent.tilebac_1_19 import isolation  # noqa: E402  (pure: no numpy, no file access at import)
from mic_agent.tilebac_1_19 import schema as S  # noqa: E402

LOCKED_MODE = "LOCKED_DEV_ONCE"
LABEL = "prior_exposed_reread (falsification comparison vs v0.1.0 4d57361)"
BUNDLE_SCHEMA = "tb_1_19_v11_frozen_bundle_v1"
SUMMARY_SCHEMA = "tb_1_19_v11_locked_reread_summary_v1"
PRIMARY_ARM, ABLATION_ARM = "B1.1-C", "B1.1-B"
T_INT, T_BND = 0.50, 0.35
TTA = 4
FOLDS = (0, 1, 2, 3, 4)
ENSEMBLE_RULE = "equal_1_over_5_inverse_tta4_fp32"
PROB_KEYS = ("om_int", "om_bnd", "im_bnd")
FLOAT_STORAGE = "FloatStorage"
BAR = {"delta_bf1_min": 0.03, "maps_won_min": 5, "n_locked_maps": 6, "border_closures_max": 0,
       "ordering_error_max": 0.02}
DEFAULT_BUNDLE = "bench/results/2026-12-17-1-19-v11-freeze/frozen_bundle.json"
DEFAULT_BASELINE = "bench/results/2026-12-16-1-19-rd-m4-locked/locked_read_summary.json"
DEFAULT_SPLIT = "bench/results/2026-12-16-1-19-rd-m0/split_1_19_v2.json"
DEFAULT_DATA_ROOT = "data/challenges_2026/1.19"
AMENDMENT_REL = "knowledge/handoff/protocol_amendment_3c_locked_reread_2026_12_17.md"
SPLIT_FILE, METADATA_FILE = "index/split_audit.json", "index/mrc_metadata_dev.csv"
ANNOTATION_NAME = "dev_native_annotations.jsonl"
V11_CODE_PATHS = (
    "colab/run_1_19_v11_al.py", "colab/run_1_19_v11_geom.py", "scripts/tb_1_19_dashboard_v11.py",
    "scripts/tb_1_19_v11_al.py", "scripts/tb_1_19_v11_b1_1.py", "scripts/tb_1_19_v11_freeze.py",
    "scripts/tb_1_19_v11_geometry.py", "scripts/tb_1_19_v11_locked_reread.py", "scripts/tb_1_19_v11_reg.py",
    "src/mic_agent/tilebac_1_19/al_v11.py", "src/mic_agent/tilebac_1_19/geometry_b1_1.py",
    "src/mic_agent/tilebac_1_19/geometry_v11.py", "src/mic_agent/tilebac_1_19/registration_v11.py")
V0_EVALUATOR_PATHS = ("src/mic_agent/tilebac_1_19/locked_eval.py",)
PREDICTION_FILES = {PRIMARY_ARM: "predictions_b1_1_c.npz", ABLATION_ARM: "predictions_b1_1_b.npz"}
INDEX_JSON, MORPH_JSON, DIGEST_JSON = "predictions_index.json", "predictions_morphometry.json", \
    "predictions_sha256.json"
SUMMARY_JSON, NOTES_MD, RECORD_JSON = "locked_reread_summary.json", "NOTES.md", "run_record.json"
FAILURE_JSON = "reread_failure.json"
MAX_WORKERS = 24
FILE_LIMIT_BYTES = 10 * 2 ** 20
MEMBRANES = ("OM", "IM")
STRATA = (("pooled", MEMBRANES), ("OM", ("OM",)), ("IM", ("IM",)))
MATCH_PX, PAIR_SLACK_PX = 8.0, 8.0                 # as in the tune curve collection
STRICT_TOLERANCE_PX = 5.0
REFERENCE_KIND = "autonomous_vs_prior_contour"
STRICT_COUNT_KEYS = ("strict_hit_p", "strict_n_pred_ver", "strict_hit_r", "strict_n_ref")
ARC_MIN_ROWS = 96
MORPH_CONFIG = "M23"
MORPH_SMOOTH_SIGMA, MORPH_OFFSET_SIGMA, MORPH_EXTRA_MARGIN = 4.0, 8.0, 8
MORPH_KAPPA_NM = (102, 204, 408)
MORPH_BIOMARKERS = ("d_peri_nm", "d_peri_dp_nm", "H_d", "kappa_102", "kappa_204", "kappa_408", "kappa_abs_102",
                    "kappa_abs_204", "kappa_abs_408")
_BANNED = ("thick" "ness", "rup" "ture", "les" "ion", "ly" "sis", "tur" "gor", "hoop" " stress")
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_STORAGE_RE = re.compile(r"\b([A-Za-z]+Storage)\b")
_STAGE = {"references_released": False, "guard_installed": False}
PREDICT = None                                      # test seam: replaces geometry_v11.predict_tile_4x when set

np = ndimage = cKDTree = None                       # set by load_libraries(), after the firewall is locked
G = M = U = V = B = LE = None


class Refused(Exception):
    """A request that is refused before anything is written (exit code 2)."""


class ReferenceGuardViolation(PermissionError):
    """The annotation file was requested before the predictions were persisted and verified."""


class _RefusingParser(argparse.ArgumentParser):
    def error(self, message):
        print(f"REFUSED: invalid arguments: {message}", file=sys.stderr)
        raise SystemExit(2)


# ====================================================================== firewall, libraries, small helpers


def install_firewall() -> None:
    """Install and lock ``LOCKED_DEV_ONCE`` and the reference guard. Called first by ``main`` and by workers."""
    isolation.install_audit_hook(LOCKED_MODE, repo_root=REPO)
    isolation.lock_firewall_permanently()
    install_reference_guard()


def install_reference_guard() -> None:
    """Refuse every ``open`` of the annotation file until ``release_references`` was called (never in a worker)."""
    if _STAGE["guard_installed"]:
        return

    def hook(event, args, _state=_STAGE, _name=ANNOTATION_NAME):
        if event != "open" or not args or _state["references_released"]:
            return
        try:
            text = os.fspath(args[0])
        except TypeError:
            return
        if isinstance(text, bytes):
            text = os.fsdecode(text)
        if os.path.basename(text) == _name:
            raise ReferenceGuardViolation("the annotation file may not be opened before the predictions are "
                                          "persisted and their digests verified")

    sys.addaudithook(hook)
    _STAGE["guard_installed"] = True


def release_references() -> None:
    _STAGE["references_released"] = True


def load_libraries() -> None:
    """Import numpy, scipy and the pure library modules. ``main`` calls this after the firewall is locked."""
    global np, ndimage, cKDTree, G, M, U, V, B, LE
    if np is not None:
        return
    import numpy
    from scipy import ndimage as _ndimage
    from scipy.spatial import cKDTree as _tree

    from mic_agent.tilebac_1_19 import geometry, geometry_b1_1, geometry_v11, locked_eval, morphometry, unet
    np, ndimage, cKDTree = numpy, _ndimage, _tree
    G, M, U, V, B, LE = geometry, morphometry, unet, geometry_v11, geometry_b1_1, locked_eval


def repo_path(text) -> Path:
    return Path(text) if Path(text).is_absolute() else REPO / text


def public_path(path) -> str:
    """A path as written into the outputs: relative to the repository, else its last component only."""
    p = Path(path)
    try:
        return str(p.resolve().relative_to(REPO))
    except ValueError:
        return p.name


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def clean(value):
    """JSON-safe copy: numpy values to Python, non-finite floats to ``None``, keys to ``str``."""
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [clean(v) for v in value]
    if np is not None and isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, bool) or (np is not None and isinstance(value, np.bool_)):
        return bool(value)
    if isinstance(value, int) or (np is not None and isinstance(value, np.integer)):
        return int(value)
    if isinstance(value, float) or (np is not None and isinstance(value, np.floating)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    return value


def json_bytes(value) -> bytes:
    return (json.dumps(clean(value), indent=1, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def atomic_write(path: Path, raw: bytes) -> None:
    """Write ``raw`` to a new file beside ``path``, flush it to disk and rename it into place."""
    tmp = path.with_name(path.name + ".tmp")
    fd = os.open(tmp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    try:
        try:
            view = memoryview(raw)
            while view:
                view = view[os.write(fd, view):]
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def forbidden_text(text) -> str | None:
    """Reason ``text`` names the sealed partition, a sealed SearchMap or a tune SearchMap, else ``None``."""
    text = str(text)
    if "sealed_test" in text.lower():
        return "it names the sealed partition"
    if any(i in text for i in S.SEALED_IDS):
        return "it names a sealed SearchMap"
    if any(i in text for i in S.TUNE_IDS):
        return "it names a tune SearchMap"
    return None


def checked_file(path, what: str) -> Path:
    """An existing regular file reached through no symbolic link, or ``Refused``."""
    try:
        return LE.assert_no_symlink_path(Path(path), must_exist=True, expect_dir=False, what=what)
    except (OSError, ValueError) as exc:
        raise Refused(f"{what} refused ({type(exc).__name__}): {public_path(path)}") from exc


def read_pinned(path, what: str, digest=None) -> bytes:
    """The bytes of a pinned input file, read once; with ``digest`` they must match it."""
    raw = checked_file(path, what).read_bytes()
    if digest is not None and sha256_bytes(raw) != digest:
        raise Refused(f"{what}: SHA-256 differs from the frozen bundle ({public_path(path)})")
    return raw


def parse_object(raw: bytes, what: str) -> dict:
    try:
        data = json.loads(raw.decode("utf-8"))
    except ValueError as exc:
        raise Refused(f"{what} is not valid JSON") from exc
    if not isinstance(data, dict):
        raise Refused(f"{what} is not a JSON object")
    return data


# ====================================================================== preflight (nothing is written)


def split_ckpt_dirs(values) -> list:
    return [part for value in values or () for part in str(value).split(",") if part.strip()]


def lexical_refusal(args) -> str | None:
    """Reason a path argument or the requested SearchMaps are refused, from their text alone (no file access)."""
    named = {"--frozen-bundle": args.frozen_bundle, "--data-root": args.data_root, "--out": args.out,
             "--baseline-summary": args.baseline_summary, "--split-path": args.split_path}
    named.update({f"--ckpt-dirs[{i}]": d for i, d in enumerate(split_ckpt_dirs(args.ckpt_dirs))})
    for name, value in named.items():
        reason = forbidden_text(value)
        if reason:
            return f"{name} is refused: {reason}"
    maps = sorted(set(args.maps)) if args.maps else sorted(S.LOCKED_IDS)
    for m in maps:
        reason = forbidden_text(m)
        if reason:
            return f"--maps is refused: {reason}"
    if set(maps) != set(S.LOCKED_IDS):
        return "--maps must be exactly the six locked-dev SearchMaps"
    return None


def firewall_selftest(data_root: Path) -> dict:
    """Every probe must be stopped: the sealed partition and a mode change by the firewall, a tune SearchMap by the
    locked-dev map filter and the annotation file by the reference guard. No probe reaches a file."""
    sealed_id, tune_id = sorted(S.SEALED_IDS)[0], sorted(S.TUNE_IDS)[0]

    def read(path):
        with open(path, "rb"):
            pass

    probes = [("stat_sealed_partition", lambda: os.stat(data_root / "sealed_test"), isolation.SealedAccessViolation),
              ("listdir_sealed_partition", lambda: os.listdir(data_root / "sealed_test"),
               isolation.SealedAccessViolation),
              ("open_sealed_searchmap", lambda: read(data_root / "probe" / f"{sealed_id}.mrc"),
               isolation.SealedAccessViolation),
              ("downgrade_to_TUNE_ONLY", lambda: isolation.install_audit_hook("TUNE_ONLY"),
               isolation.SealedAccessViolation),
              ("switch_to_ARTIFACT_REPLAY_ONLY", lambda: isolation.install_audit_hook("ARTIFACT_REPLAY_ONLY"),
               isolation.SealedAccessViolation),
              ("request_tune_searchmap", lambda: LE._allowed_maps([tune_id]), PermissionError),
              ("request_sealed_searchmap", lambda: LE._allowed_maps([sealed_id]), PermissionError),
              ("open_annotations_before_predictions",
               lambda: read(data_root / "annotations" / ANNOTATION_NAME), ReferenceGuardViolation)]
    results = {}
    for name, probe, expected in probes:
        try:
            probe()
            results[name] = "NOT_BLOCKED"
        except expected:
            results[name] = "blocked"
        except Exception as exc:  # noqa: BLE001 - any other outcome means the guard did not decide
            results[name] = f"NOT_BLOCKED ({type(exc).__name__})"
    failed = sorted(k for k, v in results.items() if v != "blocked")
    return {"mode": isolation.current_mode(), "locked": bool(isolation.is_locked()), "probes": results,
            "failed": failed, "ok": not failed and isolation.current_mode() == LOCKED_MODE
            and bool(isolation.is_locked())}


def bundle_digest_refusal(text) -> str | None:
    """Reason ``--bundle-sha256`` cannot authenticate a bundle (absent or not 64 lower-case hex digits)."""
    if text is None:
        return ("--bundle-sha256 is required: the SHA-256 of the authorized frozen bundle, given independently of "
                "the bundle file (for a live run and for --dry-run)")
    if not isinstance(text, str) or not _SHA256_RE.fullmatch(text):
        return "--bundle-sha256 is not a SHA-256 digest (64 lower-case hexadecimal digits)"
    return None


def validate_bundle(bundle: dict) -> None:
    """The frozen bundle must declare exactly the rule this driver implements, else ``Refused``."""
    want = {"schema": BUNDLE_SCHEMA, "primary_arm": PRIMARY_ARM, "optional_ablation_arm": ABLATION_ARM,
            "ensemble_rule": ENSEMBLE_RULE, "sealed_test_excluded": True}
    wrong = [key for key, value in want.items() if bundle.get(key) != value or type(bundle.get(key)) is not type(value)]
    thresholds = bundle.get("thresholds")
    if not isinstance(thresholds, dict) or thresholds.get("t_int") != T_INT or thresholds.get("t_bnd") != T_BND \
            or set(thresholds) != {"t_int", "t_bnd"}:
        wrong.append("thresholds")
    bar = bundle.get("falsification_bar")
    if not isinstance(bar, dict) or any(bar.get(key) != value for key, value in BAR.items()):
        wrong.append("falsification_bar")
    if B.PRIMARY_ARM != PRIMARY_ARM or B.ARM_B != ABLATION_ARM:
        wrong.append("geometry_b1_1 arm names")
    for key in ("split_1_19_v2", "protocol_amendment_3c", "v0_1_0_locked_summary"):
        pin = bundle.get(key)
        if not isinstance(pin, dict) or not isinstance(pin.get("path"), str) or not re.fullmatch(
                r"[0-9a-f]{64}", str(pin.get("sha256"))):
            wrong.append(key)
    if wrong:
        raise Refused(f"the frozen bundle does not declare the frozen rule ({sorted(set(wrong))})")


def read_baseline(raw: bytes) -> dict:
    """Pooled and per-SearchMap official values of the untouched ``v0.1.0`` locked read."""
    data = parse_object(raw, "the v0.1.0 locked summary")
    try:
        s0 = data["s0"]
        pooled = dict(s0["pooled"]["metrics"])
        per_map = {m: dict(v["pooled"]) for m, v in s0["per_map"].items()}
    except (KeyError, TypeError, AttributeError) as exc:
        raise Refused("the v0.1.0 locked summary holds no s0.pooled / s0.per_map record") from exc
    if set(per_map) != set(S.LOCKED_IDS):
        raise Refused("the v0.1.0 locked summary does not cover exactly the six locked-dev SearchMaps")
    values = [pooled.get("BF1_5px")] + [v.get("BF1_5px") for v in per_map.values()]
    if not all(isinstance(v, float) and math.isfinite(v) for v in values):
        raise Refused("the v0.1.0 locked summary holds an undefined BF1@5px")
    keep = ("BF1_5px", "precision_5px", "recall_5px", "coverage", "median_disp_px", "ordering_error",
            "border_closures", "n_eligible_rows", "reference_kind")
    return {"pooled_bf1_5px": pooled["BF1_5px"], "per_map_bf1_5px": {m: per_map[m]["BF1_5px"] for m in sorted(per_map)},
            "pooled": {k: pooled.get(k) for k in keep},
            "per_map": {m: {k: per_map[m].get(k) for k in keep} for m in sorted(per_map)},
            "strict_pointwise": None, "label": data.get("label"), "split": data.get("split")}


def checkpoint_storage_types(raw: bytes) -> list:
    """Tensor storage class names found in the pickle of a ``.pt`` archive (no object is unpickled)."""
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        names = [n for n in archive.namelist() if n == "data.pkl" or n.endswith("/data.pkl")]
        if len(names) != 1:
            raise ValueError("the archive does not hold exactly one data.pkl")
        data = archive.read(names[0])
    found = set()
    for _, arg, _ in pickletools.genops(data):
        if isinstance(arg, str):
            found.update(_STORAGE_RE.findall(arg))
    return sorted(found)


def verify_checkpoints(ckpt_dirs, bundle: dict, pinned=None) -> dict:
    """``{fold: {"path", "bytes", "sha256", "storage_types"}}`` of the five pinned fp32 checkpoints, or ``Refused``.

    Each ``b1_fold_<k>.pt`` must be found exactly once in the folders, as a regular file reached through no link,
    with the byte length and SHA-256 of the frozen bundle, the SHA-256 pinned in ``geometry_b1_1`` and float32
    tensor storage only. The bytes that are inspected are the bytes that were hashed."""
    pinned = dict(B.FROZEN_B1_CKPT_SHA256 if pinned is None else pinned)
    recorded = bundle.get("checkpoints")
    if not isinstance(recorded, dict) or sorted(recorded) != [str(k) for k in FOLDS] or sorted(pinned) != list(FOLDS):
        raise Refused("the frozen bundle does not pin exactly the checkpoints of folds 0..4")
    found = {}
    for text in ckpt_dirs:
        folder = repo_path(text)
        try:
            LE.assert_no_symlink_path(folder, must_exist=True, expect_dir=True, what="--ckpt-dirs")
        except (OSError, ValueError) as exc:
            raise Refused(f"--ckpt-dirs refused ({type(exc).__name__}): {public_path(folder)}") from exc
        for k in FOLDS:
            path = folder / f"b1_fold_{k}.pt"
            if os.path.lexists(path):
                found.setdefault(k, []).append(path)
    missing = [k for k in FOLDS if k not in found]
    if missing:
        raise Refused(f"--ckpt-dirs hold no b1_fold_<k>.pt for folds {missing}; all five pinned checkpoints are needed")
    twice = [k for k in FOLDS if len(found[k]) != 1]
    if twice:
        raise Refused(f"--ckpt-dirs hold more than one b1_fold_<k>.pt for folds {twice}")
    out = {}
    for k in FOLDS:
        path, entry = found[k][0], recorded[str(k)]
        if not isinstance(entry, dict) or entry.get("dtype") != "float32" or entry.get("in_git") is not False:
            raise Refused(f"fold {k}: the frozen bundle does not record an fp32 checkpoint outside Git")
        if Path(str(entry.get("path"))).name != path.name:
            raise Refused(f"fold {k}: the frozen bundle names another checkpoint file")
        isolation.assert_allowed_path(path, LOCKED_MODE)
        raw = checked_file(path, f"checkpoint of fold {k}").read_bytes()
        digest = sha256_bytes(raw)
        if len(raw) != entry.get("bytes"):
            raise Refused(f"fold {k}: checkpoint byte length {len(raw)} is not the frozen {entry.get('bytes')}")
        if digest != entry.get("sha256") or digest != pinned[k]:
            raise Refused(f"fold {k}: checkpoint SHA-256 {digest[:16]} is not the pinned {str(pinned[k])[:16]}")
        try:
            kinds = checkpoint_storage_types(raw)
        except (ValueError, zipfile.BadZipFile, KeyError) as exc:
            raise Refused(f"fold {k}: the checkpoint archive cannot be inspected ({type(exc).__name__})") from exc
        if kinds != [FLOAT_STORAGE]:
            raise Refused(f"fold {k}: the checkpoint is not float32 only (storage types {kinds})")
        out[k] = {"path": path, "bytes": len(raw), "sha256": digest, "storage_types": kinds}
    total = sum(v["bytes"] for v in out.values())
    if bundle.get("checkpoints_total_bytes") != total:
        raise Refused("the checkpoint byte total differs from the frozen bundle")
    return out


def tensor_dtype_problems(state_dict) -> list:
    """Names of the entries of a ``state_dict`` that are not ``torch.float32`` tensors."""
    import torch
    return sorted(str(name) for name, value in state_dict.items()
                  if not isinstance(value, torch.Tensor) or value.dtype != torch.float32)


def out_refusal(out: Path) -> str | None:
    """Reason ``--out`` cannot be used: it must not exist and no folder above it may be a link. Read-only."""
    try:
        LE.assert_no_symlink_path(out, must_exist=False, expect_dir=True, what="--out")
    except (OSError, ValueError) as exc:
        return f"--out refused ({type(exc).__name__})"
    if os.path.lexists(out):
        return "--out already exists; a re-read never writes into an existing folder"
    return None


def preflight(args) -> dict:
    """Every fail-closed check. Returns the run context; raises ``Refused``. Nothing is written and, in a dry run,
    nothing below ``--data-root`` is examined."""
    data_root, out = repo_path(args.data_root), repo_path(args.out)
    reason = out_refusal(out)
    if reason:
        raise Refused(reason)
    selftest = firewall_selftest(data_root)
    if not selftest["ok"]:
        raise Refused(f"firewall self-test failed: {selftest['failed']}")
    authorized = getattr(args, "bundle_sha256", None)
    reason = bundle_digest_refusal(authorized)
    if reason:
        raise Refused(reason)
    bundle_path = repo_path(args.frozen_bundle)
    bundle_raw = read_pinned(bundle_path, "--frozen-bundle")
    if sha256_bytes(bundle_raw) != authorized:            # before the bundle is parsed or any pin in it is used
        raise Refused("--frozen-bundle: SHA-256 differs from --bundle-sha256; this is not the authorized frozen "
                      f"bundle ({public_path(bundle_path)})")
    bundle = parse_object(bundle_raw, "the frozen bundle")
    validate_bundle(bundle)
    pins = {}
    for key, given, what in (("split_1_19_v2", args.split_path, "--split-path"),
                             ("protocol_amendment_3c", AMENDMENT_REL, "the amendment text"),
                             ("v0_1_0_locked_summary", args.baseline_summary, "--baseline-summary")):
        pin = bundle[key]
        if pin["path"] != PurePosixPath(pin["path"]).as_posix() or Path(pin["path"]).is_absolute():
            raise Refused(f"the frozen bundle pins {key} by a path that is not repository-relative")
        if repo_path(given).resolve() != (REPO / pin["path"]).resolve():
            raise Refused(f"{what} is not the file pinned by the frozen bundle ({pin['path']})")
        pins[key] = {"path": pin["path"], "sha256": pin["sha256"],
                     "raw": read_pinned(repo_path(given), what, pin["sha256"])}
    split = parse_object(pins["split_1_19_v2"]["raw"], "the frozen split file")
    if split.get("schema") != "split_1_19_v2" or set(split.get("locked_dev") or []) != set(S.LOCKED_IDS) \
            or set(split.get("sealed_test") or []) != set(S.SEALED_IDS):
        raise Refused("the frozen split file does not list the canonical locked-dev and sealed SearchMaps")
    baseline = read_baseline(pins["v0_1_0_locked_summary"]["raw"])
    bar = bundle["falsification_bar"]
    if bar.get("v0_1_0_baseline_pooled_bf1_5px") != baseline["pooled_bf1_5px"] \
            or bar.get("v0_1_0_baseline_per_map_bf1_5px") != baseline["per_map_bf1_5px"]:
        raise Refused("the baseline values of the frozen bundle differ from the v0.1.0 locked summary")
    code = LE.verify_frozen_code_hashes(bundle, REPO, expected_paths=V11_CODE_PATHS)
    if not code["ok"]:
        raise Refused("a pinned v1.1.0 code hash does not match: " + json.dumps(
            {k: code[k] for k in ("mismatches", "missing", "missing_from_bundle", "extra_in_bundle") if code.get(k)}))
    library = LE.verify_frozen_code_hashes({"code_hashes": bundle.get("v0_1_0_library_hashes")}, REPO,
                                           expected_paths=LE.FROZEN_M3_PATHS)
    if not library["ok"]:
        raise Refused("a pinned v0.1.0 library hash does not match: " + json.dumps(
            {k: library[k] for k in ("mismatches", "missing", "missing_from_bundle", "extra_in_bundle")
             if library.get(k)}))
    evaluator = LE.verify_frozen_code_hashes({"code_hashes": bundle.get("v0_1_0_evaluator_hashes")}, REPO,
                                             expected_paths=V0_EVALUATOR_PATHS)
    if not evaluator["ok"]:
        raise Refused("a pinned v0.1.0 evaluator hash does not match: " + json.dumps(
            {k: evaluator[k] for k in ("mismatches", "missing", "missing_from_bundle", "extra_in_bundle")
             if evaluator.get(k)}))
    checkpoints = verify_checkpoints(split_ckpt_dirs(args.ckpt_dirs), bundle)
    if not args.dry_run:
        try:
            LE.assert_no_symlink_path(data_root, must_exist=True, expect_dir=True, what="--data-root")
        except (OSError, ValueError) as exc:
            raise Refused(f"--data-root refused ({type(exc).__name__})") from exc
    arms = (PRIMARY_ARM, ABLATION_ARM) if args.with_ablation_b else (PRIMARY_ARM,)
    return {"data_root": data_root, "out": out, "arms": arms, "tta": int(args.tta), "workers": int(args.workers),
            "baseline": baseline, "bundle": bundle, "bundle_path": bundle_path,
            "bundle_sha256": sha256_bytes(bundle_raw), "authorized_bundle_sha256": authorized,
            "checkpoints": checkpoints, "firewall_selftest": selftest,
            "pins": {k: {"path": v["path"], "sha256": v["sha256"]} for k, v in pins.items()},
            "code_hashes_checked": code["n_checked"], "library_hashes_checked": library["n_checked"],
            "evaluator_hashes_checked": evaluator["n_checked"]}


# ====================================================================== phase 1: tile list (no annotation file)


def _index_file(root: Path, rel: str) -> Path:
    path = root
    for part in PurePosixPath(rel).parts:
        path = path / part
        if os.path.islink(path):
            raise PermissionError(f"index file {rel} is reached through a symbolic link")
    isolation.assert_not_sealed(path)
    isolation.assert_allowed_path(path, LOCKED_MODE)
    return path


def list_locked_tiles(data_root: Path) -> list:
    """The tiles of the six locked-dev SearchMaps, from the split audit and the tile metadata table only.

    A row is kept only if its SearchMap is a locked-dev SearchMap; such a row must carry ``dev_fold`` 2 or 3 and a
    canonical tile path below ``raw/`` that names its own SearchMap, passes through no link and exists as a regular
    file. Rows of every other SearchMap are dropped unread. All six SearchMaps must have tiles."""
    root = LE.assert_no_symlink_path(Path(data_root), must_exist=True, expect_dir=True, what="data_root")
    isolation.assert_not_sealed(root)
    allowed = LE._allowed_maps(sorted(S.LOCKED_IDS))
    with open(_index_file(root, SPLIT_FILE), "r", encoding="utf-8") as handle:
        dev = json.load(handle)["dev_searchmaps"]
    if any(m not in dev for m in allowed):
        raise PermissionError("the split audit lacks a locked-dev SearchMap")
    media = {m: str(dev[m]["media"]) for m in sorted(allowed)}
    if any(int(dev[m]["dev_fold"]) not in LE.LOCKED_DEV_FOLDS for m in allowed):
        raise PermissionError("the split audit puts a locked-dev SearchMap outside dev_fold 2-3")
    del dev
    tiles = []
    with open(_index_file(root, METADATA_FILE), "r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            m = row.get("searchmap_id")
            if m not in allowed or row.get("kind") != "tile":
                continue
            if int(row["dev_fold"]) not in LE.LOCKED_DEV_FOLDS:
                raise PermissionError("a locked-dev tile row carries a dev_fold outside 2-3")
            path = LE._safe_tile_rel(root, row["mrc_rel"], m)
            isolation.assert_allowed_path(path, LOCKED_MODE)
            if not stat.S_ISREG(os.lstat(path).st_mode):
                raise PermissionError(f"a locked-dev tile is not a regular file: {m}/{row['tile_stem']}")
            tiles.append({"map": m, "tile": row["tile_stem"], "acq_order": int(row["acq_order_idx"]),
                          "mrc_rel": row["mrc_rel"], "nx": int(row["nx"]), "ny": int(row["ny"]),
                          "mode": int(row["mode"]), "nsymbt": int(row["nsymbt"]),
                          "pixel_nm": float(row["mrc_pixel_size_nm_x"]), "media": media[m]})
    tiles.sort(key=lambda t: (t["map"], t["tile"]))
    seen = Counter((t["map"], t["tile"]) for t in tiles)
    if any(n != 1 for n in seen.values()):
        raise PermissionError("the tile metadata lists a locked-dev tile twice")
    if {t["map"] for t in tiles} != set(S.LOCKED_IDS):
        raise PermissionError("the tile metadata does not cover exactly the six locked-dev SearchMaps")
    if forbidden_text(json.dumps(tiles)):
        raise PermissionError("a locked-dev tile row names a tune or sealed SearchMap")
    for i, tile in enumerate(tiles):
        tile["key"] = f"t{i:05d}"
    return tiles


def read_tile(data_root: Path, rec: dict):
    """The raw plane of one listed tile as float32, checked against its metadata row."""
    path = LE._safe_tile_rel(Path(data_root), rec["mrc_rel"], rec["map"])
    isolation.assert_allowed_path(path, LOCKED_MODE)
    header, image = G.read_mrc_plane(path, expect_shape=(rec["ny"], rec["nx"]), expect_pixel_nm=rec["pixel_nm"])
    if header.mode != rec["mode"] or header.nsymbt != rec["nsymbt"]:
        raise ValueError("MRC header disagrees with the metadata row (mode or extended header size)")
    return np.asarray(image, dtype=np.float32)


def native_plane(raw):
    """The normalised native plane at the precision of the tune tile stack (float16, read as float32)."""
    return U.robust_normalize_tile(raw).astype(np.float16).astype(np.float32)


def features_4x(raw):
    """The 4x features at the precision of the tune cache (float16, quantum 1/8)."""
    return V.build_4x_features(raw, quantum=V.FEATURE_QUANTUM).astype(np.float16)


# ====================================================================== phase 1: ensemble and Stage 2


def load_models(checkpoints: dict, device: str) -> dict:
    """``{fold: model}`` of the five verified checkpoints. Each file is read once; the bytes that are loaded are
    the bytes whose SHA-256 is checked again here, and every tensor must be ``torch.float32``."""
    import torch
    models = {}
    for k in FOLDS:
        raw = Path(checkpoints[k]["path"]).read_bytes()
        if sha256_bytes(raw) != checkpoints[k]["sha256"]:
            raise Refused(f"fold {k}: the checkpoint changed after it was verified")
        try:
            payload = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        except Exception as exc:  # noqa: BLE001 - any unreadable or unsafe file is refused
            raise Refused(f"fold {k}: the checkpoint cannot be read ({type(exc).__name__})") from exc
        if not isinstance(payload, dict) or not isinstance(payload.get("state_dict"), dict):
            raise Refused(f"fold {k}: the checkpoint holds no state_dict")
        if payload.get("fold") != k or payload.get("arch") != "RegionRimUNet4x":
            raise Refused(f"fold {k}: the checkpoint records another fold or architecture")
        seen = set(payload.get("train") or []) | set(payload.get("early_stop") or [])
        if not seen or not seen <= set(S.TUNE_IDS):
            raise Refused(f"fold {k}: the checkpoint was not trained on tune SearchMaps only")
        wrong = tensor_dtype_problems(payload["state_dict"])
        if wrong:
            raise Refused(f"fold {k}: {len(wrong)} tensors are not torch.float32 (first: {wrong[0]})")
        try:
            model = V.RegionRimUNet4x(int(payload.get("in_channels", 2)),
                                      tuple(payload.get("channels") or V.CHANNELS_4X))
            model.load_state_dict(payload["state_dict"])
        except (RuntimeError, KeyError, TypeError, ValueError) as exc:
            raise Refused(f"fold {k}: the state_dict does not fit RegionRimUNet4x ({type(exc).__name__})") from exc
        models[k] = model.float().eval().to(device)
    return models


def ensemble_probabilities(models: dict, feat, device: str, tta: int = TTA) -> dict:
    """Equal-weight mean (1/5) of the inverse-TTA probability maps of the five checkpoints, float32.

    Each model is called through the unchanged ``geometry_v11.predict_tile_4x``; the three maps are accumulated in
    float32 in fold order and divided by the number of folds."""
    if sorted(models) != list(FOLDS):
        raise ValueError("the ensemble needs exactly the checkpoints of folds 0..4")
    predict = PREDICT if PREDICT is not None else V.predict_tile_4x
    total = None
    for k in FOLDS:
        prob = predict(models[k], feat, device=device, tta=tta)
        maps = {key: np.asarray(prob[key], dtype=np.float32) for key in PROB_KEYS}
        total = maps if total is None else {key: total[key] + maps[key] for key in PROB_KEYS}
    return {key: (total[key] / np.float32(len(FOLDS))).astype(np.float32) for key in PROB_KEYS}


def stage2_tile(native, prob: dict, arms) -> dict:
    """Contours of every requested arm and the morphometry of the primary arm on one tile. The inputs are the
    native plane and the ensemble probability maps only."""
    snap = {PRIMARY_ARM: B.snap_b1_1_c, ABLATION_ARM: B.snap_b1_1_b}
    stage1 = B.stage1_contours(prob, T_INT, T_BND)
    out = {"contours": {}, "counts": {}, "morph": None}
    for arm in arms:
        result = snap[arm](native, prob, T_INT, T_BND, stage1=stage1)
        out["contours"][arm] = {mem: [np.asarray(line, np.float32).reshape(-1, 2) for line in
                                      result["contours"][mem]] for mem in MEMBRANES}
        out["counts"][arm] = {key: int(value) for key, value in result["counts"].items()}
        if arm == PRIMARY_ARM:
            out["morph"] = autonomous_morphometry_tile(native, result["snaps"]) if result["snaps"] else []
    return out


def init_worker(threads: int = 1) -> None:
    """Worker start: the same locked firewall and reference guard as the parent, then the libraries."""
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[name] = str(threads)
    install_firewall()
    load_libraries()


def stage2_task(job) -> tuple:
    """Worker entry: ``(tile key, stage2_tile(...))``. The worker reads the tile itself; it holds no reference."""
    data_root, rec, prob, arms = job
    assert isolation.current_mode() == LOCKED_MODE and isolation.is_locked()
    assert not _STAGE["references_released"]
    return rec["key"], stage2_tile(native_plane(read_tile(Path(data_root), rec)), prob, arms)


def pack_contours(tiles: list, results: dict, arm: str) -> bytes:
    """The compressed archive of one arm: per tile and membrane one stacked ``[N, 2]`` float32 array (native
    pixels, x then y) and the lengths of its polylines."""
    arrays = {}
    for rec in tiles:
        contours = results[rec["key"]]["contours"][arm]
        for mem in MEMBRANES:
            lines = contours[mem]
            stacked = np.vstack(lines) if lines else np.zeros((0, 2), np.float32)
            arrays[f"{rec['key']}_{mem.lower()}"] = stacked.astype(np.float32)
            arrays[f"{rec['key']}_{mem.lower()}_len"] = np.asarray([len(line) for line in lines], np.int32)
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    return buffer.getvalue()


def unpack_contours(raw: bytes, tiles: list) -> dict:
    """``{(map, tile): {"OM": [...], "IM": [...]}}`` from the bytes of an archive written by ``pack_contours``."""
    out = {}
    with np.load(io.BytesIO(raw), allow_pickle=False) as data:
        for rec in tiles:
            contours = {}
            for mem in MEMBRANES:
                stacked = np.asarray(data[f"{rec['key']}_{mem.lower()}"], np.float64).reshape(-1, 2)
                lengths = np.asarray(data[f"{rec['key']}_{mem.lower()}_len"], int)
                if int(lengths.sum()) != len(stacked):
                    raise ValueError("a contour archive is inconsistent")
                contours[mem] = [part for part in np.split(stacked, np.cumsum(lengths)[:-1])] if len(lengths) else []
            out[(rec["map"], rec["tile"])] = contours
    return out


def run_phase1(ctx: dict, models: dict, device: str) -> dict:
    """Predict every listed tile and persist the predictions. The annotation file is not opened here (the
    reference guard refuses it) and nothing of it is known to this phase."""
    data_root, out, arms = ctx["data_root"], ctx["out"], ctx["arms"]
    tiles = list_locked_tiles(data_root)
    results, pool = {}, None
    if ctx["workers"] > 1:
        import multiprocessing as mp
        pool = mp.get_context("forkserver").Pool(ctx["workers"], init_worker)
    try:
        chunk = max(1, 2 * ctx["workers"])
        for start in range(0, len(tiles), chunk):
            jobs = []
            for rec in tiles[start:start + chunk]:
                raw = read_tile(data_root, rec)
                prob = ensemble_probabilities(models, features_4x(raw), device, ctx["tta"])
                if pool is None:
                    results[rec["key"]] = stage2_tile(native_plane(raw), prob, arms)
                else:
                    jobs.append((str(data_root), rec, prob, arms))
                del raw
            if pool is not None:
                results.update(dict(pool.map(stage2_task, jobs, chunksize=1)))
            print(f"[v11-reread] phase 1: {min(start + chunk, len(tiles))}/{len(tiles)} tiles", flush=True)
    finally:
        if pool is not None:
            pool.terminate()
            pool.join()
    for rec in tiles:
        rec["morph"] = results[rec["key"]]["morph"]
        rec["counts"] = results[rec["key"]]["counts"]
    media = {rec["map"]: rec["media"] for rec in tiles}
    files = {PREDICTION_FILES[arm]: pack_contours(tiles, results, arm) for arm in arms}
    index = {"schema": "tb_1_19_v11_locked_reread_predictions_v1", "label": LABEL, "arms": list(arms),
             "primary_arm": PRIMARY_ARM, "thresholds": {"t_int": T_INT, "t_bnd": T_BND}, "tta": ctx["tta"],
             "ensemble_rule": ENSEMBLE_RULE, "folds": list(FOLDS),
             "checkpoint_sha256": {str(k): ctx["checkpoints"][k]["sha256"] for k in FOLDS},
             "frozen_bundle_sha256": ctx["bundle_sha256"], "files": {arm: PREDICTION_FILES[arm] for arm in arms},
             "layout": "per tile key and membrane: <key>_om / <key>_im are stacked [N, 2] float32 native pixel "
                       "coordinates (x, y); <key>_om_len / <key>_im_len split them into polylines",
             "inputs": "tile list from the split audit and the tile metadata table; no annotation was opened",
             "n_tiles": len(tiles),
             "tiles": [{k: rec[k] for k in ("key", "map", "tile", "acq_order", "media", "counts")} for rec in tiles]}
    morph = summarise_morphometry(tiles, media)
    files[INDEX_JSON], files[MORPH_JSON] = json_bytes(index), json_bytes(morph)
    for name, raw in files.items():
        atomic_write(out / name, raw)
    digest = {"schema": "tb_1_19_v11_locked_reread_predictions_sha256_v1", "label": LABEL,
              "predictions_persisted_before_reference_open": True, "references_released": False,
              "files": {name: {"sha256": sha256_bytes(raw), "bytes": len(raw)} for name, raw in sorted(files.items())}}
    atomic_write(out / DIGEST_JSON, json_bytes(digest))        # written last: it seals the prediction phase
    return {"n_tiles": len(tiles), "files": sorted(files), "media": media}


# ====================================================================== annotation-free morphometry (M23)


def _finite_stat(values, reducer) -> float:
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    return float(reducer(v)) if len(v) else math.nan


def autonomous_morphometry_tile(tile_1x, snaps) -> list:
    """Morphometry of the paired runs of one tile, one record per run: the measurement of the tune run. The only
    inputs are the native plane and the paired runs; no annotation or reference curve is an argument."""
    unit, floor = S.LENGTHS_NM[204], M.MIN_UNIT_ROWS
    out, image = [], None
    for j, snap in enumerate(snaps):
        om = np.asarray(snap["OM"], np.float64).reshape(-1, 2)
        im = np.asarray(snap["IM"], np.float64).reshape(-1, 2)
        sep = np.asarray(snap["separation_px"], np.float64).reshape(-1)
        closed, n = bool(snap["closed"]), len(om)
        starts = [s for s in range(0, n, unit) if min(s + unit, n) - s >= floor]
        rec = {"envelope": j, "n_rows": int(n), "closed": closed, "status": "MEASURED", "n_valid_rows": 0,
               "n_segments_possible": len(starts), "segments": []}
        out.append(rec)
        if n < floor:
            rec["status"] = "ABSTAINED_SHORT_RUN"
            continue
        xy = G.smooth_curve(om, closed, sigma=MORPH_SMOOTH_SIGMA)
        normal = G.outward_normals(xy, closed)
        if float(np.mean(((om - im) * normal).sum(axis=1))) < 0:        # the IM lies inside: reverse the traversal
            xy, om, im, sep = xy[::-1].copy(), om[::-1], im[::-1], sep[::-1]
            normal = G.outward_normals(xy, closed)
        offset = ndimage.gaussian_filter1d(((im - xy) * normal).sum(axis=1), MORPH_OFFSET_SIGMA,
                                           mode="wrap" if closed else "nearest")
        offset = np.minimum(offset, -float(M.MIN_SEPARATION_PX))
        if image is None:
            image = np.asarray(tile_1x, np.float32)
        try:
            stack = G.lwo_crop_stack(image, xy, normal, offset, extra_margin=MORPH_EXTRA_MARGIN)
            meas = M.measure_envelope(stack.om, stack.im, xy, normal, offset, MORPH_CONFIG, closed=closed)
        except (ValueError, FloatingPointError):
            rec["status"] = "ABSTAINED_MEASURE_FAILED"
            continue
        valid = np.asarray(meas["valid"], bool)
        dp_nm = np.where(valid, sep * M.PIXEL_NM, np.nan)
        kappa = {}
        for nm in MORPH_KAPPA_NM:
            if nm in meas["kappa_per_nm"]:
                kappa[nm] = np.asarray(meas["kappa_per_nm"][nm], float)
            else:
                curve = M.signed_curvature(meas["snapped_om_xy"], S.LENGTHS_NM[nm], closed) / M.PIXEL_NM
                kappa[nm] = np.where(valid, curve, np.nan)
        rec.update(n_valid_rows=int(valid.sum()), coverage=meas["coverage"],
                   ordering_error_fraction=meas["ordering_error_fraction"],
                   d_peri_median_nm=meas["d_peri_median_nm"], H_d=meas["H_d"],
                   d_peri_dp_median_nm=_finite_stat(dp_nm, np.median),
                   kappa_abs_median_per_nm={nm: _finite_stat(np.abs(kappa[nm]), np.median) for nm in kappa})
        if not valid.any():
            rec["status"] = "ABSTAINED_NO_VALID_ROW"
            continue
        for start in starts:
            rows = np.arange(start, min(start + unit, n))
            s = M.summarise_rows(meas, rows)
            if s["n_finite"] < floor:
                continue
            seg = {"start_row": int(start), "n_rows": int(len(rows)), "n_valid_rows": int(s["n_finite"]),
                   "d_peri_nm": s["d_peri_nm"], "d_peri_dp_nm": _finite_stat(dp_nm[rows], np.median),
                   "H_d": s["H_d"]}
            for nm in kappa:
                seg[f"kappa_{nm}"] = _finite_stat(kappa[nm][rows], np.mean)
                seg[f"kappa_abs_{nm}"] = _finite_stat(np.abs(kappa[nm][rows]), np.median)
            rec["segments"].append(seg)
    return out


def _distribution(values, maps) -> dict:
    v = np.asarray(values, float)
    ok = np.isfinite(v)
    if not ok.any():
        return {"n_segments": 0, "n_maps": 0, "median": math.nan, "IQR": math.nan, "P25": math.nan,
                "P75": math.nan, "P10": math.nan, "P90": math.nan}
    p10, p25, p50, p75, p90 = (float(q) for q in np.percentile(v[ok], [10, 25, 50, 75, 90]))
    return {"n_segments": int(ok.sum()), "n_maps": len({m for m, keep in zip(maps, ok) if keep}), "median": p50,
            "IQR": p75 - p25, "P25": p25, "P75": p75, "P10": p10, "P90": p90}


def morph_stratum(tiles) -> dict:
    """Denominators, abstention rates and segment / run distributions of the tile records ``tiles``."""
    runs = [(t, r) for t in tiles for r in (t.get("morph") or [])]
    segments = [(t["map"], s) for t, r in runs for s in r["segments"]]
    measured = [(t, r) for t, r in runs if r["status"] == "MEASURED"]
    n_rows, n_valid = sum(r["n_rows"] for _, r in runs), sum(r["n_valid_rows"] for _, r in runs)
    possible = sum(r["n_segments_possible"] for _, r in runs)
    with_segment = sum(any(r["segments"] for r in (t.get("morph") or [])) for t in tiles)

    def rate(part, whole):
        return 1.0 - part / whole if whole else math.nan

    den = {"n_tiles": len(tiles), "n_maps": len({t["map"] for t in tiles}),
           "n_tiles_with_stage2_run": sum(bool(t.get("morph")) for t in tiles),
           "n_tiles_with_valid_segment": int(with_segment), "tile_abstention_rate": rate(with_segment, len(tiles)),
           "n_runs": len(runs), "n_runs_measured": len(measured),
           "runs_by_status": dict(sorted(Counter(r["status"] for _, r in runs).items())),
           "run_abstention_rate": rate(len(measured), len(runs)),
           "n_rows": int(n_rows), "n_valid_rows": int(n_valid), "row_abstention_rate": rate(n_valid, n_rows),
           "n_segments_possible": int(possible), "n_segments_valid": len(segments),
           "segment_abstention_rate": rate(len(segments), possible)}
    maps = [m for m, _ in segments]
    run_maps = [t["map"] for t, _ in measured]
    runs_out = {"d_peri_median_nm": _distribution([r["d_peri_median_nm"] for _, r in measured], run_maps),
                "d_peri_dp_median_nm": _distribution([r["d_peri_dp_median_nm"] for _, r in measured], run_maps),
                "H_d": _distribution([r["H_d"] for _, r in measured], run_maps)}
    for nm in MORPH_KAPPA_NM:
        runs_out[f"kappa_abs_{nm}"] = _distribution([r["kappa_abs_median_per_nm"][nm] for _, r in measured], run_maps)
    for value in runs_out.values():
        value["n_runs"] = value.pop("n_segments")
    return {"denominators": den,
            "segments": {key: _distribution([s[key] for _, s in segments], maps) for key in MORPH_BIOMARKERS},
            "runs": runs_out}


def summarise_morphometry(tiles: list, media: dict) -> dict:
    """Pooled, per-SearchMap and per-medium morphometry of the primary arm over every predicted tile."""
    maps = sorted({t["map"] for t in tiles})
    groups = {}
    for m in maps:
        groups.setdefault(media.get(m) or "unknown", set()).add(m)
    return {"schema": "tb_1_19_v11_locked_reread_morphometry_v1", "label": LABEL, "arm": PRIMARY_ARM,
            "config": MORPH_CONFIG, "pixel_nm": M.PIXEL_NM,
            "inputs": "native tiles and the paired runs of the same tiles; no annotation enters the measurement",
            "support": "every tile of the six locked-dev SearchMaps (annotated or not)",
            "pooled": morph_stratum(tiles), "per_map": {m: morph_stratum([t for t in tiles if t["map"] == m])
                                                        for m in maps},
            "by_media": {name: dict(morph_stratum([t for t in tiles if t["map"] in ms]), maps=sorted(ms))
                         for name, ms in sorted(groups.items())},
            "segments": [dict(seg, map=t["map"], media=t["media"], tile=t["tile"], envelope=r["envelope"])
                         for t in tiles for r in (t.get("morph") or []) for seg in r["segments"]]}


# ====================================================================== phase 2: scoring (official metric code)


def new_bag() -> dict:
    return {"curves": [], "false_pos": [], "raw": [], "paired": [], "strict": [], "n_arcs": 0, "tiles": 0}


def near(lines, curve, radius):
    """Points of the polylines ``lines`` within ``radius`` px of the curve ``curve``."""
    points = np.vstack(lines) if len(lines) else np.zeros((0, 2))
    if not len(points) or not len(curve):
        return np.zeros((0, 2))
    return points[np.isfinite(cKDTree(curve).query(points, distance_upper_bound=radius)[0])]


def tile_curves(ref, contours, bag, m) -> None:
    """Append the ``compute_s0_boundary_metrics`` curves of one tile to ``bag``: per cell and membrane one row per
    eligible reference row (the nearest traced point within ``MATCH_PX``, else NaN), the traced points in an
    annotated quadrant further than the corridor from every annotation (false positives) and the traced polylines
    themselves (border-closure count). The same collection as in the tune run."""
    corridor, quad = float(U.CORRIDOR_PX), S.QUAD_PX
    points = {mem: np.vstack(contours[mem]) if contours[mem] else np.zeros((0, 2)) for mem in MEMBRANES}
    trees = {mem: cKDTree(points[mem]) if len(points[mem]) else None for mem in MEMBRANES}
    for cell in ref["cells"]:
        rows = {mem: np.asarray(cell[mem], float).reshape(-1, 2) for mem in MEMBRANES}
        matched = {mem: np.full(rows[mem].shape, np.nan) for mem in MEMBRANES}
        for mem in MEMBRANES:
            if trees[mem] is not None and len(rows[mem]):
                d, j = trees[mem].query(rows[mem], distance_upper_bound=MATCH_PX)
                matched[mem][np.isfinite(d)] = points[mem][j[np.isfinite(d)]]
        sep = ((matched["OM"] - matched["IM"]) * np.asarray(cell["normal"], float).reshape(-1, 2)).sum(axis=1)
        bag["curves"] += [{"pred_xy": matched[mem], "ref_xy": rows[mem], "separation_px": sep, "membrane": mem,
                           "map": m} for mem in MEMBRANES]
    annotation = np.asarray(ref["annotated_xy"], float).reshape(-1, 2)
    quads = [r * 2 + c for r, c in ref["quads"]]
    for mem in MEMBRANES:
        p = points[mem]
        if len(p):
            stray = np.isin((p[:, 1] // quad).astype(int) * 2 + (p[:, 0] // quad).astype(int), quads)
            if len(annotation):
                stray &= cKDTree(annotation).query(p)[0] > corridor
            if stray.any():
                bag["false_pos"].append({"pred_xy": p[stray], "ref_xy": np.zeros((0, 2)), "membrane": mem, "map": m})
        bag["raw"] += [{"pred_xy": line, "ref_xy": np.zeros((0, 2)), "membrane": mem, "map": m}
                       for line in contours[mem]]


def strict_pointwise_counts(ref: dict, contours: dict, tolerance_px: float = STRICT_TOLERANCE_PX) -> dict:
    """Supplementary strict point-wise counts of one tile, per membrane: every traced point in a verified quadrant
    is a hit only within ``tolerance_px`` of the same-membrane eligible reference rows (precision side); a
    reference row is a hit within ``tolerance_px`` of any traced point of the membrane (recall side)."""
    quads = [int(r) * 2 + int(c) for r, c in ref["quads"]]
    out = {}
    for mem in MEMBRANES:
        lines = [np.asarray(line, float).reshape(-1, 2) for line in contours[mem] if len(line)]
        p = np.vstack(lines) if lines else np.zeros((0, 2))
        p = p[np.isfinite(p).all(axis=1)]
        p_ver = p[np.isin((p[:, 1] // S.QUAD_PX).astype(int) * 2 + (p[:, 0] // S.QUAD_PX).astype(int), quads)]
        rows = [np.asarray(cell[mem], float).reshape(-1, 2) for cell in ref["cells"] if len(cell[mem])]
        r = np.vstack(rows) if rows else np.zeros((0, 2))
        r = r[np.isfinite(r).all(axis=1)]
        hit_p = int((cKDTree(r).query(p_ver)[0] <= tolerance_px).sum()) if len(p_ver) and len(r) else 0
        hit_r = int((cKDTree(p).query(r)[0] <= tolerance_px).sum()) if len(r) and len(p) else 0
        out[mem] = {"strict_hit_p": hit_p, "strict_n_pred_ver": int(len(p_ver)), "strict_hit_r": hit_r,
                    "strict_n_ref": int(len(r))}
    return out


def strict_pointwise_metrics(rows) -> dict:
    total = {key: int(sum(row[key] for row in rows)) for key in STRICT_COUNT_KEYS}
    precision = total["strict_hit_p"] / total["strict_n_pred_ver"] if total["strict_n_pred_ver"] else math.nan
    recall = total["strict_hit_r"] / total["strict_n_ref"] if total["strict_n_ref"] else math.nan
    if math.isfinite(precision) and math.isfinite(recall):
        bf1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    else:
        bf1 = math.nan
    return dict(total, strict_pointwise_precision_5px=precision, strict_pointwise_recall_5px=recall,
                strict_pointwise_bf1_5px=bf1)


def add_to_bag(bag: dict, m: str, refs: dict, traced: dict) -> dict:
    """Append the curves of one SearchMap: ``refs`` holds ``annotated`` (tile names), ``arcs`` (paired overlap
    arcs) and ``refs`` (per annotated tile: eligible reference rows, quadrants, annotation points); ``traced`` maps
    a tile name to its ``{"OM": [...], "IM": [...]}`` polylines."""
    wanted = list(refs["annotated"])
    for tile in wanted:
        if tile in traced:
            tile_curves(refs["refs"][tile], traced[tile], bag, m)
            for mem, counts in strict_pointwise_counts(refs["refs"][tile], traced[tile]).items():
                bag["strict"].append(dict(counts, membrane=mem, map=m, tile=tile))
    for arc in (a for a in refs["arcs"] if a["earlier"] in wanted):
        if arc["earlier"] not in traced or arc["later"] not in traced:
            continue
        shift = np.asarray(arc["shift_xy"], float)
        for mem in MEMBRANES:
            rows = np.asarray(arc[mem], float)
            first = near(traced[arc["earlier"]][mem], rows, MATCH_PX)
            second = near(traced[arc["later"]][mem], rows + shift, MATCH_PX + PAIR_SLACK_PX) - shift
            if len(first) or len(second):
                bag["paired"].append({"pred_xy": second, "ref_xy": first, "membrane": mem, "map": m})
        bag["n_arcs"] += 1
    bag["tiles"] += len(traced)
    return bag


def _stratum(bag, members, maps=None) -> dict:
    rows, extra, raw, paired = ([c for c in bag[key] if c["membrane"] in members and (maps is None or c["map"] in maps)]
                                for key in ("curves", "false_pos", "raw", "paired"))
    met = M.compute_s0_boundary_metrics(rows, reference_kind=REFERENCE_KIND)
    full = M.compute_s0_boundary_metrics(rows + extra, reference_kind=REFERENCE_KIND)
    pair = M.compute_s0_boundary_metrics(paired) if paired else {"BF1_5px": math.nan}
    strict = strict_pointwise_metrics([c for c in bag.get("strict", []) if c["membrane"] in members
                                       and (maps is None or c["map"] in maps)])
    return {**strict,
            "BF1_5px": full["BF1_5px"], "precision_5px": full["precision_5px"], "recall_5px": full["recall_5px"],
            "matched_only": {"BF1_5px": met["BF1_5px"], "precision_5px": met["precision_5px"]},
            "coverage": met["coverage"], "median_disp_px": met["median_disp_px"],
            "ordering_error": met["ordering_error"], "n_separation_rows": met["n_separation_rows"],
            "border_closures": int(M.compute_s0_boundary_metrics(raw)["border_closures"]),
            "n_false_positive_points": sum(len(c["pred_xy"]) for c in extra), "n_polylines": len(raw),
            "n_eligible_rows": met["n_eligible_rows"], "paired_bf1_5px": pair["BF1_5px"],
            "reference_kind": REFERENCE_KIND}


def score_arm(bag: dict, media: dict = None) -> dict:
    """Official and supplementary strict point-wise metrics of one arm: ``pooled``, ``OM``, ``IM``, ``per_map``
    and ``by_media``, with the formula of the tune run."""
    out = {name: _stratum(bag, members) for name, members in STRATA}
    maps = sorted({c["map"] for c in bag["curves"]} | {c["map"] for c in bag["raw"]})
    out["per_map"] = {m: _stratum(bag, MEMBRANES, {m}) for m in maps}
    groups = {}
    for m in maps:
        groups.setdefault((media or {}).get(m) or "unknown", set()).add(m)
    out["by_media"] = {name: dict(_stratum(bag, MEMBRANES, ms), maps=sorted(ms)) for name, ms in sorted(groups.items())}
    out.update(n_tiles=bag["tiles"], n_arcs=bag["n_arcs"], maps=maps, label=LABEL)
    return out


def map_references(index, m: str, pairs) -> dict:
    """Reference rows of one locked-dev SearchMap, built as the tune cache builds them: per annotated tile the
    eligible rows (``REST`` and not a duplicate of an earlier exposure) of every cell, the annotated quadrants and
    the annotation points; and the paired overlap arcs of annotated earlier exposures."""
    annotated = sorted(t for mm, t in index.annotations if mm == m)
    built = {}

    def cells_of(tile):
        if tile not in built:
            built[tile] = G.build_cells(index, m, tile)
        return built[tile]

    arcs = []
    for pair in pairs:
        earlier, later = pair.earlier_tile, pair.later_tile
        seam = next((s for s in index.seams.get(m, {}).get(earlier, []) if s["neighbor_tile"] == later), None)
        if pair.searchmap != m or seam is None or earlier not in annotated:
            continue
        dy, dx = pair.shift_t_to_f_yx
        for c in cells_of(earlier):
            for a, b in G.runs(G.in_overlap(c.xy, seam) & ~G.ms0_edge_mask(c.xy), ARC_MIN_ROWS):
                arcs.append({"earlier": earlier, "later": later, "cell": c.cell_id, "rows": [a, b],
                             "shift_xy": [dx, dy], "OM": np.round(c.xy[a:b], 2), "IM": np.round(c.im_xy[a:b], 2)})
    refs, eligible_rows = {}, 0
    for tile in annotated:
        cells = cells_of(tile)
        points, owner = G.annotated_points(index, m, tile)
        cell_refs = []
        for c in cells:
            eligible = G.row_partition(index, c, points, owner)["REST"] & ~G.duplicate_rows(index, c)
            cell_refs.append({"cell": c.cell_id, "OM": np.round(c.xy[eligible], 2),
                              "IM": np.round(c.im_xy[eligible], 2), "normal": np.round(c.normal[eligible], 4)})
            eligible_rows += int(eligible.sum())
        every = [points] + [np.vstack([c.xy[::4], c.im_xy[::4]]) for c in cells]
        refs[tile] = {"cells": cell_refs, "quads": sorted(index.quads[(m, tile)]),
                      "annotated_xy": np.round(np.vstack(every), 1)}
    return {"annotated": annotated, "arcs": arcs, "refs": refs, "eligible_rows": eligible_rows}


def _finite(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def falsification_verdict(arm: dict, baseline: dict) -> dict:
    """The pre-declared bar of the amendment on the primary arm. An undefined value fails its check."""
    pooled, per_map = arm["pooled"], arm["per_map"]
    base, base_maps = baseline["pooled_bf1_5px"], baseline["per_map_bf1_5px"]
    bf1 = pooled.get("BF1_5px")
    rows = {}
    for m in sorted(base_maps):
        value = (per_map.get(m) or {}).get("BF1_5px")
        rows[m] = {"v0_1_0_bf1_5px": base_maps[m], "bf1_5px": value if _finite(value) else None,
                   "delta": value - base_maps[m] if _finite(value) else None,
                   "won": bool(_finite(value) and value > base_maps[m]),
                   "strict_pointwise_bf1_5px": (per_map.get(m) or {}).get("strict_pointwise_bf1_5px"),
                   "v0_1_0_strict_pointwise_bf1_5px": None}
    won = sum(r["won"] for r in rows.values())
    threshold = base + BAR["delta_bf1_min"]
    closures, ordering = pooled.get("border_closures"), pooled.get("ordering_error")
    checks = {"delta_pooled_bf1_5px>=0.03": bool(_finite(bf1) and bf1 >= threshold),
              "maps_won>=5/6": bool(won >= BAR["maps_won_min"] and len(rows) == BAR["n_locked_maps"]),
              "border_closures==0": bool(_finite(closures) and closures == BAR["border_closures_max"]),
              "ordering_error<=0.02": bool(_finite(ordering) and ordering <= BAR["ordering_error_max"])}
    passed = all(checks.values())
    return {"checks": checks, "passed": passed,
            "status": "FALSIFICATION_BAR_MET" if passed else "FALSIFICATION_BAR_NOT_MET",
            "consequence": "the human decides on promotion; nothing is promoted by this script" if passed
            else "published as measured; v0.1.0 ships unchanged",
            "thresholds": dict(BAR, pooled_bf1_5px_min=threshold),
            "values": {"pooled_bf1_5px": bf1 if _finite(bf1) else None, "v0_1_0_pooled_bf1_5px": base,
                       "delta_pooled_bf1_5px": bf1 - base if _finite(bf1) else None, "maps_won": int(won),
                       "n_maps": len(rows), "border_closures": closures,
                       "ordering_error": ordering if _finite(ordering) else None},
            "per_map": rows}


def verify_predictions(out: Path) -> dict:
    """``{name: bytes}`` of the persisted prediction files, each read once and returned only if its length and
    SHA-256 match ``predictions_sha256.json``. ``Refused`` otherwise; no reference has been opened at this point."""
    digest_path = out / DIGEST_JSON
    if os.path.islink(digest_path) or not digest_path.is_file():
        raise Refused(f"{DIGEST_JSON} is missing; the prediction phase did not finish")
    digest = parse_object(digest_path.read_bytes(), DIGEST_JSON)
    files = digest.get("files")
    if digest.get("predictions_persisted_before_reference_open") is not True or not isinstance(files, dict) \
            or INDEX_JSON not in files or PREDICTION_FILES[PRIMARY_ARM] not in files:
        raise Refused(f"{DIGEST_JSON} does not seal a prediction phase")
    loaded = {}
    for name, entry in sorted(files.items()):
        path = out / name
        if name != Path(name).name or os.path.islink(path) or not path.is_file():
            raise Refused(f"prediction file {name} is not a regular file of the output folder")
        raw = path.read_bytes()
        if len(raw) != entry.get("bytes") or sha256_bytes(raw) != entry.get("sha256"):
            raise Refused(f"prediction file {name} differs from {DIGEST_JSON}; nothing is scored")
        loaded[name] = raw
    return loaded


def run_phase2(ctx: dict) -> dict:
    """Verify the persisted predictions, then open the locked-dev annotation index and score them."""
    out, data_root = ctx["out"], ctx["data_root"]
    loaded = verify_predictions(out)
    index_data = parse_object(loaded[INDEX_JSON], INDEX_JSON)
    tiles, arms = index_data["tiles"], tuple(index_data["arms"])
    if arms != tuple(ctx["arms"]) or index_data.get("thresholds") != {"t_int": T_INT, "t_bnd": T_BND}:
        raise Refused("the persisted predictions were made under another rule")
    contours = {arm: unpack_contours(loaded[PREDICTION_FILES[arm]], tiles) for arm in arms}
    media = {t["map"]: t["media"] for t in tiles}
    release_references()                       # from here on the evaluator may read the annotation file
    index = LE.LockedDevIndex(data_root, maps=sorted(S.LOCKED_IDS))
    pairs = LE.load_locked_overlaps(index)
    predicted = {key for key in contours[PRIMARY_ARM]}
    bags, reference_counts = {arm: new_bag() for arm in arms}, {}
    for m in sorted(S.LOCKED_IDS):
        refs = map_references(index, m, pairs)
        needed = set(refs["annotated"]) | {a["later"] for a in refs["arcs"]}
        absent = sorted(t for t in needed if (m, t) not in predicted)
        if absent:
            raise Refused(f"{len(absent)} scored tiles of a locked-dev SearchMap have no persisted prediction")
        for arm in arms:
            traced = {t: contours[arm][(m, t)] for t in sorted(needed)}
            add_to_bag(bags[arm], m, refs, traced)
        reference_counts[m] = {"annotated_tiles": len(refs["annotated"]), "paired_arcs": len(refs["arcs"]),
                               "eligible_rows": refs["eligible_rows"], "scored_tiles": len(needed)}
    scores = {arm: score_arm(bags[arm], media) for arm in arms}
    verdict = falsification_verdict(scores[PRIMARY_ARM], ctx["baseline"])
    morph = parse_object(loaded[MORPH_JSON], MORPH_JSON)
    return {"schema": SUMMARY_SCHEMA, "label": LABEL, "split": "locked_dev (six SearchMaps), prior-exposed re-read",
            "primary_arm": PRIMARY_ARM, "arms_run": list(arms),
            "ablation_note": f"{ABLATION_ARM} is a declared ablation row; it enters no criterion and cannot be "
                             "promoted" if ABLATION_ARM in arms else None,
            "thresholds": {"t_int": T_INT, "t_bnd": T_BND}, "tta": ctx["tta"], "ensemble_rule": ENSEMBLE_RULE,
            "ensemble_disclosure": "the five-checkpoint equal-weight ensemble at one fixed threshold pair was "
                                   "never evaluated on tune; this read is its first and only measurement",
            "metric": "morphometry.compute_s0_boundary_metrics on the tune curve collection (official); "
                      "strict point-wise values are supplementary and enter no criterion",
            "reference_kind": REFERENCE_KIND, "arms": scores, "falsification": verdict,
            "v0_1_0_4d57361": dict(ctx["baseline"], source=ctx["pins"]["v0_1_0_locked_summary"],
                                   note="annotation-conditioned classical S0 of the single v0.1.0 locked read; it "
                                        "recorded no strict point-wise value, which is not recomputed here"),
            "comparison_caveat": "v0.1.0 S0 starts from the annotated prior contour; the v1.1.0 arm is "
                                 "annotation-free and its official metric carries the false-positive penalty",
            "side_by_side": side_by_side(scores, ctx["baseline"]),
            "autonomous_morphometry": {"file": MORPH_JSON, "arm": PRIMARY_ARM, "config": MORPH_CONFIG,
                                       "pooled": morph.get("pooled"), "support": morph.get("support")},
            "reference_counts": reference_counts, "n_tiles_predicted": len(tiles),
            "predictions_sha256": {name: sha256_bytes(raw) for name, raw in sorted(loaded.items())},
            "predictions_persisted_before_reference_open": True, "sealed_test_touched": False,
            "tune_touched": False, "training_epochs": 0, "frozen_bundle_sha256": ctx["bundle_sha256"],
            "authorized_bundle_sha256": ctx["authorized_bundle_sha256"],
            "checkpoint_sha256": {str(k): ctx["checkpoints"][k]["sha256"] for k in FOLDS}}


def side_by_side(scores: dict, baseline: dict) -> list:
    """One row per method for the report: official and strict point-wise values next to ``v0.1.0``."""
    keys = ("BF1_5px", "precision_5px", "recall_5px", "coverage", "median_disp_px", "ordering_error",
            "border_closures")
    strict = ("strict_pointwise_bf1_5px", "strict_pointwise_precision_5px", "strict_pointwise_recall_5px")
    rows = [dict({k: baseline["pooled"].get(k) for k in keys}, **{k: None for k in strict},
                 method="v0.1.0 4d57361 S0", kind="annotation-conditioned classical baseline, locked read of v0.1.0")]
    for arm, score in scores.items():
        kind = "primary arm, annotation-free" if arm == PRIMARY_ARM else "declared ablation row, not promotable"
        rows.append(dict({k: score["pooled"].get(k) for k in keys + strict}, method=arm, kind=kind))
    return rows


# ====================================================================== notes, record, CLI


def fmt(value, digits: int = 4) -> str:
    return "n/a" if not _finite(value) else f"{value:.{digits}f}"


def render_notes(summary: dict, record: dict) -> str:
    verdict = summary["falsification"]
    lines = ["# 1.19 v1.1.0 geometry: locked-dev re-read", "",
             f"- Label: `{LABEL}`.",
             f"- Split: {summary['split']}. Protocol Amendment 3c, frozen before this read.",
             f"- Command: `{record['command']}`",
             f"- Rule: `{PRIMARY_ARM}`, ensemble `{ENSEMBLE_RULE}`, `t_int = {T_INT}`, `t_bnd = {T_BND}`, "
             f"TTA {summary['tta']}, 0 training epochs, no tuning on locked-dev.",
             f"- Disclosure: {summary['ensemble_disclosure']}.",
             f"- Caveat: {summary['comparison_caveat']}.",
             "- The predictions were written and hashed before the annotation index was opened "
             f"(`{DIGEST_JSON}`). The sealed partition was not touched; no tune SearchMap was read.", "",
             "## Falsification bar", "", f"**{verdict['status']}** ({verdict['consequence']}).", "",
             "| check | met |", "|---|---|"]
    lines += [f"| `{name}` | {'yes' if ok else 'no'} |" for name, ok in verdict["checks"].items()]
    values = verdict["values"]
    lines += ["", f"Pooled official BF1@5px {fmt(values['pooled_bf1_5px'])} against v0.1.0 "
              f"{fmt(values['v0_1_0_pooled_bf1_5px'])} (difference {fmt(values['delta_pooled_bf1_5px'])}); "
              f"{values['maps_won']} of {values['n_maps']} SearchMaps higher.", "",
              "## Side by side (pooled)", "",
              "| method | kind | BF1@5px | precision | recall | coverage | strict BF1@5px | strict precision |",
              "|---|---|---|---|---|---|---|---|"]
    for row in summary["side_by_side"]:
        lines.append(f"| `{row['method']}` | {row['kind']} | {fmt(row['BF1_5px'])} | {fmt(row['precision_5px'])} | "
                     f"{fmt(row['recall_5px'])} | {fmt(row['coverage'])} | {fmt(row['strict_pointwise_bf1_5px'])} | "
                     f"{fmt(row['strict_pointwise_precision_5px'])} |")
    lines += ["", "## Per SearchMap (primary arm)", "",
              "| SearchMap | v0.1.0 BF1@5px | BF1@5px | difference | higher | strict BF1@5px |",
              "|---|---|---|---|---|---|"]
    for m, row in verdict["per_map"].items():
        lines.append(f"| `{m}` | {fmt(row['v0_1_0_bf1_5px'])} | {fmt(row['bf1_5px'])} | {fmt(row['delta'])} | "
                     f"{'yes' if row['won'] else 'no'} | {fmt(row['strict_pointwise_bf1_5px'])} |")
    lines += ["", "## Reading", "",
              "- This SearchMap set was read once before by v0.1.0, so the result is prior-exposed: it can falsify "
              "the tune result, it is not a held-out estimate.",
              "- The strict point-wise values are supplementary; v0.1.0 recorded none.",
              f"- Morphometry of the paired runs (annotation-free, `{MORPH_CONFIG}`): `{MORPH_JSON}`.", ""]
    return "\n".join(lines)


def wording_hits(paths) -> list:
    pattern = re.compile(r"\b(?:" + "|".join(re.escape(w) for w in _BANNED) + r")\b", re.IGNORECASE)
    return sorted({f"{p.name}:{m.group(0).lower()}" for p in paths for m in pattern.finditer(p.read_text("utf-8"))})


def git_head() -> str | None:
    try:
        done = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True,
                              timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def public_argv(argv) -> list:
    return [public_path(a) if os.sep in str(a) and "," not in str(a) else
            ",".join(public_path(p) for p in str(a).split(",")) if os.sep in str(a) else str(a) for a in argv]


def resolve_device(requested: str, allow_cpu: bool) -> str:
    if requested == "cpu":
        return "cpu"
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if allow_cpu:
        return "cpu"
    raise Refused("--device cuda was requested but CUDA is not available (pass --allow-cpu to run on the CPU)")


def execute(ctx: dict, models: dict, device: str, record: dict) -> dict:
    """The live run: create ``--out``, predict and persist, then score. Returns the summary."""
    out = ctx["out"]
    out.mkdir(parents=True, exist_ok=False)                     # atomic: an existing folder is never reused
    t0 = time.time()
    try:
        phase1 = run_phase1(ctx, models, device)
        t1 = time.time()
        summary = run_phase2(ctx)
    except BaseException as exc:
        with contextlib.suppress(Exception):
            atomic_write(out / FAILURE_JSON, json_bytes({
                "label": LABEL, "status": "FAILED", "exception": type(exc).__name__,
                "references_released": bool(_STAGE["references_released"]), "sealed_test_touched": False}))
        raise
    summary.update(device=device, wall_s={"phase1": round(t1 - t0, 1), "phase2": round(time.time() - t1, 1)},
                   prediction_files=phase1["files"])
    atomic_write(out / SUMMARY_JSON, json_bytes(summary))
    atomic_write(out / NOTES_MD, render_notes(clean(summary), record).encode("utf-8"))
    produced = sorted(p for p in out.iterdir() if p.is_file())
    record.update(device=device, label=LABEL, sealed_test_touched=False, tune_touched=False, training_epochs=0,
                  predictions_persisted_before_reference_open=True, status=summary["falsification"]["status"],
                  banned_term_hits=wording_hits([p for p in produced if p.suffix in (".json", ".md")]),
                  oversize_files=sorted(p.name for p in produced if p.stat().st_size >= FILE_LIMIT_BYTES),
                  outputs_sha256={p.name: sha256_bytes(p.read_bytes()) for p in produced})
    atomic_write(out / RECORD_JSON, json_bytes(record))
    return summary


def build_parser() -> argparse.ArgumentParser:
    ap = _RefusingParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    ap.add_argument("--frozen-bundle", default=DEFAULT_BUNDLE, help="frozen_bundle.json of the v1.1.0 freeze")
    ap.add_argument("--bundle-sha256", metavar="SHA256",
                    help="required (live run and --dry-run): SHA-256 of the authorized frozen bundle, 64 lower-case "
                         "hex digits; --frozen-bundle is refused unless its bytes have this digest")
    ap.add_argument("--ckpt-dirs", nargs="+", required=True, metavar="DIR",
                    help="folders (space or comma separated) that together hold b1_fold_0.pt .. b1_fold_4.pt")
    ap.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    ap.add_argument("--out", required=True, help="a folder that does not exist yet")
    ap.add_argument("--baseline-summary", default=DEFAULT_BASELINE, help="the untouched v0.1.0 locked summary")
    ap.add_argument("--split-path", default=DEFAULT_SPLIT)
    ap.add_argument("--maps", nargs="+", help="must be exactly the six locked-dev SearchMaps (the default)")
    ap.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    ap.add_argument("--allow-cpu", action="store_true", help="with --device cuda: fall back to the CPU")
    ap.add_argument("--tta", type=int, choices=(TTA,), default=TTA)
    ap.add_argument("--workers", type=int, default=8, help=f"CPU processes for Stage 2 (1..{MAX_WORKERS})")
    ap.add_argument("--with-ablation-b", action="store_true", help="also report the B1.1-B ablation row")
    ap.add_argument("--confirm-human-reread-authorization", action="store_true",
                    help="required for a live run: a human authorized this single locked-dev re-read")
    ap.add_argument("--dry-run", action="store_true", help="verify the frozen inputs only; opens no data file")
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if not args.dry_run and not args.confirm_human_reread_authorization:
        print("REFUSED: a live locked-dev re-read needs --confirm-human-reread-authorization (a human decision); "
              "use --dry-run to verify the frozen inputs without opening any data", file=sys.stderr)
        return 2
    if not 1 <= args.workers <= MAX_WORKERS:
        print(f"REFUSED: --workers must be within 1..{MAX_WORKERS}", file=sys.stderr)
        return 2
    reason = lexical_refusal(args)
    if reason:
        print(f"REFUSED: {reason}", file=sys.stderr)
        return 2
    reason = bundle_digest_refusal(args.bundle_sha256)
    if reason:
        print(f"REFUSED: {reason}", file=sys.stderr)
        return 2
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba_cache_1_19_rd")
    install_firewall()                                     # before numpy, scipy, torch and every data path
    data_root_text = os.path.abspath(repo_path(args.data_root))
    seen = {"data_root_events": 0}

    def count(event, hook_args, _root=data_root_text, _seen=seen):
        if event in ("open", "os.listdir", "os.scandir") and hook_args:
            with contextlib.suppress(TypeError, ValueError):
                text = os.path.abspath(os.fsdecode(os.fspath(hook_args[0])))
                if text == _root or text.startswith(_root + os.sep):
                    _seen["data_root_events"] += 1

    sys.addaudithook(count)                                 # sees only the events the firewall let through
    load_libraries()
    argv_used = public_argv(list(sys.argv[1:] if argv is None else argv))
    try:
        ctx = preflight(args)
        if args.dry_run:
            report = {"status": "DRY_RUN_OK", "label": LABEL, "dry_run": True,
                      "data_reads": seen["data_root_events"], "data_root_examined": False,
                      "out_created": False, "primary_arm": PRIMARY_ARM, "arms": list(ctx["arms"]),
                      "thresholds": {"t_int": T_INT, "t_bnd": T_BND}, "tta": ctx["tta"],
                      "ensemble_rule": ENSEMBLE_RULE, "frozen_bundle_sha256": ctx["bundle_sha256"],
                      "authorized_bundle_sha256": ctx["authorized_bundle_sha256"],
                      "evaluator_hashes_checked": ctx["evaluator_hashes_checked"],
                      "pins_verified": ctx["pins"], "code_hashes_checked": ctx["code_hashes_checked"],
                      "library_hashes_checked": ctx["library_hashes_checked"],
                      "checkpoints": {str(k): {"file": Path(v["path"]).name, "bytes": v["bytes"],
                                               "sha256": v["sha256"], "storage_types": v["storage_types"]}
                                      for k, v in ctx["checkpoints"].items()},
                      "checkpoints_total_bytes": sum(v["bytes"] for v in ctx["checkpoints"].values()),
                      "firewall_selftest": ctx["firewall_selftest"], "sealed_test_touched": False,
                      "v0_1_0_pooled_bf1_5px": ctx["baseline"]["pooled_bf1_5px"],
                      "pooled_bf1_5px_needed": ctx["baseline"]["pooled_bf1_5px"] + BAR["delta_bf1_min"],
                      "live_run_needs": "--confirm-human-reread-authorization --bundle-sha256 <sha256>"}
            if report["data_reads"]:
                raise Refused("the dry run touched the data root")
            print(json.dumps(clean(report), sort_keys=True))
            return 0
        device = resolve_device(args.device, args.allow_cpu)
        if device == "cpu":
            import torch
            torch.set_num_threads(int(args.workers))
        models = load_models(ctx["checkpoints"], device)
        record = {"argv": argv_used, "command": "python scripts/tb_1_19_v11_locked_reread.py " + " ".join(argv_used),
                  "git_head": git_head(), "workers": args.workers, "stage": "v11_geometry:locked-reread",
                  "human_reread_authorization_confirmed": True, "firewall_selftest": ctx["firewall_selftest"],
                  "frozen_bundle": public_path(ctx["bundle_path"]), "frozen_bundle_sha256": ctx["bundle_sha256"],
                  "authorized_bundle_sha256": ctx["authorized_bundle_sha256"],
                  "evaluator_hashes_checked": ctx["evaluator_hashes_checked"],
                  "pins": ctx["pins"], "code_sha256": dict(ctx["bundle"]["code_hashes"])}
        summary = execute(ctx, models, device, record)
    except Refused as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    verdict = summary["falsification"]
    print(json.dumps(clean({"label": LABEL, "status": verdict["status"], "checks": verdict["checks"],
                            "values": verdict["values"], "sealed_test_touched": False})))
    return 0


if __name__ == "__main__":
    sys.exit(main())
