#!/usr/bin/env python3
# Copyright (c) 2026 Okayama University
# SPDX-License-Identifier: MIT
"""Single-use locked development review evaluation for challenge 1.19 (thin command-line wrapper).

Checks 1-8 are read-only: a failed check prints ``REFUSED: ...`` on stderr and exits 2 with nothing written, no
lock file created and the output directory left absent. Check 8b then creates and probes the output directory
(and removes what it created if the probe fails). Only after that is the single-use gate key consumed. A failure
after consumption exits 1 and leaves a durable failure record; the gate is never reopened. ``--tune-dry-run``
runs the same code path on the tune maps only, needs no gate state and never consumes a gate.
"""
from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_name] = "1"
os.environ["NUMBA_CACHE_DIR"] = "/tmp/numba_cache_1_19_rd"

import argparse  # noqa: E402
import contextlib  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import stat  # noqa: E402
import sys  # noqa: E402
import traceback  # noqa: E402
from collections.abc import Mapping  # noqa: E402
from pathlib import Path  # noqa: E402


def _find_repo() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "src" / "mic_agent" / "tilebac_1_19").is_dir():
            return parent
    return here.parents[1]


REPO = _find_repo()
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

# The firewall is installed inside main() only: pool workers re-import this file and the mode depends on the flags.
from mic_agent.tilebac_1_19 import freeze, isolation, ledger, locked_eval, locked_outputs, locked_runner  # noqa: E402
from mic_agent.tilebac_1_19 import geometry as G  # noqa: E402
from mic_agent.tilebac_1_19 import schema as S  # noqa: E402

FIGURE_SPECS = REPO / "submission" / "challenge_1_19" / "figure_specs.json"
GATE = "G4_LOCKED_READ"
PROBE_NAME = ".m4_write_probe.tmp"
PROBE_BYTES = 4096
FAILURE_RECORD = "m4_failure_record.json"
_PATH_TOKEN = re.compile(r"\S*[/\\]\S*")


class Refused(Exception):
    """A preflight check failed; no gate has been consumed and the output directory is left absent."""


class _RefusingParser(argparse.ArgumentParser):
    def error(self, message):
        print(f"REFUSED: invalid arguments: {message}", file=sys.stderr)
        raise SystemExit(2)


def _checked_path(path, *, expect_dir: bool, what: str) -> Path:
    """An existing input path of the expected kind that is reached through no symbolic link, or ``Refused``."""
    try:
        return locked_eval.assert_no_symlink_path(Path(path), must_exist=True, expect_dir=expect_dir, what=what)
    except (OSError, ValueError) as exc:
        raise Refused(f"{what} refused ({type(exc).__name__}): {exc}") from exc


def out_dir_refusal(out: Path):
    """Reason the output path cannot be used, or ``None``: it must be absent or an empty real directory, and
    neither it nor any folder above it may be a symbolic link or lie below a regular file. Read-only."""
    try:
        locked_eval.assert_no_symlink_path(out, must_exist=False, expect_dir=True, what="--out")
    except (OSError, ValueError) as exc:
        return f"--out refused ({type(exc).__name__}): {exc}"
    try:
        st = os.lstat(out)
    except FileNotFoundError:
        return None
    except OSError as exc:
        return f"--out cannot be examined ({type(exc).__name__})"
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        return f"--out exists and is not a directory: {out}"
    try:
        if any(out.iterdir()):
            return f"--out exists and is not empty: {out}"
    except OSError as exc:
        return f"--out cannot be listed ({type(exc).__name__})"
    return None


def _assert_real_empty_dir(path: Path) -> None:
    st = os.lstat(path)
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        raise NotADirectoryError("--out is not a real directory")
    if any(path.iterdir()):
        raise FileExistsError("--out is not empty")


def prepare_and_probe_out_dir(out: Path, min_free_bytes: int = 256 * 1024 * 1024, created: list | None = None) -> None:
    """Check 8b. Create ``out`` and prove that it can be written, before the single-use gate is consumed.

    Every directory created here is appended to ``created`` (when given). On any error the probe file and every
    directory created by this call are removed again and ``Refused`` is raised, so ``out`` stays absent."""
    out = Path(out)
    made = [] if created is None else created
    probe = out / PROBE_NAME
    probe_made = False
    try:
        locked_eval.assert_no_symlink_path(out, must_exist=False, expect_dir=True, what="--out")
        # 1. nearest existing ancestor and free space
        missing, ancestor = [], out
        while not os.path.lexists(ancestor):
            missing.append(ancestor)
            if ancestor.parent == ancestor:
                raise FileNotFoundError("--out has no existing ancestor")
            ancestor = ancestor.parent
        st = os.lstat(ancestor)
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
            raise NotADirectoryError("nearest existing ancestor of --out is not a real directory")
        free = shutil.disk_usage(ancestor).free
        if free < min_free_bytes:
            raise OSError(f"free space {free} bytes is below the required {min_free_bytes} bytes")
        # 2. create the missing directories, top down (os.mkdir never accepts an existing path)
        if not missing:
            _assert_real_empty_dir(out)
        for d in reversed(missing):
            os.mkdir(d, 0o755)
            made.append(d)
        _assert_real_empty_dir(out)
        # 3. write probe: exclusive create, fsync, read back, remove
        payload = bytes(i % 251 for i in range(PROBE_BYTES))
        fd = os.open(probe, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        probe_made = True
        try:
            view = memoryview(payload)
            while view:
                view = view[os.write(fd, view):]
            os.fsync(fd)
        finally:
            os.close(fd)
        back = probe.read_bytes()
        if len(back) != PROBE_BYTES or back != payload:
            raise OSError("write probe did not read back as written")
        os.unlink(probe)
        probe_made = False
        if any(out.iterdir()):
            raise FileExistsError("--out is not empty after the write probe")
    except Exception as exc:  # noqa: BLE001 - every error here is a refusal; the gate has not been consumed
        if probe_made:
            try:
                os.unlink(probe)
            except OSError:
                pass
        remove_created_dirs(made)
        raise Refused(f"destination storage probe failed: {type(exc).__name__}: {exc}") from exc


def remove_created_dirs(created: list) -> None:
    """Best-effort removal, deepest first, of the (empty) directories a failed run created."""
    for d in reversed(list(created)):
        try:
            os.rmdir(d)
        except OSError:
            pass
    del created[:]


def _inside(path: Path, base: Path) -> bool:
    path, base = path.resolve(), base.resolve()
    return path == base or base in path.parents


def _mapping_from_bytes(raw: bytes, what: str) -> dict:
    try:
        obj = json.loads(raw.decode("utf-8"))
    except ValueError as exc:
        raise Refused(f"{what} is not readable JSON ({type(exc).__name__})") from exc
    if not isinstance(obj, dict):
        raise Refused(f"{what} is not a JSON mapping")
    return obj


def _load_mapping(path: Path, what: str) -> dict:
    try:
        raw = Path(path).read_bytes()
    except OSError as exc:
        raise Refused(f"{what} is not readable ({type(exc).__name__})") from exc
    return _mapping_from_bytes(raw, what)


def _finite_or_none(value) -> bool:
    if value is None:
        return True
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def validate_map_medians(tune_morph: Mapping) -> None:
    """``map_medians`` is optional; when present and not ``None`` every entry must be well formed."""
    if "map_medians" not in tune_morph or tune_morph["map_medians"] is None:
        return
    medians = tune_morph["map_medians"]
    if not isinstance(medians, Mapping) or not medians:
        raise Refused("--tune-morph-summary map_medians must be a non-empty mapping")
    for key, row in medians.items():
        if not isinstance(key, str) or not key:
            raise Refused("--tune-morph-summary map_medians has a key that is not a non-empty string")
        if not isinstance(row, Mapping):
            raise Refused("--tune-morph-summary map_medians has an entry that is not a mapping")
        media = row.get("media")
        if not isinstance(media, str) or not media:
            raise Refused("--tune-morph-summary map_medians entry needs a non-empty string 'media'")
        for field in ("d_peri_nm", "H_d"):
            if field not in row or not _finite_or_none(row[field]):
                raise Refused(f"--tune-morph-summary map_medians entry needs '{field}' as null or a finite number")


def firewall_selftest(data_root: Path, mode: str) -> dict:
    """Every probe must be stopped by the firewall with ``SealedAccessViolation``; anything else is a failure."""
    sealed_dir = data_root / "sealed_test"
    sealed_tile = data_root / "probe" / f"{sorted(S.SEALED_IDS)[0]}.mrc"
    other = "LOCKED_DEV_ONCE" if mode == "TUNE_ONLY" else "TUNE_ONLY"

    def read(path):
        with open(path, "rb"):
            pass

    probes = [("stat_sealed_dir", lambda: os.stat(sealed_dir)),
              ("listdir_sealed_dir", lambda: os.listdir(sealed_dir)),
              ("open_sealed_tile", lambda: read(sealed_tile)),
              ("reinstall_ARTIFACT_REPLAY_ONLY", lambda: isolation.install_audit_hook("ARTIFACT_REPLAY_ONLY")),
              (f"reinstall_{other}", lambda: isolation.install_audit_hook(other))]
    if mode == "TUNE_ONLY":
        locked_tile = data_root / "probe" / f"{sorted(S.LOCKED_IDS)[0]}.mrc"
        probes.append(("open_locked_tile_in_tune_mode", lambda: read(locked_tile)))
    results = {}
    for name, probe in probes:
        try:
            probe()
            results[name] = "NOT_BLOCKED"
        except isolation.SealedAccessViolation:
            results[name] = "blocked"
        except Exception as exc:  # noqa: BLE001 - any other outcome means the firewall did not decide
            results[name] = f"NOT_BLOCKED ({type(exc).__name__})"
    failed = sorted(k for k, v in results.items() if v != "blocked")
    return {"mode": mode, "locked": bool(isolation.is_locked()), "probes": results, "failed": failed,
            "ok": not failed and bool(isolation.is_locked())}


def preflight(args) -> dict:
    """Checks 1-8. Raises ``Refused``; strictly read-only: creates nothing (no lock file) and consumes nothing."""
    tune = bool(args.tune_dry_run)
    mode = "TUNE_ONLY" if tune else "LOCKED_DEV_ONCE"

    # 1. command-line bounds and path safety
    workers, seed = args.workers, args.seed
    if not isinstance(workers, int) or isinstance(workers, bool) or not 1 <= workers <= 24:
        raise Refused("--workers must satisfy 1 <= workers <= 24")
    if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed <= 0xFFFFFFFF:
        raise Refused("--seed must satisfy 0 <= seed <= 4294967295")
    out = Path(args.out)
    bundle_path = _checked_path(args.bundle, expect_dir=False, what="--bundle")
    ledger_path = _checked_path(args.ledger, expect_dir=False, what="--ledger")
    data_root = _checked_path(args.data_root, expect_dir=True, what="--data-root")
    tune_morph_path = None
    if args.tune_morph_summary:
        tune_morph_path = _checked_path(args.tune_morph_summary, expect_dir=False, what="--tune-morph-summary")
    reason = out_dir_refusal(out)
    if reason:
        raise Refused(reason)
    gate_path = None
    if tune:
        if args.gate_state is not None:
            raise Refused("--gate-state must not be given with --tune-dry-run")
        if _inside(out, REPO / "bench" / "results"):
            raise Refused("--tune-dry-run output must not be inside bench/results")
    else:
        if args.gate_state is None:
            raise Refused("--gate-state must be an existing file for the locked read")
        gate_path = _checked_path(args.gate_state, expect_dir=False, what="--gate-state")

    # 2. firewall: install, lock, self-test
    isolation.install_audit_hook(mode, repo_root=REPO)
    isolation.lock_firewall_permanently()
    selftest = firewall_selftest(data_root, mode)
    if not selftest["ok"]:
        raise Refused(f"firewall self-test failed: {selftest['failed'] or 'not locked'}")

    # 3. frozen bundle
    bundle = _load_mapping(bundle_path, "--bundle")
    verdict = freeze.verify_frozen_bundle(bundle)
    if not (verdict.get("ok") is True and verdict.get("g3_frozen") is True
            and verdict.get("m4_locked_read_allowed") is True):
        raise Refused(f"bundle does not verify as frozen: {verdict.get('problems')}")
    if bundle.get("status") != "G3_FROZEN":
        raise Refused("bundle status is not G3_FROZEN")
    if _get(bundle, "replay_spec", "entrypoint") != freeze.M4_ENTRYPOINT:
        raise Refused("bundle replay_spec.entrypoint is not the canonical locked-read entrypoint")

    # 4. frozen code hashes: always against the pinned inventory of frozen paths
    code_check = locked_eval.verify_frozen_code_hashes(bundle, REPO, expected_paths=locked_eval.FROZEN_M3_PATHS)
    if code_check.get("ok") is not True:
        raise Refused(f"frozen code hashes do not verify: {code_check.get('n_checked')}/"
                      f"{code_check.get('n_expected')} checked, mismatches={code_check.get('mismatches')}, "
                      f"missing={code_check.get('missing')}, "
                      f"missing_from_bundle={code_check.get('missing_from_bundle')}, "
                      f"extra_in_bundle={code_check.get('extra_in_bundle')}")

    # 5. ledger digest
    try:
        ledger_sha = S.sha256_file(ledger_path)
    except OSError as exc:
        raise Refused(f"--ledger is not readable ({type(exc).__name__})") from exc
    if ledger_sha != bundle.get("final_ledger_sha256"):
        raise Refused("ledger sha256 differs from bundle final_ledger_sha256")

    # 6. optional JSON inputs (the summary is hashed and parsed from the same bytes)
    tune_morph, tune_morph_sha = None, None
    if tune_morph_path is not None:
        try:
            raw = Path(args.tune_morph_summary).read_bytes()
        except OSError as exc:
            raise Refused(f"--tune-morph-summary is not readable ({type(exc).__name__})") from exc
        tune_morph_sha = hashlib.sha256(raw).hexdigest()
        tune_morph = _mapping_from_bytes(raw, "--tune-morph-summary")
        validate_map_medians(tune_morph)
    figure_specs = _load_mapping(FIGURE_SPECS, "figure_specs.json") if FIGURE_SPECS.exists() else None

    # Portable arguments: base names and digests only, never a filesystem path.
    args_meta = {"mode": mode, "tune_dry_run": tune, "workers": int(workers), "seed": int(seed),
                 "out_name": out.name, "data_root_name": data_root.name, "bundle_name": bundle_path.name,
                 "ledger_name": ledger_path.name, "gate_state_name": gate_path.name if gate_path else None,
                 "tune_morph_sha256": tune_morph_sha}
    # A name that the output hygiene check would reject is refused here, before the gate can be consumed.
    raw_args = json.dumps(args_meta, sort_keys=True)
    if not out.name or locked_outputs._private_word_hits(raw_args) != 0 or locked_outputs.BANNED_RE.search(raw_args):
        raise Refused("an argument file name is empty or contains a word that must not reach a public output")

    # 7. metadata index and overlap pairs (no tile pixels are read)
    try:
        if tune:
            index = G.TuneIndex(data_root)
            pairs = locked_runner.registration.load_tune_overlaps(index)
        else:
            index = locked_eval.LockedDevIndex(data_root)
            if set(index.maps) != set(S.LOCKED_IDS):
                raise Refused("locked-dev index does not hold exactly the locked maps")
            index.verify_tile_files()
            pairs = locked_eval.load_locked_overlaps(index)
    except isolation.SealedAccessViolation:
        raise
    except (PermissionError, OSError) as exc:
        raise Refused(f"metadata index or tile files refused ({type(exc).__name__}): {exc}") from exc

    # 8. gate state (locked read only): read-only validation, no lock file is created
    if not tune:
        try:
            locked_eval.preflight_gate_state_readonly(gate_path, bundle_sha=bundle["bundle_sha256"],
                                                      ledger_sha=ledger_sha)
        except (ledger.GateViolationError, PermissionError, OSError, ValueError) as exc:
            raise Refused(f"{GATE} preflight refused ({type(exc).__name__}): {exc}") from exc

    return {"mode": mode, "tune": tune, "out": out, "data_root": data_root, "bundle": bundle,
            "code_check": code_check, "ledger_path": ledger_path, "ledger_sha": ledger_sha, "selftest": selftest,
            "tune_morph": tune_morph, "figure_specs": figure_specs, "index": index, "pairs": pairs,
            "gate_path": gate_path, "args_meta": args_meta}


def _get(obj, *keys):
    for key in keys:
        if not isinstance(obj, Mapping) or key not in obj:
            return None
        obj = obj[key]
    return obj


def _sanitized_summary(exc_type: str, message: str) -> str:
    """One line with no filesystem path and no private word (a summary that cannot be cleaned is withheld)."""
    text = _PATH_TOKEN.sub("<path>", " ".join(str(message).split()))[:400]
    text = f"{exc_type}: {text}" if text else exc_type
    if locked_outputs._private_word_hits(text) != 0 or locked_outputs.BANNED_RE.search(text):
        return f"{exc_type}: summary withheld by the hygiene self-check"
    return text


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    fd = os.open(tmp, os.O_CREAT | os.O_TRUNC | os.O_WRONLY, 0o644)
    try:
        try:
            view = memoryview(text.encode("utf-8"))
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
    with contextlib.suppress(OSError):                      # as ledger._atomic_write: flush the folder entry too
        dir_fd = os.open(str(path.parent), os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)


def write_failure_record(ctx: Mapping, exc_type: str, message: str) -> bool:
    """Durable record of a failure after the gate step. Returns whether it was written; never raises."""
    try:
        record = {"schema": "tb_1_19_locked_failure_record_v1", "gate_consumed": not ctx["tune"],
                  "gate_reopened": False, "mode": ctx["mode"], "exception_type": exc_type,
                  "summary": _sanitized_summary(exc_type, message), "args_meta": dict(ctx["args_meta"]),
                  "bundle_sha256": ctx["bundle"]["bundle_sha256"], "ledger_sha256": ctx["ledger_sha"]}
        raw = json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n"
        if locked_outputs._private_word_hits(raw) != 0 or locked_outputs.BANNED_RE.search(raw):
            record["args_meta"] = {k: (locked_outputs.REDACTED if k.endswith("_name") else v)
                                   for k, v in record["args_meta"].items()}
            record["exception_type"] = "Exception"
            record["summary"] = "summary withheld by the hygiene self-check"
            raw = json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n"
        out = Path(ctx["out"])
        out.mkdir(parents=True, exist_ok=True)
        _atomic_write_text(out / FAILURE_RECORD, raw)
        return True
    except Exception as exc:  # noqa: BLE001 - the exit code and the stderr line still report the failure
        print(f"WARNING: failure record could not be written ({type(exc).__name__})", file=sys.stderr)
        return False


def build_parser() -> argparse.ArgumentParser:
    p = _RefusingParser(description=__doc__.splitlines()[0])
    p.add_argument("--bundle", required=True)
    p.add_argument("--gate-state", default=None)
    p.add_argument("--ledger", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--data-root", default="data/challenges_2026/1.19")
    p.add_argument("--tune-morph-summary", default=None)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--seed", type=int, default=119)
    p.add_argument("--tune-dry-run", action="store_true")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    created: list = []
    try:
        ctx = preflight(args)                                   # checks 1-8, read-only
        prepare_and_probe_out_dir(ctx["out"], created=created)  # check 8b, strictly before the gate is consumed
    except Refused as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 - fail closed: nothing was consumed
        remove_created_dirs(created)
        print(f"REFUSED: preflight error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    out, bundle, index = ctx["out"], ctx["bundle"], ctx["index"]
    if not ctx["tune"]:
        try:  # 9. single-use key, only after checks 1-8b; the checks are repeated inside the exclusive lock
            locked_eval.consume_g4_locked_read_atomic(
                ctx["gate_path"], bundle_sha=bundle["bundle_sha256"], ledger_sha=ctx["ledger_sha"],
                payload={"bundle_sha256": bundle["bundle_sha256"],
                         "final_ledger_sha256": bundle["final_ledger_sha256"], "out_name": out.name,
                         "seed": int(args.seed), "locked_maps": sorted(index.maps)})
        except Exception as exc:  # noqa: BLE001 - includes GateViolationError from a concurrent run
            remove_created_dirs(created)
            print(f"REFUSED: {GATE} could not be consumed: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 2

    args_meta = ctx["args_meta"]
    failure, ok = None, False
    try:
        eval_result = locked_runner.evaluate_partition(
            index, ctx["pairs"], data_root=ctx["data_root"], mode=ctx["mode"], cfg=bundle["morphometry_config"],
            workers=args.workers, seed=args.seed, tune_morph_summary=ctx["tune_morph"])
        if ctx["tune"]:
            result = locked_outputs.write_tune_dry_run(
                out, eval_result, bundle=bundle, code_check=ctx["code_check"], ledger_sha=ctx["ledger_sha"],
                selftest=ctx["selftest"], args_meta=args_meta)
            ok = isinstance(result, Mapping) and (out / "tune_dry_run_summary.json").is_file() \
                and result.get("self_check_ok", True) is True and result.get("ok", True) is True
        else:
            result = locked_outputs.write_m4_outputs(
                out, eval_result, bundle=bundle, code_check=ctx["code_check"],
                ledger_path=ctx["ledger_path"].name, ledger_sha=ctx["ledger_sha"], selftest=ctx["selftest"],
                figure_specs=ctx["figure_specs"], repo_root=REPO, args_meta=args_meta)
            ok = isinstance(result, Mapping) and result.get("self_check_ok") is True \
                and result.get("required_outputs_present") is True
        if not ok:
            failure = ("IncompleteOutputs", "outputs are incomplete or the self-check did not pass")
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        failure = (type(exc).__name__, str(exc))
    if failure is not None:
        write_failure_record(ctx, *failure)
        note = "" if ctx["tune"] else f" {GATE} has been consumed and is not reopened."
        print(f"FAILED: evaluation did not complete.{note}", file=sys.stderr)
        return 1
    print(f"OK: {ctx['mode']} outputs written to {out.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
