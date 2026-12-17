# Copyright (c) 2026 Okayama University
# SPDX-License-Identifier: MIT
"""Colab driver: multi-fold Stage-1 training of the v1.1.0 geometry arm on the packed 4x tune cache.

Runs inside a Colab runtime. It expects the code directory in ``MIC_WORK`` (default: the parent of this file's
folder) and the archive ``/content/v11_tune_4x_cache.tar.gz`` (or ``MIC_V11_CACHE_TAR``). The archive holds 4x
features, 4x supervision and reference curves of the tune SearchMaps only; native tiles never leave the local
machine, so the remote run reports ``B1_stage1_only`` and marks ``B1_two_stage_dp`` as not run.

Before anything is extracted the driver checks every archive member (a regular file, an allowlisted name, a
SearchMap id in the canonical tune set of ``schema.py`` in the code directory) and the two manifests read from the
archive; while extracting it verifies the SHA-256 of every file against ``files_sha256``. It then calls
``scripts/tb_1_19_v11_geometry.py --step train-b1`` (5 folds by default) and writes the checkpoints (< 15 MiB each)
and the JSON results under ``MIC_OUT``. A heartbeat line is printed at least every 30 s.

Environment: ``MIC_OUT``, ``MIC_WORK``, ``MIC_V11_CACHE_TAR``, ``MIC_V11_CACHE_DIR``, ``MIC_V11_FOLDS``
(``0,1,2,3,4``), ``MIC_V11_EPOCHS`` (``60``), ``MIC_V11_BATCH`` (``16``), ``MIC_V11_TTA`` (``4``),
``MIC_V11_EXTRA_ARGS`` (appended verbatim, for example ``--max-tiles-per-map 2 --allow-cpu`` for a smoke run).
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import shlex
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path

CACHE_SUBDIR = "cache_4x_v11"
PAYLOAD_KINDS = (("feats_4x", "npy"), ("sup_4x", "npz"), ("refs_1x", "json"))     # each prefix has one extension
MEMBER_RE = re.compile(r"^%s/(?:feats_4x_(\d{8}_\d{6})\.npy|sup_4x_(\d{8}_\d{6})\.npz|refs_1x_(\d{8}_\d{6})\.json|"
                       r"cache_manifest\.json|allowlist_manifest\.json)$" % CACHE_SUBDIR)
ALLOWLIST_MEMBER = f"{CACHE_SUBDIR}/allowlist_manifest.json"
MANIFEST_MEMBER = f"{CACHE_SUBDIR}/cache_manifest.json"
SCHEMA_RELATIVE = ("src", "mic_agent", "tilebac_1_19", "schema.py")


def log(message: str) -> None:
    print(f"[v11-colab {time.strftime('%H:%M:%S')}] {message}", flush=True)


def refuse(message: str):
    raise SystemExit(f"REFUSED: {message}")


def canonical_tune_ids(code: Path) -> frozenset:
    """``TUNE_IDS`` (with the locked and sealed ids, for the cross-check) from ``schema.py`` of the code directory.
    The file is loaded on its own, so no other module of the package is imported. Missing file: refusal."""
    path = Path(code).joinpath(*SCHEMA_RELATIVE)
    if not path.is_file():
        refuse(f"{'/'.join(SCHEMA_RELATIVE)} not found under the code directory; the tune set cannot be checked")
    spec = importlib.util.spec_from_file_location("_v11_schema_for_unpack", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    tune = frozenset(module.TUNE_IDS)
    if not tune or tune & (frozenset(module.LOCKED_IDS) | frozenset(module.SEALED_IDS)):
        refuse("the canonical tune set is empty or overlaps the locked or sealed sets")
    return tune


def expected_cache_members(maps) -> set:
    """The exact member set of a cache of ``maps``: the two manifests and one ``feats_4x_<id>.npy``,
    ``sup_4x_<id>.npz`` and ``refs_1x_<id>.json`` per SearchMap (the same rule as in the geometry script)."""
    return ({MANIFEST_MEMBER, ALLOWLIST_MEMBER}
            | {f"{CACHE_SUBDIR}/{prefix}_{m}.{ext}" for m in maps for prefix, ext in PAYLOAD_KINDS})


def member_map(name: str):
    """The SearchMap id in an allowlisted member name (``None`` for a manifest or a name outside the pattern)."""
    found = MEMBER_RE.match(name)
    return next((g for g in found.groups() if g is not None), None) if found else None


def unpack(archive: Path, work: Path, tune_ids) -> dict:
    """Unpack the cache archive into ``work`` and return its allowlist manifest. Nothing is written before these
    checks pass: every member is a regular file with a unique allowlisted name whose SearchMap id is in
    ``tune_ids`` (the canonical set, never a list from the archive); both manifests, read from the archive, name
    only tune SearchMaps and no forbidden one; the member list equals the manifest's; the archive members and the
    listed members are both exactly ``expected_cache_members`` of the manifest maps (no payload file missing, none
    extra, each prefix with its one extension); ``files_sha256`` covers every member except the allowlist
    manifest. Each file is then written from the archive stream (no link or special
    member can be created) and its SHA-256 compared; a mismatch removes every file written and refuses."""
    tune = frozenset(tune_ids)
    if not tune:
        refuse("no canonical tune set was given")
    dest = Path(work) / CACHE_SUBDIR
    with tarfile.open(archive, "r:gz") as tar:
        members = tar.getmembers()
        names = [m.name for m in members]
        bad = [m.name for m in members if not (m.isfile() and MEMBER_RE.match(m.name))]
        if bad:
            refuse(f"archive members outside the allowlist pattern: {bad[:5]}")
        if len(set(names)) != len(names):
            refuse("the archive holds duplicate member names")
        foreign = sorted({member_map(n) for n in names} - {None} - tune)
        if foreign:
            refuse(f"archive members name a SearchMap outside the canonical tune set: {foreign[:5]}")
        if ALLOWLIST_MEMBER not in names or MANIFEST_MEMBER not in names:
            refuse("the archive lacks its allowlist manifest or its cache manifest")
        by_name = {m.name: m for m in members}
        allow = json.loads(tar.extractfile(by_name[ALLOWLIST_MEMBER]).read())
        manifest = json.loads(tar.extractfile(by_name[MANIFEST_MEMBER]).read())
        allowed, named = set(allow.get("allowed_maps") or []), set(manifest.get("maps") or [])
        if not allowed <= tune or not named <= tune or not named <= allowed:
            refuse("a manifest names a SearchMap outside the canonical tune set")
        if manifest.get("forbidden_maps"):
            refuse("the cache manifest records forbidden maps")
        if sorted(names) != sorted(allow.get("members") or []):
            refuse("the archive does not match its allowlist manifest")
        expected = expected_cache_members(named)
        if set(names) != expected or set(allow.get("members") or []) != expected:
            refuse("the archive is not exactly the expected payload set of its manifest maps: unexpected "
                   f"{sorted(set(names) - expected)[:5]}, missing {sorted(expected - set(names))[:5]}")
        digests = allow.get("files_sha256")
        if not isinstance(digests, dict) or set(digests) != set(names) - {ALLOWLIST_MEMBER}:
            refuse("files_sha256 is missing or does not cover exactly the archive members")
        if dest.is_symlink() or (dest.exists() and not dest.is_dir()):
            refuse("the cache destination exists and is not a folder")
        if dest.is_dir() and {p.name for p in dest.iterdir()} - {Path(n).name for n in names}:
            refuse("the cache destination holds files that are not archive members")
        dest.mkdir(parents=True, exist_ok=True)
        written = []
        try:
            for i, member in enumerate(members):
                target = dest / Path(member.name).name
                if target.is_symlink():
                    refuse(f"{member.name}: the destination is a link")
                digest = hashlib.sha256()
                written.append(target)
                with tar.extractfile(member) as stream, open(target, "wb") as handle:
                    for chunk in iter(lambda: stream.read(1 << 20), b""):
                        digest.update(chunk)
                        handle.write(chunk)
                if member.name != ALLOWLIST_MEMBER and digest.hexdigest() != digests[member.name]:
                    refuse(f"SHA-256 mismatch for {member.name}")
                log(f"unpacked and verified {i + 1}/{len(members)} {member.name}")
        except BaseException:
            for target in written:
                target.unlink(missing_ok=True)
            raise
    return allow


def heartbeat(stop: threading.Event, started: float) -> None:
    while not stop.wait(30.0):
        log(f"running, {time.time() - started:.0f} s elapsed")


def main() -> int:
    started = time.time()
    code = Path(os.environ.get("MIC_WORK", Path(__file__).resolve().parents[1]))
    out = Path(os.environ.get("MIC_OUT", "/content/mic_out"))
    archive = Path(os.environ.get("MIC_V11_CACHE_TAR", "/content/v11_tune_4x_cache.tar.gz"))
    work = Path(os.environ.get("MIC_V11_CACHE_DIR", "/content/v11_cache"))
    script = code / "scripts" / "tb_1_19_v11_geometry.py"
    if not script.is_file():
        raise SystemExit(f"REFUSED: {script} not found; set MIC_WORK to the code directory")
    if not (work / CACHE_SUBDIR / "cache_manifest.json").is_file():
        if not archive.is_file():
            raise SystemExit(f"REFUSED: neither an unpacked cache under {work} nor the archive {archive} exists")
        log(f"unpacking {archive.name} ({archive.stat().st_size / 2 ** 20:.0f} MiB)")
        unpack(archive, work, canonical_tune_ids(code))
    out.mkdir(parents=True, exist_ok=True)
    run_dir = out / "v11_geom_b1"
    if run_dir.exists() and any(run_dir.iterdir()):
        run_dir = out / f"v11_geom_b1_{time.strftime('%Y%m%dT%H%M%S')}"
    command = [sys.executable, "-u", str(script), "--step", "train-b1", "--cache-dir", str(work), "--out",
               str(run_dir), "--checkpoint-dir", str(run_dir / "checkpoints"), "--folds", os.environ.get("MIC_V11_FOLDS", "0,1,2,3,4"),
               "--epochs", os.environ.get("MIC_V11_EPOCHS", "60"), "--batch-size", os.environ.get("MIC_V11_BATCH", "16"),
               "--tta", os.environ.get("MIC_V11_TTA", "4")] + shlex.split(os.environ.get("MIC_V11_EXTRA_ARGS", ""))
    log("starting: " + " ".join(command[2:]))
    stop = threading.Event()
    beat = threading.Thread(target=heartbeat, args=(stop, started), daemon=True)
    beat.start()
    try:
        proc = subprocess.Popen(command, cwd=code, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in proc.stdout:
            print(line, end="", flush=True)
        code_out = proc.wait()
    finally:
        stop.set()
    status = {"returncode": code_out, "wall_s": round(time.time() - started, 1), "run_dir": run_dir.name,
              "files": sorted(str(p.relative_to(out)) for p in run_dir.rglob("*") if p.is_file())
              if run_dir.is_dir() else []}
    summary = run_dir / "b1_summary.json"
    if summary.is_file():
        data = json.loads(summary.read_text())
        status["kill_gate_B_R1"] = {k: v.get("passed") for k, v in data.get("kill_gate_B_R1", {}).items()}
        status["checkpoints_under_15mb"] = all(f.get("checkpoint_under_15mb") for f in data.get("per_fold", []))
    (out / "v11_geom_colab_status.json").write_text(json.dumps(status, indent=1) + "\n", encoding="utf-8")
    log(f"done: {json.dumps(status)}")
    return int(code_out)


if __name__ == "__main__":
    sys.exit(main())
