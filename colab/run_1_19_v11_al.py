# Copyright (c) 2026 Okayama University
# SPDX-License-Identifier: MIT
"""Colab driver: one fold of the v1.1.0 label-free active-learning study on the packed 4x tune cache.

Runs inside a Colab runtime. It expects the code directory in ``MIC_WORK`` (default: the parent of this file's
folder) and the archive ``/content/v11_tune_4x_cache.tar.gz`` (or ``MIC_V11_CACHE_TAR``). The archive is unpacked
with ``unpack`` of ``run_1_19_v11_geom.py``: every member must be a regular, allowlisted file of a SearchMap in the
canonical tune set of ``schema.py``, and the SHA-256 of every file is compared with ``files_sha256`` (a tampered
or foreign archive is refused). Native tiles never leave the local machine, so the remote run reports Stage 1 only.

It then calls ``scripts/tb_1_19_v11_al.py --step run-fold`` for the fold in ``MIC_V11_AL_FOLD`` and writes
``al_fold_<k>/`` (results) and ``checkpoints_fold_<k>/`` (fp16 weights) under ``MIC_OUT``, with a status file
``v11_al_colab_status_f<k>.json``. A heartbeat line is printed at least every 30 s.

Environment: ``MIC_OUT``, ``MIC_WORK``, ``MIC_V11_CACHE_TAR``, ``MIC_V11_CACHE_DIR``, ``MIC_V11_AL_FOLD`` (required,
``0`` or ``1``), ``MIC_V11_AL_STEPS`` (``1200``), ``MIC_V11_AL_BATCH`` (``8``), ``MIC_V11_AL_SEEDS``
(``119,120,121``), ``MIC_V11_AL_EXTRA_ARGS`` (appended verbatim, for example
``--max-tiles-per-map 6 --steps 2 --allow-cpu`` for a smoke run).
"""

from __future__ import annotations

import importlib.util
import json
import os
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path

FOLDS = ("0", "1")


def _work_dir() -> Path:
    if "MIC_WORK" in os.environ:
        return Path(os.environ["MIC_WORK"])
    if "__file__" in globals():
        return Path(__file__).resolve().parents[1]
    return Path("/content/mic_hackathon_3") if Path("/content/mic_hackathon_3").is_dir() else Path.cwd()


GEOM_DRIVER = (Path(__file__).resolve().with_name("run_1_19_v11_geom.py") if "__file__" in globals()
               else _work_dir() / "colab" / "run_1_19_v11_geom.py")


def log(message: str) -> None:
    print(f"[v11-al-colab {time.strftime('%H:%M:%S')}] {message}", flush=True)


def geom_driver():
    """The geometry driver module, loaded from its file beside this one (for ``unpack`` and
    ``canonical_tune_ids``; the archive checks exist in one place only)."""
    driver = GEOM_DRIVER if GEOM_DRIVER.is_file() else _work_dir() / "colab" / "run_1_19_v11_geom.py"
    if not driver.is_file():
        raise SystemExit(f"REFUSED: {driver.name} not found beside this driver")
    spec = importlib.util.spec_from_file_location("_v11_geom_driver_for_al", driver)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def heartbeat(stop: threading.Event, started: float) -> None:
    while not stop.wait(30.0):
        log(f"running, {time.time() - started:.0f} s elapsed")


def build_command(code: Path, work: Path, out: Path, fold: str, env=None) -> list:
    env = os.environ if env is None else env
    script = code / "scripts" / "tb_1_19_v11_al.py"
    return [sys.executable, "-u", str(script), "--step", "run-fold", "--fold", fold, "--cache-dir", str(work),
            "--out", str(out / f"al_fold_{fold}"), "--checkpoint-dir", str(out / f"checkpoints_fold_{fold}"),
            "--steps", env.get("MIC_V11_AL_STEPS", "1200"), "--batch-size", env.get("MIC_V11_AL_BATCH", "8"),
            "--seeds", env.get("MIC_V11_AL_SEEDS", "119,120,121")] + shlex.split(env.get("MIC_V11_AL_EXTRA_ARGS", ""))


def main() -> int:
    started = time.time()
    fold = os.environ.get("MIC_V11_AL_FOLD", "").strip()
    if fold not in FOLDS:
        raise SystemExit("REFUSED: set MIC_V11_AL_FOLD to 0 or 1")
    code = _work_dir()
    out = Path(os.environ.get("MIC_OUT", "/content/mic_out"))
    archive = Path(os.environ.get("MIC_V11_CACHE_TAR", "/content/v11_tune_4x_cache.tar.gz"))
    work = Path(os.environ.get("MIC_V11_CACHE_DIR", "/content/v11_cache"))
    if not (code / "scripts" / "tb_1_19_v11_al.py").is_file():
        raise SystemExit("REFUSED: scripts/tb_1_19_v11_al.py not found; set MIC_WORK to the code directory")
    geom = geom_driver()
    if not (work / geom.CACHE_SUBDIR / "cache_manifest.json").is_file():
        if not archive.is_file():
            raise SystemExit(f"REFUSED: neither an unpacked cache under {work} nor the archive {archive} exists")
        log(f"unpacking {archive.name} ({archive.stat().st_size / 2 ** 20:.0f} MiB)")
        geom.unpack(archive, work, geom.canonical_tune_ids(code))
    out.mkdir(parents=True, exist_ok=True)
    run_dir, ckpt_dir = out / f"al_fold_{fold}", out / f"checkpoints_fold_{fold}"
    for folder in (run_dir, ckpt_dir):
        if folder.exists() and any(folder.iterdir()):
            raise SystemExit(f"REFUSED: {folder.name} under MIC_OUT already holds files; use a new MIC_OUT")
    command = build_command(code, work, out, fold)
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
    status = {"returncode": code_out, "fold": int(fold), "wall_s": round(time.time() - started, 1),
              "run_dir": run_dir.name, "checkpoint_dir": ckpt_dir.name,
              "files": sorted(str(p.relative_to(out)) for folder in (run_dir, ckpt_dir) if folder.is_dir()
                              for p in folder.rglob("*") if p.is_file())}
    result = run_dir / f"al_fold_{fold}.json"
    if result.is_file():
        data = json.loads(result.read_text())
        status.update(smoke=data.get("smoke"), trainings=data.get("protocol", {}).get("trainings"),
                      n_units=len(data.get("units", [])), pool_tiles=data.get("pool", {}).get("n_tiles"),
                      early_stop_maps_opened=data.get("early_stop_maps_opened"), gpu_h=data.get("gpu_h"),
                      weights_in_results=[f for f in status["files"]
                                          if f.startswith(run_dir.name + "/") and f.endswith(".pt")])
    (out / f"v11_al_colab_status_f{fold}.json").write_text(json.dumps(status, indent=1) + "\n", encoding="utf-8")
    log(f"done: {json.dumps(status)}")
    return int(code_out)


if __name__ == "__main__":
    rc = int(main())
    if rc:
        raise SystemExit(rc)
