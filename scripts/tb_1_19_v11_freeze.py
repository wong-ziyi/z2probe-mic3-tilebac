# Copyright (c) 2026 Okayama University
# SPDX-License-Identifier: MIT
"""Write the v1.1.0 pre-locked frozen bundle: ``frozen_bundle.json`` and ``NOTES.md``.

The bundle pins everything ``scripts/tb_1_19_v11_locked_reread.py`` verifies before a locked-dev re-read: the rule
(primary arm, ensemble, thresholds, falsification bar), the frozen split file, Protocol Amendment 3c, the untouched
``v0.1.0`` locked summary, the SHA-256 of every v1.1.0 code file, of the 23 frozen ``v0.1.0`` library modules
and of the frozen ``v0.1.0`` evaluator module ``locked_eval.py``, and the five fp32 Stage-1 checkpoints (byte
length and SHA-256; the weights stay outside Git).

This script reads tracked repository files and the checkpoint files only. It opens nothing below the data folder,
loads no model and runs no inference. Re-running it on an unchanged tree gives the same bundle (no timestamp).
``--verification FILE`` copies a JSON object with the outcome of the verification commands into the bundle.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT_REL = "bench/results/2026-12-17-1-19-v11-freeze"
SCHEMA, VERSION = "tb_1_19_v11_frozen_bundle_v1", "v1.1.0-pre-locked-freeze"
LABEL = "prior_exposed_reread (falsification comparison vs v0.1.0 4d57361)"
SPLIT_REL = "bench/results/2026-12-16-1-19-rd-m0/split_1_19_v2.json"
AMENDMENT_REL = "knowledge/handoff/protocol_amendment_3c_locked_reread_2026_12_17.md"
BASELINE_REL = "bench/results/2026-12-16-1-19-rd-m4-locked/locked_read_summary.json"
V0_ANCHOR, V0_MODULES_ANCHOR, V0_LOCKED_ANCHOR = "c113f66", "517c191", "4d57361"
V0_RESULT_DIRS = ("bench/results/2026-12-16-1-19-rd-m3-freeze-v4", "bench/results/2026-12-16-1-19-rd-m4-locked")
B1_5FOLD_DIR = "bench/results/2026-12-17-1-19-v11-b1-5fold"
V11_CODE_PATHS = (
    "colab/run_1_19_v11_al.py", "colab/run_1_19_v11_geom.py", "scripts/tb_1_19_dashboard_v11.py",
    "scripts/tb_1_19_v11_al.py", "scripts/tb_1_19_v11_b1_1.py", "scripts/tb_1_19_v11_freeze.py",
    "scripts/tb_1_19_v11_geometry.py", "scripts/tb_1_19_v11_locked_reread.py", "scripts/tb_1_19_v11_reg.py",
    "src/mic_agent/tilebac_1_19/al_v11.py", "src/mic_agent/tilebac_1_19/geometry_b1_1.py",
    "src/mic_agent/tilebac_1_19/geometry_v11.py", "src/mic_agent/tilebac_1_19/registration_v11.py")
V0_LIBRARY_PATHS = tuple(sorted(
    ["scripts/tb_1_19_audit.py", "scripts/tb_1_19_explore.py", "scripts/tb_1_19_freeze.py",
     "scripts/tb_1_19_m3_diagnostics.py", "scripts/tb_1_19_morphometry.py", "scripts/tb_1_19_track_s.py"]
    + [f"src/mic_agent/tilebac_1_19/{name}.py" for name in (
        "__init__", "acquisition", "denoising", "falsifiers", "freeze", "geometry", "glrt", "isolation", "ledger",
        "losses", "morphometry", "pilot_adapters", "registration", "scheduler", "schema", "taxonomy", "unet")]))
V0_EVALUATOR_PATHS = ("src/mic_agent/tilebac_1_19/locked_eval.py",)
CHECKPOINTS = {
    0: ("runs/1_19_v11/checkpoints/b1_r1/b1_fold_0.pt", 13247448,
        "97b3d34dac5c7877afc5f9c0ff2d2b2cff10128100f9901c9c07b572ffb51ab9"),
    1: ("runs/1_19_v11/checkpoints/b1_r1/b1_fold_1.pt", 13247448,
        "b61266d2b660347ed5aa91e8802a029c224c2523ddd862c1d9f5f63282108626"),
    2: ("runs/1_19_v11/checkpoints/b1_5fold/b1_fold_2.pt", 13247512,
        "8c75a3aa25937387408465906b5a379056e04f5c360b14bf715ef01d19190175"),
    3: ("runs/1_19_v11/checkpoints/b1_5fold/b1_fold_3.pt", 13247512,
        "9e6cf8e2293a2bc8cc7f023789348dd825427d25d183ff7fec2822cd2853953e"),
    4: ("runs/1_19_v11/checkpoints/b1_5fold/b1_fold_4.pt", 13247512,
        "9dbb0c761ab4bfbaabf500c5479300f4448936ab797e4ab485d43ff5af645ea1")}
TOTAL_BYTES = 66237432
FILE_LIMIT_BYTES = 10 * 2 ** 20


class Refusal(Exception):
    """The tree is not in the state the bundle describes; nothing is written."""


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pinned(rel: str) -> dict:
    path = REPO / rel
    if path.is_symlink() or not path.is_file():
        raise Refusal(f"{rel} is missing")
    return {"path": rel, "sha256": sha256_file(path)}


def git(*args) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, timeout=120)


def code_hashes(paths) -> dict:
    return {rel: pinned(rel)["sha256"] for rel in sorted(paths)}


def checkpoints() -> dict:
    """The five pinned fp32 checkpoints, verified by byte length and SHA-256 (they must be outside Git)."""
    out = {}
    for fold, (rel, size, digest) in sorted(CHECKPOINTS.items()):
        path = REPO / rel
        if path.is_symlink() or not path.is_file():
            raise Refusal(f"checkpoint of fold {fold} is missing: {rel}")
        if path.stat().st_size != size or sha256_file(path) != digest:
            raise Refusal(f"checkpoint of fold {fold} differs from its pin: {rel}")
        if git("ls-files", "--error-unmatch", "--", rel).returncode == 0:
            raise Refusal(f"checkpoint of fold {fold} is tracked by Git: {rel}")
        out[str(fold)] = {"path": rel, "bytes": size, "sha256": digest, "dtype": "float32", "in_git": False}
    if sum(v["bytes"] for v in out.values()) != TOTAL_BYTES:
        raise Refusal("the checkpoint byte total is not the pinned total")
    return out


def baseline() -> dict:
    """Pooled and per-SearchMap official BF1@5px of the untouched ``v0.1.0`` locked read."""
    s0 = json.loads((REPO / BASELINE_REL).read_text(encoding="utf-8"))["s0"]
    return {"pooled": s0["pooled"]["metrics"]["BF1_5px"],
            "per_map": {m: s0["per_map"][m]["pooled"]["BF1_5px"] for m in sorted(s0["per_map"])}}


def zero_diff_check() -> dict:
    """Commit-range and working-tree comparison of the frozen ``v0.1.0`` files with their anchors."""
    targets = list(V0_LIBRARY_PATHS) + list(V0_RESULT_DIRS)
    head = git("rev-parse", "HEAD").stdout.strip()
    stat = git("diff", "--stat", f"{V0_ANCHOR}..HEAD", "--", *V0_RESULT_DIRS)
    modules = git("diff", "--stat", f"{V0_MODULES_ANCHOR}..HEAD", "--", *V0_LIBRARY_PATHS)
    tree_results = git("diff", "--quiet", V0_ANCHOR, "--", *V0_RESULT_DIRS)
    tree_modules = git("diff", "--quiet", V0_MODULES_ANCHOR, "--", *V0_LIBRARY_PATHS)
    evaluator_stat = [git("diff", "--stat", f"{anchor}..HEAD", "--", *V0_EVALUATOR_PATHS)
                      for anchor in (V0_ANCHOR, V0_LOCKED_ANCHOR)]
    evaluator_tree = [git("diff", "--quiet", anchor, "--", *V0_EVALUATOR_PATHS)
                      for anchor in (V0_ANCHOR, V0_LOCKED_ANCHOR)]
    b1 = git("diff", "--quiet", "HEAD", "--", B1_5FOLD_DIR, "src/mic_agent/tilebac_1_19/geometry_v11.py",
             "src/mic_agent/tilebac_1_19/geometry_b1_1.py", "src/mic_agent/tilebac_1_19/al_v11.py")
    untracked = git("status", "--porcelain", "--", *targets, *V0_EVALUATOR_PATHS, B1_5FOLD_DIR).stdout.strip()
    ok = (stat.returncode == 0 and not stat.stdout.strip() and modules.returncode == 0
          and not modules.stdout.strip() and tree_results.returncode == 0 and tree_modules.returncode == 0
          and all(done.returncode == 0 and not done.stdout.strip() for done in evaluator_stat)
          and all(done.returncode == 0 for done in evaluator_tree)
          and b1.returncode == 0 and not untracked)
    if not ok:
        raise Refusal("a frozen v0.1.0 file or a committed v1.1.0 result differs from its anchor")
    return {"head": head, "ok": True,
            "frozen_result_folders": {"anchor": V0_ANCHOR, "paths": list(V0_RESULT_DIRS),
                                      "command": f"git diff --stat {V0_ANCHOR}..HEAD -- <paths>", "diff_stat": "",
                                      "working_tree_equal": True},
            "frozen_v0_1_0_modules": {"anchor": V0_MODULES_ANCHOR, "n_files": len(V0_LIBRARY_PATHS),
                                      "command": f"git diff --stat {V0_MODULES_ANCHOR}..HEAD -- <23 files>",
                                      "diff_stat": "", "working_tree_equal": True},
            "frozen_v0_1_0_evaluator": {"anchors": [V0_ANCHOR, V0_LOCKED_ANCHOR], "paths": list(V0_EVALUATOR_PATHS),
                                        "command": f"git diff --stat {V0_ANCHOR}..HEAD -- <locked_eval.py> (and "
                                                   f"{V0_LOCKED_ANCHOR}..HEAD)",
                                        "diff_stat": "", "working_tree_equal": True},
            "untouched_v1_1_0": {"paths": [B1_5FOLD_DIR, "src/mic_agent/tilebac_1_19/geometry_v11.py",
                                           "src/mic_agent/tilebac_1_19/geometry_b1_1.py",
                                           "src/mic_agent/tilebac_1_19/al_v11.py"],
                                 "command": "git diff --quiet HEAD -- <paths>", "working_tree_equal": True}}


def build(verification) -> dict:
    base = baseline()
    files = checkpoints()
    return {
        "schema": SCHEMA, "version": VERSION, "label": LABEL, "dated": "2026-12-17",
        "primary_arm": "B1.1-C", "optional_ablation_arm": "B1.1-B",
        "ensemble_rule": "equal_1_over_5_inverse_tta4_fp32", "tta": 4,
        "thresholds": {"t_int": 0.50, "t_bnd": 0.35},
        "thresholds_source": "medians of the five per-fold early_stop selections of B1.1-C in the committed B1.1 "
                             "run: t_int [0.5, 0.5, 0.5, 0.5, 0.6], t_bnd [0.50, 0.55, 0.35, 0.30, 0.35]",
        "ensemble_disclosure": "the five-checkpoint equal-weight ensemble is a new deployment rule that was never "
                               "evaluated on tune and must not be checked there (it would be in-sample)",
        "training_epochs_on_locked_dev": 0, "sealed_test_excluded": True,
        "sealed_test_exclusion_reason": "registration gate A1 ended in KILL, which leaves level L2 unmet",
        "a1_registration_status": "KILL", "al_status": "MEASURED_LEARNING_CURVES_ONLY",
        "tune_status": "B1.1-C passed 7/7 checks of the 5-fold promotion gate; selection_biased_tune_oof, second "
                       "pass, non-confirmatory",
        "falsification_bar": {
            "delta_bf1_min": 0.03, "maps_won_min": 5, "n_locked_maps": 6, "border_closures_max": 0,
            "ordering_error_max": 0.02, "v0_1_0_baseline_pooled_bf1_5px": base["pooled"],
            "v0_1_0_baseline_per_map_bf1_5px": base["per_map"],
            "pooled_bf1_5px_needed": base["pooled"] + 0.03, "v0_1_0_anchor": V0_LOCKED_ANCHOR,
            "on_failure": "published as measured; v0.1.0 ships unchanged"},
        "split_1_19_v2": pinned(SPLIT_REL), "protocol_amendment_3c": pinned(AMENDMENT_REL),
        "v0_1_0_locked_summary": pinned(BASELINE_REL),
        "code_hashes": code_hashes(V11_CODE_PATHS), "v0_1_0_library_hashes": code_hashes(V0_LIBRARY_PATHS),
        "v0_1_0_evaluator_hashes": code_hashes(V0_EVALUATOR_PATHS),
        "checkpoints": files, "checkpoints_total_bytes": TOTAL_BYTES,
        "checkpoints_total_mib": round(TOTAL_BYTES / 2 ** 20, 2),
        "external_release_asset_plan": {
            "in_git": False, "git_file_limit_bytes": FILE_LIMIT_BYTES, "licence": "MIT",
            "channel": "release assets of the public challenge repository (a human act; not done by any script)",
            "assets": [Path(v["path"]).name for v in files.values()] + ["SHA256SUMS.txt"],
            "sha256sums": {Path(v["path"]).name: v["sha256"] for v in files.values()},
            "load_time_check": "byte length and SHA-256 are verified fail-closed before a tensor is used"},
        "reread_driver": {"script": "scripts/tb_1_19_v11_locked_reread.py",
                          "live_run_needs": "--confirm-human-reread-authorization",
                          "bundle_authentication": "--bundle-sha256 <sha256 of this file>, required for a live "
                                                   "run and for --dry-run",
                          "executed": False, "locked_dev_accessed": False, "sealed_test_accessed": False},
        "v0_1_0_zero_diff_check": zero_diff_check(),
        "verification": verification if verification is not None else {"status": "not recorded"},
        "gpu_h": 0, "colab_calls": 0, "reruns": 0}


def render_notes(bundle: dict, bundle_sha: str) -> str:
    bar, files = bundle["falsification_bar"], bundle["checkpoints"]
    lines = [
        "# 1.19 v1.1.0: pre-locked frozen bundle", "",
        "- Copyright (c) 2026 Okayama University. Licence: MIT. Dated 2026-12-17.",
        f"- `frozen_bundle.json` (schema `{bundle['schema']}`, version `{bundle['version']}`), SHA-256 "
        f"`{bundle_sha}`. Written by `python scripts/tb_1_19_v11_freeze.py`.",
        "- **`locked_dev` and `sealed_test` were NOT accessed.** No file below the data folder was opened to build "
        "this bundle, no model was loaded and no inference was run: 0 GPU-h, 0 remote runs, 0 re-runs of `B1.1` or "
        "of the active-learning study.",
        "- The re-read driver was exercised with `--dry-run` and on synthetic fixtures only. A live run needs "
        "`--confirm-human-reread-authorization`, which is a human decision.",
        f"- Both a live run and `--dry-run` also need `--bundle-sha256 {bundle_sha}`: the driver compares the bytes "
        "of the bundle with this digest before it parses the bundle or accepts any pin in it, so a substituted "
        "bundle is refused. The digest is passed by the human who authorizes the read; it is not read from the "
        "bundle.", "",
        "## What is frozen", "",
        f"- Candidate: `{bundle['primary_arm']}` only. `{bundle['optional_ablation_arm']}` may be reported as a "
        "declared ablation row; it is not eligible for promotion.",
        f"- Stage 1: `{bundle['ensemble_rule']}`: the equal-weight mean (1/5) of the inverse-TTA-4 probability maps "
        "of the five fp32 checkpoints.",
        f"- Stage 2: `geometry_b1_1.snap_b1_1_c` at `t_int = {bundle['thresholds']['t_int']:.2f}`, "
        f"`t_bnd = {bundle['thresholds']['t_bnd']:.2f}` ({bundle['thresholds_source']}).",
        f"- Disclosure: {bundle['ensemble_disclosure']}.",
        f"- Tune status: {bundle['tune_status']}.",
        f"- Registration: `{bundle['a1_registration_status']}`. Active learning: `{bundle['al_status']}`. "
        f"`sealed_test` excluded: {bundle['sealed_test_exclusion_reason']}.", "",
        "## Falsification bar (Protocol Amendment 3, unchanged)", "",
        f"- Pooled official BF1@5px at least `{bar['pooled_bf1_5px_needed']}` (`v0.1.0` "
        f"`{bar['v0_1_0_anchor']}` `{bar['v0_1_0_baseline_pooled_bf1_5px']}` + `{bar['delta_bf1_min']}`).",
        f"- Higher than `v0.1.0` on at least {bar['maps_won_min']} of {bar['n_locked_maps']} locked SearchMaps; "
        f"border closures = {bar['border_closures_max']}; ordering error <= {bar['ordering_error_max']}.",
        f"- On failure: {bar['on_failure']}.", "",
        "| locked SearchMap | `v0.1.0` BF1@5px |", "|---|---|"]
    lines += [f"| `{m}` | {value:.6f} |" for m, value in bar["v0_1_0_baseline_per_map_bf1_5px"].items()]
    lines += ["", "## Pinned inputs", "",
              "| input | path | SHA-256 |", "|---|---|---|"]
    for key in ("split_1_19_v2", "protocol_amendment_3c", "v0_1_0_locked_summary"):
        lines.append(f"| `{key}` | `{bundle[key]['path']}` | `{bundle[key]['sha256']}` |")
    lines += ["", f"- `code_hashes`: {len(bundle['code_hashes'])} v1.1.0 code files. `v0_1_0_library_hashes`: "
              f"{len(bundle['v0_1_0_library_hashes'])} frozen `v0.1.0` modules. `v0_1_0_evaluator_hashes`: "
              f"{len(bundle['v0_1_0_evaluator_hashes'])} frozen `v0.1.0` evaluator module ("
              + ", ".join(f"`{rel}`" for rel in bundle["v0_1_0_evaluator_hashes"])
              + "). The re-read driver recomputes all of them and refuses on any difference.", "",
              "## Checkpoints (fp32, outside Git)", "", "| fold | path | bytes | SHA-256 |", "|---|---|---|---|"]
    lines += [f"| {k} | `{v['path']}` | {v['bytes']:,} | `{v['sha256']}` |" for k, v in files.items()]
    plan = bundle["external_release_asset_plan"]
    lines += ["", f"Total {bundle['checkpoints_total_bytes']:,} B ({bundle['checkpoints_total_mib']} MiB). The "
              "weights are never committed (every tracked file stays under 10 MiB). Plan: "
              f"{plan['channel']}, licence {plan['licence']}, with `SHA256SUMS.txt`; {plan['load_time_check']}.", "",
              "## Untouched `v0.1.0`", ""]
    check = bundle["v0_1_0_zero_diff_check"]
    lines += [f"- `{check['frozen_result_folders']['command']}`: empty; the working tree is equal too.",
              f"- `{check['frozen_v0_1_0_modules']['command']}`: empty; the working tree is equal too.",
              f"- `{check['frozen_v0_1_0_evaluator']['command']}`: empty; the working tree is equal too.",
              f"- `{check['untouched_v1_1_0']['command']}`: no difference (5-fold `B1` results, `geometry_v11.py`, "
              "`geometry_b1_1.py`, `al_v11.py`).", "", "## Verification", ""]
    verification = bundle["verification"]
    if isinstance(verification.get("commands"), list):
        lines += ["| command | result |", "|---|---|"]
        lines += [f"| `{row['command']}` | {row['result']} |" for row in verification["commands"]]
    else:
        lines.append(f"- {verification.get('status', 'not recorded')}")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=OUT_REL)
    ap.add_argument("--verification", help="JSON object with the outcome of the verification commands")
    args = ap.parse_args(argv)
    out = Path(args.out) if Path(args.out).is_absolute() else REPO / args.out
    try:
        verification = json.loads(Path(args.verification).read_text(encoding="utf-8")) if args.verification else None
        bundle = build(verification)
    except Refusal as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    raw = (json.dumps(bundle, indent=1, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    if len(raw) >= FILE_LIMIT_BYTES:
        print("REFUSED: the bundle is not under 10 MiB", file=sys.stderr)
        return 2
    out.mkdir(parents=True, exist_ok=True)
    (out / "frozen_bundle.json").write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()
    (out / "NOTES.md").write_text(render_notes(bundle, digest), encoding="utf-8")
    print(json.dumps({"frozen_bundle": str((out / "frozen_bundle.json").relative_to(REPO))
                      if out.is_relative_to(REPO) else out.name, "sha256": digest, "bytes": len(raw)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
