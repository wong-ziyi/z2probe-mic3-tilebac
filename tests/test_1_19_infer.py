# Copyright (c) 2026 Okayama University
# SPDX-License-Identifier: MIT
"""Unit and smoke tests for scripts/tb_1_19_infer.py (standalone single-tile inference CLI)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "tb_1_19_infer.py"


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_demo_synthetic_end_to_end_cpu(tmp_path: Path) -> None:
    """Zero-PyTorch pure-CPU synthetic demo writes the complete output contract and withholds unsupported break counts."""
    out_dir = tmp_path / "demo_out"
    res = _run_cli("--demo-synthetic", "--out", str(out_dir))
    assert res.returncode == 0, f"stderr={res.stderr}\nstdout={res.stdout}"
    assert "INFER_OK" in res.stdout

    expected_files = ("overlay.png", "contours.json", "contours.csv", "morphometry.csv", "summary.json", "provenance.json")
    for fname in expected_files:
        fp = out_dir / fname
        assert fp.is_file() and fp.stat().st_size > 0, f"Missing or empty output: {fname}"

    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["schema"] == "tb_1_19_infer_summary_v1"
    assert summary["localization"]["zero_annotation_prior"] is True
    assert summary["localization"]["n_om_traces"] >= 1
    assert summary["localization"]["n_im_traces"] >= 1
    assert summary["morphometry"]["d_peri_median_nm"] is not None
    assert 20.0 <= summary["morphometry"]["d_peri_median_nm"] <= 40.0

    # Biological break counts must stay null rather than reporting zero when no biological detector is qualified
    brk = summary["detectability_and_breaks"]
    assert brk["break_count"] is None
    assert brk["missing_length_nm"] is None
    assert brk["biological_continuity"] is None
    assert brk["break_colocalization"] is None

    atlas = summary["artefact_atlas_a1_a5"]
    assert atlas["counts"]["A3"] is None
    assert atlas["counts"]["A4"] is None

    prov = json.loads((out_dir / "provenance.json").read_text(encoding="utf-8"))
    assert prov["schema"] == "tb_1_19_infer_provenance_v1"
    assert prov["mode"] == "demo_synthetic_cpu"


def test_refuses_sealed_path_and_bad_dimensions(tmp_path: Path) -> None:
    """CLI fails closed on sealed SearchMap identifiers and unsupported image dimensions."""
    sealed_fake = tmp_path / "SearchMap_20250628_230339_tile.npy"
    np.save(sealed_fake, np.zeros((64, 64), dtype=np.float32))
    res_sealed = _run_cli("--image", str(sealed_fake), "--weights", str(tmp_path), "--out", str(tmp_path / "out1"))
    assert res_sealed.returncode == 2
    assert "REFUSED" in res_sealed.stderr

    small_tile = tmp_path / "wrong_size.npy"
    np.save(small_tile, np.zeros((256, 256), dtype=np.float32))
    res_small = _run_cli("--image", str(small_tile), "--weights", str(tmp_path), "--out", str(tmp_path / "out2"))
    assert res_small.returncode == 2
    assert "Unsupported image dimensions" in res_small.stderr


def test_demo_synthetic_with_optional_masks(tmp_path: Path) -> None:
    """Optional reference masks write metrics.json strictly post-prediction."""
    yy, xx = np.mgrid[0:1024, 0:1024].astype(np.float32)
    dist = np.hypot(np.maximum(np.abs(xx - 512.0) - 150.0, 0.0), np.abs(yy - 512.0))
    om_mask = tmp_path / "om.npy"
    im_mask = tmp_path / "im.npy"
    np.save(om_mask, (dist <= 138.0).astype(np.uint8))
    np.save(im_mask, (dist <= 124.0).astype(np.uint8))

    out_dir = tmp_path / "demo_masked"
    res = _run_cli(
        "--demo-synthetic",
        "--om-mask", str(om_mask),
        "--im-mask", str(im_mask),
        "--out", str(out_dir),
    )
    assert res.returncode == 0, res.stderr
    metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["tolerance_px"] == 5.0
    assert metrics["membranes"]["OM"]["strict_pointwise_bf1_5px"] > 0.85
    assert metrics["membranes"]["IM"]["strict_pointwise_bf1_5px"] > 0.85
