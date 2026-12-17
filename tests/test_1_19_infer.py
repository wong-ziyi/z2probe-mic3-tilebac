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
    assert summary["morphometry"]["apparent_fringe_width_om_nm"] is not None
    assert summary["morphometry"]["apparent_fringe_width_im_nm"] is not None

    spatial = summary["spatial_characterization"]
    assert spatial["polar_lateral_status"] == "MEASURED"
    assert spatial["polar_d_peri_median_nm"] is not None
    assert spatial["lateral_d_peri_median_nm"] is not None
    assert spatial["im_om_break_colocalization"] is None

    # Biological break counts must stay null rather than reporting zero when no biological detector is qualified
    brk = summary["detectability_and_breaks"]
    assert brk["detectability_status"] in ("MEASURED", "INSUFFICIENT_SUPPORT")
    assert brk["detectability_errors"] == []
    assert brk["break_count"] is None
    assert brk["missing_length_nm"] is None
    assert brk["biological_continuity"] is None
    assert brk["break_colocalization"] is None

    atlas = summary["artefact_atlas_a1_a5"]
    assert atlas["populated_categories"] == ["A1", "A2", "A5"]
    assert atlas["inactive_categories"] == ["A3", "A4"]
    assert atlas["counts"]["A3"] is None
    assert atlas["counts"]["A4"] is None
    assert (atlas["counts"]["A1"] + atlas["counts"]["A2"] + atlas["counts"]["A5"]) == atlas["total_paired_rows"]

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


def test_partition_artefact_rows_mutually_exclusive() -> None:
    """Valid border rows must not steal counts from invalid interior rows (mutually exclusive A1/A2/A5 partition)."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("tb_1_19_infer_mod", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # 100 rows: 20 valid border (A1), 10 invalid non-border (A2), 70 valid non-border (A5)
    near_border = np.zeros(100, dtype=bool)
    near_border[:20] = True
    valid = np.ones(100, dtype=bool)
    valid[20:30] = False
    a1, a2, a5 = mod.partition_artefact_rows(near_border, valid)
    assert (a1, a2, a5) == (20, 10, 70)
    assert a1 + a2 + a5 == 100

    # Abstained run (all valid=False) with 5 border rows and 15 interior rows -> A1=5, A2=15, A5=0
    nb2 = np.zeros(20, dtype=bool)
    nb2[:5] = True
    assert mod.partition_artefact_rows(nb2, np.zeros(20, dtype=bool)) == (5, 15, 0)
