# Copyright (c) 2026 Okayama University
# SPDX-License-Identifier: MIT
"""Synthetic checks of the v1.1.0 pipeline, no raw data needed: Workstream A (registration) and Workstream B
(two-stage geometry: 4x features and supervision, tracer, Stage 2, CLI)."""

from __future__ import annotations

import ast
import importlib.util
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import ndimage
from scipy.ndimage import gaussian_filter
from scipy.ndimage import shift as nd_shift
from scipy.spatial import cKDTree

from mic_agent.tilebac_1_19 import geometry, registration
from mic_agent.tilebac_1_19 import geometry_v11 as V
from mic_agent.tilebac_1_19 import morphometry as M
from mic_agent.tilebac_1_19 import registration_v11 as R
from mic_agent.tilebac_1_19 import schema as S

REPO = Path(__file__).resolve().parents[1]
REG_SCRIPT = REPO / "scripts" / "tb_1_19_v11_reg.py"
GEOM_SCRIPT = REPO / "scripts" / "tb_1_19_v11_geometry.py"
TUNE_A = sorted(S.TUNE_IDS)[0]
TRUE_DX, TRUE_DY = 2.35, -1.65
HAS_TORCH = importlib.util.find_spec("torch") is not None
needs_torch = pytest.mark.skipif(not HAS_TORCH, reason="torch is not installed in this environment")


def _child_env() -> dict:
    return dict(os.environ, PYTHONPATH=str(REPO / "src"), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                MKL_NUM_THREADS="1", NUMBA_NUM_THREADS="1", NUMBA_CACHE_DIR="/tmp/numba_cache_1_19_rd")


def _pair(searchmap=TUNE_A, shift_yx=(0.0, 0.0), number=0):
    return SimpleNamespace(searchmap=searchmap, earlier_tile=f"Tile_{number}_T", later_tile=f"Tile_{number}_F",
                           shift_t_to_f_yx=shift_yx)


def _ellipse_cell(cx, cy, ax, ay, cell_id="c0", gap=14.0):
    t = np.linspace(0.0, 2.0 * math.pi, 4000, endpoint=False)
    xy = geometry.resample_closed(np.column_stack((cx + ax * np.cos(t), cy + ay * np.sin(t))))
    normal = geometry.outward_normals(xy, True)
    if np.mean(((xy - [cx, cy]) * normal).sum(axis=1)) < 0:
        normal = -normal
    return SimpleNamespace(cell_id=cell_id, xy=xy, im_xy=xy - gap * normal, closed=True)


def _synthetic_pair(shape, cell, seed, noise=1.5, shift=(TRUE_DX, TRUE_DY)):
    """``T`` and ``F`` of one scene: smooth texture plus a dark double membrane, ``F`` shifted by ``shift`` (the
    ``T`` to ``F`` translation) with independent correlated and white noise in each view."""
    rng = np.random.default_rng(seed)
    h, w = shape
    scene = 4.0 * gaussian_filter(rng.normal(size=shape), 3.0)
    yy, xx = np.mgrid[0:h, 0:w]
    for curve in (cell.xy, cell.im_xy):
        dist = cKDTree(curve).query(np.column_stack((xx.ravel(), yy.ravel())))[0].reshape(shape)
        scene -= 3.0 * np.exp(-0.5 * (dist / 2.5) ** 2)

    def noisy(image):
        return image + noise * rng.normal(size=shape) + 2.0 * gaussian_filter(rng.normal(size=shape), 1.5)

    return noisy(scene), noisy(nd_shift(scene, (shift[1], shift[0]), order=3, mode="reflect"))


def test_v11_montage_prior_sign_convention(tmp_path):
    rows = [{"searchmap_id": TUNE_A, "dev_fold": "0", "tile_stem": "Tile_0_T", "montage_x0_px": "100.0",
             "montage_y0_px": "50.0", "scale_tile_to_stitched": "0.5"},
            {"searchmap_id": TUNE_A, "dev_fold": "0", "tile_stem": "Tile_0_F", "montage_x0_px": "2025.0",
             "montage_y0_px": "45.0", "scale_tile_to_stitched": "0.5"},
            {"searchmap_id": sorted(S.LOCKED_IDS)[0], "dev_fold": "2", "tile_stem": "Tile_L", "montage_x0_px": "0",
             "montage_y0_px": "0", "scale_tile_to_stitched": "0.5"}]
    montage = R.parse_montage_rows(rows)
    assert set(montage) == {(TUNE_A, "Tile_0_T"), (TUNE_A, "Tile_0_F")}             # the locked row is not kept
    dy, dx = R.montage_prior_t_to_f_yx(montage, _pair())
    assert dx == pytest.approx(-3850.0) and dy == pytest.approx(10.0) and dx < 0    # F right of T: dx < 0
    # The same geometry in the overlap table: tile_a = T, shift_b_to_a = +3850 gives shift_t_to_f dx = -3850.
    real = registration.OverlapPair(TUNE_A, "r2a", 0, "Tile_0_T", "Tile_0_F", "Tile_0_T", "Tile_0_F", 246, 4096,
                                    3850.0, -10.0, 0.5, 0.9)
    assert real.shift_t_to_f_yx == pytest.approx((dy, dx))
    assert R.common_overlap_box((4096, 4096), (4096, 4096), (dy, dx)) == (3850, 0, 4096, 4086)
    assert R.common_overlap_box((4096, 4096), (4096, 4096), (0.0, -4000.0)) is None  # 96 px wide: too narrow
    assert R.montage_prior_t_to_f_yx(montage, _pair(number=1)) is None
    with pytest.raises(PermissionError):
        R.parse_montage_rows([dict(rows[0], dev_fold="2")])
    for forbidden in (sorted(S.LOCKED_IDS)[0], sorted(S.SEALED_IDS)[0]):
        with pytest.raises(PermissionError):
            R.parse_montage_rows(rows, maps={TUNE_A, forbidden})
    path = tmp_path / "index" / "tile_to_montage_alignment_dev.csv"
    path.parent.mkdir()
    path.write_text("searchmap_id,dev_fold,tile_stem,montage_x0_px,montage_y0_px,scale_tile_to_stitched\n"
                    + "\n".join(",".join(r[k] for k in ("searchmap_id", "dev_fold", "tile_stem", "montage_x0_px",
                                                        "montage_y0_px", "scale_tile_to_stitched")) for r in rows)
                    + "\n")
    assert R.load_tune_montage_alignment(tmp_path) == montage
    assert (R.eval_margin(), R.buffer_px()) == (15, 36)


def test_v11_census_block_placement_and_gate_a0():
    box = (3851, 0, 4096, 4058)                                    # a 245 px wide vertical strip of T
    cell = _ellipse_cell(4100.0, 2000.0, 160.0, 600.0)             # its left flank bends through the strip
    pair = _pair(shift_yx=(38.0, -3851.0))
    result = R.census_for_pair(pair, [cell], [])
    assert result["box"] == box and result["earlier_annotated"] and len(result["arcs"]) == 1
    arc = result["arcs"][0]
    bx0, by0, bx1, by1 = arc.block["box"]
    m = R.eval_margin()
    assert arc.n_rows >= R.MIN_ARC_ROWS and min(bx1 - bx0, by1 - by0) >= R.MIN_BLOCK_PX
    assert bx0 >= box[0] + m and bx1 <= box[2] - m and by0 >= box[1] + m and by1 <= box[3] - m
    assert bx0 + pair.shift_t_to_f_yx[1] - m >= 0 and by0 + pair.shift_t_to_f_yx[0] - m >= 0   # F patch inside F
    assert result["disjointness"]["regions_disjoint"] and result["disjointness"]["min_separation_px"] > 36
    assert abs(arc.block["normal"][0] ** 2 + arc.block["normal"][1] ** 2 - 1.0) < 1e-9
    # Geometry only: the same contour gives the same block, whatever the images are (none is passed in).
    assert R.census_for_pair(pair, [cell], [])["arcs"][0].block == arc.block
    # Only the later tile annotated: the F contour is mapped into T by -shift and T stays the earlier tile.
    in_f = SimpleNamespace(cell_id="f0", xy=cell.xy + [-3851.0, 38.0], im_xy=cell.im_xy + [-3851.0, 38.0],
                           closed=True)
    later = R.census_for_pair(pair, [], [in_f])
    assert not later["earlier_annotated"] and later["either_tile_annotated"]
    assert [a.source for a in later["arcs"]] == ["later"] and later["arcs"][0].earlier_tile == "Tile_0_T"
    assert np.allclose(later["arcs"][0].xy, arc.xy) and later["arcs"][0].block is not None
    # A strip too narrow for a 128 px block keeps the arc and places no block.
    narrow = R.census_for_pair(_pair(shift_yx=(0.0, -3946.0)), [cell], [])
    assert narrow["box"] == (3946, 0, 4096, 4096) and all(a.block is None for a in narrow["arcs"])
    # Gate A0: 30 arcs on 4 maps pass; 3 maps or 29 arcs do not.
    def many(n_maps, n_pairs):
        maps = sorted(S.TUNE_IDS)[:n_maps]
        return [R.census_for_pair(_pair(maps[i % n_maps], (38.0, -3851.0), i), [cell], [], verify=False)
                for i in range(n_pairs)]
    ok = R.summarize_census(many(4, 30) + [later])
    assert ok["kill_gate_a0"]["status"] == "PASS" and ok["earlier_annotated"]["n_physical_paired_arcs"] == 30
    assert ok["either_tile_annotated"]["n_physical_paired_arcs"] == 31 and ok["earlier_annotated"]["n_maps"] == 4
    assert ok["earlier_annotated"]["n_blocks_disjoint"] == 30 and ok["disjointness"]["all_regions_disjoint"]
    assert ok["earlier_annotated"]["max_replicated_blocks_192"] == 30 * R.replicated_blocks(arc.n_rows)
    for bad in (many(3, 30), many(4, 29)):
        assert R.summarize_census(bad)["kill_gate_a0"]["status"] == R.UNRESOLVED
    assert (R.replicated_blocks(255), R.replicated_blocks(256), R.replicated_blocks(448)) == (0, 1, 2)


def test_v11_withheld_2d_block_disjointness_and_bit_identity():
    shape = (2400, 600)
    cell = _ellipse_cell(300.0, 1200.0, 150.0, 500.0)
    img_t, img_f = _synthetic_pair(shape, cell, seed=7)
    result = R.census_for_pair(_pair(), [cell], [], shape, shape)
    assert result["box"] == (0, 0, 600, 2400) and len(result["arcs"]) == 1
    arc = result["arcs"][0]
    block = arc.block["box"]
    assert (block[2] - block[0], block[3] - block[1]) == (192, 192)
    assert abs(arc.block["pole_xy"][0] - 300.0) < 20 and min(abs(arc.block["pole_xy"][1] - y) for y in (700, 1700)) < 20
    # Disjoint in T and in the F search regions, on the actual masks.
    grow = R.buffer_px()
    est = ~R.exclusion_mask(result["box"], [block], grow)
    blk = R.exclusion_mask(result["box"], [block], 0)
    assert not (est & blk).any()
    assert not (registration._search_region(est, R.MAX_SHIFT_EST)
                & registration._search_region(blk, R.MAX_SHIFT_EVAL)).any()
    assert result["disjointness"]["regions_disjoint"] and result["disjointness"]["t_disjoint"]
    tile_shape, tiles = R.clean_tiles(~est)
    assert tiles and all(not (~est)[r:r + tile_shape[0], c:c + tile_shape[1]].any() for r, c in tiles)
    # Estimates, then the same estimates after overwriting the withheld block + buffer in both views.
    a10 = R.estimate_a10_strip_translation(img_t, img_f, (0.0, 0.0), [block])
    a11 = R.estimate_a11_cell_translation(img_t, img_f, (0.0, 0.0), (a10["dx"], a10["dy"]), arc.xy, [block])
    assert a10["measured"] and a11["refined"] and a10["n_tiles"] == len(tiles)
    t2, f2 = img_t.copy(), img_f.copy()
    for image in (t2, f2):
        image[block[1] - grow:block[3] + grow, block[0] - grow:block[2] + grow] = 1.0e5
    b10 = R.estimate_a10_strip_translation(t2, f2, (0.0, 0.0), [block])
    b11 = R.estimate_a11_cell_translation(t2, f2, (0.0, 0.0), (b10["dx"], b10["dy"]), arc.xy, [block])
    assert (b10["dx"] - a10["dx"], b10["dy"] - a10["dy"]) == (0.0, 0.0)
    assert (b11["dx"] - a11["dx"], b11["dy"] - a11["dy"]) == (0.0, 0.0) and b11["refined"]
    check = R.check_withheld_perturbation_identity(img_t, img_f, (0.0, 0.0), [block], arc.xy)   # 1e6 in T, NaN in F
    assert check["a10_bit_identical"] and check["a11_bit_identical"]
    assert check["a10_max_abs_diff"] == 0.0 and check["a11_max_abs_diff"] == 0.0
    # Control: a change outside the guard zone does move the estimate.
    t3 = img_t.copy()
    t3[0:600, :] = np.random.default_rng(1).normal(size=(600, 600))
    c10 = R.estimate_a10_strip_translation(t3, img_f, (0.0, 0.0), [block])
    assert (c10["dx"], c10["dy"]) != (a10["dx"], a10["dy"])
    # The A11 guard falls back to A10 unchanged when too few clean pixels are available.
    back = R.estimate_a11_cell_translation(img_t, img_f, (0.0, 0.0), (a10["dx"], a10["dy"]), arc.xy, [block],
                                           min_pixels=10 ** 9)
    assert not back["refined"] and back["reason"] == "FEW_LOCAL_PIXELS" and (back["dx"], back["dy"]) == (
        a10["dx"], a10["dy"])
    # The montage diagnostic converges from a prior that is 60 px off and reads no withheld pixel either.
    wide_t = np.full((2400, 760), np.nan)
    wide_t[:, :600] = img_t
    wide_f = np.full((2400, 760), np.nan)
    wide_f[:, 60:660] = img_f                                # F content moved by +60 px in x: true dx = 62.35
    coarse = R.estimate_montage_coarse(wide_t, wide_f, (0.0, 0.0))
    assert coarse["measured"] and abs(coarse["dx"] - (60 + TRUE_DX)) < 4 and abs(coarse["dy"] - TRUE_DY) < 4


def test_v11_a10_a11_accuracy_and_180_null_separation():
    shape = (1400, 420)
    cell = _ellipse_cell(210.0, 700.0, 110.0, 380.0)
    records, a10_errors, a11_errors = [], [], []
    for seed in range(5):
        img_t, img_f = _synthetic_pair(shape, cell, seed=100 + seed)
        result = R.census_for_pair(_pair(sorted(S.TUNE_IDS)[seed % 4], number=seed), [cell], [], shape, shape,
                                   verify=False)
        arc = result["arcs"][0]
        blocks = [arc.block["box"]]
        arms = R.evaluate_arc_arms(img_t, img_f, (0.0, 0.0), arc.xy, arc.block, blocks)
        a10_errors.append(math.hypot(arms["a10"]["dx"] - TRUE_DX, arms["a10"]["dy"] - TRUE_DY))
        a11_errors.append(math.hypot(arms["a11"]["dx"] - TRUE_DX, arms["a11"]["dy"] - TRUE_DY))
        for arm in ("A10", "A11"):
            assert arms["arms"][arm]["measured"] and arms["arms"][arm]["residual_px"] < 1.0
            assert arms["arms"][arm]["leak_free"] and math.isfinite(arms["arms"][arm]["radial_px"])
        assert not arms["arms"]["A00"]["leak_free"] and arms["a00_frozen"]["measured"]
        records.append(dict(arc.record(), **arms))
    assert max(a10_errors) < 0.5 and max(a11_errors) < 0.5
    summary = {arm: R.summarize_arm(records, arm) for arm in ("A00", "A10", "A11")}
    for arm in ("A10", "A11"):
        assert summary[arm]["n_arcs_measured"] == 5 and summary[arm]["n_maps"] == 4
        assert summary[arm]["auc_vs_180_null"] >= 0.90 and summary[arm]["median_residual_px"] < 1.0
        assert summary[arm]["p_one_sided"] < 0.05
    # Known-shift recovery with the exact A10 / A11 code on independent noise realisations.
    rng = np.random.default_rng(5)
    strips = [8.0 * gaussian_filter(rng.normal(size=(768, 256)), 2.0) + rng.normal(size=(768, 256)) for _ in range(2)]
    known = R.evaluate_known_shift_recovery(strips, seed=119)
    assert known["n_trials"] == 2 * len(R.KNOWN_SHIFTS_XY) and known["a10_n"] == known["n_trials"]
    assert known["a10_median_px"] <= 0.5 and known["a11_median_px"] <= 0.5
    # Kill gate A1: four criteria hold here; 5 arcs are fewer than 30, so the gate reports KILL, never PASS.
    gate = R.evaluate_kill_gate_a1(summary, known)
    assert gate["selected_arm"] in ("A10", "A11") and gate["status"] == "KILL" and not gate["arms"]["A00"]["selectable"]
    checks = gate["arms"][gate["selected_arm"]]["checks"]
    assert [k for k, v in checks.items() if not v] == ["n_arcs_ge_30_and_n_maps_ge_4"]
    full = {arm: dict(summary[arm], n_arcs_measured=30) for arm in summary}
    assert R.evaluate_kill_gate_a1(full, known)["status"] == "PASS"
    for key, bad in (("median_residual_px", 2.01), ("p90_residual_px", 5.01), ("auc_vs_180_null", 0.899),
                     ("n_maps", 3), ("median_residual_px", math.nan)):
        worse = {arm: dict(full[arm], **{key: bad}) for arm in full}
        assert R.evaluate_kill_gate_a1(worse, known)["status"] == "KILL"
    assert R.evaluate_kill_gate_a1(full, dict(known, a10_median_px=0.51, a11_median_px=0.51))["status"] == "KILL"
    assert R._auc([5.0, 6.0], [1.0, 2.0]) == 1.0 and R._auc([1.0], [1.0]) == 0.5


def test_v11_cli_refuses_non_empty_out_and_locked_map_in_subprocess(tmp_path):
    held = tmp_path / "held"
    held.mkdir()
    (held / "a0_census.json").write_text('{"kept": true}')
    before = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in held.iterdir()}
    empty_root = tmp_path / "root"
    empty_root.mkdir()
    cases = ((["--workers", "25", "--out", str(tmp_path / "fresh")], "--workers must be within 1..24"),
             (["--workers", "1", "--out", str(held)], "already holds files"),
             (["--workers", "1", "--out", str(tmp_path / "fresh"), "--data-root", str(empty_root)],
              "no valid index/split_audit.json"))
    for args, message in cases:
        proc = subprocess.run([sys.executable, str(REG_SCRIPT), *args], capture_output=True, text=True, timeout=180,
                              env=_child_env())
        assert proc.returncode == 2 and "REFUSED" in proc.stderr and message in proc.stderr, proc.stderr
    assert not (tmp_path / "fresh").exists()
    assert {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in held.iterdir()} == before
    # Loading the script installs and locks the TUNE_ONLY firewall: locked and sealed SearchMaps cannot be opened.
    child = (
        "import json, runpy, sys\n"
        "ns = runpy.run_path(sys.argv[1], run_name='v11_probe')\n"
        "from mic_agent.tilebac_1_19 import isolation\n"
        "from pathlib import Path\n"
        "out = {'mode': isolation.current_mode(), 'locked': isolation.is_locked(),\n"
        "       'selftest': ns['firewall_selftest'](Path(sys.argv[2]))}\n"
        "for name in sys.argv[3:]:\n"
        "    try:\n"
        "        open(Path(sys.argv[2]) / (name + '.mrc'), 'rb')\n"
        "        out[name] = 'ALLOWED'\n"
        "    except isolation.SealedAccessViolation:\n"
        "        out[name] = 'DENIED'\n"
        "    except OSError:\n"
        "        out[name] = 'OSERROR'\n"
        "print(json.dumps(out))\n")
    locked, sealed = sorted(S.LOCKED_IDS)[0], sorted(S.SEALED_IDS)[0]
    proc = subprocess.run([sys.executable, "-c", child, str(REG_SCRIPT), str(empty_root), locked, sealed],
                          capture_output=True, text=True, timeout=180, env=_child_env())
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert out["mode"] == "TUNE_ONLY" and out["locked"] is True
    assert out[locked] == "DENIED" and out[sealed] == "DENIED"
    assert out["selftest"]["all_denied"] and len(out["selftest"]["probes"]) == 5
    # Public wording: licence header first, no machine-specific paths in the new sources.
    for path in (REG_SCRIPT, Path(R.__file__), Path(__file__)):
        text = path.read_text(encoding="utf-8")
        assert text.startswith("# Copyright (c) 2026 Okayama University\n# SPDX-License-Identifier: MIT\n")
        assert "/mnt/" + "Public" not in text and "/ho" + "me/" not in text


# -------------------- Workstream B: two-stage geometry --------------------

def _ellipse(cx, cy, a, b, n=720):
    t = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    return np.column_stack([cx + a * np.cos(t), cy + b * np.sin(t)])


def _soft_line(shape, polylines, sigma=0.9):
    """A boundary probability map: a Gaussian ridge around polylines given in map pixels."""
    hit = np.zeros(shape, bool)
    for line in polylines:
        dense = geometry.resample_open(np.asarray(line, float))
        hit[np.rint(dense[:, 1]).astype(int), np.rint(dense[:, 0]).astype(int)] = True
    return np.exp(-ndimage.distance_transform_edt(~hit) ** 2 / (2.0 * sigma ** 2)).astype(np.float32)


def test_v11_4x_coordinate_roundtrip_and_center_offset():
    pts = np.array([[0.0, 0.0], [10.25, 511.5], [1023.0, 7.0]])
    assert np.allclose(V.to_4x(V.to_1x(pts)), pts, atol=1e-12)
    assert np.allclose(V.to_1x(np.zeros((1, 2))), 1.5)             # block {0, 1, 2, 3} has its centre at 1.5
    # Zero bias: the intensity centroid of a native 4 x 4 block equals the mapped centre of its 4x pixel.
    tile = np.zeros((64, 64), np.float32)
    r4, c4 = 5, 11
    tile[4 * r4:4 * r4 + 4, 4 * c4:4 * c4 + 4] = 3.0
    binned = V.bin_tile_4x(tile)
    assert binned.shape == (16, 16) and binned[r4, c4] == pytest.approx(3.0) and binned.sum() == pytest.approx(3.0)
    yy, xx = np.mgrid[0:64, 0:64]
    centroid = np.array([(xx * tile).sum(), (yy * tile).sum()]) / tile.sum()
    assert np.allclose(centroid, V.to_1x(np.array([c4, r4])), atol=1e-9)
    assert np.allclose(centroid, [4.0 * c4 + 1.5, 4.0 * r4 + 1.5], atol=1e-9)
    # Exact block mean, and a finite-masked mean where a pixel is missing; an empty block stays finite.
    rng = np.random.default_rng(0)
    noise = rng.normal(size=(64, 64)).astype(np.float32)
    assert np.allclose(V.bin_tile_4x(noise), noise.reshape(16, 4, 16, 4).mean(axis=(1, 3)), atol=1e-6)
    holed = noise.copy()
    holed[0, 0] = np.nan
    holed[8:12, 8:12] = np.inf
    out = V.bin_tile_4x(holed)
    assert np.isfinite(out).all() and out[0, 0] == pytest.approx(np.delete(noise[:4, :4].ravel(), 0).mean(), abs=1e-5)
    feats = V.build_4x_features(rng.normal(100.0, 5.0, (256, 256)).astype(np.float32))
    assert feats.shape == (2, 64, 64) and feats.dtype == np.float16 and float(np.abs(feats).max()) <= 6.0


def test_v11_4x_supervision_keeps_verified_background_valid():
    # Quadrant (0, 0) of a 4096-px tile: one complete cell and one cell cut by the tile's left border (x = 0).
    whole_om, whole_im = _ellipse(1200.0, 600.0, 300.0, 150.0), _ellipse(1200.0, 600.0, 286.0, 136.0)
    t = np.linspace(-np.pi / 2, np.pi / 2, 400)
    arc_om = np.column_stack([300.0 * np.cos(t), 1500.0 + 160.0 * np.sin(t)])           # ends on the border x = 0
    arc_im = np.column_stack([286.0 * np.cos(t), 1500.0 + 146.0 * np.sin(t)])
    chord_om, chord_im = ((0.0, 1340.0), (0.0, 1660.0)), ((0.0, 1354.0), (0.0, 1646.0))
    cells = [{"xy": whole_om, "im_xy": whole_im, "closed": True},
             {"xy": arc_om[5:-5], "im_xy": arc_im[5:-5], "closed": False, "border_chords": [chord_om, chord_im]}]
    annotations = [{"xy": whole_om, "boundary": "OM", "quad": (0, 0)}, {"xy": whole_im, "boundary": "IM", "quad": (0, 0)},
                   {"xy": arc_om, "boundary": "OM", "quad": (0, 0)}, {"xy": arc_im, "boundary": "IM", "quad": (0, 0)}]
    sup = V.build_4x_supervision(cells, annotations, quads=[(0, 0)])
    assert set(sup) == set(V.SUP_KEYS) and all(v.shape == (1024, 1024) for v in sup.values())
    # Empty ice inside the annotated quadrant: verified, labelled background (the v0.1.0 targets left it unknown).
    background = (slice(380, 500), slice(380, 500))
    assert (sup["int_valid"][background] == 1).all() and (sup["int_om"][background] == 0).all()
    assert (sup["valid_mask"][background] == 1).all() and float(sup["bnd_om"][background].max()) < 1e-3
    share = sup["int_valid"][:512, :512].mean()
    assert share > 0.97 and sup["int_valid"][600:, :].sum() == 0 and sup["int_valid"][:, 600:].sum() == 0
    # Both cells are filled from the raw polygons, nested, including the cell cut by the border.
    assert sup["int_om"][150, 300] == 1 and sup["int_im"][150, 300] == 1          # complete cell centre
    assert sup["int_om"][375, 30] == 1 and sup["int_im"][375, 30] == 1            # cut cell, next to the border
    assert (sup["int_im"] <= sup["int_om"]).all() and sup["int_om"].sum() > sup["int_im"].sum()
    # The closing chord along the border is never a boundary target and is masked out of the boundary terms.
    chord_rows = slice(340, 410)
    assert sup["skel_om"][chord_rows, :2].sum() == 0 and sup["skel_im"][chord_rows, :2].sum() == 0
    assert float(sup["bnd_om"][chord_rows, 0].max()) < 0.05 and float(sup["bnd_im"][chord_rows, 0].max()) < 0.05
    assert (sup["valid_mask"][chord_rows, :3] == 0).all()
    # The real arcs are targets: the OM arc apex (x = 300, y = 1500) maps to 4x (74.6, 374.6).
    assert sup["skel_om"][374:376, 74:76].any() and float(sup["bnd_om"][374:376, 74:76].max()) > 0.6
    assert sup["skel_om"].sum() > 500 and sup["skel_im"].sum() > 450
    # OM and IM ridges (3.5 px apart at 4x) stay distinct with sigma = 0.9 px.
    assert float(sup["bnd_om"][sup["skel_im"] > 0].mean()) < 0.05
    assert float(sup["sdf_om"][150, 300]) == 1.0 and float(sup["sdf_om"][440, 440]) == -1.0
    # Even-odd polygon fill against an analytic disc.
    disc = V.fill_polygon((64, 64), _ellipse(31.3, 30.7, 20.0, 20.0, 400))
    assert abs(int(disc.sum()) - np.pi * 400.0) < 25


def test_v11_multi_branch_contour_tracer_recovers_multiple_cells_and_branches():
    shape = (256, 256)
    # One connected halo with three branches (a Y), a second separate cell arc and a loop; plus a ridge on the frame.
    arm_a = np.column_stack([np.linspace(30, 100, 50), np.full(50, 60.0)])
    arm_b = np.column_stack([np.linspace(100, 170, 50), np.linspace(60, 30, 50)])
    arm_c = np.column_stack([np.linspace(100, 160, 50), np.linspace(60, 120, 50)])
    other = np.column_stack([np.linspace(40, 200, 80), 190.0 + 10.0 * np.sin(np.linspace(0, 3, 80))])
    loop = _ellipse(210.0, 120.0, 22.0, 18.0, 200)
    frame = np.column_stack([np.linspace(5, 250, 100), np.zeros(100)])
    prob = _soft_line(shape, [arm_a, arm_b, arm_c, other, np.vstack([loop, loop[:1]]), frame])
    lines = V.extract_multi_branch_contours_4x(prob, t_bnd=0.30)
    assert len(lines) >= 4
    label, _ = ndimage.label(prob >= 0.30, structure=np.ones((3, 3), int))
    halo = label[60, 60]
    in_halo = [line for line in lines
               if label[tuple(np.rint(V.to_4x(line[len(line) // 2])).astype(int)[::-1])] == halo]
    assert len(in_halo) >= 2                                      # more than one polyline from one connected halo
    # Every branch tip is reached by a traced polyline (the single-longest-path tracer loses one arm).
    traced = np.vstack(lines)
    for tip in (arm_a[0], arm_b[-1], arm_c[-1], other[0], other[-1]):
        assert np.hypot(*(traced - V.to_1x(tip)).T).min() < 12.0
    assert np.hypot(*(traced - V.to_1x(loop[0])).T).min() < 8.0
    # Native coordinates: the straight arm sits at y = 4 * 60 + 1.5, with unit spacing.
    on_arm = traced[(traced[:, 0] > 180) & (traced[:, 0] < 360) & (np.abs(traced[:, 1] - 241.5) < 6)]
    assert len(on_arm) > 100 and abs(float(np.median(on_arm[:, 1])) - 241.5) < 1.0
    assert all(abs(float(np.hypot(*np.diff(line, axis=0).T).mean()) - 1.0) < 0.05 for line in lines)
    # Zero border closures by construction, also through the official metric code.
    assert min(float(line.min()) for line in lines) >= 6.0 and max(float(line.max()) for line in lines) <= 1017.0
    curves = [{"pred_xy": line, "ref_xy": np.zeros((0, 2))} for line in lines]
    assert M.compute_s0_boundary_metrics(curves, tile_px=1024)["border_closures"] == 0
    # The interior gate removes ridges far from any predicted cell interior; determinism.
    inside = np.zeros(shape, np.float32)
    inside[45:75, 25:110] = 1.0
    gated = V.extract_multi_branch_contours_4x(prob, inside, t_bnd=0.30)
    assert gated and np.vstack(gated)[:, 1].max() < 4 * 110
    again = V.extract_multi_branch_contours_4x(prob, t_bnd=0.30)
    assert len(again) == len(lines) and all(np.array_equal(a, b) for a, b in zip(again, lines))
    assert V.extract_multi_branch_contours_4x(np.zeros(shape, np.float32)) == []


@needs_torch
def test_v11_stage1_model_size_and_stage2_coupled_dp_synthetic():
    import torch
    torch.manual_seed(0)
    model = V.RegionRimUNet4x()
    assert V.model_size_mb(model) < 15.0
    out = model(torch.zeros(1, 2, 64, 64))
    assert tuple(out) == V.HEAD_KEYS and all(v.shape == (1, 1, 64, 64) for v in out.values())
    batch = {k: torch.zeros(1, 1, 64, 64) for k in V.SUP_KEYS}
    batch["valid_mask"], batch["int_valid"] = torch.ones(1, 1, 64, 64), torch.ones(1, 1, 64, 64)
    loss, parts = V.losses_4x(out, batch)
    assert torch.isfinite(loss) and set(parts) == set(V.LOSS_WEIGHTS)
    loss.backward()
    prob = V.predict_tile_4x(model, np.zeros((2, 64, 64), np.float16), device="cpu", tta=8)
    assert set(prob) == {"om_int", "im_int", "om_bnd", "im_bnd", "om_sdf", "im_sdf"} and prob["om_int"].shape == (64, 64)

    # Stage 2 on a synthetic native tile: two dark fringes (OM, and IM 12 px inside) around an elliptical cell.
    size, centre = 512, np.array([256.0, 250.0])
    yy, xx = np.mgrid[0:size, 0:size]
    radius = np.hypot((xx - centre[0]) / 1.25, yy - centre[1])
    rng = np.random.default_rng(3)
    tile = (rng.normal(0.0, 0.25, (size, size)) - 2.0 * np.exp(-(radius - 120.0) ** 2 / 4.5)
            - 2.0 * np.exp(-(radius - 108.0) ** 2 / 4.5)).astype(np.float32)
    y4, x4 = np.mgrid[0:size // 4, 0:size // 4]
    om_int = (np.hypot((4 * x4 + 1.5 - centre[0]) / 1.25, 4 * y4 + 1.5 - centre[1]) < 120.0).astype(np.float32)
    om_int = ndimage.gaussian_filter(om_int, 0.7)
    t = np.linspace(0.3, 2.6, 400)

    def ring(r):
        return np.column_stack([centre[0] + 1.25 * r * np.cos(t), centre[1] + r * np.sin(t)])

    truth_om, stage1_om, stage1_im = ring(120.0), ring(123.0), ring(111.0)        # Stage 1 is 3 px off
    for contour in (stage1_om, stage1_om[::-1]):                                   # either traversal direction
        snaps = V.snap_autonomous_contours_1x(tile, [contour], [stage1_im], om_int)
        assert len(snaps) == 1
        snap = snaps[0]
        assert snap["quality"]["orientation_score"] is not None and len(snap["OM"]) == len(snap["IM"]) > 250
        separation = snap["separation_px"]
        assert float(separation.min()) >= 3.0                                     # ordering error 0 by construction
        outward = np.hypot((snap["OM"][:, 0] - centre[0]) / 1.25, snap["OM"][:, 1] - centre[1]) - np.hypot(
            (snap["IM"][:, 0] - centre[0]) / 1.25, snap["IM"][:, 1] - centre[1])
        assert (outward > 0).all()                                                # IM lies inside OM everywhere
        distance = np.sqrt(((snap["OM"][:, None, :] - truth_om[None, ::2, :]) ** 2).sum(axis=2)).min(axis=1)
        dense = geometry.resample_open(contour)
        before = np.sqrt(((dense[:, None, :] - truth_om[None, ::2, :]) ** 2).sum(axis=2)).min(axis=1)
        assert float(np.median(distance)) < 1.5 < float(np.median(before))        # the snap recovers the fringe
        assert abs(float(np.median(separation)) - 12.0) < 3.0
        metric = M.compute_s0_boundary_metrics(
            [{"pred_xy": snap["OM"], "ref_xy": truth_om, "separation_px": separation}], tile_px=size)
        assert metric["ordering_error"] == 0.0 and metric["border_closures"] == 0
    # No IM contour at all: the fallback prior still yields ordered curves; short contours are skipped.
    lone = V.snap_autonomous_contours_1x(tile, [stage1_om], [], om_int)
    assert len(lone) == 1 and float(lone[0]["separation_px"].min()) >= 3.0
    assert V.snap_autonomous_contours_1x(tile, [stage1_om[:20]], [], om_int) == []
    both = V.snapped_contours(lone)
    assert len(both["OM"]) == len(both["IM"]) == 1 and V.snapped_contours(lone, min_path_score=1e9)["OM"] == []
    # Dynamic crops: deterministic, balanced, with the expected keys and shapes.
    sup = {k: np.zeros((128, 128), np.float16 if k in V.FLOAT_SUP_KEYS else np.uint8) for k in V.SUP_KEYS}
    sup["int_valid"][:], sup["valid_mask"][:] = 1, 1
    sup["skel_om"][40, 20:100], sup["int_om"][40:60, 20:100] = 1, 1
    tiles = [{"feat": rng.normal(size=(2, 128, 128)).astype(np.float16), "sup": sup, "media": media}
             for media in ("r2a", "MOPSglu")]
    crops = V.CropSet4x(tiles, seed=1, samples_per_epoch=8, crop=64)
    first, second = crops[0], crops[0]
    assert len(crops) == 8 and first["img"].shape == (2, 64, 64) and first["int_om"].shape == (1, 64, 64)
    assert np.array_equal(first["img"], second["img"]) and first["skel_om"].sum() > 0
    assert set(first) == {"img", *V.SUP_KEYS}


def test_v11_geometry_cli_firewall_and_s0r_refuses_bad_out(tmp_path):
    source = GEOM_SCRIPT.read_text(encoding="utf-8")
    lock = source.index("isolation.lock_firewall_permanently()")
    assert source.index('isolation.install_audit_hook("TUNE_ONLY"') < lock < source.index("import numpy")
    assert "annotation_conditioned_refiner_NOT_autonomous" in source
    probe = ("import sys; sys.argv = ['x']; import runpy; ns = runpy.run_path(sys.argv[1] if False else %r, "
             "run_name='probe'); from mic_agent.tilebac_1_19 import isolation as I; "
             "print(I.current_mode(), I.is_locked(), ns['S0R_ARM_TYPE'], ns['member_allowed']("
             "'cache_4x_v11/tiles_1x_20250630_200447.npy', ['20250630_200447']), ns['member_allowed']("
             "'cache_4x_v11/feats_4x_20250630_200447.npy', ['20250630_200447']), ns['member_allowed']("
             "'cache_4x_v11/feats_4x_20250628_230339.npy', ['20250630_200447']))" % str(GEOM_SCRIPT))
    done = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, timeout=300, cwd=REPO)
    assert done.returncode == 0, done.stderr
    assert done.stdout.split() == ["TUNE_ONLY", "True", "annotation_conditioned_refiner_NOT_autonomous", "False",
                                   "True", "False"]
    used = tmp_path / "used"
    used.mkdir()
    (used / "keep.txt").write_text("x", encoding="utf-8")
    for step in ("b2-s0r", "train-b1", "b0-decomp"):
        refused = subprocess.run([sys.executable, str(GEOM_SCRIPT), "--step", step, "--out", str(used), "--data-root",
                                  str(tmp_path / "no_data")], capture_output=True, text=True, timeout=300,
                                 cwd=REPO)
        assert refused.returncode == 2 and "REFUSED" in refused.stderr and "already holds files" in refused.stderr
    missing = subprocess.run([sys.executable, str(GEOM_SCRIPT), "--step", "b2-s0r"], capture_output=True, text=True,
                             timeout=300, cwd=REPO)
    assert missing.returncode == 2 and "--out is required" in missing.stderr
    assert sorted(p.name for p in used.iterdir()) == ["keep.txt"] and not (tmp_path / "no_data").exists()
    # Public wording: licence header and no workbench identifiers in the new source files.
    tokens = ("AGENTS" ".md", "LLM" "-Wiki", "member" "1", "member" "2", "/mnt" "/Public", "/home" "/", "DEC" "-",
              "CSP" "-")
    for path in (GEOM_SCRIPT, Path(V.__file__),
                 REPO / "colab" / "run_1_19_v11_geom.py", Path(__file__)):
        text = path.read_text(encoding="utf-8")
        assert text.startswith("# Copyright (c) 2026 Okayama University\n# SPDX-License-Identifier: MIT\n")
        assert not [t for t in tokens if t in text], path.name


# ====================================================================== R2 audit remediation and Phase 2 preparation

COLAB_DRIVER = REPO / "colab" / "run_1_19_v11_geom.py"
DISPATCH = REPO / "colab" / "colab_dispatch.sh"
TUNE_B = sorted(S.TUNE_IDS)[1]
NOT_TUNE = "20200101_000000"                      # a well-formed id that is in no split
assert NOT_TUNE not in S.TUNE_IDS | S.LOCKED_IDS | S.SEALED_IDS

_PROBE_HEAD = r"""
import importlib.util, json, sys, tarfile
from pathlib import Path
from types import SimpleNamespace
spec = importlib.util.spec_from_file_location("v11_geom_probe", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
tmp, tune_a, tune_b, not_tune = Path(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5]
out = {}

def make_cache(root, maps, allowed=None, extra=()):
    cache = root / mod.CACHE_SUBDIR
    cache.mkdir(parents=True)
    for m in maps:
        (cache / f"feats_4x_{m}.npy").write_bytes(b"feats" + m.encode())
        (cache / f"sup_4x_{m}.npz").write_bytes(b"sup" + m.encode())
        (cache / f"refs_1x_{m}.json").write_text(json.dumps({"map": m, "defocus_um": -5.0}))
    for name in extra:
        (cache / name).write_bytes(b"x")
    (cache / "cache_manifest.json").write_text(json.dumps({"maps": list(maps), "forbidden_maps": [], "media": {}}))
    names = sorted(p.name for p in cache.iterdir()) + ["allowlist_manifest.json"]
    (cache / "allowlist_manifest.json").write_text(json.dumps({
        "allowed_maps": list(maps if allowed is None else allowed),
        "members": [f"{mod.CACHE_SUBDIR}/{n}" for n in names]}))
    return cache

def refusal(call):
    try:
        call()
    except mod.TS.Refusal as exc:
        return str(exc)
    return None
"""

_PROBE_CACHE = _PROBE_HEAD + r"""
root = tmp / "good"
cache = make_cache(root, [tune_a])
packed = mod.pack_cache(root)
allow = json.loads((cache / "allowlist_manifest.json").read_text())
with tarfile.open(root / mod.TAR_NAME) as tar:
    tar_names = sorted(tar.getnames())
out["packed"] = {k: packed[k] for k in ("members", "members_outside_allowlist", "members_match_manifest",
                                        "native_tiles_in_tar", "payload_sha256_verified",
                                        "maps_equal_canonical_tune")}
out["tar_names_match"] = tar_names == sorted(allow["members"])
out["digest_keys"] = sorted(allow["files_sha256"])
out["digest_ok"] = allow["files_sha256"][f"{mod.CACHE_SUBDIR}/feats_4x_{tune_a}.npy"] == mod.base.sha256_file(
    cache / f"feats_4x_{tune_a}.npy")
out["load_ok"] = mod.load_manifest(cache)["maps"] == [tune_a]
feats = cache / f"feats_4x_{tune_a}.npy"
original = feats.read_bytes()
feats.write_bytes(original[:-1] + b"?")                     # same size, one byte changed
out["corrupt"] = refusal(lambda: mod.load_manifest(cache, verify_hashes=True))
out["corrupt_without_hashes"] = refusal(lambda: mod.load_manifest(cache, verify_hashes=False))
feats.write_bytes(original)
(cache / "notes.txt").write_text("x")
out["extra_plain"] = refusal(lambda: mod.load_manifest(cache))
(cache / "notes.txt").unlink()
(cache / f"feats_4x_{tune_b}.npy").write_bytes(b"x")         # a tune id, allowlisted pattern, but not listed
out["extra_unlisted"] = refusal(lambda: mod.load_manifest(cache, verify_hashes=False))
(cache / f"feats_4x_{tune_b}.npy").unlink()
(cache / f"sup_4x_{tune_a}.npz").unlink()
out["missing_member"] = refusal(lambda: mod.load_manifest(cache, verify_hashes=False))
(cache / f"sup_4x_{tune_a}.npz").write_bytes(b"sup" + tune_a.encode())
out["restored"] = refusal(lambda: mod.load_manifest(cache))
stripped = dict(allow)
stripped.pop("files_sha256")
(cache / "allowlist_manifest.json").write_text(json.dumps(stripped))
out["no_digests"] = refusal(lambda: mod.load_manifest(cache))
(cache / "allowlist_manifest.json").unlink()
out["no_allowlist"] = refusal(lambda: mod.load_manifest(cache, verify_hashes=False))

for label, maps, extra in (("foreign", [tune_a, not_tune], ()), ("native", [tune_a], (f"tiles_1x_{tune_a}.npy",)),
                           ("stray", [tune_a], ("notes.txt",))):
    bad_root = tmp / label
    bad_cache = make_cache(bad_root, maps, extra=extra)
    (bad_root / mod.TAR_NAME).write_bytes(b"stale archive")
    before = (bad_cache / "allowlist_manifest.json").read_bytes()
    out[label] = {"pack": refusal(lambda: mod.pack_cache(bad_root)), "tar_exists": (bad_root / mod.TAR_NAME).exists(),
                  "allowlist_untouched": (bad_cache / "allowlist_manifest.json").read_bytes() == before,
                  "load": refusal(lambda: mod.load_manifest(bad_cache, verify_hashes=False))}
# The archive list alone cannot widen the allowlist: allowed_maps names a non-tune id, the folder does not.
sneaky = make_cache(tmp / "sneaky", [tune_a], allowed=[tune_a, not_tune])
out["sneaky"] = {"pack": refusal(lambda: mod.pack_cache(tmp / "sneaky")),
                 "load": refusal(lambda: mod.load_manifest(sneaky, verify_hashes=False))}

# Exact payload set: a cross-extension file, an extra triplet or a missing file is refused even when the
# allowlist manifest lists it and files_sha256 hashes it.
sub = mod.CACHE_SUBDIR
out["expected_members"] = sorted(mod.expected_cache_members([tune_a]))
out["member_allowed"] = {n: mod.member_allowed(f"{sub}/{n}", [tune_a]) for n in (
    f"feats_4x_{tune_a}.npy", f"sup_4x_{tune_a}.npz", f"refs_1x_{tune_a}.json", "cache_manifest.json",
    "allowlist_manifest.json", f"refs_1x_{tune_a}.npy", f"refs_1x_{tune_a}.npz", f"feats_4x_{tune_a}.json",
    f"feats_4x_{tune_a}.npz", f"sup_4x_{tune_a}.npy", f"sup_4x_{tune_a}.json", f"feats_4x_{tune_b}.npy")}

def relist(cache, maps=None):
    names = sorted(p.name for p in cache.iterdir())
    allow = json.loads((cache / "allowlist_manifest.json").read_text())
    if maps is not None:
        allow["allowed_maps"] = list(maps)
    allow["members"] = [f"{sub}/{n}" for n in names]
    allow["files_sha256"] = {f"{sub}/{n}": mod.base.sha256_file(cache / n) for n in names
                             if n != "allowlist_manifest.json"}
    (cache / "allowlist_manifest.json").write_text(json.dumps(allow))

def exact_case(label, change, maps=None):
    case_root = tmp / f"exact_{label}"
    case_cache = make_cache(case_root, [tune_a])
    mod.pack_cache(case_root)
    clean = refusal(lambda: mod.load_manifest(case_cache))
    change(case_cache)
    relist(case_cache, maps)                                    # listed and hashed: the manifests agree with it
    (case_root / mod.TAR_NAME).write_bytes(b"stale archive")
    return {"clean": clean, "load": refusal(lambda: mod.load_manifest(case_cache, verify_hashes=True)),
            "load_no_hashes": refusal(lambda: mod.load_manifest(case_cache, verify_hashes=False)),
            "pack": refusal(lambda: mod.pack_cache(case_root)), "tar_exists": (case_root / mod.TAR_NAME).exists()}

def add_triplet(cache):
    for prefix, ext in mod.PAYLOAD_KINDS:
        (cache / f"{prefix}_{tune_b}.{ext}").write_bytes(b"x")

out["exact"] = {
    "cross_ext": exact_case("cross_ext", lambda c: (c / f"refs_1x_{tune_a}.npy").write_bytes(b"x")),
    "cross_ext_only": exact_case("cross_ext_only", lambda c: (c / f"refs_1x_{tune_a}.json").rename(
        c / f"refs_1x_{tune_a}.npy")),
    "missing_file": exact_case("missing_file", lambda c: (c / f"sup_4x_{tune_a}.npz").unlink()),
    "extra_triplet": exact_case("extra_triplet", add_triplet, maps=[tune_a, tune_b])}

roles = {"fit": [tune_a], "early_stop": [tune_b]}
out["roles_ok"] = mod.checkpoint_roles(dict(roles, state_dict={}), 0)
for label, payload in (("no_fit", {"early_stop": [tune_b]}), ("no_early_stop", {"fit": [tune_a]}),
                       ("empty_fit", dict(roles, fit=[])), ("none_early_stop", dict(roles, early_stop=None)),
                       ("string_fit", dict(roles, fit=tune_a)), ("foreign_fit", dict(roles, fit=[not_tune]))):
    out["roles_" + label] = refusal(lambda: mod.checkpoint_roles(payload, 0))
out["disclaimer"] = [mod.B0_DECOMPOSITION_STATUS, mod.B0_DECOMPOSITION_DISCLAIMER]
print(json.dumps(out))
"""

_PROBE_TRAIN = _PROBE_HEAD + r"""
roles = mod.V.fold_roles_v11(0)
tune = sorted(mod.S.TUNE_IDS)
root = tmp / "cache_root"
(root / mod.LOCAL_SUBDIR).mkdir(parents=True)
for m in roles["early_stop"] + roles["eval"]:
    (root / mod.LOCAL_SUBDIR / f"tiles_1x_{m}.npy").write_bytes(b"")
events = []

class FakeMapData:
    def __init__(self, cache, local, m):
        self.map, self.native = m, object()
        events.append(["open", m])
    def training_tiles(self, limit=None):
        return []

def fake_fit(train_set, early_score, **kw):
    events.append(["fit", early_score(None)])
    Path(kw["ckpt_path"]).parent.mkdir(parents=True, exist_ok=True)
    Path(kw["ckpt_path"]).write_bytes(b"weights")
    return {"model": None, "steps_per_epoch": 1, "batch_size": 1}

def fake_snap(data, probs, stage1):
    events.append(["snap", data.map])
    return {}

pooled = {"BF1_5px": 0.0, "precision_5px": 0.0, "border_closures": 0, "ordering_error": 0.0}
mod.load_manifest = lambda cache, verify_hashes=True, verify_maps=None, verify_kinds=None: {"maps": tune, "media": {}}
mod.verify_map_payload_hashes = lambda *a, **k: None
mod.MapData = FakeMapData
mod.V.CropSet4x = lambda *a, **k: object()
mod.V.train_b1_fold = fake_fit
mod.predict_map = lambda model, data, *a: events.append(["predict", data.map]) or {}
mod.stage2_snaps = fake_snap
mod.add_to_bag = lambda bag, *a, **k: bag
mod.official_bf1 = lambda bag: 0.0
mod.score_autonomous_arm = lambda bag, media=None: {"pooled": dict(pooled)}
mod.s0_baseline = lambda args, maps: {}
args = SimpleNamespace(max_tiles_per_map=None, folds="0", time_budget_min=None, seed=1, samples_per_epoch=None,
                       epochs=1, batch_size=1, eval_every=1, eval_from=0, tta=1, s0_summary="none.json",
                       checkpoint_dir=str(tmp / "weights"), reuse_checkpoints=None)
results = tmp / "results"
results.mkdir()
summary = mod.train_b1(args, root, results, "cpu")
out = {"events": list(events), "roles": roles, "checkpoint_dir": summary["checkpoint_dir"],
       "checkpoint": summary["per_fold"][0]["checkpoint"], "selection_protocol": summary["selection_protocol"],
       "two_stage": "pooled" in summary["arms"]["B1_two_stage_dp"],
       "weights": sorted(p.name for p in (tmp / "weights").iterdir()),
       "results_files": sorted(str(p.relative_to(results)) for p in results.rglob("*")),
       "grid": summary["per_fold"][0]["threshold_grid"],
       "dp_grid": [g["min_path_score"] for g in summary["per_fold"][0]["dp_score_grid"]],
       "selected": summary["per_fold"][0]["selected"],
       "flags": [summary["per_fold"][0]["reused_checkpoint"], summary["per_fold"][0]["retrained"]],
       "receipt_keys": all(k in summary for k in mod.RECEIPT_KEYS) and len(summary["split_1_19_v2_sha256"]) == 64,
       "promotion": summary["promotion_gate_5fold"]["status"], "rerun": refusal(lambda: mod.train_b1(args, root, results,
                                                                                               "cpu"))}
# Without the native stack of one eval SearchMap the two-stage arm is not run, and no eval file is opened for it.
(root / mod.LOCAL_SUBDIR / f"tiles_1x_{roles['eval'][0]}.npy").unlink()
out["native_all"] = mod.native_available(root / mod.LOCAL_SUBDIR, roles["early_stop"] + roles["eval"])
del events[:]
args.checkpoint_dir = str(tmp / "weights_2")
second = mod.train_b1(args, root, results, "cpu")
out["second"] = {"status": second["arms"]["B1_two_stage_dp"].get("status"), "events": list(events)}
out["smoke_epochs"] = [summary["smoke"], summary["smoke_reasons"], summary["promotion_gate_5fold"]["smoke"]]

# A full-length run is not a smoke run; a cache built with a tile limit makes it one, whatever the CLI says.
(root / mod.LOCAL_SUBDIR / f"tiles_1x_{roles['eval'][0]}.npy").write_bytes(b"")
def gate_of(label, manifest_extra, **changes):
    mod.load_manifest = lambda cache, verify_hashes=True, verify_maps=None, verify_kinds=None: dict(
        {"maps": tune, "media": {}}, **manifest_extra)
    run = SimpleNamespace(**dict(vars(args), epochs=60, checkpoint_dir=str(tmp / f"weights_{label}"), **changes))
    done = mod.train_b1(run, root, results, "cpu")
    gate = done["promotion_gate_5fold"]
    return {"smoke": done["smoke"], "reasons": done["smoke_reasons"], "status": gate["status"],
            "passed": gate["passed"], "complete": gate["complete_5fold"], "gate_smoke": gate["smoke"],
            "ablation": gate["ablation"]["B1_stage1_only"]["status"],
            "cache_limit": done["cache_max_tiles_per_map"]}

out["full_length"] = gate_of("full", {"max_tiles_per_map": None})
out["cache_truncated"] = gate_of("cache", {"max_tiles_per_map": 2})
out["cli_truncated"] = gate_of("cli", {}, max_tiles_per_map=2)
print(json.dumps(out))
"""

_PROBE_B0 = _PROBE_HEAD + r"""
import torch
root = tmp / "cache_root"
make_cache(root, [tune_a])
mod.pack_cache(root)
(root / mod.LOCAL_SUBDIR).mkdir()
for label, payload in (("no_fit", {"early_stop": [tune_b]}), ("no_early_stop", {"fit": [tune_a]}),
                       ("empty", {"fit": [], "early_stop": []})):
    ckpts = tmp / label
    ckpts.mkdir()
    torch.save(dict(payload, state_dict={}, arm="S11", val_bf1_5px=0.5, epoch=1), ckpts / "fold_0.pt")
    args = SimpleNamespace(max_tiles_per_map=None, folds="0", batch_size=1, s11_ckpt_dir=str(ckpts))
    out[label] = refusal(lambda: mod.b0_decomp(args, root, "cpu"))
print(json.dumps(out))
"""


def _probe(code, tmp_path) -> dict:
    done = subprocess.run([sys.executable, "-c", code, str(GEOM_SCRIPT), str(tmp_path), TUNE_A, TUNE_B, NOT_TUNE],
                          capture_output=True, text=True, timeout=600, cwd=REPO, env=_child_env())
    assert done.returncode == 0, done.stderr[-4000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


def test_v11_a10_prior_source_and_montage_coarse_bit_identity():
    shape = (2400, 600)
    cell = _ellipse_cell(300.0, 1200.0, 150.0, 500.0)
    img_t, img_f = _synthetic_pair(shape, cell, seed=7)
    arc = R.census_for_pair(_pair(), [cell], [], shape, shape)["arcs"][0]
    block, montage = arc.block["box"], (3.0, -2.0)
    plain = R.estimate_a10_strip_translation(img_t, img_f, (0.0, 0.0), [block])
    runs = [R.estimate_a10_strip_translation(img_t.copy(), img_f.copy(), (0.0, 0.0), [block],
                                             montage_shift_yx=montage, from_montage_coarse=True) for _ in range(2)]
    first, second = runs
    assert first["measured"] and first["montage"]["coarse"]["measured"]
    for key in ("dx", "dy", "peak_snr"):                     # the same call twice: exactly the same numbers
        assert first[key] - second[key] == 0.0
        assert first["montage"]["coarse"][key] - second["montage"]["coarse"][key] == 0.0
    assert (first["n_tiles"], first["est_pixels"], first["tile_shape"]) == (
        second["n_tiles"], second["est_pixels"], second["tile_shape"])
    # Disclosure: the estimate is seeded by the overlap prior; the montage path is a diagnostic and changes nothing.
    assert (first["dx"] - plain["dx"], first["dy"] - plain["dy"]) == (0.0, 0.0)
    assert first["prior_source"] == plain["prior_source"] == R.A10_PRIOR_SOURCE == "overlap_prior"
    assert first["montage_used_for_estimate"] is False and plain["montage_used_for_estimate"] is False
    assert first["from_montage_coarse"] is True and first["montage_diagnostic"] == "prior_and_coarse"
    assert plain["from_montage_coarse"] is False and plain["montage_diagnostic"] == "none" and plain["montage"] is None
    only_prior = R.estimate_a10_strip_translation(img_t, img_f, (0.0, 0.0), [block], montage_shift_yx=montage)
    assert only_prior["montage_diagnostic"] == "prior_only" and "coarse" not in only_prior["montage"]
    note = first["protocol_note"]
    assert note == R.A10_PROTOCOL_NOTE and "Deviation" in note and "diagnostics only" in note
    assert "kill gate A1 result is reported unchanged" in note
    unmeasured = R.estimate_a10_strip_translation(img_t[:40, :40], img_f[:40, :40], (0.0, 0.0), [])
    assert not unmeasured["measured"] and unmeasured["prior_source"] == "overlap_prior"
    # The registration script serialises every disclosure field, protocol_note included, into each pair record.
    found = re.search(r'"a10": \{k: a10\[k\] for k in (\(.*?\))\}', REG_SCRIPT.read_text(encoding="utf-8"), re.S)
    kept = ast.literal_eval(found.group(1))
    assert {"prior_source", "from_montage_coarse", "montage_diagnostic", "montage_used_for_estimate",
            "protocol_note"} <= set(kept) and len(kept) == len(set(kept))
    assert set(kept) <= set(first) and set(kept) <= set(unmeasured)
    assert unmeasured["protocol_note"] == R.A10_PROTOCOL_NOTE
    # The withheld-block perturbation in the production configuration (montage prior + coarse diagnostic).
    check = R.check_withheld_perturbation_identity(img_t, img_f, (0.0, 0.0), [block], arc.xy,
                                                   montage_shift_yx=montage, from_montage_coarse=True)
    assert check["from_montage_coarse"] and check["prior_source"] == "overlap_prior"
    assert check["a10_max_abs_diff"] == 0.0 and check["a11_max_abs_diff"] == 0.0
    assert check["a10_bit_identical"] and check["a11_bit_identical"]
    assert check["coarse_measured"] and check["coarse_max_abs_diff"] == 0.0 and check["coarse_bit_identical"]
    legacy = R.check_withheld_perturbation_identity(img_t, img_f, (0.0, 0.0), [block], arc.xy)
    assert legacy["from_montage_coarse"] is False and "coarse_bit_identical" not in legacy
    assert legacy["a10_bit_identical"] and legacy["a11_bit_identical"]


def test_v11_threshold_grid_is_frozen_before_phase_2():
    assert V.T_BND_GRID == (0.25, 0.30, 0.35, 0.40) and V.T_INT_GRID == (0.40, 0.50, 0.60)
    source = GEOM_SCRIPT.read_text(encoding="utf-8")
    assert "\nDP_SCORE_GRID = (None,)" in source                 # min_path_score is fixed, not searched


def test_v11_cache_pack_and_load_verify_canonical_tune_ids_and_hashes(tmp_path):
    out = _probe(_PROBE_CACHE, tmp_path)
    sub = "cache_4x_v11"
    assert out["packed"] == {"members": 5, "members_outside_allowlist": [], "members_match_manifest": True,
                             "native_tiles_in_tar": [], "payload_sha256_verified": 4,
                             "maps_equal_canonical_tune": False}
    assert out["tar_names_match"] and out["digest_ok"] and out["load_ok"]
    assert out["digest_keys"] == sorted(f"{sub}/{n}" for n in (
        "cache_manifest.json", f"feats_4x_{TUNE_A}.npy", f"refs_1x_{TUNE_A}.json", f"sup_4x_{TUNE_A}.npz"))
    assert "SHA-256 mismatch" in out["corrupt"] and out["corrupt_without_hashes"] is None
    assert "notes.txt" in out["extra_plain"]
    assert out["extra_unlisted"] and TUNE_B in out["extra_unlisted"]
    assert "missing" in out["missing_member"] and out["restored"] is None
    assert "files_sha256" in out["no_digests"] and "allowlist_manifest.json" in out["no_allowlist"]
    for label, word in (("foreign", NOT_TUNE), ("native", "native tiles"), ("stray", "notes.txt")):
        case = out[label]
        assert case["pack"] and "nothing was packed" in case["pack"] and word in case["pack"], label
        assert case["tar_exists"] is False and case["allowlist_untouched"] is True and case["load"], label
    assert NOT_TUNE in out["sneaky"]["pack"] and out["sneaky"]["load"]
    # MUST_FIX 3: prefix and extension are bound together and the payload set is exact.
    assert out["expected_members"] == sorted(f"{sub}/{n}" for n in (
        "allowlist_manifest.json", "cache_manifest.json", f"feats_4x_{TUNE_A}.npy", f"refs_1x_{TUNE_A}.json",
        f"sup_4x_{TUNE_A}.npz"))
    allowed_names = {f"feats_4x_{TUNE_A}.npy", f"sup_4x_{TUNE_A}.npz", f"refs_1x_{TUNE_A}.json",
                     "cache_manifest.json", "allowlist_manifest.json"}
    assert len(out["member_allowed"]) == 12
    assert {n for n, ok in out["member_allowed"].items() if ok} == allowed_names
    words = {"cross_ext": f"refs_1x_{TUNE_A}.npy", "cross_ext_only": f"refs_1x_{TUNE_A}.npy",
             "missing_file": f"sup_4x_{TUNE_A}.npz", "extra_triplet": TUNE_B}
    assert set(out["exact"]) == set(words)
    for label, word in words.items():
        case = out["exact"][label]
        assert case["clean"] is None, label
        for key in ("load", "load_no_hashes", "pack"):
            assert case[key] and word in case[key], (label, key, case[key])
        assert "nothing was packed" in case["pack"] and case["tar_exists"] is False, label
    assert "expected payload" in out["exact"]["missing_file"]["load"]
    assert "expected payload set" in out["exact"]["extra_triplet"]["load"]
    assert out["roles_ok"] == {"fit": [TUNE_A], "early_stop": [TUNE_B]}
    for label in ("no_fit", "no_early_stop", "empty_fit", "none_early_stop", "string_fit"):
        assert "provenance cannot be verified" in out["roles_" + label], label
    assert "outside the tune set" in out["roles_foreign_fit"]
    status, text = out["disclaimer"]
    assert status.startswith("INCOMPLETE") and "not the exact scorer decomposition on identical predictions" in text
    source = GEOM_SCRIPT.read_text(encoding="utf-8")
    assert '"defocus_um": float(INDEX.defocus_um[m])' in source
    assert '"decomposition_disclaimer": B0_DECOMPOSITION_DISCLAIMER' in source
    assert '"non_identical_predictions_note"' in source


def test_v11_train_b1_opens_eval_maps_only_after_selection(tmp_path):
    out = _probe(_PROBE_TRAIN, tmp_path)
    events, roles = [tuple(e) for e in out["events"]], out["roles"]
    opened = [e[1] for e in events if e[0] == "open"]
    assert sorted(m for m in opened if m in roles["eval"]) == sorted(roles["eval"])      # once each, no early peek
    first_eval = min(i for i, e in enumerate(events) if e[1] in roles["eval"])
    last_selection = max(i for i, e in enumerate(events) if e[0] == "snap" and e[1] in roles["early_stop"])
    assert last_selection < first_eval
    assert all(e[1] not in roles["eval"] for e in events[:first_eval])
    assert out["two_stage"] and "path check that opens no eval file" in out["selection_protocol"]
    assert len(out["grid"]) == len(V.T_INT_GRID) * len(V.T_BND_GRID)
    assert sorted({g["t_bnd"] for g in out["grid"]}) == [0.25, 0.30, 0.35, 0.40]
    assert out["dp_grid"] == [None] and out["selected"]["min_path_score"] is None
    # Weights live in --checkpoint-dir, never in the results folder, and are not overwritten.
    assert out["weights"] == ["b1_fold_0.pt"]
    assert out["results_files"] == ["autonomous_contours.npz", "autonomous_contours_index.json",
                                    "autonomous_morphometry.json"]
    # This probe trains for one epoch, so it is a smoke run: never a provisional or passing promotion status.
    assert out["flags"] == [False, True] and out["receipt_keys"]
    assert out["promotion"] == "INCOMPLETE_SMOKE_TRUNCATED"
    assert out["smoke_epochs"] == [True, ["fewer than 60 epochs"], True]
    assert out["full_length"] == {"smoke": False, "reasons": [], "status": "PROVISIONAL_PARTIAL_FOLDS",
                                  "passed": False, "complete": False, "gate_smoke": False,
                                  "ablation": "PROVISIONAL_PARTIAL_FOLDS", "cache_limit": None}
    assert out["cache_truncated"] == {"smoke": True, "reasons": ["the cache was built with a tile limit"],
                                      "status": "INCOMPLETE_SMOKE_TRUNCATED", "passed": False, "complete": False,
                                      "gate_smoke": True, "ablation": "INCOMPLETE_SMOKE_TRUNCATED", "cache_limit": 2}
    assert out["cli_truncated"] == {"smoke": True, "reasons": ["--max-tiles-per-map limits the evaluated tiles"],
                                    "status": "INCOMPLETE_SMOKE_TRUNCATED", "passed": False, "complete": False,
                                    "gate_smoke": True, "ablation": "INCOMPLETE_SMOKE_TRUNCATED", "cache_limit": None}
    assert out["checkpoint_dir"] == "<external>/weights" and out["checkpoint"] == "<external>/b1_fold_0.pt"
    assert "already holds" in out["rerun"]
    assert out["native_all"] is False and out["second"]["status"] == "NOT_RUN"
    second = [tuple(e) for e in out["second"]["events"]]
    assert not [e for e in second if e[0] == "snap"]
    assert sorted(e[1] for e in second if e[0] == "open" and e[1] in roles["eval"]) == sorted(roles["eval"])
    args = subprocess.run([sys.executable, str(GEOM_SCRIPT), "--help"], capture_output=True, text=True, timeout=300,
                          cwd=REPO, env=_child_env())
    assert args.returncode == 0 and "--checkpoint-dir" in args.stdout
    assert "runs/1_19_v11/checkpoints" in GEOM_SCRIPT.read_text(encoding="utf-8")


@needs_torch
def test_v11_b0_decomp_refuses_checkpoint_without_role_metadata(tmp_path):
    out = _probe(_PROBE_B0, tmp_path)
    assert "records no 'fit'" in out["no_fit"] and "records no 'early_stop'" in out["no_early_stop"]
    assert "records no 'fit'" in out["empty"]


def _colab_driver():
    spec = importlib.util.spec_from_file_location("v11_colab_driver_under_test", COLAB_DRIVER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_archive(path, maps, *, corrupt=None, extra=(), omit_digests=False, link=None, listed=None,
                   hashed_extra=(), drop=(), payload_maps=None):
    """A cache archive like ``pack_cache`` writes it; the keywords plant one defect each. ``hashed_extra`` names
    are packed, listed in ``members`` and hashed in ``files_sha256``; ``drop`` names are left out consistently;
    ``payload_maps`` packs the payload of other SearchMaps than the manifest ``maps``."""
    import hashlib
    import io
    import tarfile
    sub = "cache_4x_v11"
    files = {f"{sub}/{kind}_{m}.{ext}": f"{kind}:{m}".encode()
             for m in (maps if payload_maps is None else payload_maps)
             for kind, ext in (("feats_4x", "npy"), ("sup_4x", "npz"), ("refs_1x", "json"))}
    files[f"{sub}/cache_manifest.json"] = json.dumps({"maps": list(maps), "forbidden_maps": []}).encode()
    files.update({name: b"listed and hashed" for name in hashed_extra})
    for name in drop:
        del files[name]
    allow = {"allowed_maps": list(maps if listed is None else listed),
             "members": sorted(list(files) + [f"{sub}/allowlist_manifest.json"]),
             "files_sha256": {n: hashlib.sha256(b).hexdigest() for n, b in files.items()}}
    if omit_digests:
        del allow["files_sha256"]
    if corrupt:
        files[corrupt] = files[corrupt][:-1] + b"?"
    files[f"{sub}/allowlist_manifest.json"] = json.dumps(allow).encode()
    files.update({name: b"extra" for name in extra})
    with tarfile.open(path, "w:gz") as tar:
        for name in sorted(files):
            info = tarfile.TarInfo(name)
            info.size = len(files[name])
            tar.addfile(info, io.BytesIO(files[name]))
        if link:
            info = tarfile.TarInfo(link)
            info.type, info.linkname = tarfile.SYMTYPE, "/etc/hostname"
            tar.addfile(info)
    return files


def test_v11_colab_unpack_verifies_tune_ids_and_hashes_before_use(tmp_path):
    driver = _colab_driver()
    tune = driver.canonical_tune_ids(REPO)
    assert tune == S.TUNE_IDS
    with pytest.raises(SystemExit, match="REFUSED"):
        driver.canonical_tune_ids(tmp_path / "no_code")
    sub = "cache_4x_v11"
    good = tmp_path / "good.tar.gz"
    files = _write_archive(good, [TUNE_A, TUNE_B])
    allow = driver.unpack(good, tmp_path / "good", tune)
    assert sorted(allow["allowed_maps"]) == [TUNE_A, TUNE_B]
    for name, content in files.items():
        assert (tmp_path / "good" / name).read_bytes() == content
    driver.unpack(good, tmp_path / "good", tune)                     # the same archive again: allowed
    cases = {
        "corrupt": (dict(corrupt=f"{sub}/feats_4x_{TUNE_A}.npy"), [TUNE_A], "SHA-256 mismatch"),
        "extra": (dict(extra=[f"{sub}/feats_4x_{TUNE_B}.npy"]), [TUNE_A], "does not match its allowlist manifest"),
        "stray_name": (dict(extra=[f"{sub}/notes.txt"]), [TUNE_A], "outside the allowlist pattern"),
        "traversal": (dict(extra=["../evil.npy"]), [TUNE_A], "outside the allowlist pattern"),
        "native": (dict(extra=[f"{sub}/tiles_1x_{TUNE_A}.npy"]), [TUNE_A], "outside the allowlist pattern"),
        "foreign": ({}, [TUNE_A, NOT_TUNE], "outside the canonical tune set"),
        "foreign_listed": (dict(listed=[TUNE_A, NOT_TUNE]), [TUNE_A], "outside the canonical tune set"),
        "link": (dict(link=f"{sub}/refs_1x_{TUNE_B}.json"), [TUNE_A], "outside the allowlist pattern"),
        "no_digests": (dict(omit_digests=True), [TUNE_A], "files_sha256 is missing"),
        # MUST_FIX 3: listed in members and hashed in files_sha256, and still refused.
        "cross_ext": (dict(hashed_extra=[f"{sub}/refs_1x_{TUNE_A}.npy"]), [TUNE_A], "outside the allowlist pattern"),
        "cross_ext_feats": (dict(hashed_extra=[f"{sub}/feats_4x_{TUNE_A}.npz"]), [TUNE_A],
                            "outside the allowlist pattern"),
        "cross_ext_sup": (dict(hashed_extra=[f"{sub}/sup_4x_{TUNE_A}.json"]), [TUNE_A],
                          "outside the allowlist pattern"),
        "missing_file": (dict(drop=[f"{sub}/sup_4x_{TUNE_A}.npz"]), [TUNE_A], "not exactly the expected payload set"),
        "extra_triplet": (dict(payload_maps=[TUNE_A, TUNE_B], listed=[TUNE_A, TUNE_B]), [TUNE_A],
                          "not exactly the expected payload set"),
        "missing_triplet": (dict(payload_maps=[TUNE_A]), [TUNE_A, TUNE_B], "not exactly the expected payload set"),
    }
    for label, (defect, maps, message) in cases.items():
        archive, work = tmp_path / f"{label}.tar.gz", tmp_path / label
        _write_archive(archive, maps, **defect)
        with pytest.raises(SystemExit, match=message):
            driver.unpack(archive, work, tune)
        left = sorted(p.name for p in work.rglob("*") if p.is_file() or p.is_symlink())
        assert left == [], (label, left)                             # nothing usable is left behind
    assert not (tmp_path / "evil.npy").exists()
    assert driver.expected_cache_members([TUNE_A]) == {f"{sub}/{n}" for n in (
        "allowlist_manifest.json", "cache_manifest.json", f"feats_4x_{TUNE_A}.npy", f"refs_1x_{TUNE_A}.json",
        f"sup_4x_{TUNE_A}.npz")}
    assert driver.member_map(f"{sub}/refs_1x_{TUNE_A}.json") == TUNE_A
    assert driver.member_map(f"{sub}/sup_4x_{TUNE_B}.npz") == TUNE_B
    assert driver.member_map(f"{sub}/cache_manifest.json") is None
    assert driver.MEMBER_RE.match(f"{sub}/refs_1x_{TUNE_A}.npy") is None
    # The driver and the geometry script hold the same member pattern and the same payload kinds.
    geometry = GEOM_SCRIPT.read_text(encoding="utf-8")
    driver_source = COLAB_DRIVER.read_text(encoding="utf-8")
    pattern = driver_source.split("MEMBER_RE = re.compile(", 1)[1].split("% CACHE_SUBDIR)", 1)[0]
    assert "".join(pattern.split()) == "".join(
        geometry.split("_MEMBER_RE = re.compile(", 1)[1].split("% CACHE_SUBDIR)", 1)[0].split())
    kinds = 'PAYLOAD_KINDS = (("feats_4x", "npy"), ("sup_4x", "npz"), ("refs_1x", "json"))'
    assert kinds in geometry and kinds in driver_source
    with pytest.raises(SystemExit, match="no canonical tune set"):
        driver.unpack(good, tmp_path / "empty_tune", frozenset())
    # A destination that already holds a foreign file is refused before anything is written.
    dirty = tmp_path / "dirty" / sub
    dirty.mkdir(parents=True)
    (dirty / "left_over.npy").write_bytes(b"x")
    with pytest.raises(SystemExit, match="not archive members"):
        driver.unpack(good, tmp_path / "dirty", tune)
    assert sorted(p.name for p in dirty.iterdir()) == ["left_over.npy"]
    assert '"--checkpoint-dir", str(run_dir / "checkpoints")' in COLAB_DRIVER.read_text(encoding="utf-8")


def test_v11_colab_dispatch_data_archive_dry_run(tmp_path):
    if not DISPATCH.is_file():
        pytest.skip("colab_dispatch.sh absent in clean public clone")
    stub = tmp_path / "colab"
    stub.write_text("#!/bin/sh\necho \"colab-stub $*\" >> \"$(dirname \"$0\")/calls.log\"\nexit 0\n", encoding="utf-8")
    stub.chmod(0o755)
    archive = tmp_path / "v11_tune_4x_cache.tar.gz"
    archive.write_bytes(b"not a real archive, only its path and name are checked in a dry run")
    env = dict(os.environ, COLAB_BIN=str(stub), MIC_COLAB_LOCAL_ENV=str(tmp_path / "no_local.env"),
               MIC_SESSION_PREFIX="mic-local-", MIC_COLAB_OUT=str(tmp_path / "out"))

    def run(*flags):
        return subprocess.run(["bash", str(DISPATCH), "run", str(COLAB_DRIVER), *flags], capture_output=True,
                              text=True, timeout=120, cwd=REPO, env=env)

    for extra in ((), ("--no-bundle",)):
        done = run("--data-archive", str(archive), *extra)
        assert done.returncode == 0, done.stderr
        assert "/content/v11_tune_4x_cache.tar.gz" in done.stdout and "Dry run only" in done.stdout
        assert ("[no bundle]" in done.stdout) == bool(extra)
    assert "data archive" not in run().stdout
    refused = {"missing": run("--data-archive", str(tmp_path / "absent.tar.gz")),
               "folder": run("--data-archive", str(tmp_path)), "no_value": run("--data-archive")}
    wrong = tmp_path / "cache.zip"
    wrong.write_bytes(b"x")
    refused["suffix"] = run("--data-archive", str(wrong))
    empty = tmp_path / "empty.tar.gz"
    empty.write_bytes(b"")
    refused["empty"] = run("--data-archive", str(empty))
    reserved = tmp_path / "mic_bundle.tar.gz"
    reserved.write_bytes(b"x")
    refused["reserved"] = run("--data-archive", str(reserved))
    for label, done in refused.items():
        assert done.returncode == 2 and "ERROR" in done.stderr and "Dry run only" not in done.stdout, label
    assert not (tmp_path / "calls.log").exists() and not (tmp_path / "out").exists()   # a dry run calls nothing
    text = DISPATCH.read_text(encoding="utf-8")
    assert 'upload -s "$session" "$data_archive" "$remote_data_archive"' in text


# ====================================================================== Protocol Amendment 3a: Phase-2 locks

_PROBE_SPLIT = _PROBE_HEAD + r"""
import hashlib
tune, sha = mod.load_frozen_split_tune_ids()
out["real"] = {"equal": set(tune) == set(mod.S.TUNE_IDS), "n": len(tune),
               "sha_ok": sha == hashlib.sha256(mod.SPLIT_PATH.read_bytes()).hexdigest(),
               "path": mod.public_path(mod.SPLIT_PATH)}
good = json.loads(mod.SPLIT_PATH.read_text())

def variant(label, change):
    data = json.loads(json.dumps(good))
    change(data)
    path = tmp / f"split_{label}.json"
    path.write_text(json.dumps(data))
    return path

def swap_group(d):
    d["groups"][0][0] = not_tune

def swap_everywhere(d):
    old = d["groups"][0][0]
    d["groups"][0][0] = not_tune
    for fold in d["folds"]:
        for key in mod.SPLIT_ROLE_KEYS:
            fold[key] = [not_tune if m == old else m for m in fold[key]]

cases = {
    "wrong_schema": lambda d: d.update(schema="split_1_19_v1"),
    "foreign_in_group": swap_group,
    "foreign_everywhere": swap_everywhere,
    "tune_also_locked": lambda d: d["locked_dev"].append(d["groups"][0][0]),
    "count": lambda d: d["counts"].update(tune=9),
    "fold_role_lost": lambda d: d["folds"][2].update(eval=list(d["folds"][2]["fit"][:2])),
    "no_groups": lambda d: d.pop("groups"),
    "no_folds": lambda d: d.update(folds=[]),
    "duplicate": lambda d: d["groups"][1].append(d["groups"][0][0]),
}
out["refused"] = {label: refusal(lambda: mod.load_frozen_split_tune_ids(variant(label, change)))
                  for label, change in cases.items()}
out["missing"] = refusal(lambda: mod.load_frozen_split_tune_ids(tmp / "absent.json"))
(tmp / "broken.json").write_text("{not json")
out["broken"] = refusal(lambda: mod.load_frozen_split_tune_ids(tmp / "broken.json"))
out["copy_ok"] = sorted(mod.load_frozen_split_tune_ids(variant("copy", lambda d: None))[0]) == sorted(tune)

# The cache is checked against the split ids before packing and before reading.
root = tmp / "good"
cache = make_cache(root, [tune_a])
out["membership_ok"] = mod.split_membership_problems(cache, [tune_a], [tune_a], tune)
out["membership_bad"] = mod.split_membership_problems(cache, [tune_a], [tune_a], {tune_b})
packed = mod.pack_cache(root)
out["packed"] = {"sha_ok": packed["split_1_19_v2_sha256"] == sha, "within": packed["maps_within_split_tune"],
                 "allowlist_sha_ok": packed["allowlist_manifest_sha256"] == mod.base.sha256_file(
                     cache / "allowlist_manifest.json")}
receipts = mod.cache_receipts(cache, [tune_a])
out["receipts"] = {"keys": sorted(receipts) == sorted(mod.RECEIPT_KEYS), "sha_ok": receipts[
    "split_1_19_v2_sha256"] == sha, "allowlist_ok": receipts["allowlist_manifest_sha256"] == packed[
    "allowlist_manifest_sha256"]}
out["receipts_foreign"] = refusal(lambda: mod.cache_receipts(cache, [tune_a, not_tune]))
original = mod.SPLIT_PATH
mod.SPLIT_PATH = variant("tampered", swap_everywhere)
root_2 = tmp / "second"
cache_2 = make_cache(root_2, [tune_a])
out["tampered"] = {"pack": refusal(lambda: mod.pack_cache(root_2)), "tar_exists": (root_2 / mod.TAR_NAME).exists(),
                   "load": refusal(lambda: mod.load_manifest(cache, verify_hashes=False)),
                   "receipts": refusal(lambda: mod.cache_receipts(cache, [tune_a]))}
mod.SPLIT_PATH = tmp / "absent.json"
out["absent"] = {"pack": refusal(lambda: mod.pack_cache(root_2)),
                 "load": refusal(lambda: mod.load_manifest(cache, verify_hashes=False))}
mod.SPLIT_PATH = original
out["restored"] = refusal(lambda: mod.load_manifest(cache))
print(json.dumps(out))
"""


def test_v11_frozen_split_verification_refuses_tampering(tmp_path):
    out = _probe(_PROBE_SPLIT, tmp_path)
    assert out["real"] == {"equal": True, "n": 10, "sha_ok": True,
                           "path": "bench/results/2026-12-16-1-19-rd-m0/split_1_19_v2.json"}
    words = {"wrong_schema": "schema", "foreign_in_group": "fold roles and the groups",
             "foreign_everywhere": "canonical schema.TUNE_IDS", "tune_also_locked": "locked or sealed",
             "count": "counts.tune", "fold_role_lost": "fold roles and the groups", "no_groups": "'groups'",
             "no_folds": "'folds'", "duplicate": "two groups"}
    assert set(out["refused"]) == set(words)
    for label, word in words.items():
        assert out["refused"][label] and word in out["refused"][label], label
    assert "missing" in out["missing"] and "not valid JSON" in out["broken"] and out["copy_ok"]
    assert out["membership_ok"] == [] and len(out["membership_bad"]) == 3
    assert all(TUNE_A in line for line in out["membership_bad"])
    assert out["packed"] == {"sha_ok": True, "within": True, "allowlist_sha_ok": True}
    assert out["receipts"] == {"keys": True, "sha_ok": True, "allowlist_ok": True}
    assert NOT_TUNE in out["receipts_foreign"]
    tampered = out["tampered"]
    assert all(tampered[k] and "frozen split file" in tampered[k] for k in ("pack", "load", "receipts"))
    assert tampered["tar_exists"] is False
    assert all("missing" in out["absent"][k] for k in ("pack", "load")) and out["restored"] is None
    # b0-decomp works from the cache alone: only b2-s0r needs --data-root.
    for step, needs_data in (("b0-decomp", False), ("b2-s0r", True)):
        done = subprocess.run([sys.executable, str(GEOM_SCRIPT), "--step", step, "--out", str(tmp_path / f"o_{step}"),
                               "--data-root", str(tmp_path / "no_data"), "--cache-dir", str(tmp_path / "no_cache"),
                               "--allow-cpu"], capture_output=True, text=True, timeout=300, cwd=REPO,
                              env=_child_env())
        assert done.returncode == 2 and "REFUSED" in done.stderr, done.stderr[-2000:]
        assert ("--data-root is not a folder" in done.stderr) is needs_data, step
        assert not (tmp_path / f"o_{step}").exists()


_PROBE_STRICT = _PROBE_HEAD + r"""
import numpy as np
x = np.arange(200.0, 1201.0)
om = np.column_stack([x, np.full(len(x), 1000.0)])
im = np.column_stack([x, np.full(len(x), 1012.0)])
normal = np.column_stack([np.zeros(len(x)), -np.ones(len(x))])
ref = {"cells": [{"cell": "c0", "OM": om, "IM": im, "normal": normal}], "quads": [[0, 0]],
       "annotated_xy": np.vstack([om, im])}

def data_for(tile="Tile_A"):
    data = mod.MapData.__new__(mod.MapData)
    data.map, data.media, data.native = tune_a, "r2a", None
    data.refs = {"tiles": [tile], "annotated": [tile], "arcs": [], "refs": {tile: ref}}
    return data

def score(extra_om=()):
    bag = mod.add_to_bag(mod.new_bag(), data_for(), {"Tile_A": {"OM": [om.copy(), *extra_om], "IM": [im.copy()]}})
    arm = mod.score_autonomous_arm(bag, {tune_a: "r2a"})
    keep = ("BF1_5px", "precision_5px", "recall_5px", "n_false_positive_points", "strict_pointwise_precision_5px",
            "strict_pointwise_recall_5px", "strict_pointwise_bf1_5px", "strict_hit_p", "strict_n_pred_ver",
            "strict_hit_r", "strict_n_ref")
    return {name: {k: arm[name][k] for k in keep} for name in ("pooled", "OM", "IM")} | {
        "per_map": {k: arm["per_map"][tune_a][k] for k in keep},
        "by_media": {k: arm["by_media"]["r2a"][k] for k in keep}}

stray = om[100:701] + np.array([0.0, -12.0])                 # 12 px outside the OM reference, verified quadrant
far = om[100:701] + np.array([0.0, -60.0])                   # 60 px away: also an official false positive
other_quadrant = np.column_stack([np.arange(2300.0, 2901.0), np.full(601, 988.0)])   # quadrant (0, 1): not verified
out["clean"] = score()
out["corridor"] = score([stray])
out["far"] = score([far])
out["unverified"] = score([other_quadrant])
counts = mod.strict_pointwise_counts(ref, {"OM": [om, stray], "IM": []})
out["counts"] = counts
out["empty"] = mod.strict_pointwise_counts({"cells": [], "quads": [[0, 0]], "annotated_xy": []},
                                           {"OM": [om], "IM": []})
out["nan_metrics"] = mod.base.clean(mod.strict_pointwise_metrics([]))
out["corridor_px"] = [mod.TS.MATCH_PX, mod.TS.CORRIDOR_PX, mod.STRICT_TOLERANCE_PX]
print(json.dumps(mod.base.clean(out)))
"""


def test_v11_strict_pointwise_corridor(tmp_path):
    out = _probe(_PROBE_STRICT, tmp_path)
    match_px, corridor_px, tolerance = out["corridor_px"]
    assert match_px < 12.0 < corridor_px and tolerance == 5.0           # 12 px lies in the unscored corridor
    clean, corridor, far = out["clean"], out["corridor"], out["far"]
    for name in ("pooled", "OM", "IM", "per_map", "by_media"):
        assert clean[name]["strict_pointwise_precision_5px"] == 1.0 and clean[name]["BF1_5px"] == 1.0, name
        assert clean[name]["strict_pointwise_bf1_5px"] == 1.0
    # The frozen official scorer does not see the stray polyline in the corridor ...
    for name in ("pooled", "OM", "IM", "per_map", "by_media"):
        for key in ("BF1_5px", "precision_5px", "recall_5px", "n_false_positive_points"):
            assert corridor[name][key] == clean[name][key], (name, key)
    assert corridor["pooled"]["n_false_positive_points"] == 0
    # ... the strict point-wise scorer counts every one of its points as a miss.
    assert corridor["OM"]["strict_n_pred_ver"] == clean["OM"]["strict_n_pred_ver"] + 601 == 1001 + 601
    assert corridor["OM"]["strict_hit_p"] == clean["OM"]["strict_hit_p"] == 1001
    assert corridor["OM"]["strict_pointwise_precision_5px"] == pytest.approx(1001 / 1602)
    assert corridor["OM"]["strict_pointwise_recall_5px"] == 1.0
    assert corridor["OM"]["strict_pointwise_bf1_5px"] == pytest.approx(2 * (1001 / 1602) / (1 + 1001 / 1602))
    for name in ("pooled", "OM", "per_map", "by_media"):
        assert corridor[name]["strict_pointwise_precision_5px"] < clean[name]["strict_pointwise_precision_5px"]
        assert corridor[name]["strict_pointwise_bf1_5px"] < clean[name]["strict_pointwise_bf1_5px"], name
    assert corridor["IM"]["strict_pointwise_bf1_5px"] == 1.0            # same-membrane reference only
    assert corridor["pooled"]["strict_pointwise_precision_5px"] == pytest.approx(2002 / 2603)
    # Beyond the corridor both scorers penalise; outside the verified quadrants neither counts the points.
    assert far["pooled"]["n_false_positive_points"] == 601 and far["pooled"]["BF1_5px"] < 1.0
    assert far["OM"]["strict_pointwise_precision_5px"] == pytest.approx(1001 / 1602)
    assert out["unverified"] == clean
    assert out["counts"]["OM"] == {"strict_hit_p": 1001, "strict_n_pred_ver": 1602, "strict_hit_r": 1001,
                                   "strict_n_ref": 1001}
    assert out["counts"]["IM"] == {"strict_hit_p": 0, "strict_n_pred_ver": 0, "strict_hit_r": 0, "strict_n_ref": 1001}
    assert out["empty"]["OM"] == {"strict_hit_p": 0, "strict_n_pred_ver": 1001, "strict_hit_r": 0, "strict_n_ref": 0}
    assert out["nan_metrics"]["strict_pointwise_bf1_5px"] is None and out["nan_metrics"]["strict_n_ref"] == 0
    # The official scorer itself is untouched: the supplementary code lives in the script only.
    assert "strict_pointwise" not in Path(M.__file__).read_text(encoding="utf-8")


_PROBE_INVARIANCE = _PROBE_HEAD + r"""
import inspect
import numpy as np
import torch
from scipy import ndimage
V = mod.V
size, centre = 512, np.array([256.0, 250.0])
yy, xx = np.mgrid[0:size, 0:size]
radius = np.hypot((xx - centre[0]) / 1.25, yy - centre[1])
rng = np.random.default_rng(3)
tile = (rng.normal(0.0, 0.25, (size, size)) - 2.0 * np.exp(-(radius - 120.0) ** 2 / 4.5)
        - 2.0 * np.exp(-(radius - 108.0) ** 2 / 4.5)).astype(np.float32)
y4, x4 = np.mgrid[0:size // 4, 0:size // 4]
radius_4x = np.hypot((4 * x4 + 1.5 - centre[0]) / 1.25, 4 * y4 + 1.5 - centre[1])

class Pointwise(torch.nn.Module):
    # A fixed pixel-wise Stage-1 stand-in: channel 0 carries the OM rim, channel 1 the interior and the IM rim.
    def forward(self, x):
        rim, body = x[:, 0:1], x[:, 1:2]
        maps = {"om_int_logits": 12.0 * body.clamp(0.0, 0.5) * 2.0 - 6.0, "im_int_logits": 12.0 * body - 9.0,
                "om_bnd_logits": 12.0 * rim - 6.0, "im_bnd_logits": 12.0 * (body - 0.5).clamp(0.0, 0.5) * 2.0 - 6.0,
                "om_sdf": torch.zeros_like(rim), "im_sdf": torch.zeros_like(rim)}
        return {k: maps[k] for k in V.HEAD_KEYS}

def ridge(r0):
    return np.exp(-((radius_4x - r0) / 4.0) ** 2 / (2.0 * 0.9 ** 2))

feats = np.stack([ridge(123.0), 0.5 * (radius_4x < 121.0) + 0.5 * ridge(111.0) * (radius_4x < 121.0)]).astype(
    np.float16)
t = np.linspace(0.0, 2.0 * np.pi, 900, endpoint=False)

def ring(r):
    return np.column_stack([centre[0] + 1.25 * r * np.cos(t), centre[1] + r * np.sin(t)])

normal = np.column_stack([np.cos(t) / 1.25, np.sin(t)])
normal /= np.hypot(*normal.T)[:, None]
truth = {"cells": [{"cell": "c0", "OM": ring(120.0), "IM": ring(108.0), "normal": normal}], "quads": [[0, 0]],
         "annotated_xy": np.vstack([ring(120.0), ring(108.0)])}
shuffled = np.random.default_rng(11)
scrambled = {"cells": [{"cell": "zz", "OM": shuffled.uniform(0, size, (500, 2)),
                        "IM": shuffled.uniform(0, size, (500, 2)), "normal": normal[:500][::-1]}],
             "quads": [[1, 1], [0, 1]],
             "annotated_xy": shuffled.uniform(0, size, (800, 2))}
empty = {"cells": [], "quads": [], "annotated_xy": []}

def data_for(ref):
    data = mod.MapData.__new__(mod.MapData)
    data.map, data.media = tune_a, "r2a"
    data.refs = {"tiles": ["Tile_A"], "annotated": ["Tile_A"], "arcs": [], "refs": {"Tile_A": ref}}
    data.feats, data.native = feats[None], tile[None].astype(np.float16)
    data.native_verified = True                 # synthetic in-memory planes: there is no disk stack to authenticate
    return data

def flatten(value, into):
    if isinstance(value, dict):
        for key in sorted(value, key=str):
            flatten(value[key], into)
    elif isinstance(value, (list, tuple)):
        for item in value:
            flatten(item, into)
    elif value is None or isinstance(value, str):
        into.append(np.array([float(len(value or ""))]))
    else:
        into.append(np.asarray(value, np.float64).ravel())
    return into

def run(ref, model):
    data = data_for(ref)
    probs = mod.predict_map(model, data, "cpu", 4, None, True)
    first = mod.stage1_contours(probs, 0.5, 0.3)
    snaps = {tile: mod.kept_snaps(v, None) for tile, v in mod.stage2_snaps(data, probs, first).items()}
    both = {tile: V.snapped_contours(v) for tile, v in snaps.items()}
    morph = {tile: mod.autonomous_morphometry_tile(data.native[data.index(tile)], v) for tile, v in snaps.items()}
    store = {"tiles": []}
    mod.collect_tile_outputs(store, 0, data, first, snaps, "r2a")
    arrays, index = mod.pack_contours(store, 0.125)
    stratum = mod._morph_stratum(store["tiles"])
    bag = mod.add_to_bag(mod.new_bag(), data, both)
    parts = {"probabilities": probs, "stage1": first, "stage2": snaps, "snapped": both, "morphometry": morph,
             "stored_morphometry": [t["morph"] for t in store["tiles"]], "arrays": arrays, "stratum": stratum}
    return {k: np.concatenate(flatten(v, [np.zeros(1)])) for k, v in parts.items()}, {
        "runs": sum(len(v) for v in snaps.values()), "rows": sum(len(s["OM"]) for v in snaps.values() for s in v),
        "stage1_lines": {mem: len(first["Tile_A"][mem]) for mem in ("OM", "IM")},
        "segments": sum(len(r["segments"]) for v in morph.values() for r in v),
        "statuses": sorted({r["status"] for v in morph.values() for r in v}),
        "d_peri_px": [r["d_peri_median_nm"] / mod.M.PIXEL_NM for v in morph.values() for r in v],
        "official_bf1": mod.official_bf1(bag), "strict_n_ref": sum(c["strict_n_ref"] for c in bag["strict"])}

pointwise = Pointwise()
torch.manual_seed(0)
network = V.RegionRimUNet4x()
base_parts, base_info = run(truth, pointwise)
out["base"] = base_info
out["diff"] = {}
for label, ref in (("scrambled", scrambled), ("empty", empty), ("repeat", truth)):
    parts, info = run(ref, pointwise)
    out["diff"][label] = {k: (float(np.abs(parts[k] - base_parts[k]).max()) if parts[k].shape == base_parts[k].shape
                              else None) for k in base_parts}
    out[label] = info
net_base = mod.predict_map(network, data_for(truth), "cpu", 4, None, True)
net_other = mod.predict_map(network, data_for(scrambled), "cpu", 4, None, True)
out["network_diff"] = max(float(np.abs(net_base["Tile_A"][k].astype(np.float64)
                                       - net_other["Tile_A"][k].astype(np.float64)).max()) for k in net_base["Tile_A"])
out["network_keys"] = sorted(net_base["Tile_A"])
out["signature"] = list(inspect.signature(mod.autonomous_morphometry_tile).parameters)
source = inspect.getsource(mod.autonomous_morphometry_tile)
body = source.split(chr(34) * 3)[2]                           # the code after the docstring
out["reads_refs"] = [w for w in ("refs", "annotat", "ref[", "MapData", "INDEX") if w in body]
print(json.dumps(mod.base.clean(out)))
"""


@needs_torch
def test_v11_annotation_perturbation_invariance(tmp_path):
    """Stage 1, Stage 2 and the autonomous morphometry are functions of the pixels only: with the input tile held
    fixed, scrambling or deleting the annotations changes no output bit, while the score against them does."""
    out = _probe(_PROBE_INVARIANCE, tmp_path)
    base = out["base"]
    assert base["runs"] >= 1 and base["rows"] > 250 and base["segments"] >= 2 and base["statuses"] == ["MEASURED"]
    assert base["stage1_lines"]["OM"] >= 1 and base["stage1_lines"]["IM"] >= 1
    assert all(abs(d - 12.0) < 3.0 for d in base["d_peri_px"])           # the synthetic fringes are 12 px apart
    keys = {"probabilities", "stage1", "stage2", "snapped", "morphometry", "stored_morphometry", "arrays", "stratum"}
    for label in ("scrambled", "empty", "repeat"):
        assert set(out["diff"][label]) == keys
        for key, value in out["diff"][label].items():
            assert value == 0.0, (label, key, value)                     # bit-identical: max abs diff 0.0
        for key in ("runs", "rows", "segments", "statuses", "d_peri_px", "stage1_lines"):
            assert out[label][key] == base[key], (label, key)
    assert out["network_diff"] == 0.0 and out["network_keys"] == ["im_bnd", "om_bnd", "om_int"]
    # The perturbation is real: only the evaluation against the annotations moves.
    assert base["official_bf1"] > 0.5 and out["repeat"]["official_bf1"] == base["official_bf1"]
    assert out["scrambled"]["official_bf1"] < 0.2 and out["empty"]["strict_n_ref"] == 0 < base["strict_n_ref"]
    assert out["signature"] == ["tile_1x", "snaps"] and out["reads_refs"] == []


_PROBE_REUSE = _PROBE_HEAD + r"""
import os, shutil
import torch
V = mod.V
tune = sorted(mod.S.TUNE_IDS)
roles = {k: V.fold_roles_v11(k) for k in (0, 1)}
root = tmp / "cache_root"
(root / mod.LOCAL_SUBDIR).mkdir(parents=True)
for k in roles:
    for m in roles[k]["early_stop"] + roles[k]["eval"]:
        (root / mod.LOCAL_SUBDIR / f"tiles_1x_{m}.npy").write_bytes(b"")
events = []

class FakeMapData:
    def __init__(self, cache, local, m):
        self.map, self.native, self.media = m, object(), "r2a"
    def training_tiles(self, limit=None):
        events.append(["training_tiles", self.map])
        return []

def fake_fit(train_set, early_score, **kw):
    events.append(["fit", kw["meta"]["fold"], kw["seed"], kw["epochs"]])
    events.append(["meta", sorted(kw["meta"]), kw["meta"]["eval"]])
    Path(kw["ckpt_path"]).parent.mkdir(parents=True, exist_ok=True)
    Path(kw["ckpt_path"]).write_bytes(b"new weights")
    return {"model": None, "steps_per_epoch": 1, "batch_size": 1, "best_epoch": 0, "epochs_run": kw["epochs"]}

pooled = {"BF1_5px": 0.0, "precision_5px": 0.0, "border_closures": 0, "ordering_error": 0.0}
mod.load_manifest = lambda cache, verify_hashes=True, verify_maps=None, verify_kinds=None: {"maps": tune, "media": {}}
mod.verify_map_payload_hashes = lambda *a, **k: None
mod.MapData = FakeMapData
mod.V.CropSet4x = lambda *a, **k: object()
mod.V.train_b1_fold = fake_fit
mod.predict_map = lambda model, data, *a: events.append(["predict", data.map, type(model).__name__]) or {}
mod.stage2_snaps = lambda data, probs, stage1: {}
mod.add_to_bag = lambda bag, *a, **k: bag
mod.official_bf1 = lambda bag: 0.0
mod.score_autonomous_arm = lambda bag, media=None: {"pooled": dict(pooled)}
mod.s0_baseline = lambda args, maps: {}

def payload_for(k, **changes):
    r = roles[k]
    payload = {"fold": k, "train": list(r["train"]), "early_stop": list(r["early_stop"]),
               "train_roles_used": V.TRAIN_ROLES_USED, "state_dict": {}, "in_channels": 2,
               "channels": list(V.CHANNELS_4X), "epoch": 7, "seed": 5, "early_stop_score": 0.5,
               "arch": "RegionRimUNet4x"}
    payload.update(changes)
    return payload

torch.manual_seed(0)
state = V.RegionRimUNet4x().state_dict()
reuse = tmp / "reuse"
reuse.mkdir()
good = reuse / "b1_fold_0.pt"
torch.save(payload_for(0, state_dict=state), good)
before = (mod.base.sha256_file(good), good.stat().st_mtime_ns, good.stat().st_size)

def args_for(folds, weights, reuse_dir, reuse_folds=None):
    return SimpleNamespace(max_tiles_per_map=None, folds=folds, time_budget_min=None, seed=119,
                           samples_per_epoch=None, epochs=60, batch_size=1, eval_every=1, eval_from=0, tta=1,
                           s0_summary="none.json", checkpoint_dir=str(tmp / weights),
                           reuse_checkpoints=None if reuse_dir is None else str(reuse_dir), reuse_folds=reuse_folds)

results = tmp / "results"
results.mkdir()
# Fail closed: folds 0 and 1 are required by default, and b1_fold_1.pt is missing. Nothing is trained or written.
message = refusal(lambda: mod.train_b1(args_for("0,1", "weights_closed", reuse), root, results, "cpu"))
out["missing_fold_1"] = [message, list(events), (tmp / "weights_closed").exists(),
                         sorted(p.name for p in results.iterdir())]
(tmp / "weights").mkdir()
(tmp / "weights" / "b1_fold_0.pt").write_bytes(b"stale")       # fold 0 is reused, so this name is not needed
summary = mod.train_b1(args_for("0,1", "weights", reuse, "0"), root, results, "cpu")
folds = {f["fold"]: f for f in summary["per_fold"]}
keep = ("reused_checkpoint", "retrained", "checkpoint", "checkpoint_sha256", "checkpoint_bytes", "best_epoch",
        "best_early_stop_score", "epochs_run", "n_training_tiles", "seed")
out["fold_0"] = {k: folds[0][k] for k in keep}
out["fold_1"] = {k: folds[1].get(k) for k in keep}
out["events"] = list(events)
out["reuse_untouched"] = before == (mod.base.sha256_file(good), good.stat().st_mtime_ns, good.stat().st_size)
out["reuse_listing"] = sorted(p.name for p in reuse.iterdir())
out["stale_untouched"] = (tmp / "weights" / "b1_fold_0.pt").read_bytes() == b"stale"
out["weights"] = sorted(p.name for p in (tmp / "weights").iterdir())
out["sha"] = before[0]
out["summary"] = {k: summary[k] for k in ("folds_reused", "folds_retrained", "reuse_checkpoints", "schema")}
out["promotion"] = [summary["promotion_gate_5fold"]["status"], summary["promotion_gate_5fold"]["passed"]]
out["new_meta"] = [e for e in events if e[0] == "meta"]

# Both default folds present (fold 1 records its eval SearchMaps, fold 0 is in the older format): nothing trains.
both = tmp / "reuse_both"
both.mkdir()
shutil.copy2(good, both / "b1_fold_0.pt")
torch.save(payload_for(1, state_dict=state, eval=list(roles[1]["eval"])), both / "b1_fold_1.pt")
del events[:]
results_both = tmp / "results_both"
results_both.mkdir()
twice = mod.train_b1(args_for("0,1", "weights_both", both), root, results_both, "cpu")
out["both"] = {"folds_reused": twice["folds_reused"], "folds_retrained": twice["folds_retrained"],
               "fits": [e for e in events if e[0] in ("fit", "training_tiles")],
               "weights_made": (tmp / "weights_both").exists(),
               "flags": [[f["fold"], f["reused_checkpoint"], f["epochs_run"]] for f in twice["per_fold"]],
               "smoke": twice["smoke"], "listing": sorted(p.name for p in both.iterdir())}
model, loaded = mod.load_reused_checkpoint(good, 0, roles[0])
out["loaded_with_eval"] = sorted(mod.load_reused_checkpoint(both / "b1_fold_1.pt", 1, roles[1],
                                                            split_tune=tune)[1]["eval"]) == sorted(roles[1]["eval"])
out["loaded"] = [type(model).__name__, model.training, loaded["epoch"], sorted(loaded) == sorted(payload_for(0))]

# Refusals of load_reused_checkpoint: provenance must match the fold roles exactly.
eval_map = roles[0]["eval"][0]
bad = {"fold_mismatch": payload_for(1), "fold_missing": {k: v for k, v in payload_for(0).items() if k != "fold"},
       "fold_bool": payload_for(0, fold=False),
       "eval_in_train": payload_for(0, train=roles[0]["train"] + [eval_map]),
       "eval_as_early_stop": payload_for(0, early_stop=[eval_map]),
       "train_subset": payload_for(0, train=roles[0]["train"][:-1]),
       "train_missing": payload_for(0, train=None), "early_other": payload_for(0, early_stop=[roles[0]["train"][0]]),
       "roles_nested_only": {**{k: v for k, v in payload_for(0).items() if k not in ("train", "early_stop")},
                             "roles": {"train": roles[0]["train"], "early_stop": roles[0]["early_stop"]}},
       "roles_used": payload_for(0, train_roles_used="fit"), "arch": payload_for(0, arch="S11"),
       "no_epoch": payload_for(0, epoch=None), "bad_state": payload_for(0, state_dict={"x": torch.zeros(1)}),
       "no_state": {k: v for k, v in payload_for(0).items() if k != "state_dict"},
       # Eval provenance: a recorded 'eval' must be a non-empty string list equal to the eval SearchMaps.
       "eval_other_fold": payload_for(0, state_dict=state, eval=list(roles[1]["eval"])),
       "eval_subset": payload_for(0, state_dict=state, eval=roles[0]["eval"][:1]),
       "eval_superset": payload_for(0, state_dict=state, eval=roles[0]["eval"] + roles[0]["early_stop"]),
       "eval_empty": payload_for(0, state_dict=state, eval=[]),
       "eval_none": payload_for(0, state_dict=state, eval=None),
       "eval_string": payload_for(0, state_dict=state, eval=eval_map)}
out["refused"] = {}
for label, payload in bad.items():
    path = tmp / f"bad_{label}.pt"
    torch.save(payload, path)
    out["refused"][label] = refusal(lambda: mod.load_reused_checkpoint(path, 0, roles[0]))
# The unseen tune SearchMaps must be exactly the eval SearchMaps: a wider or narrower tune universe is refused,
# and so are fold roles whose eval list is not that complement.
out["refused"]["complement_wider"] = refusal(lambda: mod.load_reused_checkpoint(
    good, 0, roles[0], split_tune=tune + [not_tune]))
out["refused"]["complement_narrower"] = refusal(lambda: mod.load_reused_checkpoint(
    good, 0, roles[0], split_tune=[m for m in tune if m != eval_map]))
out["refused"]["complement_train_outside"] = refusal(lambda: mod.load_reused_checkpoint(
    good, 0, roles[0], split_tune=[m for m in tune if m != roles[0]["train"][0]]))
out["refused"]["complement_roles"] = refusal(lambda: mod.load_reused_checkpoint(
    good, 0, dict(roles[0], eval=roles[0]["eval"][:1])))
out["accepted_explicit_universe"] = refusal(lambda: mod.load_reused_checkpoint(good, 0, roles[0], split_tune=tune))
(tmp / "garbage.pt").write_bytes(b"not a checkpoint")
out["refused"]["garbage"] = refusal(lambda: mod.load_reused_checkpoint(tmp / "garbage.pt", 0, roles[0]))

# train_b1 refuses a wrong checkpoint before anything is trained or written.
def attempt(label, payload, folds="1"):
    folder = tmp / f"reuse_{label}"
    folder.mkdir()
    torch.save(payload, folder / "b1_fold_1.pt")
    del events[:]
    message = refusal(lambda: mod.train_b1(args_for(folds, f"weights_{label}", folder), root, results, "cpu"))
    return [message, [e for e in events if e[0] == "fit"], (tmp / f"weights_{label}").exists()]

out["train_fold_mismatch"] = attempt("mismatch", payload_for(0, state_dict=state))
out["train_eval_overlap"] = attempt("overlap", payload_for(1, train=roles[1]["train"] + [roles[1]["eval"][1]],
                                                            state_dict=state))
out["train_eval_mismatch"] = attempt("evalid", payload_for(1, state_dict=state, eval=list(roles[0]["eval"])))
(tmp / "weights_taken").mkdir()
(tmp / "weights_taken" / "b1_fold_1.pt").write_bytes(b"old")
out["taken"] = refusal(lambda: mod.train_b1(args_for("0,1", "weights_taken", reuse, "0"), root, results, "cpu"))
# The reuse folder is checked first: with fold 1 required and missing, that is the refusal that is reported.
out["taken_default"] = refusal(lambda: mod.train_b1(args_for("0,1", "weights_taken", reuse), root, results, "cpu"))
out["same_folder"] = refusal(lambda: mod.train_b1(args_for("0", "reuse", reuse), root, results, "cpu"))
out["no_folder"] = refusal(lambda: mod.train_b1(args_for("0", "weights_x", tmp / "absent"), root, results, "cpu"))
os.symlink(good, tmp / "weights_taken" / "b1_fold_0.pt")
out["link"] = refusal(lambda: mod.reuse_plan(tmp / "weights_taken", tmp / "weights_y", [0]))
plan = lambda folder, folds, reuse_folds=None: {
    str(k): v.name for k, v in mod.reuse_plan(folder, tmp / "weights_y", folds, reuse_folds).items()}
out["plan"] = plan(reuse, [0, 1, 2], "0")
out["plan_default_missing"] = refusal(lambda: plan(reuse, [0, 1, 2]))
out["plan_both"] = plan(both, [0, 1, 2, 3, 4])
out["plan_fold_1_only"] = plan(both, [0, 1, 2], "1")          # fold 0 exists but is not required: it is trained
out["plan_default_subset"] = plan(reuse, [0, 2, 3])            # default: folds 0 and 1 where they are requested
out["plan_refused"] = {
    "explicit_missing": refusal(lambda: plan(both, [0, 1, 2], "0,1,2")),
    "not_requested": refusal(lambda: plan(both, [0, 2], "0,1")),
    "nothing_to_reuse": refusal(lambda: plan(both, [2, 3, 4])),
    "out_of_range": refusal(lambda: plan(both, [0, 1], "0,7")),
    "not_a_number": refusal(lambda: plan(both, [0, 1], "zero")),
    "folds_without_folder": refusal(lambda: mod.reuse_plan(None, tmp / "weights_y", [0, 1], "0"))}
(both / "b1_fold_2.pt").mkdir()
out["plan_refused"]["not_a_file"] = refusal(lambda: plan(both, [0, 1, 2], "2"))
(both / "b1_fold_2.pt").rmdir()
out["plan_none"] = mod.reuse_plan(None, tmp / "weights_y", [0, 1])
out["still_untouched"] = before == (mod.base.sha256_file(good), good.stat().st_mtime_ns, good.stat().st_size)
print(json.dumps(mod.base.clean(out)))
"""


@needs_torch
def test_v11_reuse_checkpoints_and_split_verification(tmp_path):
    out = _probe(_PROBE_REUSE, tmp_path)
    zero, one = out["fold_0"], out["fold_1"]
    # Fold 0: verified, loaded read-only, zero training epochs. Fold 1: trained with seed + k.
    assert zero == {"reused_checkpoint": True, "retrained": False, "checkpoint": "<external>/b1_fold_0.pt",
                    "checkpoint_sha256": out["sha"], "checkpoint_bytes": zero["checkpoint_bytes"], "best_epoch": 7,
                    "best_early_stop_score": 0.5, "epochs_run": 0, "n_training_tiles": None, "seed": 5}
    assert zero["checkpoint_bytes"] > 10 ** 6
    assert (one["reused_checkpoint"], one["retrained"], one["seed"], one["epochs_run"]) == (False, True, 120, 60)
    fits = [e for e in out["events"] if e[0] == "fit"]
    assert fits == [["fit", 1, 120, 60]]
    roles_0, roles_1 = V.fold_roles_v11(0), V.fold_roles_v11(1)
    loaded = {e[1] for e in out["events"] if e[0] == "training_tiles"}
    assert loaded == set(roles_1["train"])                               # no training tile is read for fold 0
    kinds = {e[1]: e[2] for e in out["events"] if e[0] == "predict"}
    assert all(kinds[m] == "_RegionRimUNet4x" for m in roles_0["early_stop"] + roles_0["eval"])
    assert out["reuse_untouched"] and out["still_untouched"] and out["reuse_listing"] == ["b1_fold_0.pt"]
    assert out["stale_untouched"] and out["weights"] == ["b1_fold_0.pt", "b1_fold_1.pt"]
    assert out["summary"] == {"folds_reused": [0], "folds_retrained": [1], "reuse_checkpoints": "<external>/reuse",
                              "schema": "tb_1_19_v11_b1_summary_v2"}
    # MUST_FIX 1: by default folds 0 and 1 must both be reused; a missing b1_fold_1.pt refuses, it never retrains.
    message, seen, weights_made, written = out["missing_fold_1"]
    assert message and "fold 1" in message and "b1_fold_1.pt is missing" in message
    assert "not retrained" in message and seen == [] and weights_made is False and written == []
    assert out["new_meta"] == [["meta", ["early_stop", "eval", "fold", "train", "train_roles_used"],
                                roles_1["eval"]]]
    assert out["both"] == {"folds_reused": [0, 1], "folds_retrained": [], "fits": [], "weights_made": False,
                           "flags": [[0, True, 0], [1, True, 0]], "smoke": False,
                           "listing": ["b1_fold_0.pt", "b1_fold_1.pt"]}
    assert out["loaded_with_eval"] is True and out["accepted_explicit_universe"] is None
    assert out["promotion"] == ["PROVISIONAL_PARTIAL_FOLDS", False]
    assert out["loaded"] == ["_RegionRimUNet4x", False, 7, True]
    words = {"fold_mismatch": "fold mismatch", "fold_missing": "fold mismatch", "fold_bool": "fold mismatch",
             "eval_in_train": "eval SearchMap", "eval_as_early_stop": "eval SearchMap",
             "train_subset": "'train' SearchMaps", "train_missing": "records no 'train'",
             "early_other": "'early_stop' SearchMaps", "roles_nested_only": "records no 'train'",
             "roles_used": "train_roles_used", "arch": "RegionRimUNet4x", "no_epoch": "selected epoch",
             "bad_state": "state_dict does not fit", "no_state": "no state_dict", "garbage": "cannot be read",
             "eval_other_fold": "eval provenance mismatch", "eval_subset": "eval provenance mismatch",
             "eval_superset": "eval provenance mismatch", "eval_empty": "records no 'eval'",
             "eval_none": "records no 'eval'", "eval_string": "records no 'eval'",
             "complement_wider": "eval provenance mismatch", "complement_narrower": "eval provenance mismatch",
             "complement_train_outside": "outside the tune set",
             "complement_roles": "eval provenance mismatch"}
    assert set(out["refused"]) == set(words)
    for label, word in words.items():
        assert out["refused"][label] and word in out["refused"][label], (label, out["refused"][label])
    for key, word in (("train_fold_mismatch", "fold mismatch"), ("train_eval_overlap", "eval SearchMap"),
                      ("train_eval_mismatch", "eval provenance mismatch")):
        message, fits, weights_made = out[key]
        assert message and word in message and fits == [] and weights_made is False, key
    assert "already holds ['b1_fold_1.pt']" in out["taken"]
    assert "must be different folders" in out["same_folder"] and "not a folder" in out["no_folder"]
    assert "is a link" in out["link"] and out["plan"] == {"0": "b1_fold_0.pt"} and out["plan_none"] == {}
    assert "b1_fold_1.pt is missing" in out["taken_default"]
    assert "b1_fold_1.pt is missing" in out["plan_default_missing"]
    assert out["plan_both"] == {"0": "b1_fold_0.pt", "1": "b1_fold_1.pt"}
    assert out["plan_fold_1_only"] == {"1": "b1_fold_1.pt"} and out["plan_default_subset"] == {"0": "b1_fold_0.pt"}
    refused = {"explicit_missing": "b1_fold_2.pt is missing", "not_requested": "not all among the requested folds",
               "nothing_to_reuse": "no fold is to be reused", "out_of_range": "within 0..4",
               "not_a_number": "comma-separated fold numbers", "folds_without_folder": "needs --reuse-checkpoints",
               "not_a_file": "b1_fold_2.pt is missing"}
    assert set(out["plan_refused"]) == set(refused)
    for label, word in refused.items():
        assert out["plan_refused"][label] and word in out["plan_refused"][label], (label, out["plan_refused"][label])
    # The frozen split file is verified by the same run, and the option is documented.
    split = _probe(_PROBE_HEAD + "ids, sha = mod.load_frozen_split_tune_ids()\n"
                   "print(json.dumps({'n': len(ids), 'ok': set(ids) == set(mod.S.TUNE_IDS), 'sha': len(sha)}))\n",
                   tmp_path / "split")
    assert split == {"n": 10, "ok": True, "sha": 64}
    usage = subprocess.run([sys.executable, str(GEOM_SCRIPT), "--help"], capture_output=True, text=True, timeout=300,
                           cwd=REPO, env=_child_env())
    assert usage.returncode == 0 and "--reuse-checkpoints" in usage.stdout and "--reuse-folds" in usage.stdout


def test_v11_promotion_gate_5fold_needs_all_seven_checks_and_all_folds(tmp_path):
    code = _PROBE_HEAD + r"""
tune = sorted(mod.S.TUNE_IDS)
def arm(bf1=0.78, coverage=0.8, disp=2.0, order=0.0, closures=0, low=None):
    per_map = {m: {"BF1_5px": 0.7} for m in tune}
    if low is not None:
        per_map[tune[3]] = {"BF1_5px": low}
    return {"pooled": {"BF1_5px": bf1, "coverage": coverage, "median_disp_px": disp, "ordering_error": order,
                       "border_closures": closures}, "per_map": per_map}
def s0(bf1=0.70, exact=True):
    return {"available": True, "exact": exact, "source": "s", "strata": {"pooled": {"BF1_5px": bf1}}}
five = [0, 1, 2, 3, 4]
gate = mod.promotion_gate_5fold
cases = {"pass": gate(arm(), s0(), five, tune), "bf1": gate(arm(bf1=0.749), s0(0.6), five, tune),
         "coverage": gate(arm(coverage=0.69), s0(), five, tune), "disp": gate(arm(disp=5.1), s0(), five, tune),
         "order": gate(arm(order=0.03), s0(), five, tune), "closure": gate(arm(closures=1), s0(), five, tune),
         "gain": gate(arm(), s0(0.76), five, tune), "map": gate(arm(low=0.59), s0(), five, tune),
         "s0_inexact": gate(arm(), s0(exact=False), five, tune), "s0_absent": gate(arm(), {}, five, tune),
         "nan": gate(arm(order=float("nan")), s0(), five, tune),
         "map_missing": gate({"pooled": arm()["pooled"], "per_map": {m: {"BF1_5px": 0.7} for m in tune[:9]}},
                             s0(), five, tune),
         "partial": gate({"pooled": arm()["pooled"], "per_map": {m: {"BF1_5px": 0.7} for m in tune[:4]}},
                         s0(), [0, 1], tune[:4]),
         "not_run": gate({"status": "NOT_RUN"}, s0(), five, tune),
         "explicit_full": gate(arm(), s0(), five, tune, smoke=False),
         "smoke_all_met": gate(arm(), s0(), five, tune, smoke=True),
         "smoke_failing": gate(arm(bf1=0.5), s0(0.3), five, tune, smoke=True),
         "smoke_partial": gate({"pooled": arm()["pooled"], "per_map": {m: {"BF1_5px": 0.7} for m in tune[:4]}},
                               s0(), [0, 1], tune[:4], smoke=True),
         "smoke_not_run": gate({"status": "NOT_RUN"}, s0(), five, tune, smoke=True)}
smoke_flags = {k: [v["complete_5fold"], v["smoke"], v.get("all_checks_met_on_evaluated_folds")]
               for k, v in cases.items() if k in ("pass", "explicit_full") or k.startswith("smoke")}
out = {k: {"passed": v["passed"], "status": v["status"],
           "failed": sorted(c for c, met in (v.get("checks") or {}).items() if not met)} for k, v in cases.items()}
out["smoke_flags"] = smoke_flags
out["n_checks"] = len(cases["pass"]["checks"])
out["thresholds"] = cases["pass"]["thresholds"]
print(json.dumps(mod.base.clean(out)))
"""
    out = _probe(code, tmp_path)
    assert out["n_checks"] == 7 and out["pass"] == {"passed": True, "status": "PASS", "failed": []}
    assert out["thresholds"] == {"official_bf1_5px_min": 0.75, "coverage_min": 0.70, "median_disp_px_max": 5.0,
                                 "ordering_error_max": 0.02, "border_closures_max": 0,
                                 "bf1_gain_over_matched_s0_min": 0.03, "per_map_bf1_5px_min": 0.60}
    single = {"bf1": "official_bf1_5px>=0.75", "coverage": "coverage>=0.70", "disp": "median_disp_px<=5.0",
              "order": "ordering_error<=0.02", "closure": "border_closures==0", "gain": "bf1_minus_matched_S0>=0.03",
              "map": "min_per_map_bf1_5px>=0.60", "s0_inexact": "bf1_minus_matched_S0>=0.03",
              "s0_absent": "bf1_minus_matched_S0>=0.03", "nan": "ordering_error<=0.02",
              "map_missing": "min_per_map_bf1_5px>=0.60"}
    for label, check in single.items():
        assert out[label] == {"passed": False, "status": "FAIL", "failed": [check]}, label
    assert out["partial"] == {"passed": False, "status": "PROVISIONAL_PARTIAL_FOLDS", "failed": []}
    assert out["not_run"] == {"passed": False, "status": "NOT_RUN", "failed": []}
    # MUST_FIX 2: all five folds, all ten SearchMaps and seven met checks still cannot promote a smoke run.
    assert out["explicit_full"] == out["pass"]
    truncated = "INCOMPLETE_SMOKE_TRUNCATED"
    assert out["smoke_all_met"] == {"passed": False, "status": truncated, "failed": []}
    assert out["smoke_failing"] == {"passed": False, "status": truncated, "failed": ["official_bf1_5px>=0.75"]}
    assert out["smoke_partial"] == {"passed": False, "status": truncated, "failed": []}
    assert out["smoke_not_run"] == {"passed": False, "status": "NOT_RUN", "failed": []}
    assert out["smoke_flags"] == {"pass": [True, False, True], "explicit_full": [True, False, True],
                                  "smoke_all_met": [False, True, True], "smoke_failing": [False, True, False],
                                  "smoke_partial": [False, True, True], "smoke_not_run": [False, True, None]}


# ====================================================================== Workstream D: label-free active learning

AL_SCRIPT = REPO / "scripts" / "tb_1_19_v11_al.py"
AL_COLAB_DRIVER = REPO / "colab" / "run_1_19_v11_al.py"
AL_MODULE = REPO / "src" / "mic_agent" / "tilebac_1_19" / "al_v11.py"


def _al():
    from mic_agent.tilebac_1_19 import al_v11
    return al_v11


def _al_pool(labels: str, n: int = 14, size: int = 64) -> dict:
    """A synthetic candidate pool. The pixels and the exposure metadata are the same for every ``labels`` value;
    only the supervision and the reference curves change (``intact``, ``zeroed`` or ``scrambled``)."""
    pool = {}
    for j in range(n):
        rng = np.random.default_rng([11, j])
        feat = gaussian_filter(rng.normal(size=(2, size, size)), (0, 1.0 + 0.2 * (j % 4), 1.0)).astype(np.float32)
        feat[:, 16:40, 10 + j:14 + j] -= 1.5 + 0.1 * j
        ring = (np.hypot(*np.mgrid[0:size, 0:size] - size / 2.0) < 12 + j).astype(np.uint8)
        curve = _ellipse(size / 2.0, size / 2.0, 12.0 + j, 12.0 + j, 90)
        sup, refs = {"int_om": ring, "bnd_om": ring.astype(np.float32)}, {"refs": {"cells": [{"OM": curve}]},
                                                                         "arcs": [{"OM": curve[:9]}]}
        if labels == "zeroed":
            sup, refs = {k: np.zeros_like(v) for k, v in sup.items()}, {"refs": {}, "arcs": []}
        elif labels == "scrambled":
            noise = np.random.default_rng([97, j])
            sup = {k: noise.permutation(v.ravel()).reshape(v.shape) for k, v in sup.items()}
            refs = {"refs": {"cells": [{"OM": noise.normal(size=curve.shape)}]}, "arcs": [{"OM": curve[::-1]}]}
        pool[f"m{j % 3}/Tile_{j:02d}"] = {"feats_4x": feat, "media": "MOPSglu" if j % 5 == 0 else "r2a",
                                         "defocus_um": -10.0 if j % 4 == 1 else -5.0, "sup_4x": sup,
                                         "refs_1x": refs}
    return pool


def _al_acquire(pool: dict, uncertainty, selected, k_add: int):
    """The acquisition path on a pool: only ``feats_4x``, ``media`` and ``defocus_um`` of a tile are passed on."""
    al = _al()
    desc = {i: al.tile_image_descriptor(t["feats_4x"], t["media"], t["defocus_um"]) for i, t in pool.items()}
    unc = {i: uncertainty(t["feats_4x"]) for i, t in pool.items() if i not in selected}
    strata = {i: (t["media"], t["defocus_um"]) for i, t in pool.items()}
    picked, trace = al.select_next_batch_label_free(unc, desc, strata, list(selected), k_add)
    return desc, unc, picked, trace


def test_v11_al_constants_and_label_free_acquisition_firewall():
    al = _al()
    assert (al.K_BUDGETS, al.SEEDS, al.AL_FOLDS) == ((8, 16, 24, 40), (119, 120, 121), (0, 1))
    assert (al.FIXED_STEPS, al.BATCH_SIZE, al.FIXED_T_INT, al.FIXED_T_BND) == (1200, 8, 0.50, 0.40)
    assert al.MIN_WIN_PAIRS == 5 and al.N_PAIRS == 6
    assert al.ACQ_WEIGHTS == {"uncertainty": 0.50, "diversity": 0.35, "stratum": 0.15}
    assert al.TTA_VIEWS == (0, 2, 4, 6)                       # the 4-view set of predict_tile_4x(tta=4)
    # No acquisition function has a parameter that could carry an annotation.
    import inspect
    names = {fn.__name__: list(inspect.signature(fn).parameters) for fn in (
        al.tile_image_descriptor, al.tta_epistemic_uncertainty, al.select_next_batch_label_free,
        al.select_next_batch_uniform)}
    assert names == {"tile_image_descriptor": ["feats_4x", "media", "defocus_um"],
                     "tta_epistemic_uncertainty": ["model", "feats_4x", "device"],
                     "select_next_batch_label_free": ["unc_by_id", "desc_by_id", "strata_by_id", "selected_ids",
                                                      "k_add"],
                     "select_next_batch_uniform": ["pool_ids", "selected_ids", "k_add", "rng"]}
    tree = ast.parse(AL_MODULE.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            used = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)} | {
                n.attr for n in ast.walk(node) if isinstance(n, ast.Attribute)}
            assert not [u for u in used if re.search(r"sup|refs|arcs|annot|label|cells", u)], node.name
    # The descriptor: 14 values, the documented order.
    pool = _al_pool("intact")
    first = pool["m0/Tile_00"]
    d = al.tile_image_descriptor(first["feats_4x"], first["media"], first["defocus_um"])
    x = first["feats_4x"].astype(np.float64)
    assert d.shape == (14,) and d.dtype == np.float64
    assert d[0] == x[0].mean() and d[1] == x[0].std() and d[7] == np.quantile(x[1], 0.10)
    assert list(d[2:5]) == list(np.quantile(x[0], (0.10, 0.50, 0.90)))
    gy, gx = np.gradient(x[0])
    assert d[10] == np.hypot(gy, gx).mean() and d[11] == ndimage.laplace(x[0]).var()
    assert list(d[12:]) == [1.0, 0.0]
    assert list(al.tile_image_descriptor(first["feats_4x"], "r2a", -10.0)[12:]) == [0.0, -1.0]
    with pytest.raises(ValueError):
        al.tile_image_descriptor(x[0], "r2a", -5.0)

    def image_only_uncertainty(feats):
        return float(np.abs(np.diff(np.asarray(feats, np.float64), axis=-1)).mean())

    selected = ["m0/Tile_03", "m1/Tile_07"]
    runs = {labels: _al_acquire(_al_pool(labels), image_only_uncertainty, selected, 6)
            for labels in ("intact", "zeroed", "scrambled")}
    assert not np.array_equal(_al_pool("intact")["m0/Tile_00"]["sup_4x"]["int_om"],
                              _al_pool("scrambled")["m0/Tile_00"]["sup_4x"]["int_om"])
    base_desc, base_unc, base_picked, base_trace = runs["intact"]
    assert len(base_picked) == len(set(base_picked)) == 6 and not set(base_picked) & set(selected)
    for labels in ("zeroed", "scrambled"):
        desc, unc, picked, trace = runs[labels]
        assert picked == base_picked and trace == base_trace and unc == base_unc, labels
        assert max(float(np.abs(desc[i] - base_desc[i]).max()) for i in desc) == 0.0
    assert [row["tile_id"] for row in base_trace] == base_picked
    assert [row["n_candidates"] for row in base_trace] == [12, 11, 10, 9, 8, 7]
    assert all(0.0 < row["rank_unc"] <= 1.0 and 0.0 < row["rank_div"] <= 1.0 and 0.0 <= row["stratum_bonus"] <= 1.0
               for row in base_trace)
    for row in base_trace:
        assert row["score"] == pytest.approx(0.50 * row["rank_unc"] + 0.35 * row["rank_div"]
                                             + 0.15 * row["stratum_bonus"], abs=1e-12)


def test_v11_al_greedy_selection_rule_and_uniform_baseline():
    al = _al()
    ids = [f"t{j}" for j in range(6)]
    flat = {i: np.zeros(14) for i in ids}
    plain = {i: ("r2a", -5.0) for i in ids}
    # Equal diversity and no stratum deficit: the most uncertain tile wins, then the next one.
    unc = dict(zip(ids, (0.1, 0.9, 0.3, 0.8, 0.2, 0.5)))
    assert al.select_next_batch_label_free(unc, flat, plain, [], 3)[0] == ["t1", "t3", "t5"]
    # A full tie goes to the smallest id.
    assert al.select_next_batch_label_free({i: 0.5 for i in ids}, flat, plain, [], 2)[0] == ["t0", "t1"]
    # Equal uncertainty: the tile farthest (z-scored) from the chosen one wins.
    spread = {i: np.r_[float(j), np.zeros(13)] for j, i in enumerate(ids)}
    picked, trace = al.select_next_batch_label_free({i: 0.5 for i in ids}, spread, plain, ["t0"], 2)
    assert picked == ["t5", "t2"] or picked == ["t5", "t3"]
    assert trace[0]["min_dist"] == pytest.approx(5.0 / np.std(np.arange(6.0)))
    assert trace[0]["rank_div"] == 1.0 and trace[0]["rank_unc"] == pytest.approx(3.0 / 5.0)
    # Stratum bonus: with no MOPSglu and no strong-defocus tile chosen, both deficits are 1.
    strata = dict(plain, t4=("MOPSglu", -5.0), t5=("r2a", -9.99), t2=("MOPSglu", -10.0))
    picked, trace = al.select_next_batch_label_free({i: 0.5 for i in ids}, flat, strata, ["t0"], 3)
    assert picked[0] == "t2" and trace[0]["stratum_bonus"] == 1.0
    assert (trace[0]["deficit_mops"], trace[0]["deficit_m10um"]) == (1.0, 1.0)
    assert (trace[1]["deficit_mops"], trace[1]["deficit_m10um"]) == (0.0, 0.0)     # 1 of 2 chosen >= pool share
    assert al.stratum_flags(("MOPSglu", -7.5)) == (True, True) and al.stratum_flags(("r2a", -7.4)) == (False, False)
    # A non-finite uncertainty ranks lowest; bad requests are refused.
    assert al.select_next_batch_label_free(dict(unc, t1=float("nan")), flat, plain, [], 1)[0] == ["t3"]
    for call in (lambda: al.select_next_batch_label_free(unc, flat, plain, ["zz"], 1),
                 lambda: al.select_next_batch_label_free(unc, flat, plain, [], 7),
                 lambda: al.select_next_batch_label_free({"t0": 1.0}, flat, plain, [], 1),
                 lambda: al.select_next_batch_uniform(ids, ids[:4], 3, np.random.default_rng(0))):
        with pytest.raises(ValueError):
            call()
    # Uniform baseline: reproducible, without replacement, independent of the order of the pool list.
    a = al.select_next_batch_uniform(ids, ["t2"], 4, np.random.default_rng([119, 0, 1]))
    b = al.select_next_batch_uniform(ids[::-1], ["t2"], 4, np.random.default_rng([119, 0, 1]))
    assert a == b and len(set(a)) == 4 and "t2" not in a
    draws = {tuple(al.select_next_batch_uniform(ids, [], 2, np.random.default_rng(s))) for s in range(40)}
    assert len(draws) > 10


def _al_unit(fold, seed, deltas, base_bf1=0.5):
    rows = {"uniform": {}, "label_free_active": {}}
    for k, d in zip((8, 16, 24, 40), (0.0,) + tuple(deltas)):
        gain = 0.002 * k
        rows["uniform"][str(k)] = {"bf1_5px": base_bf1 + gain, "strict_pointwise_bf1_5px": 0.4 + gain,
                                   "d_peri_median_nm": 30.0, "per_map_bf1_5px": {"m": 0.1}}
        rows["label_free_active"][str(k)] = {"bf1_5px": base_bf1 + gain + d, "strict_pointwise_bf1_5px": 0.4 + gain,
                                             "d_peri_median_nm": 30.0 - 10 * d, "per_map_bf1_5px": {"m": 0.2}}
    return {"fold": fold, "seed": seed, "curves": rows}


def _al_folds(win_flags):
    units = [(f, s) for f in (0, 1) for s in (119, 120, 121)]
    deltas = [(0.03, -0.01, 0.02) if win else (0.01, -0.05, 0.01) for win in win_flags]
    return [{"fold": f, "units": [_al_unit(ff, s, d) for (ff, s), d in zip(units, deltas) if ff == f]}
            for f in (0, 1)]


def test_v11_al_paired_win_criterion_aggregator():
    al = _al()
    five = al.summarize_al_curves(_al_folds([True, True, True, False, True, True]))
    assert five["wins_positive_mean_delta"] == 5 and five["win_criterion_met"] is True
    assert five["status"] == "WIN_CRITERION_MET" and five["n_units"] == 6 and five["complete_design"]
    four = al.summarize_al_curves(_al_folds([True, False, True, False, True, True]))
    assert four["wins_positive_mean_delta"] == 4 and four["win_criterion_met"] is False
    assert four["status"] == "MEASURED_LEARNING_CURVES_ONLY"
    six = al.summarize_al_curves(_al_folds([True] * 6))
    assert six["wins_positive_mean_delta"] == 6 and six["win_criterion_met"] is True
    assert al.summarize_al_curves(_al_folds([False] * 6))["wins_positive_mean_delta"] == 0
    # Exact values: the K = 8 difference is 0 and is left out of the mean over K = 16, 24, 40.
    win_mean, loss_mean = (0.03 - 0.01 + 0.02) / 3.0, (0.01 - 0.05 + 0.01) / 3.0
    assert [r["win"] for r in five["per_unit"]] == [True, True, True, False, True, True]
    assert [(r["fold"], r["seed"]) for r in five["per_unit"]] == [(f, s) for f in (0, 1) for s in (119, 120, 121)]
    for row in five["per_unit"]:
        assert row["delta_bf1_5px"]["8"] == 0.0
        assert row["mean_delta_bf1_5px"] == pytest.approx(win_mean if row["win"] else loss_mean, abs=1e-12)
    assert five["mean_paired_delta_bf1_5px"] == pytest.approx((5 * win_mean + loss_mean) / 6.0, abs=1e-12)
    assert five["paired_delta"]["bf1_5px"]["per_k"]["8"] == {"mean": 0.0, "sd": 0.0, "n": 6}
    assert five["paired_delta"]["bf1_5px"]["per_k"]["24"]["mean"] == pytest.approx((5 * -0.01 - 0.05) / 6.0)
    assert five["per_k"]["uniform"]["40"]["bf1_5px"] == {"mean": pytest.approx(0.58), "sd": pytest.approx(0.0),
                                                        "n": 6}
    assert five["per_k"]["label_free_active"]["16"]["bf1_5px"]["mean"] == pytest.approx(
        0.532 + (5 * 0.03 + 0.01) / 6.0)
    assert five["metrics"] == ["bf1_5px", "strict_pointwise_bf1_5px", "d_peri_median_nm"]
    assert five["paired_delta"]["strict_pointwise_bf1_5px"]["mean_over_k_16_24_40"]["mean"] == pytest.approx(0.0)
    assert five["paired_delta"]["d_peri_median_nm"]["per_k"]["16"]["mean"] == pytest.approx(
        -10 * (5 * 0.03 + 0.01) / 6.0)
    assert five["k_budgets"] == [8, 16, 24, 40] and five["delta_budgets"] == [16, 24, 40]
    # A mean difference of exactly 0 is not a win; a missing value is not a win either.
    zero = _al_folds([True] * 6)
    zero[0]["units"][0] = _al_unit(0, 119, (0.01, -0.02, 0.01))
    assert al.summarize_al_curves(zero)["per_unit"][0]["mean_delta_bf1_5px"] == pytest.approx(0.0, abs=1e-15)
    missing = _al_folds([True] * 6)
    missing[1]["units"][2]["curves"]["label_free_active"]["24"]["bf1_5px"] = None
    gone = al.summarize_al_curves(missing)
    assert gone["wins_positive_mean_delta"] == 5 and gone["per_unit"][5]["win"] is False
    assert math.isnan(gone["per_unit"][5]["mean_delta_bf1_5px"])
    # Five wins in an incomplete design, or in a smoke run, never meet the criterion; a repeated unit is refused.
    partial = _al_folds([True] * 6)
    partial[1]["units"].pop()
    short = al.summarize_al_curves(partial)
    assert short["wins_positive_mean_delta"] == 5 and short["win_criterion_met"] is False
    assert short["status"] == "INCOMPLETE_DESIGN" and short["units_missing"] == [[1, 121]]
    smoke = _al_folds([True] * 6)
    smoke[0]["smoke"] = True
    truncated = al.summarize_al_curves(smoke)
    assert truncated["wins_positive_mean_delta"] == 6 and truncated["win_criterion_met"] is False
    assert truncated["status"] == "INCOMPLETE_SMOKE_TRUNCATED"
    twice = _al_folds([True] * 6)
    twice[1]["units"].append(_al_unit(0, 119, (0.1, 0.1, 0.1)))
    with pytest.raises(ValueError, match="appears twice"):
        al.summarize_al_curves(twice)
    json.dumps(base_clean_probe(five))


def base_clean_probe(value):
    """NaN-free copy for ``json.dumps`` (the scripts use their own ``clean``)."""
    if isinstance(value, dict):
        return {str(k): base_clean_probe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [base_clean_probe(v) for v in value]
    return None if isinstance(value, float) and not math.isfinite(value) else value


def test_v11_al_stage1_d_peri_uses_schema_pixel_size():
    al = _al()
    assert M.PIXEL_NM == S.PIXEL_NM and al.D_PERI_BAND_PX == (3.0, 26.0)
    om = geometry.resample_closed(_ellipse(400.0, 400.0, 200.0, 200.0, 2000))
    im = geometry.resample_closed(_ellipse(400.0, 400.0, 186.0, 186.0, 2000))
    far = geometry.resample_closed(_ellipse(1500.0, 1500.0, 60.0, 60.0, 500))          # an IM with no OM: left out
    contours = {"a/T1": {"OM": [om[:700], om[700:]], "IM": [im]}, "a/T2": {"OM": [], "IM": [far]},
                "a/T3": {"OM": [om + 1000.0], "IM": []}}
    out = al.stage1_d_peri_summary(contours)
    assert out["n_tiles"] == 3 and out["n_tiles_with_points"] == 1 and out["n_points"] == len(im)
    assert out["d_peri_median_nm"] == pytest.approx(14.0 * M.PIXEL_NM, abs=0.05 * M.PIXEL_NM)
    assert out["pixel_nm"] == M.PIXEL_NM and out["d_peri_iqr_nm"] < 0.1 * M.PIXEL_NM
    assert "reference_median_nm" not in out
    half = al.stage1_d_peri_summary(contours, pixel_nm=1.0)
    assert half["d_peri_median_nm"] == pytest.approx(14.0, abs=0.05)
    ref_im = geometry.resample_closed(_ellipse(400.0, 400.0, 190.0, 190.0, 2000))
    n = min(len(om), len(ref_im))
    refs = {"a/T1": {"cells": [{"OM": om[:n].tolist(), "IM": ref_im[:n].tolist()}]}}
    scored = al.stage1_d_peri_summary(contours, refs)
    assert scored["reference_median_nm"] == pytest.approx(10.0 * M.PIXEL_NM, abs=0.05 * M.PIXEL_NM)
    assert scored["d_peri_error_nm"] == pytest.approx(4.0 * M.PIXEL_NM, abs=0.1 * M.PIXEL_NM)
    assert scored["d_peri_abs_error_nm"] == abs(scored["d_peri_error_nm"])
    empty = al.stage1_d_peri_summary({"a/T2": contours["a/T2"]}, refs)
    assert empty["n_points"] == 0 and math.isnan(empty["d_peri_median_nm"]) and math.isnan(empty["d_peri_error_nm"])


_PROBE_AL = r"""
import importlib.util, io, json, os, sys, zipfile
import numpy as np
from pathlib import Path
from types import SimpleNamespace
spec = importlib.util.spec_from_file_location("v11_al_probe", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
tmp, repo = Path(sys.argv[2]), Path(sys.argv[3])
GEO, V = mod.GEO, mod.V
tune = sorted(GEO.S.TUNE_IDS)
events = []
root = tmp / "cache_root"
cache, local, sub = root / GEO.CACHE_SUBDIR, root / GEO.LOCAL_SUBDIR, GEO.CACHE_SUBDIR
cache_text = str(cache)
real_sha = mod.base.sha256_file

def refusal(call):
    try:
        call()
    except mod.TS.Refusal as exc:
        return str(exc)
    return None

def relist():
    names = sorted(p.name for p in cache.iterdir() if p.name != "allowlist_manifest.json")
    (cache / "allowlist_manifest.json").write_text(json.dumps({
        "allowed_maps": tune, "members": [f"{sub}/{n}" for n in names + ["allowlist_manifest.json"]],
        "files_sha256": {f"{sub}/{n}": real_sha(cache / n) for n in names}}))

def build_cache(labels, fold):
    # A real, tiny cache of all ten tune SearchMaps: 8 annotated tiles and one unannotated tile each. The pixels
    # and the exposure metadata are the same for every ``labels`` value; only the supervision and the reference
    # files change. The manifests carry the tile names and the SHA-256 of every file.
    cache.mkdir(parents=True, exist_ok=True)
    local.mkdir(exist_ok=True)
    for stale in sorted(cache.iterdir()):
        stale.unlink()
    train = V.fold_roles_v11(fold)["train"]
    per_map = []
    for m in tune:
        annotated = [f"Tile_{j}" for j in range(8)]
        names = annotated + ["Tile_unannotated"]
        feats = np.stack([np.random.default_rng([int(m[-6:]), j]).normal(size=(2, 32, 32)) for j in range(9)])
        np.save(cache / f"feats_4x_{m}.npy", feats.astype(np.float16))
        rows = []
        for j in range(8):
            row = (np.arange(1024).reshape(32, 32) % (j + 2)).astype(np.float32)
            if labels == "zeroed":
                row = np.zeros_like(row)
            elif labels == "scrambled":
                row = np.random.default_rng([5, j]).permutation(row.ravel()).reshape(32, 32) + 1.0
            rows.append(row)
        np.savez_compressed(cache / f"sup_4x_{m}.npz", **{            # ``per_tile_v2``: one member per tile, key
            GEO.sup_member_name(j, key): rows[j].astype(np.float16 if key in V.FLOAT_SUP_KEYS else np.uint8)
            for j in range(8) for key in V.SUP_KEYS})
        media, defocus = "MOPSglu" if m == train[0] else "r2a", -10.0 if m == train[1] else -5.0
        (cache / f"refs_1x_{m}.json").write_text(json.dumps({
            "map": m, "tiles": names, "annotated": annotated, "arcs": [], "media": media, "defocus_um": defocus,
            "refs": {t: {"cells": [], "quads": [], "variant": labels} for t in annotated}}))
        per_map.append({"map": m, "media": media, "defocus_um": defocus, "tiles_cached": 9, "tiles_annotated": 8,
                        "arcs": 0, "tiles": names, "annotated": annotated})
    (cache / "cache_manifest.json").write_text(json.dumps({
        "schema": "tb_1_19_v11_cache_4x_v1", "maps": tune, "forbidden_maps": [], "max_tiles_per_map": None,
        "media": {r["map"]: r["media"] for r in per_map}, "per_map": per_map, "sup_layout": GEO.SUP_LAYOUT}))
    relist()

def flip(name):
    path = cache / name
    raw = path.read_bytes()
    path.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))              # same size, one byte changed
    return lambda: path.write_bytes(raw)

def spy_sha(path, *args, **kwargs):
    if Path(path).parent == cache:
        events.append(["hash", Path(path).name])
    return real_sha(path, *args, **kwargs)

real_read_verified, real_zip_open = GEO.read_verified_payload_bytes, zipfile.ZipFile.open

def spy_read_verified(cache_dir, m, kind):
    # The in-memory check: the bytes read once are the bytes hashed and the bytes returned for decoding.
    name = f"{kind}_{m}.{dict(GEO.PAYLOAD_KINDS).get(kind, 'bin')}"
    if Path(cache_dir) == cache:
        events.append(["hash", name])
        events.append(["hash_bytes", name])
    return real_read_verified(cache_dir, m, kind)

def spy_zip_open(self, name, *args, **kwargs):
    # ``zip_open``: a member decompressed from an in-memory archive (the verified bytes of a reveal).
    # ``zip_disk``: a member decompressed from an archive file of the cache folder.
    member = getattr(name, "filename", name)
    if self.filename is None:
        events.append(["zip_open", member])
    elif os.path.dirname(os.fspath(self.filename)) == cache_text:
        events.append(["zip_disk", member, os.path.basename(os.fspath(self.filename))])
    return real_zip_open(self, name, *args, **kwargs)

def audit(event, args):
    if event != "open" or not args:
        return
    try:
        name = os.fspath(args[0])
    except TypeError:
        return
    if isinstance(name, str) and os.path.dirname(name) == cache_text:
        events.append(["file", os.path.basename(name)])

class SpyMapData(GEO.MapData):
    def __init__(self, cache, local, m):
        events.append(["open", m])
        super().__init__(cache, local, m)

def fake_train(tiles, *, fixed_steps, batch_size, seed, device, log_fn=None, loader_threads=4):
    ids = [t["map"] + "/" + t["tile"] for t in tiles]
    assert all(set(t["sup"]) == set(V.SUP_KEYS) and t["sup"]["int_om"].shape == (32, 32) for t in tiles)
    events.append(["train", ids, int(fixed_steps), int(seed), float(sum(t["sup"]["int_om"].sum() for t in tiles))])
    return {"model": ("model", len(tiles), int(seed)), "state_dict": {}, "steps_run": int(fixed_steps),
            "loss_final": 0.0}

def fake_uncertainty(*args, **kwargs):
    model, feats, device = args                       # exactly the model, the pixels and the device
    assert not kwargs and isinstance(feats, np.ndarray) and feats.shape == (2, 32, 32)
    return {"uncertainty": float(np.abs(np.diff(feats.astype(np.float64), axis=-1)).mean()) * (1 + model[1] % 3),
            "whole_tile_fallback": False}

real_select, real_reveal = mod.AL.select_next_batch_label_free, mod.LabelVault.reveal

def spy_select(unc, desc, strata, selected, k_add):
    for value in list(desc.values()) + list(strata.values()):
        assert np.asarray(value, dtype=object).size in (14, 2)
    picked, trace = real_select(unc, desc, strata, selected, k_add)
    events.append(["select", picked])
    return picked, trace

def spy_reveal(self, ids, inputs):
    events.append(["reveal", list(ids)])
    return real_reveal(self, ids, inputs)

def fake_save(path, meta, state_dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    assert not path.exists()
    path.write_bytes(json.dumps(meta, sort_keys=True).encode())
    return {"checkpoint": mod.GEO.public_path(path), "checkpoint_file": path.name,
            "checkpoint_bytes": path.stat().st_size, "checkpoint_sha256": mod.base.sha256_file(path)}

def fake_eval(model, eval_data, device, tta, limit, media):
    assert [type(d).__name__ for d in eval_data] == ["SpyMapData", "SpyMapData"]
    return {"bf1_5px": 0.2 + 0.01 * model[1] + 0.001 * (model[2] % 7), "strict_pointwise_bf1_5px": 0.1,
            "d_peri_median_nm": 30.0}

# The cache checks are the real ones: load_manifest, verify_map_payload_hashes, build_pool and LabelVault read
# the files written above. Only the receipts, the training, the scoring and the weight file are stand-ins.
mod.base.sha256_file = spy_sha
mod.GEO.read_verified_payload_bytes = spy_read_verified
zipfile.ZipFile.open = spy_zip_open
sys.addaudithook(audit)
mod.GEO.cache_receipts = lambda cache, maps: {k: "r" for k in mod.GEO.RECEIPT_KEYS}
mod.GEO.MapData = SpyMapData
mod.AL.train_al_fixed_steps = fake_train
mod.AL.tta_epistemic_uncertainty = fake_uncertainty
mod.AL.select_next_batch_label_free = spy_select
mod.LabelVault.reveal = spy_reveal
mod.save_checkpoint = fake_save
mod.evaluate_stage1 = fake_eval

def run(label, fold=0, labels="intact", tamper=None, **changes):
    build_cache(labels, fold)
    if tamper:
        flip(tamper)
    del events[:]
    args = SimpleNamespace(**dict(dict(fold=fold, max_tiles_per_map=None, seeds="119,120", steps=5, batch_size=8,
                                       tta=4, loader_threads=1, checkpoint_dir=str(tmp / f"weights_{label}")),
                                  **changes))
    results = tmp / f"results_{label}"
    results.mkdir(exist_ok=True)
    summary = mod.run_fold(args, root, results, "cpu")
    return args, results, summary, [list(e) for e in events]

out = {}
variants = {}
for labels in ("intact", "zeroed", "scrambled"):
    args, results, summary, seen = run(labels, labels=labels)
    variants[labels] = {
        "picked": [[r["arm"], r["seed"], r["k_budget"], r["train_tile_ids"], r.get("acquisition")]
                   for u in summary["units"] for r in u["runs"]],
        "label_sums": [e[4] for e in seen if e[0] == "train"]}
    if labels == "intact":
        first = (args, results, summary, seen)
out["variants"] = variants
args, results, summary, seen = first
roles = mod.V.fold_roles_v11(0)
out["roles"] = roles
out["events"] = seen
out["summary"] = {k: summary[k] for k in ("schema", "fold", "roles", "maps_opened", "early_stop_maps_opened",
                                          "protocol", "smoke", "protocol_deviations", "n_labels_revealed", "pool",
                                          "label_free_note")}
out["units"] = summary["units"]
out["weights"] = sorted(p.name for p in (tmp / "weights_intact").iterdir())
out["results_files"] = sorted(p.name for p in results.rglob("*"))
out["rerun"] = refusal(lambda: mod.run_fold(args, root, results, "cpu"))
inside = SimpleNamespace(**dict(vars(args), checkpoint_dir=str(results / "weights")))
out["inside_out"] = refusal(lambda: mod.run_fold(inside, root, results, "cpu"))
tracked = SimpleNamespace(**dict(vars(args), checkpoint_dir=str(repo / "bench" / "results" / "x" / "weights")))
out["inside_results"] = refusal(lambda: mod.run_fold(tracked, root, results, "cpu"))
small = SimpleNamespace(**dict(vars(args), checkpoint_dir=str(tmp / "weights_small"), max_tiles_per_map=5))
out["small_pool"] = refusal(lambda: mod.run_fold(small, root, results, "cpu"))

# Role-scoped integrity inside run_fold: an altered early_stop file is never hashed, so the run completes; an
# altered eval file refuses the run at the first scoring call, after the first selection and training.
early, held, train = roles["early_stop"][0], roles["eval"], roles["train"]
done = run("tampered_early", tamper=f"feats_4x_{early}.npy")
out["tampered_early"] = [done[2]["protocol"]["trainings"], sorted({e[1] for e in done[3] if e[0] in ("file", "hash")
                                                                   and early in e[1]})]
out["tampered_eval"] = [refusal(lambda: run("tampered_eval", tamper=f"refs_1x_{held[1]}.json")),
                        [e[:2] if e[0] != "train" else [e[0], len(e[1])] for e in events]]

# Lazy supervision on a targeted subset: tiles of two train SearchMaps are revealed, the other five stay closed.
build_cache("intact", 0)
del events[:]
manifest = GEO.load_manifest(cache, verify_hashes=True, verify_maps=[])
opened = []
inputs, vault = mod.build_pool(cache, local, train, None, {}, opened, manifest=manifest)
events.append(["mark", "pool_built"])
held_before = [len(vault._revealed_sup), sorted(vars(vault)), list(vault.revealed),
               all(isinstance(v, tuple) and len(v) == 3 and isinstance(v[2], int) for v in vault._loc.values())]
ids = [mod.tile_id(train[2], "Tile_5"), mod.tile_id(train[4], "Tile_1"), mod.tile_id(train[2], "Tile_0")]
tiles = vault.reveal(ids, inputs)
events.append(["mark", "first_reveal_done"])
again = vault.reveal([ids[0], mod.tile_id(train[2], "Tile_7")], inputs)
events.append(["mark", "second_reveal_done"])
third = vault.reveal([ids[0]], inputs)                    # nothing new: no disk open, no hash, no decompression
events.append(["mark", "third_reveal_done"])
lazy_events = [list(e) for e in events]
rows_ok = True
for t in tiles + again + third:
    j = int(t["tile"].split("_")[1])
    with np.load(cache / f"sup_4x_{t['map']}.npz") as npz:
        rows_ok &= all(np.array_equal(t["sup"][k], npz[GEO.sup_member_name(j, k)]) and t["sup"][k].base is None
                       for k in V.SUP_KEYS)
    rows_ok &= bool(np.array_equal(t["feat"], np.load(cache / f"feats_4x_{t['map']}.npy")[j]))
out["lazy"] = {"events": lazy_events, "train": train, "held_before": held_before, "ids": ids,
               "held_after": sorted(vault._revealed_sup), "revealed": list(vault.revealed), "rows_ok": bool(rows_ok),
               "opened": opened, "pool": len(inputs), "same_object": tiles[0]["sup"] is again[0]["sup"]
               is third[0]["sup"], "input_keys": sorted({k for v in inputs.values() for k in v}),
               "sup_keys": list(V.SUP_KEYS), "layout": [GEO.SUP_LAYOUT, GEO.sup_member_name(5, "int_om")]}

# The verified read itself: the bytes on disk, one read; a symlink, an unknown kind and a foreign map are refused.
raw_ok = real_read_verified(cache, train[2], "sup_4x")
link = cache / f"sup_4x_{train[1]}.npz"
kept_link = link.read_bytes()
link.unlink()
link.symlink_to(cache / f"sup_4x_{train[2]}.npz")
link_refusal = refusal(lambda: real_read_verified(cache, train[1], "sup_4x"))
link.unlink()
link.write_bytes(kept_link)
out["verified_bytes"] = {
    "same": raw_ok == (cache / f"sup_4x_{train[2]}.npz").read_bytes() and isinstance(raw_ok, bytes),
    "feats": real_read_verified(cache, train[2], "feats_4x") == (cache / f"feats_4x_{train[2]}.npy").read_bytes(),
    "bad_kind": refusal(lambda: real_read_verified(cache, train[2], "tiles_1x")),
    "foreign": refusal(lambda: real_read_verified(cache, "20200101_000000", "sup_4x")),
    "symlink": link_refusal, "restored": refusal(lambda: real_read_verified(cache, train[1], "sup_4x"))}

# Between-reveals tamper: one tile of train[2] is revealed cleanly, then one byte of the file changes on disk. The
# next reveal of another tile of that SearchMap is refused and records nothing; after the restore it succeeds.
inputs_t, vault_t = mod.build_pool(cache, local, train, None, {}, [], manifest=manifest)
key_5, key_7, key_other = (mod.tile_id(train[2], "Tile_5"), mod.tile_id(train[2], "Tile_7"),
                           mod.tile_id(train[4], "Tile_2"))
vault_t.reveal([key_5], inputs_t)
restore = flip(f"sup_4x_{train[2]}.npz")
del events[:]
tamper = {"refusal": refusal(lambda: vault_t.reveal([key_7], inputs_t)),
          "events": [list(e) for e in events],
          "held": sorted(vault_t._revealed_sup), "revealed": list(vault_t.revealed)}
# A call that mixes a sound SearchMap (decoded first) with the altered one commits nothing of either.
tamper["mixed_refusal"] = refusal(lambda: vault_t.reveal([key_other, key_7], inputs_t))
tamper["mixed_held"] = [sorted(vault_t._revealed_sup), list(vault_t.revealed)]
del events[:]
tamper["cached_ok"] = [t["tile"] for t in vault_t.reveal([key_5], inputs_t)]       # held in memory: no disk open
tamper["cached_events"] = [list(e) for e in events if e[0] != "reveal"]
restore()
tamper["after_restore"] = [t["tile"] for t in vault_t.reveal([key_7], inputs_t)]
tamper["held_after"] = [sorted(vault_t._revealed_sup), list(vault_t.revealed)]
out["tamper_between"] = dict(tamper, keys=[key_5, key_7, key_other])

# Poisoned unselected member: a well-formed archive whose ``tile_0003__int_om.npy`` entry is not an NPY stream,
# with its SHA-256 recorded in the allowlist manifest. A reveal of Tile_5 never decodes it; a reveal of Tile_3 fails.
sup_file = cache / f"sup_4x_{train[2]}.npz"
sound = sup_file.read_bytes()
poisoned_member = GEO.sup_member_name(3, "int_om") + ".npy"
buffer = io.BytesIO()
with zipfile.ZipFile(io.BytesIO(sound)) as src, zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as dst:
    for info in src.infolist():
        dst.writestr(info.filename, b"POISON_NOT_NPY" if info.filename == poisoned_member else src.read(info))
sup_file.write_bytes(buffer.getvalue())
relist()
inputs_p, vault_p = mod.build_pool(cache, local, train, None, {}, [], manifest=manifest)
del events[:]
poison = {"member": poisoned_member, "tile_5": [t["tile"] for t in vault_p.reveal([key_5], inputs_p)],
          "tile_5_events": [list(e) for e in events]}
try:
    vault_p.reveal([mod.tile_id(train[2], "Tile_3")], inputs_p)
    poison["tile_3"] = None
except Exception as exc:
    poison["tile_3"] = [type(exc).__name__, str(exc)]
poison["held"] = [sorted(vault_p._revealed_sup), list(vault_p.revealed)]
poison["tile_6"] = [t["tile"] for t in vault_p.reveal([mod.tile_id(train[2], "Tile_6")], inputs_p)]
sup_file.write_bytes(sound)
relist()
out["poison"] = poison

# ``MapData.training_tiles`` reads the per-tile layout and, for a cache built earlier, the stacked layout.
def stacked_bytes(m):
    with np.load(cache / f"sup_4x_{m}.npz") as npz:
        stacks = {k: np.stack([npz[GEO.sup_member_name(j, k)] for j in range(8)]) for k in V.SUP_KEYS}
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **stacks)
    return buffer.getvalue(), stacks

per_tile = real_read_verified(cache, train[2], "sup_4x")
legacy_raw, stacks = stacked_bytes(train[2])
tiles_v2 = GEO.MapData(cache, local, train[2]).training_tiles()
tiles_v2_limit = GEO.MapData(cache, local, train[2]).training_tiles(3)
sup_file.write_bytes(legacy_raw)
relist()
tiles_legacy = GEO.MapData(cache, local, train[2]).training_tiles()
same = lambda a, b: all(np.array_equal(x["sup"][k], y["sup"][k]) and x["sup"][k].dtype == y["sup"][k].dtype
                        for x, y in zip(a, b) for k in V.SUP_KEYS)
layouts = {"n": [len(tiles_v2), len(tiles_v2_limit), len(tiles_legacy)],
           "tiles": [t["tile"] for t in tiles_v2],
           "v2_matches_stack": all(np.array_equal(t["sup"][k], stacks[k][j]) and t["sup"][k].base is None
                                   for j, t in enumerate(tiles_v2) for k in V.SUP_KEYS),
           "legacy_matches_v2": same(tiles_v2, tiles_legacy), "limit_matches": same(tiles_v2[:3], tiles_v2_limit)}
# A stacked archive is refused by the vault (valid SHA-256, no per-tile member) and commits nothing; a manifest
# without ``sup_layout = per_tile_v2`` is refused by build_pool before any payload file is touched.
inputs_l, vault_l = mod.build_pool(cache, local, train, None, {}, [], manifest=manifest)
del events[:]
layouts["legacy_reveal"] = refusal(lambda: vault_l.reveal([key_5], inputs_l))
layouts["legacy_reveal_zip"] = [list(e) for e in events if e[0] in ("zip_open", "zip_disk")]
layouts["legacy_held"] = [sorted(vault_l._revealed_sup), list(vault_l.revealed)]
del events[:]
layouts["legacy_pool"] = [
    refusal(lambda: mod.build_pool(cache, local, train, None, {}, [],
                                   manifest={k: v for k, v in manifest.items() if k != "sup_layout"})),
    refusal(lambda: mod.build_pool(cache, local, train, None, {}, [], manifest=dict(manifest, sup_layout="stacked"))),
    [list(e) for e in events]]
sup_file.write_bytes(per_tile)
relist()
layouts["restored"] = refusal(lambda: GEO.load_manifest(cache))
out["layouts"] = layouts

# build_pool refuses a manifest without the tile names, before any payload file is touched.
legacy = dict(manifest, per_map=[{k: v for k, v in r.items() if k not in ("tiles", "annotated")}
                                 for r in manifest["per_map"]])
del events[:]
out["no_tiles_meta"] = [refusal(lambda: mod.build_pool(cache, local, train, None, {}, [], manifest=legacy)),
                        refusal(lambda: mod.build_pool(cache, local, train, None, {}, [],
                                                       manifest=dict(manifest, per_map=None))),
                        [list(e) for e in events]]
restore = flip(f"sup_4x_{train[3]}.npz")
inputs_2, vault_2 = mod.build_pool(cache, local, train, None, {}, [], manifest=manifest)    # sup is not read here
out["tampered_sup"] = [refusal(lambda: vault_2.reveal([mod.tile_id(train[3], "Tile_0")], inputs_2)),
                       sorted(vault_2._revealed_sup), len(inputs_2)]
restore()
restore = flip(f"feats_4x_{train[0]}.npy")
out["tampered_feats"] = refusal(lambda: mod.build_pool(cache, local, train, None, {}, [], manifest=manifest))
restore()

# Role-scoped hashing of the geometry script itself, on a cache whose early_stop features were altered.
restore = flip(f"feats_4x_{early}.npy")
del events[:]
scoped = {"none": refusal(lambda: GEO.load_manifest(cache, verify_hashes=True, verify_maps=[]))}
scoped["none_events"] = [list(e) for e in events]
scoped["train_only"] = refusal(lambda: GEO.load_manifest(cache, verify_maps=train[:2], verify_kinds=("feats_4x",)))
scoped["train_only_hashed"] = sorted({e[1] for e in events if e[0] == "hash"})
scoped["all"] = refusal(lambda: GEO.load_manifest(cache))
scoped["map"] = refusal(lambda: GEO.verify_map_payload_hashes(cache, early, kinds=("feats_4x",)))
scoped["map_default"] = refusal(lambda: GEO.verify_map_payload_hashes(cache, early))
scoped["map_other_kinds"] = refusal(lambda: GEO.verify_map_payload_hashes(cache, early, kinds=("refs_1x", "sup_4x")))
scoped["load_map"] = refusal(lambda: GEO.load_manifest(cache, verify_maps=[early]))
scoped["load_map_other_kinds"] = refusal(lambda: GEO.load_manifest(cache, verify_maps=[early],
                                                                   verify_kinds=("refs_1x", "sup_4x")))
scoped["bad_kind"] = [refusal(lambda: GEO.verify_map_payload_hashes(cache, train[0], kinds=("tiles_1x",))),
                      refusal(lambda: GEO.load_manifest(cache, verify_maps=[train[0]], verify_kinds=("tiles_1x",)))]
scoped["foreign"] = [refusal(lambda: GEO.verify_map_payload_hashes(cache, "20200101_000000")),
                     refusal(lambda: GEO.load_manifest(cache, verify_maps=["20200101_000000"]))]
restore()
scoped["restored"] = refusal(lambda: GEO.load_manifest(cache))
original = (cache / "cache_manifest.json").read_bytes()               # still valid JSON, one value changed
(cache / "cache_manifest.json").write_bytes(original.replace(b'"max_tiles_per_map": null', b'"max_tiles_per_map": 7'))
restore = lambda: (cache / "cache_manifest.json").write_bytes(original)
scoped["manifest"] = [refusal(lambda: GEO.load_manifest(cache, verify_hashes=True, verify_maps=[])),
                      refusal(lambda: GEO.verify_map_payload_hashes(cache, train[0], kinds=("feats_4x",)))]
restore()
stripped = json.loads((cache / "allowlist_manifest.json").read_text())
digests = stripped.pop("files_sha256")
(cache / "allowlist_manifest.json").write_text(json.dumps(stripped))
scoped["no_digests"] = [refusal(lambda: GEO.load_manifest(cache, verify_hashes=True, verify_maps=[])),
                        refusal(lambda: GEO.verify_map_payload_hashes(cache, train[0]))]
partial = dict(digests)
partial.pop(f"{sub}/sup_4x_{train[0]}.npz")
(cache / "allowlist_manifest.json").write_text(json.dumps(dict(stripped, files_sha256=partial)))
scoped["partial_digests"] = [refusal(lambda: GEO.load_manifest(cache, verify_hashes=True, verify_maps=[])),
                             refusal(lambda: GEO.verify_map_payload_hashes(cache, train[0], kinds=("feats_4x",)))]
out["scoped"] = scoped

# The frozen protocol on both folds (fake training), merged without Stage 2.
dirs = []
for fold in (0, 1):
    _, folder, full, _ = run(f"full_{fold}", fold=fold, seeds="119,120,121", steps=1200)
    full.update(device="cpu", gpu_h=0)
    mod.base.write_json(folder / f"al_fold_{fold}.json", full)
    dirs.append(str(folder))
out["full_smoke"] = [full["smoke"], full["protocol_deviations"], full["protocol"]["trainings"]]
merged = tmp / "merged"
code = mod.main(["--step", "merge", "--in-dirs", ",".join(dirs), "--out", str(merged), "--cache-dir",
                 str(tmp / "no_cache"), "--data-root", str(tmp / "no_data")])
data = json.loads((merged / "al_summary.json").read_text())
record = json.loads((merged / "run_record.json").read_text())
out["merge"] = {"code": code, "files": sorted(p.name for p in merged.rglob("*")),
                "max_bytes": max(p.stat().st_size for p in merged.rglob("*")),
                "stage2": data["stage2"], "status": data["curves"]["status"], "n_units": data["curves"]["n_units"],
                "wins": data["curves"]["wins_positive_mean_delta"], "met": data["curves"]["win_criterion_met"],
                "baseline": data["baseline"]["arm"], "smoke": data["smoke"], "label": data["label"],
                "early": data["early_stop_maps_opened"], "weights": record["weight_files_in_out"],
                "oversize": record["files_over_10mib"], "hits": [record["banned_term_hits"],
                                                                record["internal_token_hits"]],
                "fold_bytes_kept": all((merged / f"al_fold_{k}.json").read_bytes()
                                       == (Path(d) / f"al_fold_{k}.json").read_bytes() for k, d in enumerate(dirs)),
                "notes": (merged / "NOTES.md").read_text()}
ns = lambda **kw: SimpleNamespace(**dict(dict(in_dirs=",".join(dirs), checkpoint_dirs=None, stage2_dp=None,
                                              stage2_k="40", stage2_device="cpu", workers=1), **kw))
out["merge_twice"] = refusal(lambda: mod.merge(ns(in_dirs=dirs[0] + "," + dirs[0]), tmp / "no_cache", tmp / "m2"))
out["merge_forced_stage2"] = refusal(lambda: mod.merge(ns(stage2_dp=True), tmp / "no_cache", tmp / "m3"))
out["merge_bad_k"] = refusal(lambda: mod.merge(ns(stage2_k="12"), tmp / "no_cache", tmp / "m4"))
out["merge_empty"] = refusal(lambda: mod.merge(ns(in_dirs=str(tmp / "nothing")), tmp / "no_cache", tmp / "m5"))
out["no_partial_dirs"] = [p.name for p in tmp.iterdir() if p.name in ("m2", "m3", "m4", "m5")]
print(json.dumps(mod.base.clean(out)))
"""


@pytest.fixture(scope="module")
def al_probe(tmp_path_factory) -> dict:
    """One run of ``_PROBE_AL`` (a child process under the firewall), shared by the tests that read it."""
    env = dict(_child_env(), CUDA_VISIBLE_DEVICES="")
    done = subprocess.run([sys.executable, "-c", _PROBE_AL, str(AL_SCRIPT), str(tmp_path_factory.mktemp("al_probe")),
                           str(REPO)], capture_output=True, text=True, timeout=900, cwd=REPO, env=env)
    assert done.returncode == 0, done.stderr[-4000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


def test_v11_al_runner_shares_k8_fixed_steps_and_never_opens_early_stop(al_probe):
    out = al_probe
    roles, events, head = out["roles"], out["events"], out["summary"]
    # Only train and eval SearchMaps are used; the early_stop SearchMap never is. ``MapData`` (features plus the
    # reference file) is opened for the eval SearchMaps only: the pool reads the train features alone.
    opened = [e[1] for e in events if e[0] == "open"]
    assert opened == roles["eval"] and head["maps_opened"] == roles["train"] + roles["eval"]
    assert not set(head["maps_opened"]) & set(roles["early_stop"]) and head["early_stop_maps_opened"] == []
    assert not [e for e in events if e[0] in ("file", "hash") and any(m in e[1] for m in roles["early_stop"])]
    assert head["roles"]["early_stop_never_loaded"] == roles["early_stop"]
    assert head["pool"]["n_tiles"] == 56 and head["pool"]["n_mops"] == 8 and head["pool"]["n_defocus_m10um"] == 8
    # 7 trainings per seed (1 shared + 3 + 3), each with exactly --steps updates and no validation.
    trains = [e for e in events if e[0] == "train"]
    assert len(trains) == 14 == head["protocol"]["trainings"] and {e[2] for e in trains} == {5}
    assert head["protocol"]["early_stop_used"] is False and head["protocol"]["threshold_search"] is False
    assert (head["protocol"]["t_int"], head["protocol"]["t_bnd"]) == (0.50, 0.40)
    assert head["protocol"]["k_budgets"] == [8, 16, 24, 40]
    assert head["smoke"] is True and len(head["protocol_deviations"]) == 2      # 5 steps, 2 seeds
    for unit in out["units"]:
        init, runs = unit["initial_tile_ids"], unit["runs"]
        assert len(init) == len(set(init)) == 8
        assert [(r["arm"], r["k_budget"]) for r in runs] == [
            ("shared", 8), ("label_free_active", 16), ("label_free_active", 24), ("label_free_active", 40),
            ("uniform", 16), ("uniform", 24), ("uniform", 40)]
        # One K = 8 training, shared: the same tiles and the same metrics object for both arms.
        assert runs[0]["train_tile_ids"] == init
        assert unit["curves"]["uniform"]["8"] == unit["curves"]["label_free_active"]["8"] == runs[0]["metrics"]
        for arm in ("uniform", "label_free_active"):
            previous = init
            for row in [r for r in runs if r["arm"] == arm]:
                ids = row["train_tile_ids"]
                assert len(ids) == len(set(ids)) == row["k_budget"] and ids[:len(previous)] == previous
                assert row["fit"]["steps_run"] == 5
                assert unit["curves"][arm][str(row["k_budget"])] == row["metrics"]
                previous = ids
        active = [r for r in runs if r["arm"] == "label_free_active"]
        assert [r["acquisition"]["model_used"].split("_", 2)[2] for r in active] == [
            f"shared_s{unit['seed']}_k8.pt", f"label_free_active_s{unit['seed']}_k16.pt",
            f"label_free_active_s{unit['seed']}_k24.pt"]
        assert active[0]["train_tile_ids"] != [r for r in runs if r["arm"] == "uniform"][0]["train_tile_ids"]
    assert out["units"][0]["initial_tile_ids"] != out["units"][1]["initial_tile_ids"]
    # A label is revealed only after its tile was selected. Each seed is its own experiment and starts with the
    # reveal of its 8 shared tiles; its label_free_active curve runs before its uniform curve.
    revealed = set()
    for event in events:
        if event[0] == "reveal":
            revealed = set(event[1]) if len(event[1]) == 8 else revealed | set(event[1])
        elif event[0] == "select":
            assert not set(event[1]) & revealed
    assert sum(e[0] == "select" for e in events) == 6
    # Zeroed or scrambled labels change what the trainer sees and nothing the acquisition does.
    intact = out["variants"]["intact"]
    for labels in ("zeroed", "scrambled"):
        assert out["variants"][labels]["picked"] == intact["picked"], labels
        assert out["variants"][labels]["label_sums"] != intact["label_sums"]
    assert set(out["variants"]["zeroed"]["label_sums"]) == {0.0}
    # Weights: one file per training, outside the results folder, never overwritten.
    assert len(out["weights"]) == 14 and "al_f0_shared_s119_k8.pt" in out["weights"]
    assert "al_f0_uniform_s120_k40.pt" in out["weights"] and "al_f0_label_free_active_s119_k24.pt" in out["weights"]
    assert not [w for w in out["weights"] if re.search(r"_(uniform|label_free_active)_s\d+_k8\.pt$", w)]
    assert out["results_files"] == []
    assert "already holds" in out["rerun"] and "inside --out" in out["inside_out"]
    assert "inside bench/results" in out["inside_results"] and "fewer than K = 40" in out["small_pool"]
    # The frozen protocol is not a smoke run: 21 trainings per fold; the merge writes text files only.
    assert out["full_smoke"] == [False, [], 21]
    merge = out["merge"]
    assert merge["code"] == 0 and merge["files"] == ["NOTES.md", "al_fold_0.json", "al_fold_1.json",
                                                     "al_summary.json", "run_record.json"]
    assert merge["max_bytes"] < 10 * 2 ** 20 and merge["weights"] == [] and merge["oversize"] == []
    assert merge["hits"] == [[], []] and merge["fold_bytes_kept"] and merge["early"] == []
    assert merge["n_units"] == 6 and merge["smoke"] is False and merge["baseline"] == "uniform"
    assert merge["status"] in ("WIN_CRITERION_MET", "MEASURED_LEARNING_CURVES_ONLY")
    assert merge["met"] is (merge["wins"] >= 5) and merge["label"] == "selection_biased_tune_oof"
    assert merge["stage2"]["status"] == "NOT_RUN" and "no local cache" in merge["stage2"]["reason"]
    assert "uniform (baseline)" in merge["notes"] and "Units with a positive mean" in merge["notes"]
    assert "appears twice" in out["merge_twice"] and "--stage2-dp was requested" in out["merge_forced_stage2"]
    assert "--stage2-k" in out["merge_bad_k"] and "exactly one al_fold" in out["merge_empty"]
    assert out["no_partial_dirs"] == []


def test_v11_al_lazy_supervision_and_role_scoped_hashing(al_probe):
    """No supervision or reference byte of a train SearchMap is hashed or opened before a tile of it was selected,
    the early_stop SearchMap is never touched and the eval SearchMaps are hashed and opened at the first scoring."""
    out = al_probe
    roles, events = out["roles"], out["events"]
    train, early, held = roles["train"], roles["early_stop"], roles["eval"]
    manifests = {"cache_manifest.json", "allowlist_manifest.json"}
    train_feats = {f"feats_4x_{m}.npy" for m in train}
    touched = [(i, e[0], e[1]) for i, e in enumerate(events) if e[0] in ("file", "hash")]
    assert len(touched) > 40

    def names(maps):
        return [t for t in touched if any(m in t[2] for m in maps)]

    # (a) early_stop: no payload file is hashed or opened, in the whole run.
    assert names(early) == [] and len(early) == 1
    # (b) up to the first reveal (manifest check, pool, descriptors, the uniform K = 8 draw) only the manifests and
    # the train features are read; only the manifest and those features are hashed.
    first_reveal = next(i for i, e in enumerate(events) if e[0] == "reveal")
    assert {name for i, _, name in touched if i < first_reveal} == manifests | train_feats
    assert {name for i, kind, name in touched if kind == "hash" and i < first_reveal} == (
        {"cache_manifest.json"} | train_feats)
    # The reference file of a train SearchMap is never read at all; neither is the supervision of an eval one.
    assert not [t for t in names(train) if t[2].startswith("refs_1x_")]
    assert not [t for t in names(held) if t[2].startswith("sup_4x_")]
    # A supervision file is touched only inside LabelVault.reveal, and only for a SearchMap of a tile of that call:
    # never during a selection, never during select_next_batch_label_free.
    last, seen_sup = None, set()
    for event in events:
        if event[0] in ("reveal", "select", "train", "open"):
            last = event
        elif event[0] != "zip_open" and event[1].startswith("sup_4x_"):
            assert last is not None and last[0] == "reveal", (event, last)
            assert event[1][len("sup_4x_"):-len(".npz")] in {i.split("/")[0] for i in last[1]}
            seen_sup.add(event[1])
        elif event[0] == "zip_open":                    # a member is decompressed inside a reveal, never elsewhere
            assert last is not None and last[0] == "reveal", (event, last)
    assert seen_sup and seen_sup <= {f"sup_4x_{m}.npz" for m in train}
    assert not [e for e in events if e[0] == "zip_disk" and e[2].startswith("sup_4x_")]   # never np.load from disk
    selects = [i for i, e in enumerate(events) if e[0] == "select"]
    assert len(selects) == 6
    for i in selects:                                   # nothing is read between the uncertainty pass and the pick
        assert events[i - 1][0] in ("train", "open", "file", "hash") and events[i + 1][0] == "reveal"
    # Every reveal that brings new tiles of a SearchMap reads that SearchMap's file once, verifies those bytes and
    # decompresses exactly the members of the new tiles from them; a tile already held costs no disk open.
    sup_keys, held_ids, n_reveals, n_reopened, verified_maps = out["lazy"]["sup_keys"], set(), 0, 0, []
    for i, event in enumerate(events):
        if event[0] != "reveal":
            continue
        n_reveals += 1
        new, block = {}, []
        for tile in event[1]:
            if tile not in held_ids:
                new.setdefault(tile.split("/")[0], []).append(int(tile.split("_")[-1]))
        for later_event in events[i + 1:]:
            if later_event[0] in ("reveal", "select", "train", "open"):
                break
            block.append(later_event)
        expected = []
        for m, rows in new.items():
            name = f"sup_4x_{m}.npz"
            expected += [["hash", name], ["hash_bytes", name], ["file", name]]
            expected += [["zip_open", f"tile_{j:04d}__{k}.npy"] for j in rows for k in sup_keys]
            n_reopened += m in verified_maps
            verified_maps.append(m)
        assert [e for e in block if e[1] not in manifests] == expected, (i, event)
        held_ids |= set(event[1])
    hashed_sup = [name for _, kind, name in touched if kind == "hash" and name.startswith("sup_4x_")]
    assert hashed_sup == [f"sup_4x_{m}.npz" for m in verified_maps] and set(hashed_sup) == seen_sup
    assert n_reveals == 14 and n_reopened > 0 and len(hashed_sup) > len(seen_sup)    # verified on every disk open
    # The eval SearchMaps: features and reference file, hashed once and only after the first training.
    first_train = next(i for i, e in enumerate(events) if e[0] == "train")
    assert names(held) and min(t[0] for t in names(held)) > first_train
    eval_hashes = [name for _, kind, name in names(held) if kind == "hash"]
    assert sorted(eval_hashes) == sorted(f"{kind}_{m}.{ext}" for m in held
                                         for kind, ext in (("feats_4x", "npy"), ("refs_1x", "json")))
    for m in held:
        opened_at = next(i for i, e in enumerate(events) if e == ["open", m])
        assert all(i < opened_at for i, kind, name in names([m]) if kind == "hash")        # verified, then opened
        assert [name for i, kind, name in names([m]) if kind == "file" and i > opened_at]
    assert "read from the cache only after" in out["summary"]["label_free_note"]
    # Role-scoped integrity in the runner: an altered early_stop file goes unread and the run completes; an altered
    # eval reference file refuses the run at the first scoring call, after the K = 8 training.
    assert out["tampered_early"] == [14, []]
    message, seen = out["tampered_eval"]
    assert "SHA-256 mismatch" in message and f"refs_1x_{held[1]}.json" in message
    assert [e[0] for e in seen if e[0] in ("train", "open", "select")] == ["train", "open"]
    assert [e for e in seen if e[0] == "hash"][-1] == ["hash", f"refs_1x_{held[1]}.json"]
    assert ["open", held[1]] not in seen and ["open", held[0]] in seen

    # (c) a targeted pool: tiles of two train SearchMaps are revealed and the other five stay closed for good.
    lazy = out["lazy"]
    ev, t = lazy["events"], lazy["train"]
    assert t == train and lazy["pool"] == 56 and lazy["opened"] == train
    assert lazy["input_keys"] == ["defocus_um", "feat", "map", "media", "tile"]       # no label, no reference
    built, first_done = ev.index(["mark", "pool_built"]), ev.index(["mark", "first_reveal_done"])
    assert {e[1] for e in ev[:built] if e[0] in ("file", "hash")} == manifests | train_feats
    # Locators only: no label is held yet, and the vault keeps no record of an earlier verification.
    assert lazy["held_before"] == [0, ["_loc", "_revealed_sup", "revealed"], [], True]
    assert lazy["layout"] == ["per_tile_v2", "tile_0005__int_om"]
    wanted = [f"sup_4x_{t[2]}.npz", f"sup_4x_{t[4]}.npz"]
    assert ev[built + 1][0] == "reveal" and ev[built + 1][1] == lazy["ids"]
    assert {e[1] for e in ev[built:] if e[0] in ("file", "hash")} == manifests | set(wanted)
    second_done, third_done = ev.index(["mark", "second_reveal_done"]), ev.index(["mark", "third_reveal_done"])

    def members(rows):
        return [f"tile_{j:04d}__{k}.npy" for j in rows for k in lazy["sup_keys"]]

    def zips(rows):
        return [["zip_open", name] for name in members(rows)]

    def sup_trace(block):
        return [e for e in block if e[0] in ("hash", "hash_bytes", "file", "zip_open") and e[1] not in manifests]

    def verified_read(name):
        return [["hash", name], ["hash_bytes", name], ["file", name]]

    # First reveal [train[2]/Tile_5, train[4]/Tile_1, train[2]/Tile_0]: each file is read once and verified before
    # any member is decompressed, and the members opened are those of the selected tiles only: for train[2]
    # exactly tile_0005 and tile_0000, with no member of tiles 1-4, 6 or 7.
    assert len(lazy["sup_keys"]) >= 9 and len(members([5, 0])) == 2 * len(lazy["sup_keys"])
    assert sup_trace(ev[built:first_done]) == (verified_read(wanted[0]) + zips([5, 0])
                                               + verified_read(wanted[1]) + zips([1]))
    opened_first = [e[1] for e in ev[built:first_done] if e[0] == "zip_open"]
    assert set(opened_first[:len(members([5, 0]))]) == set(members([5, 0]))
    assert not [name for name in opened_first if re.match(r"tile_000[2-467]__", name)]
    # Second reveal [Tile_5 (held), train[2]/Tile_7]: the file is read and verified again from disk, before the
    # first ZipFile.open, and only the members of Tile_7 are decompressed.
    assert sup_trace(ev[first_done:second_done]) == verified_read(wanted[0]) + zips([7])
    assert [e[1] for e in ev[built:] if e[0] == "hash" and e[1].startswith("sup_4x_")] == wanted + [wanted[0]]
    # Third reveal [Tile_5] alone: everything is held, so nothing is opened, hashed or decompressed.
    assert ev[second_done + 1:third_done] == [["reveal", [lazy["ids"][0]]]]
    assert not [e for e in ev if e[0] == "zip_disk"]
    assert lazy["held_after"] == sorted(lazy["ids"] + [f"{t[2]}/Tile_7"])
    assert lazy["revealed"] == lazy["ids"] + [f"{t[2]}/Tile_7"]
    assert lazy["rows_ok"] is True and lazy["same_object"] is True
    # (d) a cache without the tile names in its manifest is refused before any payload file is touched.
    no_tiles, no_per_map, seen = out["no_tiles_meta"]
    assert "lacks tiles/annotated metadata" in no_tiles and train[0] in no_tiles and "rebuild cache" in no_tiles
    assert "lacks tiles/annotated metadata" in no_per_map and seen == []
    message, held_after, pool = out["tampered_sup"]
    assert "SHA-256 mismatch" in message and f"sup_4x_{train[3]}.npz" in message and held_after == [] and pool == 56
    assert "SHA-256 mismatch" in out["tampered_feats"] and f"feats_4x_{train[0]}.npy" in out["tampered_feats"]
    # (e) the verified read returns the bytes on disk and refuses a symlink, an unknown kind and a foreign map.
    checked = out["verified_bytes"]
    assert checked["same"] is True and checked["feats"] is True and checked["restored"] is None
    assert "unknown cache payload kinds" in checked["bad_kind"] and "outside the canonical" in checked["foreign"]
    assert "is not a regular file" in checked["symlink"] and f"sup_4x_{train[1]}.npz" in checked["symlink"]
    # (f) a file altered between two reveals: the second reveal is refused at the hash, before any member is
    # decompressed, and nothing of it is recorded; a tile already held still comes from memory; after the restore
    # the same reveal succeeds.
    tamper = out["tamper_between"]
    key_5, key_7, key_other = tamper["keys"]
    assert (key_5, key_7) == (f"{train[2]}/Tile_5", f"{train[2]}/Tile_7") and key_other == f"{train[4]}/Tile_2"
    assert "SHA-256 mismatch" in tamper["refusal"] and f"sup_4x_{train[2]}.npz" in tamper["refusal"]
    assert ["hash_bytes", f"sup_4x_{train[2]}.npz"] in tamper["events"]
    assert not [e for e in tamper["events"] if e[0] in ("zip_open", "zip_disk")]
    assert tamper["held"] == [key_5] == tamper["revealed"] and key_7 not in tamper["held"]
    assert "SHA-256 mismatch" in tamper["mixed_refusal"] and tamper["mixed_held"] == [[key_5], [key_5]]
    assert tamper["cached_ok"] == ["Tile_5"] and tamper["cached_events"] == []
    assert tamper["after_restore"] == ["Tile_7"] and tamper["held_after"] == [[key_5, key_7], [key_5, key_7]]
    # (g) a poisoned member of an unselected tile is never decoded: Tile_5 is revealed, Tile_3 fails and leaves
    # nothing behind, and another tile of the same archive is still revealed afterwards.
    poison = out["poison"]
    assert poison["member"] == "tile_0003__int_om.npy" and poison["tile_5"] == ["Tile_5"]
    opened_members = [e[1] for e in poison["tile_5_events"] if e[0] == "zip_open"]
    assert opened_members == members([5]) and poison["member"] not in opened_members
    assert poison["tile_3"] is not None and poison["tile_3"][0] == "Refusal"
    assert "could not be decoded" in poison["tile_3"][1] and f"sup_4x_{train[2]}.npz" in poison["tile_3"][1]
    assert poison["held"] == [[key_5], [key_5]] and poison["tile_6"] == ["Tile_6"]
    # (h) layouts: the reader of the supervised trainings takes both layouts; the vault and the pool refuse the
    # stacked one.
    layouts = out["layouts"]
    assert layouts["n"] == [8, 3, 8] and layouts["tiles"] == [f"Tile_{j}" for j in range(8)]
    assert layouts["v2_matches_stack"] and layouts["legacy_matches_v2"] and layouts["limit_matches"]
    assert "lacks per-tile member tile_0005__" in layouts["legacy_reveal"]
    assert "rebuild cache" in layouts["legacy_reveal"]
    assert layouts["legacy_reveal_zip"] == [] and layouts["legacy_held"] == [[], []]
    missing, wrong, seen = layouts["legacy_pool"]
    assert all("sup_layout must be per_tile_v2" in text and "rebuild cache" in text for text in (missing, wrong))
    assert seen == [] and layouts["restored"] is None

    # The geometry script: verify_maps=[] hashes the manifest only; a SearchMap is hashed when its role asks.
    scoped = out["scoped"]
    assert scoped["none"] is None
    assert {e[1] for e in scoped["none_events"] if e[0] == "hash"} == {"cache_manifest.json"}
    assert {e[1] for e in scoped["none_events"] if e[0] == "file"} == manifests
    assert scoped["train_only"] is None
    assert scoped["train_only_hashed"] == sorted(["cache_manifest.json"] + [f"feats_4x_{m}.npy" for m in train[:2]])
    for key in ("all", "map", "map_default", "load_map"):
        assert "SHA-256 mismatch" in scoped[key] and f"feats_4x_{early[0]}.npy" in scoped[key], key
    assert scoped["map_other_kinds"] is None and scoped["load_map_other_kinds"] is None
    assert all("unknown cache payload kinds" in text for text in scoped["bad_kind"])
    assert "outside the canonical tune set" in scoped["foreign"][0] and "not a cached tune" in scoped["foreign"][1]
    assert scoped["restored"] is None
    assert all("SHA-256 mismatch" in text and "cache_manifest.json" in text for text in scoped["manifest"])
    assert all("records no files_sha256" in text for text in scoped["no_digests"])
    assert all("does not cover exactly" in text for text in scoped["partial_digests"])
    # The cache writer puts the tile names (and nothing of the annotation) into the manifest rows.
    source = GEOM_SCRIPT.read_text(encoding="utf-8")
    assert "tiles_annotated=len(annotated), arcs=len(arcs), tiles=list(names), annotated=list(annotated))" in source
    assert 'PAYLOAD_KINDS = (("feats_4x", "npy"), ("sup_4x", "npz"), ("refs_1x", "json"))' in source
    al_source = AL_SCRIPT.read_text(encoding="utf-8")
    pool_source = al_source[al_source.index("def build_pool("):al_source.index("def evaluate_stage1(")]
    assert "MapData" not in pool_source and "refs_1x" not in pool_source and "sup_4x" not in pool_source
    assert 'GEO.verify_map_payload_hashes(cache, m, kinds=("feats_4x",))' in pool_source
    vault_source = al_source[al_source.index("class LabelVault:"):al_source.index("def build_pool(")]
    assert 'raw = GEO.read_verified_payload_bytes(cache, map_id, "sup_4x")' in vault_source
    assert "zipfile.ZipFile(io.BytesIO(raw)" in vault_source and "np.lib.format.read_array(stream" in vault_source
    assert "_verified_maps" not in al_source and "np.load" not in vault_source
    assert 'manifest.get("sup_layout") != GEO.SUP_LAYOUT' in pool_source
    assert 'SUP_LAYOUT = "per_tile_v2"' in source and "sup_layout=SUP_LAYOUT" in source
    assert "np.savez_compressed(CACHE / f\"sup_4x_{m}.npz\", **sup_members)" in source
    reader = source[source.index("def read_verified_payload_bytes("):source.index("def load_manifest(")]
    assert reader.count("read_bytes()") == 1 and "hashlib.sha256(raw).hexdigest()" in reader
    assert "sha256_file" not in reader and "_validate_map_hash_state(cache, m)" in reader


def test_v11_al_cli_firewall_order_refusals_and_public_wording(tmp_path):
    source = AL_SCRIPT.read_text(encoding="utf-8")
    lock = source.index("isolation.lock_firewall_permanently()")
    assert source.index('isolation.install_audit_hook("TUNE_ONLY", repo_root=REPO)') < lock
    assert lock < source.index("import numpy") and lock < source.index("import tb_1_19_v11_geometry")
    assert "import torch" not in source[:lock]
    assert source.count("GEO.load_manifest(cache, verify_hashes=True, verify_maps=[])") == 2       # role-scoped
    assert "GEO.load_manifest(cache, verify_hashes=True)" not in source
    assert source.count('GEO.verify_map_payload_hashes(cache, m, kinds=("feats_4x", "refs_1x"))') == 2
    assert all(text not in source for text in ('roles["early_stop"]:', 'in roles["early_stop"]]'))  # never iterated
    for forbidden in ("train_b1_fold", "early_score", "T_INT_GRID", "T_BND_GRID"):     # no selection machinery
        assert forbidden not in source and forbidden not in AL_MODULE.read_text(encoding="utf-8")
    env = dict(_child_env(), CUDA_VISIBLE_DEVICES="")
    used = tmp_path / "used"
    used.mkdir()
    (used / "keep.txt").write_text("x", encoding="utf-8")
    cases = {"used_out": (["--step", "run-fold", "--fold", "0", "--out", str(used)], "already holds files"),
             "no_out": (["--step", "merge"], "--out is required"),
             "no_fold": (["--step", "run-fold", "--out", str(tmp_path / "new")], "--fold is required"),
             "no_dirs": (["--step", "merge", "--out", str(tmp_path / "new2"), "--data-root",
                          str(tmp_path / "no_data")], "--in-dirs is required")}
    for label, (argv, message) in cases.items():
        done = subprocess.run([sys.executable, str(AL_SCRIPT)] + argv, capture_output=True, text=True, timeout=300,
                              cwd=REPO, env=env)
        assert done.returncode == 2 and "REFUSED" in done.stderr and message in done.stderr, (label, done.stderr)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["used"]
    bad_fold = subprocess.run([sys.executable, str(AL_SCRIPT), "--step", "run-fold", "--fold", "2", "--out", "x"],
                              capture_output=True, text=True, timeout=300, cwd=REPO, env=env)
    assert bad_fold.returncode == 2 and "invalid choice" in bad_fold.stderr
    # Licence header and no internal identifier in the three new source files.
    rd = ast.parse((REPO / "tests" / "test_1_19_rd.py").read_text(encoding="utf-8"))
    private = next(ast.literal_eval(node.value) for node in rd.body if isinstance(node, ast.Assign)
                   and any(getattr(t, "id", None) == "PRIVATE_WORDS" for t in node.targets))
    assert len(private) >= 14
    university = "oka" "yama"
    for path in (AL_MODULE, AL_SCRIPT, AL_COLAB_DRIVER):
        text = path.read_text(encoding="utf-8")
        assert text.startswith("# Copyright (c) 2026 Okayama University\n# SPDX-License-Identifier: MIT\n"), path.name
        assert [w for w in private if w in text] == [], path.name
        assert university not in text.replace("Okayama University", "").lower(), path.name


def test_v11_al_colab_driver_reuses_the_verified_unpack(tmp_path):
    spec = importlib.util.spec_from_file_location("v11_al_colab_driver_under_test", AL_COLAB_DRIVER)
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    source = AL_COLAB_DRIVER.read_text(encoding="utf-8")
    assert "geom.unpack(archive, work, geom.canonical_tune_ids(code))" in source
    assert "def unpack" not in source and "tarfile" not in source            # one implementation of the checks
    geom = driver.geom_driver()
    assert geom.unpack.__code__.co_filename == str(COLAB_DRIVER)
    command = driver.build_command(Path("/code"), Path("/cache"), Path("/out"), "1", env={})
    assert command[2:] == ["/code/scripts/tb_1_19_v11_al.py", "--step", "run-fold", "--fold", "1", "--cache-dir",
                           "/cache", "--out", "/out/al_fold_1", "--checkpoint-dir", "/out/checkpoints_fold_1",
                           "--steps", "1200", "--batch-size", "8", "--seeds", "119,120,121"]
    custom = driver.build_command(Path("/code"), Path("/cache"), Path("/out"), "0", env={
        "MIC_V11_AL_STEPS": "3", "MIC_V11_AL_BATCH": "2", "MIC_V11_AL_SEEDS": "119",
        "MIC_V11_AL_EXTRA_ARGS": "--max-tiles-per-map 6 --allow-cpu"})
    assert custom[-9:] == ["--steps", "3", "--batch-size", "2", "--seeds", "119", "--max-tiles-per-map", "6",
                           "--allow-cpu"]
    # End to end with a stand-in runner: a verified archive is unpacked and the fold is run; a tampered or
    # foreign archive is refused before the runner starts.
    code = tmp_path / "code"
    (code / "scripts").mkdir(parents=True)
    schema = code.joinpath(*geom.SCHEMA_RELATIVE)
    schema.parent.mkdir(parents=True)
    schema.write_bytes(Path(S.__file__).read_bytes())
    (code / "scripts" / "tb_1_19_v11_al.py").write_text(
        "import json, sys\nfrom pathlib import Path\na = sys.argv\nout = Path(a[a.index('--out') + 1])\n"
        "ckpt = Path(a[a.index('--checkpoint-dir') + 1])\nfold = a[a.index('--fold') + 1]\n"
        "out.mkdir(parents=True)\nckpt.mkdir(parents=True)\n"
        "(ckpt / f'al_f{fold}_shared_s119_k8.pt').write_bytes(b'w')\n"
        "(out / f'al_fold_{fold}.json').write_text(json.dumps({'smoke': True, 'units': [1], 'protocol': "
        "{'trainings': 7}, 'pool': {'n_tiles': 42}, 'early_stop_maps_opened': [], 'argv': a[1:]}))\n"
        "print('stand-in runner done')\n", encoding="utf-8")

    def run(label, fold, **defect):
        maps = defect.pop("maps", [TUNE_A, TUNE_B])
        archive = tmp_path / f"{label}.tar.gz"
        _write_archive(archive, maps, **defect)
        env = dict(os.environ, MIC_WORK=str(code), MIC_OUT=str(tmp_path / f"out_{label}"),
                   MIC_V11_CACHE_TAR=str(archive), MIC_V11_CACHE_DIR=str(tmp_path / f"work_{label}"),
                   MIC_V11_AL_STEPS="2", CUDA_VISIBLE_DEVICES="")
        env.pop("MIC_V11_AL_FOLD", None)
        if fold is not None:
            env["MIC_V11_AL_FOLD"] = fold
        done = subprocess.run([sys.executable, str(AL_COLAB_DRIVER)], capture_output=True, text=True, timeout=300,
                              env=env, cwd=tmp_path)
        return done, tmp_path / f"out_{label}"

    done, out = run("good", "1")
    assert done.returncode == 0, done.stderr[-2000:]
    status = json.loads((out / "v11_al_colab_status_f1.json").read_text())
    assert status["returncode"] == 0 and status["fold"] == 1 and status["trainings"] == 7
    assert status["files"] == ["al_fold_1/al_fold_1.json", "checkpoints_fold_1/al_f1_shared_s119_k8.pt"]
    assert status["weights_in_results"] == [] and status["pool_tiles"] == 42
    argv = json.loads((out / "al_fold_1" / "al_fold_1.json").read_text())["argv"]
    assert argv[argv.index("--steps") + 1] == "2" and argv[argv.index("--fold") + 1] == "1"
    assert "stand-in runner done" in done.stdout and "unpacked and verified" in done.stdout
    for label, fold, defect, message in (
            ("no_fold", None, {}, "set MIC_V11_AL_FOLD to 0 or 1"), ("bad_fold", "2", {}, "set MIC_V11_AL_FOLD"),
            ("tampered", "0", dict(corrupt=f"cache_4x_v11/feats_4x_{TUNE_A}.npy"), "SHA-256 mismatch"),
            ("foreign", "0", dict(maps=[TUNE_A, NOT_TUNE]), "outside the canonical tune set")):
        done, out = run(label, fold, **defect)
        assert done.returncode != 0 and "REFUSED" in done.stderr and message in done.stderr, label
        assert "stand-in runner done" not in done.stdout and not (out / "al_fold_0").exists()


def _al_training_tile(seed: int, size: int = 96) -> dict:
    rng = np.random.default_rng(seed)
    r = np.hypot(*(np.mgrid[0:size, 0:size] - size / 2.0 + rng.uniform(-6, 6, (2, 1, 1))))
    sup = {}
    for key, radius in (("om", 30.0), ("im", 24.0)):
        sup[f"int_{key}"] = (r < radius).astype(np.uint8)
        sup[f"skel_{key}"] = (np.abs(r - radius) < 0.6).astype(np.uint8)
        sup[f"bnd_{key}"] = np.exp(-(r - radius) ** 2 / (2 * 0.81)).astype(np.float32)
        sup[f"sdf_{key}"] = np.clip((radius - r) / 6.0, -1, 1).astype(np.float32)
    sup["valid_mask"] = sup["int_valid"] = np.ones((size, size), np.uint8)
    feat = rng.normal(size=(2, size, size)).astype(np.float32) - 2.0 * sup["bnd_om"] - 2.0 * sup["bnd_im"]
    return {"map": "m", "tile": f"Tile_{seed}", "media": "MOPSglu" if seed % 2 else "r2a", "feat": feat, "sup": sup}


@needs_torch
def test_v11_al_trainer_runs_exactly_the_fixed_steps_without_validation(monkeypatch):
    import inspect
    import torch
    al = _al()
    assert not torch.cuda.is_available() or os.environ.get("CUDA_VISIBLE_DEVICES") != ""
    params = inspect.signature(al.train_al_fixed_steps).parameters
    assert list(params)[:6] == ["train_tiles", "fixed_steps", "batch_size", "seed", "device", "log_fn"]
    assert (params["fixed_steps"].default, params["batch_size"].default, params["seed"].default,
            params["device"].default) == (1200, 8, 119, "cpu")
    assert not [p for p in params if re.search(r"score|val|early|stop|thresh|eval", p)]
    body = inspect.getsource(al.train_al_fixed_steps)
    assert "score_fn" not in body and "CosineAnnealingLR(optimiser, T_max=fixed_steps)" in body
    seen = {"sets": [], "steps": 0}
    real_set, real_step = V.CropSet4x, torch.optim.AdamW.step

    def small_crops(tiles, **kwargs):
        seen["sets"].append(dict(kwargs, n_tiles=len(tiles)))
        return real_set(tiles, crop=64, **kwargs)                  # 64 px crops keep the CPU test short

    def counting_step(self, *args, **kwargs):
        seen["steps"] += 1
        return real_step(self, *args, **kwargs)

    monkeypatch.setattr(V, "CropSet4x", small_crops)
    monkeypatch.setattr(torch.optim.AdamW, "step", counting_step)
    torch.set_num_threads(4)
    results, lines = {}, []
    for n_tiles in (1, 5):                                         # 11 updates span two epochs of 8 batches
        seen["steps"] = 0
        fit = al.train_al_fixed_steps([_al_training_tile(s) for s in range(n_tiles)], fixed_steps=11, batch_size=8,
                                      seed=119, device="cpu", log_fn=lines.append, loader_threads=2)
        assert fit["steps_run"] == 11 == seen["steps"] == fit["fixed_steps"] and fit["n_train_tiles"] == n_tiles
        assert fit["epochs_started"] == 2 and fit["crop_draws"] == 88
        assert fit["early_stop_used"] is False and fit["validation_passes"] == 0
        assert math.isfinite(fit["loss_final"]) and fit["n_nonfinite_losses"] == 0
        assert all(v.dtype == torch.float16 and v.device.type == "cpu" for v in fit["state_dict"].values())
        assert set(fit["state_dict"]) == set(fit["model"].state_dict()) and not fit["model"].training
        results[n_tiles] = fit
    assert seen["sets"] == [{"seed": 119, "samples_per_epoch": 64, "augment": True, "n_tiles": n}
                            for n in (1, 5)]
    assert lines and lines[-1].startswith("step 11/11")
    with pytest.raises(ValueError):
        al.train_al_fixed_steps([_al_training_tile(0)], fixed_steps=0)
    # The fp16 weights load back into the network and drive the label-free uncertainty.
    model = al.model_from_state_dict(results[5]["state_dict"])
    feats = _al_training_tile(7)["feat"]
    first = al.tta_epistemic_uncertainty(model, feats, "cpu")
    again = al.tta_epistemic_uncertainty(model, feats.copy(), "cpu")
    assert first == again and first["views"] == 4 and math.isfinite(first["uncertainty"])
    assert first["uncertainty"] >= 0.0 and not model.training


@needs_torch
def test_v11_al_trainer_counts_only_executed_optimizer_steps(monkeypatch):
    """An update is counted, and the schedule and the EMA move, only when ``AdamW.step`` really ran."""
    import inspect
    import torch
    al = _al()
    body = inspect.getsource(al.train_al_fixed_steps)
    assert "register_step_post_hook" in body and "CosineAnnealingLR(optimiser, T_max=fixed_steps)" in body
    assert "max_attempts = 0, 0, max(fixed_steps * 4, fixed_steps + 64)" in body
    seen = {"adamw": 0, "scaler": 0, "initial": None, "snapshots": [], "schedules": [], "loss_calls": 0}
    plan = {"skip": {0, 2}, "nan_loss": set()}
    real_set, real_step, real_scaler_step = V.CropSet4x, torch.optim.AdamW.step, torch.amp.GradScaler.step
    real_cosine, real_losses = torch.optim.lr_scheduler.CosineAnnealingLR, V.losses_4x

    def counting_step(self, *args, **kwargs):
        params = self.param_groups[0]["params"]
        if seen["initial"] is None:                               # nothing has stepped yet: the initial weights
            seen["initial"] = [p.detach().clone() for p in params]
        seen["adamw"] += 1
        result = real_step(self, *args, **kwargs)
        seen["snapshots"].append([p.detach().clone() for p in params])
        return result

    def skipping_scaler_step(self, optimizer, *args, **kwargs):
        attempt = seen["scaler"]
        seen["scaler"] += 1
        if plan["skip"] is None or attempt in plan["skip"]:       # what AMP does on non-finite gradients
            return None
        return real_scaler_step(self, optimizer, *args, **kwargs)

    class RecordingCosine(real_cosine):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            seen["schedules"].append(self)

    def losses(outputs, batch):
        loss, parts = real_losses(outputs, batch)
        call = seen["loss_calls"]
        seen["loss_calls"] += 1
        return (loss * float("nan") if call in plan["nan_loss"] else loss), parts

    def reset():
        seen.update(adamw=0, scaler=0, initial=None, snapshots=[], schedules=[], loss_calls=0)

    monkeypatch.setattr(V, "CropSet4x", lambda tiles, **kwargs: real_set(tiles, crop=64, **kwargs))
    monkeypatch.setattr(V, "losses_4x", losses)
    monkeypatch.setattr(torch.optim.AdamW, "step", counting_step)
    monkeypatch.setattr(torch.amp.GradScaler, "step", skipping_scaler_step)
    monkeypatch.setattr(torch.optim.lr_scheduler, "CosineAnnealingLR", RecordingCosine)
    torch.set_num_threads(4)
    tiles, lines = [_al_training_tile(s) for s in range(2)], []
    fit = al.train_al_fixed_steps(tiles, fixed_steps=5, batch_size=2, seed=119, device="cpu", log_fn=lines.append,
                                  loader_threads=2)
    # Attempts 1 and 3 (indices 0 and 2) were skipped: 7 attempts, 5 executed updates.
    assert fit["steps_run"] == 5 == seen["adamw"] == fit["fixed_steps"] and seen["scaler"] == 7
    assert (fit["attempted_steps"], fit["skipped_steps"], fit["crop_draws"]) == (7, 2, 14)
    assert fit["n_nonfinite_losses"] == 0 and fit["early_stop_used"] is False and fit["validation_passes"] == 0
    assert len(seen["schedules"]) == 1 and seen["schedules"][0].last_epoch == 5
    assert lines[-1].startswith("step 5/5") and lines[-1].endswith("skipped 2")
    # The EMA was updated exactly five times, each time from the weights right after an executed step.
    assert len(seen["snapshots"]) == 5
    expected = [p.clone() for p in seen["initial"]]
    for update, weights in enumerate(seen["snapshots"], start=1):
        decay = min(al.EMA_DECAY, (1.0 + update) / (10.0 + update))
        for pe, pm in zip(expected, weights):
            pe.mul_(decay).add_(pm, alpha=1.0 - decay)
    got = [p.detach() for p in fit["model"].parameters()]
    assert len(got) == len(expected) > 10 and all(torch.equal(a, b) for a, b in zip(got, expected))
    assert any(not torch.equal(a, b) for a, b in zip(got, seen["initial"]))
    # With no skipped step the count is unchanged and the attempts equal the updates.
    reset()
    plan["skip"] = set()
    clean = al.train_al_fixed_steps(tiles, fixed_steps=3, batch_size=2, seed=119, device="cpu", loader_threads=2)
    assert (clean["steps_run"], clean["attempted_steps"], clean["skipped_steps"], clean["crop_draws"]) == (3, 3, 0, 6)
    assert seen["adamw"] == 3 and seen["schedules"][0].last_epoch == 3
    # CPU: a batch with a non-finite loss is skipped by the trainer itself (the scaler is never asked to step).
    reset()
    plan["nan_loss"] = {1}
    nan = al.train_al_fixed_steps(tiles, fixed_steps=3, batch_size=2, seed=119, device="cpu", loader_threads=2)
    assert (nan["steps_run"], nan["attempted_steps"], nan["skipped_steps"]) == (3, 4, 1)
    assert seen["adamw"] == 3 == seen["scaler"] and nan["n_nonfinite_losses"] == 1
    assert seen["schedules"][0].last_epoch == 3
    assert all(bool(torch.isfinite(p).all()) for p in nan["model"].parameters())
    # A scaler that never steps: the attempt bound max(4 * 2, 2 + 64) = 66 is reached and the trainer raises.
    reset()
    plan.update(skip=None, nan_loss=set())
    with pytest.raises(RuntimeError, match=r"completed 0/2 optimiser updates after 66 attempts \(66 skipped\)"):
        al.train_al_fixed_steps(tiles, fixed_steps=2, batch_size=2, seed=119, device="cpu", loader_threads=2)
    assert seen["adamw"] == 0 and seen["scaler"] == 66 and seen["schedules"][0].last_epoch == 0


@needs_torch
def test_v11_al_tta_uncertainty_is_label_free_and_matches_the_predict_views():
    import torch
    al = _al()
    torch.manual_seed(3)
    torch.set_num_threads(4)
    model = V.RegionRimUNet4x().eval()
    with torch.no_grad():
        model.head.bias[:4].fill_(0.0)                             # probabilities near 0.5: a non-empty rim mask
    values = {}
    for labels in ("intact", "zeroed", "scrambled"):
        pool = _al_pool(labels, n=6)
        desc, unc, picked, trace = _al_acquire(
            pool, lambda feats: al.tta_epistemic_uncertainty(model, feats, "cpu")["uncertainty"], [], 4)
        values[labels] = (unc, picked, trace, {i: d.tolist() for i, d in desc.items()})
    assert values["zeroed"] == values["intact"] == values["scrambled"]                 # bit-identical
    assert len(set(values["intact"][0].values())) == 6 and min(values["intact"][0].values()) > 0.0
    # The view set is closed under its own transforms, so a transformed tile gives the same disagreement; and
    # the mean of the four views is the tta=4 map of predict_tile_4x.
    feats = _al_pool("intact", n=1)["m0/Tile_00"]["feats_4x"]
    found = al.tta_epistemic_uncertainty(model, feats, "cpu")
    assert found["whole_tile_fallback"] is False and found["n_mask_px"] >= 64
    for moved in (feats[:, ::-1, ::-1], feats[:, :, ::-1], feats[:, ::-1, :]):
        other = al.tta_epistemic_uncertainty(model, np.ascontiguousarray(moved), "cpu")
        assert other["uncertainty"] == pytest.approx(found["uncertainty"], rel=1e-4)
        assert other["whole_tile_mean"] == pytest.approx(found["whole_tile_mean"], rel=1e-4)
    single = [V.predict_tile_4x(model, np.ascontiguousarray(v), device="cpu", tta=1) for v in (
        feats, feats[:, ::-1, ::-1], feats[:, :, ::-1], feats[:, ::-1, :])]
    back = [single[0]["om_bnd"], single[1]["om_bnd"][::-1, ::-1], single[2]["om_bnd"][:, ::-1],
            single[3]["om_bnd"][::-1, :]]
    four = V.predict_tile_4x(model, feats, device="cpu", tta=4)["om_bnd"]
    assert np.abs(np.mean(back, axis=0) - four).max() < 1e-5
    total = sum(np.var([s[k] if j == 0 else (s[k][::-1, ::-1], s[k][:, ::-1], s[k][::-1, :])[j - 1]
                        for j, s in enumerate(single)], axis=0) * w
                for k, w in (("om_bnd", 1.0), ("im_bnd", 1.0), ("om_int", 0.5), ("im_int", 0.5)))
    assert found["whole_tile_mean"] == pytest.approx(float(total.mean()), rel=1e-3)
    # An empty prediction (fewer than 64 rim pixels) falls back to the whole tile.
    with torch.no_grad():
        model.head.bias[:4].fill_(-12.0)
    empty = al.tta_epistemic_uncertainty(model, feats, "cpu")
    assert empty["whole_tile_fallback"] is True and empty["uncertainty"] == empty["whole_tile_mean"]


# ====================================================================== B1.1 zero-retraining refinement (Amendment 3b)

from mic_agent.tilebac_1_19 import geometry_b1_1 as B11  # noqa: E402

B11_SCRIPT = REPO / "scripts" / "tb_1_19_v11_b1_1.py"
B11_MODULE = REPO / "src" / "mic_agent" / "tilebac_1_19" / "geometry_b1_1.py"
B1_5FOLD_SUMMARY = REPO / "bench" / "results" / "2026-12-17-1-19-v11-b1-5fold" / "b1_summary.json"

# One synthetic tile shared by the in-process tests and the child-process probes: an elliptical cell with an OM
# fringe (radius 120) and an IM fringe (radius 108), and a straight OM-only fringe at y = 500 with its interior
# below it and no IM at all. The Stage-1 maps are analytic; no network and no annotation is involved.
_B11_SCENE_SRC = r"""
import numpy as np
from scipy import ndimage


def b11_scene(im_half=False, seed=3):
    size, centre = 640, np.array([300.0, 250.0])
    yy, xx = np.mgrid[0:size, 0:size]
    radius = np.hypot((xx - centre[0]) / 1.25, yy - centre[1])
    rng = np.random.default_rng(seed)
    tile = (rng.normal(0.0, 0.25, (size, size)) - 2.0 * np.exp(-(radius - 120.0) ** 2 / 4.5)
            - 2.0 * np.exp(-(radius - 108.0) ** 2 / 4.5)
            - 2.0 * np.exp(-(yy - 500.0) ** 2 / 4.5) * ((xx >= 80) & (xx <= 560))).astype(np.float32)
    y4, x4 = np.mgrid[0:size // 4, 0:size // 4]
    x1, y1 = 4.0 * x4 + 1.5, 4.0 * y4 + 1.5
    radius_4x = np.hypot((x1 - centre[0]) / 1.25, y1 - centre[1])
    in_line = (x1 >= 80) & (x1 <= 560)

    def ridge(distance_1x):
        return np.exp(-(distance_1x / 4.0) ** 2 / (2.0 * 0.9 ** 2))

    im_bnd = ridge(radius_4x - 108.0) * ((x1 < centre[0]) if im_half else 1.0)
    inside = (radius_4x < 120.0) | ((y1 > 500.0) & (y1 < 600.0) & in_line)
    prob = {"om_int": ndimage.gaussian_filter(inside.astype(np.float32), 0.7),
            "om_bnd": np.maximum(ridge(radius_4x - 120.0), ridge(y1 - 500.0) * in_line).astype(np.float32),
            "im_bnd": im_bnd.astype(np.float32)}
    return tile, prob, centre
"""
exec(_B11_SCENE_SRC)                                   # defines b11_scene in this module


def _b11_radius(points, centre):
    return np.hypot((points[:, 0] - centre[0]) / 1.25, points[:, 1] - centre[1])


def _b11_points(lines):
    return np.vstack(lines) if len(lines) else np.zeros((0, 2))


_B11_PROBE_HEAD = r"""
import hashlib, importlib.util, json, os, sys
from pathlib import Path
spec = importlib.util.spec_from_file_location("v11_b1_1_probe", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
tmp, tune_a, repo = Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
B, GEO = mod.B, mod.GEO
out = {}

def refusal(call):
    try:
        call()
    except mod.TS.Refusal as exc:
        return str(exc)
    return None
"""


def _b11_probe(code, tmp_path) -> dict:
    done = subprocess.run([sys.executable, "-c", code, str(B11_SCRIPT), str(tmp_path), TUNE_A, str(REPO)],
                          capture_output=True, text=True, timeout=900, cwd=REPO, env=_child_env())
    assert done.returncode == 0, done.stderr[-4000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


def _rd_private_words() -> list:
    tree = ast.parse((REPO / "tests" / "test_1_19_rd.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "PRIVATE_WORDS" for t in node.targets):
            return list(ast.literal_eval(node.value))
    raise AssertionError("PRIVATE_WORDS was not found")


# ---------------------------------------------------------------- 1. pinned checkpoints, fail closed

_B11_PROBE_CKPT = _B11_PROBE_HEAD + r"""
folder_a, folder_b, folder_c = tmp / "a", tmp / "b", tmp / "c"
for folder in (folder_a, folder_b, folder_c):
    folder.mkdir()
blobs = {k: bytes([65 + k]) * 4096 for k in range(5)}
for k in range(5):
    ((folder_a if k < 2 else folder_b) / f"b1_fold_{k}.pt").write_bytes(blobs[k])
dirs = [str(folder_a), str(folder_b)]
verify = mod.verify_frozen_checkpoints
pins = dict(B.FROZEN_B1_CKPT_SHA256)
out["pins"] = pins
out["unpinned"] = refusal(lambda: verify(dirs))                # stand-in files against the real pins
B.FROZEN_B1_CKPT_SHA256.update({k: hashlib.sha256(blobs[k]).hexdigest() for k in blobs})
paths, digests = verify(dirs)
out["ok"] = [sorted(paths), [paths[k].parent.name for k in sorted(paths)],
             all(digests[k] == B.FROZEN_B1_CKPT_SHA256[k] for k in range(5))]
target = folder_b / "b1_fold_3.pt"
target.write_bytes(blobs[3][:-1] + b"?")                       # same size, one byte changed
out["tampered"] = refusal(lambda: verify(dirs))
target.write_bytes(blobs[3])
out["restored"] = refusal(lambda: verify(dirs))
(folder_b / "b1_fold_4.pt").rename(tmp / "moved.pt")
out["missing"] = refusal(lambda: verify(dirs))
(tmp / "moved.pt").rename(folder_b / "b1_fold_4.pt")
(folder_c / "b1_fold_4.pt").write_bytes(blobs[4][:-1] + b"?")  # a second, altered copy of fold 4
out["duplicate_tampered"] = refusal(lambda: verify(dirs + [str(folder_c)]))
(folder_c / "b1_fold_4.pt").write_bytes(blobs[4])
out["duplicate_identical"] = refusal(lambda: verify(dirs + [str(folder_c)]))
(folder_c / "b1_fold_4.pt").unlink()
os.symlink(folder_a / "b1_fold_0.pt", folder_c / "b1_fold_0.pt")
out["link"] = refusal(lambda: verify([str(folder_c), str(folder_b), str(folder_a)]))
out["no_folder"] = refusal(lambda: verify([str(tmp / "absent")]))
out["nothing"] = refusal(lambda: verify([]))
out["untouched"] = all(((folder_a if k < 2 else folder_b) / f"b1_fold_{k}.pt").read_bytes() == blobs[k]
                       for k in range(5))
B.FROZEN_B1_CKPT_SHA256.clear()
B.FROZEN_B1_CKPT_SHA256.update(pins)
out["helper"] = [B.checkpoint_digest_problem(0, pins[0]), bool(B.checkpoint_digest_problem(0, pins[1])),
                 bool(B.checkpoint_digest_problem(7, pins[0])), bool(B.checkpoint_digest_problem(True, pins[1])),
                 bool(B.checkpoint_digest_problem(2, None))]

# The committed B1 record shown beside B1.1 must name exactly the pinned checkpoints.
summary_path = repo / "bench" / "results" / "2026-12-17-1-19-v11-b1-5fold" / "b1_summary.json"
prior = mod.committed_b1(summary_path)
out["prior"] = [sorted(prior["arms"]), sorted(prior["promotion_gate_5fold"]), len(prior["sha256"]),
                prior["arms"]["B1_two_stage_dp"]["pooled"]["BF1_5px"],
                prior["promotion_gate_5fold"]["B1_two_stage_dp"]["status"]]
altered = json.loads(summary_path.read_text())
altered["per_fold"][2]["checkpoint_sha256"] = "0" * 64
(tmp / "altered.json").write_text(json.dumps(altered))
out["prior_altered"] = refusal(lambda: mod.committed_b1(tmp / "altered.json"))
out["prior_absent"] = refusal(lambda: mod.committed_b1(tmp / "none.json"))

# Output limits: every file under 10 MiB and no weight file.
results = tmp / "results"
results.mkdir()
(results / "small.json").write_text("{}")
out["limits_clean"] = mod.output_problems(results)
(results / "weights.pt").write_bytes(b"x")
(results / "big.bin").write_bytes(b"\0" * mod.FILE_LIMIT_BYTES)
out["limits"] = mod.output_problems(results)
out["limit_bytes"] = mod.FILE_LIMIT_BYTES
print(json.dumps(mod.base.clean(out)))
"""


def test_v11_b1_1_checkpoint_sha256_pins_fail_closed(tmp_path):
    spec_pins = {0: "97b3d34dac5c7877afc5f9c0ff2d2b2cff10128100f9901c9c07b572ffb51ab9",
                 1: "b61266d2b660347ed5aa91e8802a029c224c2523ddd862c1d9f5f63282108626",
                 2: "8c75a3aa25937387408465906b5a379056e04f5c360b14bf715ef01d19190175",
                 3: "9e6cf8e2293a2bc8cc7f023789348dd825427d25d183ff7fec2822cd2853953e",
                 4: "9dbb0c761ab4bfbaabf500c5479300f4448936ab797e4ab485d43ff5af645ea1"}
    assert B11.FROZEN_B1_CKPT_SHA256 == spec_pins
    committed = json.loads(B1_5FOLD_SUMMARY.read_text(encoding="utf-8"))
    assert {f["fold"]: f["checkpoint_sha256"] for f in committed["per_fold"]} == spec_pins   # the committed record
    out = _b11_probe(_B11_PROBE_CKPT, tmp_path / "probe") if (tmp_path / "probe").mkdir() is None else None
    assert out["pins"] == {str(k): v for k, v in spec_pins.items()}
    assert "SHA-256" in out["unpinned"] and "fold 0" in out["unpinned"] and "refused" in out["unpinned"]
    assert out["ok"] == [[0, 1, 2, 3, 4], ["a", "a", "b", "b", "b"], True]
    assert "fold 3" in out["tampered"] and "SHA-256" in out["tampered"] and out["restored"] is None
    assert "[4]" in out["missing"] and "none is retrained" in out["missing"]
    assert "fold 4" in out["duplicate_tampered"] and out["duplicate_identical"] is None
    assert "not a regular file" in out["link"] and "not a folder" in out["no_folder"]
    assert "[0, 1, 2, 3, 4]" in out["nothing"] and out["untouched"] is True
    assert out["helper"] == [None, True, True, True, True]
    assert out["prior"][:3] == [["B1_stage1_only", "B1_two_stage_dp"], ["B1_stage1_only", "B1_two_stage_dp"], 64]
    assert out["prior"][3] == pytest.approx(0.7343632809010643) and out["prior"][4] == "FAIL"
    assert "other checkpoints" in out["prior_altered"] and "missing" in out["prior_absent"]
    assert out["limits_clean"] == [] and out["limit_bytes"] == 10_485_760
    assert len(out["limits"]) == 2 and any("weight file" in p for p in out["limits"])
    assert any("big.bin" in p and "10485760" in p for p in out["limits"])

    # The command line refuses altered or missing checkpoints before it creates or reads anything else.
    weights = tmp_path / "weights"
    weights.mkdir()
    for k in range(5):
        (weights / f"b1_fold_{k}.pt").write_bytes(b"not the pinned weights %d" % k)
    target = tmp_path / "results"
    cli = [sys.executable, str(B11_SCRIPT), "--cache-dir", str(tmp_path / "no_cache"), "--out", str(target),
           "--data-root", str(tmp_path / "no_data"), "--allow-cpu", "--workers", "1", "--ckpt-dirs"]
    tampered = subprocess.run(cli + [str(weights)], capture_output=True, text=True, timeout=300, cwd=REPO,
                              env=_child_env())
    assert tampered.returncode == 2 and "REFUSED" in tampered.stderr and "SHA-256" in tampered.stderr
    (weights / "b1_fold_2.pt").unlink()
    missing = subprocess.run(cli + [str(weights)], capture_output=True, text=True, timeout=300, cwd=REPO,
                             env=_child_env())
    assert missing.returncode == 2 and "REFUSED" in missing.stderr and "[2]" in missing.stderr
    assert not target.exists() and not (tmp_path / "no_cache").exists() and not (tmp_path / "no_data").exists()
    assert sorted(p.name for p in weights.iterdir()) == [f"b1_fold_{k}.pt" for k in (0, 1, 3, 4)]


# ---------------------------------------------------------------- 2. annotation-perturbation invariance

_B11_PROBE_INVARIANCE = _B11_PROBE_HEAD + _B11_SCENE_SRC + r"""
tile, prob, centre = b11_scene()
size = tile.shape[0]
t = np.linspace(0.0, 2.0 * np.pi, 900, endpoint=False)

def ring(r):
    return np.column_stack([centre[0] + 1.25 * r * np.cos(t), centre[1] + r * np.sin(t)])

normal = np.column_stack([np.cos(t) / 1.25, np.sin(t)])
normal /= np.hypot(*normal.T)[:, None]
truth = {"cells": [{"cell": "c0", "OM": ring(120.0), "IM": ring(108.0), "normal": normal}], "quads": [[0, 0]],
         "annotated_xy": np.vstack([ring(120.0), ring(108.0)])}
shuffled = np.random.default_rng(11)
scrambled = {"cells": [{"cell": "zz", "OM": shuffled.uniform(0, size, (500, 2)),
                        "IM": shuffled.uniform(0, size, (500, 2)), "normal": normal[:500][::-1]}],
             "quads": [[1, 1], [0, 1]], "annotated_xy": shuffled.uniform(0, size, (800, 2))}
empty = {"cells": [], "quads": [], "annotated_xy": []}
probs = {"Tile_A": {k: v.astype(np.float16) for k, v in prob.items()}}
selected = {arm: {"t_int": 0.5, "t_bnd": 0.3} for arm in B.ARMS}

def data_for(ref):
    data = GEO.MapData.__new__(GEO.MapData)
    data.map, data.media = tune_a, "r2a"
    data.refs = {"tiles": ["Tile_A"], "annotated": ["Tile_A"], "arcs": [], "refs": {"Tile_A": ref}}
    data.feats, data.native = None, tile[None].astype(np.float16)
    data.native_verified = True                 # synthetic in-memory planes: there is no disk stack to authenticate
    return data

def flatten(value, into):
    if isinstance(value, dict):
        for key in sorted(value, key=str):
            flatten(value[key], into)
    elif isinstance(value, (list, tuple)):
        for item in value:
            flatten(item, into)
    elif value is None or isinstance(value, str):
        into.append(np.array([float(len(value or ""))]))
    else:
        into.append(np.asarray(value, np.float64).ravel())
    return into

def run(ref):
    data = data_for(ref)
    contours, snaps, counts = mod.evaluate_map(data, probs, selected, None, tmp, None)
    native = np.asarray(data.native[0], np.float32)
    combos = [(arm, 0.5, 0.3) for arm in B.ARMS]
    every = mod.compute_tile(native, probs["Tile_A"], combos, B.ARMS)
    arm_snaps = {arm: every[(arm, 0.5, 0.3)]["snaps"] for arm in B.ARMS}
    morph = {arm: GEO.autonomous_morphometry_tile(data.native[0], arm_snaps[arm]) for arm in B.ARMS}
    store = {"tiles": []}
    GEO.collect_tile_outputs(store, 0, data, contours[B.PRIMARY_ARM], snaps, "r2a")
    arrays, index = GEO.pack_contours(store, 0.125)
    bags = {arm: GEO.add_to_bag(GEO.new_bag(), data, contours[arm]) for arm in B.ARMS}
    parts = {"contours": contours, "primary_snaps": snaps, "counts": counts, "snaps": arm_snaps,
             "morphometry": morph, "stored_morphometry": [t["morph"] for t in store["tiles"]], "arrays": arrays,
             "stratum": GEO._morph_stratum(store["tiles"])}
    info = {"paired_runs": {arm: len(arm_snaps[arm]) for arm in B.ARMS},
            "lines": {arm: [len(contours[arm]["Tile_A"][mem]) for mem in ("OM", "IM")] for arm in B.ARMS},
            "segments": {arm: sum(len(r["segments"]) for r in morph[arm]) for arm in B.ARMS},
            "statuses": {arm: sorted({r["status"] for r in morph[arm]}) for arm in B.ARMS},
            "d_peri_px": {arm: [r["d_peri_median_nm"] / GEO.M.PIXEL_NM for r in morph[arm]] for arm in B.ARMS},
            "official_bf1": {arm: GEO.official_bf1(bags[arm]) for arm in B.ARMS},
            "strict_n_ref": sum(c["strict_n_ref"] for c in bags[B.PRIMARY_ARM]["strict"])}
    return {k: np.concatenate(flatten(v, [np.zeros(1)])) for k, v in parts.items()}, info

def max_diff(a, b):
    # Largest absolute difference; an undefined value (NaN) must be undefined on both sides, else the result is
    # infinite (written as null) and the comparison fails.
    if a.shape != b.shape:
        return None
    both = np.isnan(a) & np.isnan(b)
    diff = np.where(both, 0.0, np.abs(a - b))
    return float(np.where(np.isnan(diff), np.inf, diff).max())

base_parts, out["base"] = run(truth)
out["n_values"] = {k: int(v.size) for k, v in base_parts.items()}
out["diff"] = {}
for label, ref in (("scrambled", scrambled), ("empty", empty), ("repeat", truth)):
    parts, out[label] = run(ref)
    out["diff"][label] = {k: max_diff(parts[k], base_parts[k]) for k in base_parts}
grids, chosen = mod.select_thresholds([data_for(truth)], [probs], None, tmp, None)
out["grid_sizes"] = {arm: len(grids[arm]) for arm in B.ARMS}
out["grid_t_bnd"] = {arm: sorted({g["t_bnd"] for g in grids[arm]}) for arm in B.ARMS}
out["chosen"] = {arm: [chosen[arm]["t_int"] in B.T_INT_GRID, chosen[arm]["t_bnd"] in B.T_BND_GRIDS[arm],
                       chosen[arm]["selected_on"]] for arm in B.ARMS}
out["chosen_is_best"] = all(chosen[arm]["early_stop_bf1_5px"] == max(g["early_stop_bf1_5px"] for g in grids[arm])
                            for arm in B.ARMS)
import inspect
out["signatures"] = {name: list(inspect.signature(getattr(B, name)).parameters)[:4]
                     for name in ("snap_b1_1_a", "snap_b1_1_b", "snap_b1_1_c")}
out["torch_loaded"] = "torch" in sys.modules
print(json.dumps(mod.base.clean(out)))
"""


def test_v11_b1_1_annotation_perturbation_invariance_all_arms(tmp_path):
    """The three B1.1 arms and the autonomous M23 morphometry are functions of the pixels and the Stage-1 maps
    only: scrambling or deleting the annotations changes no output bit, while the score against them does."""
    out = _b11_probe(_B11_PROBE_INVARIANCE, tmp_path)
    base, arms = out["base"], list(B11.ARMS)
    keys = {"contours", "primary_snaps", "counts", "snaps", "morphometry", "stored_morphometry", "arrays", "stratum"}
    for arm in arms:
        assert base["paired_runs"][arm] >= 1 and base["segments"][arm] >= 2 and base["statuses"][arm] == ["MEASURED"]
        assert base["lines"][arm][0] >= 2 and base["lines"][arm][1] >= 1            # the cell and the OM-only fringe
        assert all(abs(d - 12.0) < 3.0 for d in base["d_peri_px"][arm])            # the fringes are 12 px apart
    for label in ("scrambled", "empty", "repeat"):
        assert set(out["diff"][label]) == keys
        for key, value in out["diff"][label].items():
            assert value == 0.0, (label, key, value)                               # bit-identical: max abs diff 0.0
        for key in ("paired_runs", "lines", "segments", "statuses", "d_peri_px"):
            assert out[label][key] == base[key], (label, key)
    assert min(out["n_values"].values()) > 1 and out["n_values"]["contours"] > 10_000
    for arm in arms:                                    # the perturbation is real: only the evaluation moves
        assert base["official_bf1"][arm] > 0.5 and out["repeat"]["official_bf1"][arm] == base["official_bf1"][arm]
        assert out["scrambled"]["official_bf1"][arm] < 0.2
    assert out["empty"]["strict_n_ref"] == 0 < base["strict_n_ref"]
    # Each arm is selected on its own grid; only B1.1-C sees thresholds above 0.40.
    assert out["grid_sizes"] == {"B1.1-A": 12, "B1.1-B": 12, "B1.1-C": 21}
    assert out["grid_t_bnd"]["B1.1-A"] == out["grid_t_bnd"]["B1.1-B"] == [0.25, 0.30, 0.35, 0.40]
    assert out["grid_t_bnd"]["B1.1-C"] == [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55]
    assert all(v == [True, True, "early_stop only"] for v in out["chosen"].values()) and out["chosen_is_best"]
    assert all(v == ["tile_1x", "prob_4x", "t_int", "t_bnd"] for v in out["signatures"].values())
    assert out["torch_loaded"] is False


# ---------------------------------------------------------------- 3. B1.1-A: evidence-gated IM and Stage-1 union


def test_v11_b1_1_a_never_emits_unsupported_im_and_unions_stage1():
    tile, prob, centre = b11_scene()
    stage1 = B11.stage1_contours(prob, 0.5, 0.3)
    assert len(stage1["OM"]) >= 2 and len(stage1["IM"]) >= 1
    # The committed Stage 2 invents an IM 14 px inside the OM-only fringe (y = 500, interior below).
    old = _b11_points(V.snapped_contours(V.snap_autonomous_contours_1x(tile, stage1["OM"], stage1["IM"],
                                                                      prob["om_int"]))["IM"])
    invented = old[(old[:, 1] > 505) & (old[:, 1] < 525) & (old[:, 0] > 100) & (old[:, 0] < 540)]
    assert len(invented) > 300
    result = B11.snap_b1_1_a(tile, prob, 0.5, 0.3)
    om, im = _b11_points(result["contours"]["OM"]), _b11_points(result["contours"]["IM"])
    on_line = om[(np.abs(om[:, 1] - 500.0) < 2.0) & (om[:, 0] > 100) & (om[:, 0] < 540)]
    assert len(on_line) > 300                                      # the OM-only fringe is kept, as OM
    assert len(im) > 500 and float(im[:, 1].max()) < 400.0         # and no IM row exists anywhere near it
    assert float(np.abs(_b11_radius(im, centre) - 108.0).max()) < 4.0
    assert result["counts"]["pieces_om_only"] >= 1 and result["counts"]["pieces_coupled"] >= 1
    assert result["arm"] == "B1.1-A" and "im_fallback" not in B11_MODULE.read_text(encoding="utf-8")
    # The paired runs are exactly the emitted Stage-2 IM rows, row-aligned with their OM, at >= 3 px.
    snaps = result["snaps"]
    assert snaps and all(len(s["OM"]) == len(s["IM"]) == len(s["separation_px"]) >= 24 for s in snaps)
    assert all(float(s["separation_px"].min()) >= 3.0 for s in snaps)
    assert sum(len(s["IM"]) for s in snaps) == result["counts"]["rows_im"] == len(im)
    assert all(set(s) == {"OM", "IM", "separation_px", "source", "closed", "quality"} for s in snaps)

    # Stage-1 IM evidence on the left half of the cell only: OM all around, IM only where Stage 1 supports it,
    # although the native tile shows the IM fringe everywhere.
    tile_h, prob_h, _ = b11_scene(im_half=True)
    half = B11.snap_b1_1_a(tile_h, prob_h, 0.5, 0.3)
    om_h, im_h = _b11_points(half["contours"]["OM"]), _b11_points(half["contours"]["IM"])
    assert (om_h[:, 0] > centre[0] + 100).sum() > 100 and (om_h[:, 0] < centre[0] - 100).sum() > 100
    assert len(im_h) > 250 and float(im_h[:, 0].max()) < centre[0] + 20.0          # 12 rows of dilation, no more
    assert half["counts"]["rows_im_unsupported"] > 200
    assert all(float(s["IM"][:, 0].max()) < centre[0] + 20.0 for s in half["snaps"])
    stage1_h = B11.stage1_contours(prob_h, 0.5, 0.3)
    old_h = _b11_points(V.snapped_contours(V.snap_autonomous_contours_1x(tile_h, stage1_h["OM"], stage1_h["IM"],
                                                                        prob_h["om_int"]))["IM"])
    assert (old_h[:, 0] > centre[0] + 100).sum() > 100             # the committed Stage 2 emits it unsupported

    # union_stage1_contours: short Stage-1 OM lines and unattached Stage-1 IM lines survive Stage 2.
    def line(x0, x1, y):
        return np.column_stack([np.arange(float(x0), float(x1)), np.full(int(x1 - x0), float(y))])

    long_om, short_om, tiny_om, edge_om = line(100, 200, 50), line(300, 328, 80), line(300, 310, 120), line(0, 28, 90)
    s2_om, s2_im = [long_om + [0.0, 1.0]], [line(100, 200, 62)]
    attached, far, mixed = line(100, 200, 64), line(400, 460, 300), line(100, 261, 62)
    union = B11.union_stage1_contours({"OM": [long_om, short_om, tiny_om, edge_om], "IM": [attached, far, mixed]},
                                      s2_om, s2_im, tile_shape=(512, 512))
    assert len(union["OM"]) == 2 and np.array_equal(union["OM"][0], s2_om[0])
    assert np.array_equal(union["OM"][1], short_om)                # 28 rows: below 32, at least 24
    assert len(union["IM"]) == 3 and np.array_equal(union["IM"][0], s2_im[0]) and np.array_equal(union["IM"][1], far)
    tail = union["IM"][2]
    assert float(tail[:, 0].min()) == 206.0 and float(tail[:, 0].max()) == 260.0   # further than 6 px only
    covered = B11.union_stage1_contours({"OM": [], "IM": [far]}, [], [], im_lines_for_morph=[far + [0.0, 2.0]],
                                        tile_shape=(512, 512))
    assert covered == {"OM": [], "IM": []}
    assert B11.union_stage1_contours({"OM": [], "IM": []}, [], []) == {"OM": [], "IM": []}
    # Through the arm itself: a short Stage-1 OM line and a Stage-1 IM line far from every OM are both preserved.
    lone_om, lone_im = line(40, 68, 40), line(270, 331, 250)
    injected = {"OM": list(stage1["OM"]) + [lone_om], "IM": list(stage1["IM"]) + [lone_im]}
    kept = B11.snap_b1_1_a(tile, prob, 0.5, 0.3, stage1=injected)["contours"]
    assert any(np.array_equal(c, lone_om) for c in kept["OM"]) and any(np.array_equal(c, lone_im) for c in kept["IM"])
    assert len(_b11_points(kept["IM"])) == len(im) + len(lone_im)


# ---------------------------------------------------------------- 4. B1.1-B: orientation split and anchored DP


def test_v11_b1_1_b_orientation_split_and_probability_anchored_dp():
    # A straight contour whose interior side flips: below it for x < 200, above it for x > 300, undefined between.
    y4, x4 = np.mgrid[0:128, 0:128]
    x1, y1 = 4.0 * x4 + 1.5, 4.0 * y4 + 1.5
    om_int = np.where(x1 < 200, y1 > 200, np.where(x1 > 300, y1 < 200, False)).astype(np.float32)
    om_int[(x1 >= 200) & (x1 <= 300)] = 0.5
    xy = np.column_stack([np.arange(50.0, 451.0), np.full(401, 200.0)])
    up = np.column_stack([np.zeros(401), -np.ones(401)])
    pieces = B11.orient_and_split_contour(xy, up, om_int, False)
    assert len(pieces) == 2 and [p["sign"] for p in pieces] == [1.0, -1.0] and not any(p["closed"] for p in pieces)
    first, second = pieces
    assert first["rows"][0] == 0 and first["rows"][-1] < 175 and second["rows"][0] > 225 and second["rows"][-1] == 400
    assert np.array_equal(first["normal"], up[first["rows"]]) and np.array_equal(second["normal"], -up[second["rows"]])
    assert 60 < 401 - len(first["rows"]) - len(second["rows"]) < 140          # the undefined stretch is dropped
    for piece in pieces:                                                       # every kept normal points outward
        margin = B11.interior_margin(piece["xy"], piece["normal"], om_int)
        assert float(np.mean(margin > 0)) > 0.9 and piece["orientation"] > 0.5 and len(piece["xy"]) >= 24
    assert B11.orient_and_split_contour(xy, up, np.full((128, 128), 0.5, np.float32), False) == []
    assert B11.orient_and_split_contour(xy[:0], up[:0], om_int, False) == []
    # A closed ring with one consistent side stays closed, whichever way its normals came in.
    tile, prob, centre = b11_scene()
    ring = geometry.resample_closed(np.column_stack([centre[0] + 150.0 * np.cos(np.linspace(0, 2 * np.pi, 720, False)),
                                                     centre[1] + 120.0 * np.sin(np.linspace(0, 2 * np.pi, 720, False))]))
    outward = geometry.outward_normals(ring, True)
    for given, sign in ((outward, 1.0), (-outward, -1.0)):
        whole = B11.orient_and_split_contour(ring, given, prob["om_int"], True)
        assert len(whole) == 1 and whole[0]["closed"] is True and whole[0]["sign"] == sign
        assert np.allclose(whole[0]["normal"], outward) and len(whole[0]["rows"]) == len(ring)
    # Interior evidence on the right half only: one open piece that runs through the seam (row 0) without a jump.
    right_only = prob["om_int"] * (x1_of(prob["om_int"]) > centre[0])
    part = B11.orient_and_split_contour(ring, outward, right_only, True)
    assert len(part) == 1 and part[0]["closed"] is False and 24 <= len(part[0]["rows"]) < len(ring)
    assert {0, len(ring) - 1} <= set(part[0]["rows"].tolist())
    assert float(np.hypot(*np.diff(part[0]["xy"], axis=0).T).max()) < 1.5 and float(part[0]["xy"][:, 0].min()) > 270

    # dp_cut_ribbon_prob_anchored: |offset| <= 4, the 3 px separation floor, coupling and the anchor.
    rng = np.random.default_rng(5)
    n, width = 160, 49
    u = np.arange(width) - 24.0

    def ribbon(column):
        return rng.normal(0.0, 0.3, (n, width)) - 2.0 * np.exp(-(u - column) ** 2 / 4.5)[None, :]

    def anchor(column, sigma=3.6):
        return np.tile(np.exp(-(u - column) ** 2 / (2.0 * sigma ** 2)), (n, 1))

    dp = B11.dp_cut_ribbon_prob_anchored
    single = dp(ribbon(3), anchor(3))
    assert single["partner_offset"] is None and float(np.median(single["offset"])) == 3.0
    assert int(np.abs(single["offset"]).max()) <= 4 and int(np.abs(np.diff(single["offset"])).max()) <= 1
    far = dp(ribbon(9), anchor(9))                                   # a fringe 9 px away is out of reach
    assert int(np.abs(far["offset"]).max()) <= 4 and far["quality"]["max_abs_offset"] <= 4
    assert far["quality"]["search_half"] == 4 == B11.SEARCH_HALF_B and B11.IM_CLAMP_B == B11.IM_SEARCH == (-26.0, -3.0)
    pair = dp(ribbon(2), anchor(2), partner=ribbon(-2), partner_anchor=anchor(-2), separation=np.full(n, 12.0))
    assert float(np.median(pair["offset"])) == 2.0 and float(np.median(pair["partner_offset"])) == -2.0
    assert max(int(np.abs(pair["offset"]).max()), int(np.abs(pair["partner_offset"]).max())) <= 4
    assert pair["quality"]["min_separation_px"] >= 12.0
    tight = dp(ribbon(-3), anchor(-3), partner=ribbon(3), partner_anchor=anchor(3), separation=np.full(n, 5.0))
    distance = 5.0 + tight["offset"] - tight["partner_offset"]      # both fringes pull the paths together
    assert float(distance.min()) >= 3.0 and tight["quality"]["min_separation_px"] == float(distance.min())
    assert max(int(np.abs(tight["offset"]).max()), int(np.abs(tight["partner_offset"]).max())) <= 4
    # Coupling: a featureless partner follows the common shift of the primary membrane.
    blank = np.zeros((n, width))
    follow = dp(ribbon(3), anchor(3), partner=blank, partner_anchor=blank, separation=np.full(n, 12.0))
    assert np.array_equal(follow["partner_offset"], follow["offset"]) and float(np.median(follow["offset"])) == 3.0
    # The anchor is part of the cost: without weight the path follows the native fringe, with weight the ridge
    # of the Stage-1 probability.
    image = ribbon(3)
    assert float(np.median(dp(image, anchor(-4, 1.0), anchor_weight=0.0)["offset"])) == 3.0
    assert float(np.median(dp(image, anchor(-4, 1.0), anchor_weight=50.0)["offset"])) == -4.0
    closed = dp(ribbon(1), anchor(1), closed=True)
    assert len(closed["offset"]) == n and float(np.median(closed["offset"])) == 1.0
    for bad in (lambda: dp(ribbon(0), anchor(0)[:, :-2]), lambda: dp(ribbon(0)[:, :-1], anchor(0)[:, :-1]),
                lambda: dp(ribbon(0), anchor(0), search_half=30),
                lambda: dp(ribbon(0), anchor(0), partner=ribbon(0), partner_anchor=anchor(0))):
        with pytest.raises(ValueError):
            bad()

    # The arm: every paired run stays within +/- 4 px of its prior and at >= 3 px; the OM-only fringe gets no IM.
    result = B11.snap_b1_1_b(tile, prob, 0.5, 0.3)
    assert result["arm"] == "B1.1-B" and result["snaps"]
    for snap in result["snaps"]:
        assert snap["quality"]["max_abs_offset"] <= 4 and snap["quality"]["search_half"] == 4
        assert snap["quality"]["prob_anchored"] is True and float(snap["separation_px"].min()) >= 3.0
    om, im = _b11_points(result["contours"]["OM"]), _b11_points(result["contours"]["IM"])
    assert ((np.abs(om[:, 1] - 500.0) < 2.0) & (om[:, 0] > 100) & (om[:, 0] < 540)).sum() > 300
    assert float(im[:, 1].max()) < 400.0 and result["counts"]["pieces_om_only"] >= 1
    cell_om = om[om[:, 1] < 400.0]
    assert float(np.median(np.abs(_b11_radius(cell_om, centre) - 120.0))) < 1.5
    assert float(np.median(np.abs(_b11_radius(im, centre) - 108.0))) < 1.5


def x1_of(map_4x):
    """Native x coordinate of every pixel of a 4x map."""
    return 4.0 * np.mgrid[0:map_4x.shape[0], 0:map_4x.shape[1]][1] + 1.5


# ---------------------------------------------------------------- 5. B1.1-C: sub-pixel ridge, support filter, grid


def test_v11_b1_1_c_subpixel_ridge_support_filter_and_extended_grid():
    assert B11.T_INT_GRID == (0.40, 0.50, 0.60) == V.T_INT_GRID
    assert B11.T_BND_GRID_FROZEN == (0.25, 0.30, 0.35, 0.40) == V.T_BND_GRID
    assert B11.T_BND_GRID_B1_1 == (0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55)
    assert B11.ARMS == ("B1.1-A", "B1.1-B", "B1.1-C") and B11.PRIMARY_ARM == "B1.1-C"
    assert B11.T_BND_GRIDS == {"B1.1-A": B11.T_BND_GRID_FROZEN, "B1.1-B": B11.T_BND_GRID_FROZEN,
                               "B1.1-C": B11.T_BND_GRID_B1_1}
    grid = B11.threshold_grid("B1.1-C")
    assert len(grid) == 21 and len(B11.threshold_grid("B1.1-A")) == len(B11.threshold_grid("B1.1-B")) == 12
    assert max(tb for _, tb in grid) == 0.55 and max(tb for _, tb in B11.threshold_grid("B1.1-B")) == 0.40
    with pytest.raises(ValueError):
        B11.contours_and_snaps_b1_1("B1.1-D", np.zeros((64, 64), np.float32), {}, 0.5, 0.3)

    # refine_contours_subpixel_4x: a circular probability ridge of radius 120 px (sigma 0.9 px at 4x).
    size, centre = 512, np.array([256.0, 250.0])
    y4, x4 = np.mgrid[0:size // 4, 0:size // 4]
    radius = np.hypot(4.0 * x4 + 1.5 - centre[0], 4.0 * y4 + 1.5 - centre[1])
    ridge = np.exp(-((radius - 120.0) / 4.0) ** 2 / (2.0 * 0.9 ** 2)).astype(np.float32)
    t = np.linspace(0.4, 2.6, 700)

    def arc(r):
        return geometry.resample_open(np.column_stack([centre[0] + r * np.cos(t), centre[1] + r * np.sin(t)]))

    def error(points):
        return np.abs(np.hypot(points[:, 0] - centre[0], points[:, 1] - centre[1]) - 120.0)

    for start, bound in ((121.0, 0.3), (119.0, 0.3), (122.0, 1.0), (120.0, 0.3)):
        contour = arc(start)
        before = contour.copy()
        refined = B11.refine_contours_subpixel_4x([contour], ridge)
        assert len(refined) == 1 and np.array_equal(contour, before)             # the input is not modified
        assert float(np.median(error(refined[0]))) < bound, start
        assert float(np.median(error(refined[0]))) <= float(np.median(error(contour))) + 0.05
        moved = cKDTree(contour).query(refined[0])[0]
        assert float(moved.max()) <= 4.0 * B11.SUBPIXEL_MAX_SHIFT_4X + 0.5        # at most 0.75 px at 4x
        assert abs(float(np.hypot(*np.diff(refined[0], axis=0).T).mean()) - 1.0) < 0.05
        assert abs(len(refined[0]) - len(contour)) <= 8                             # the arc length follows the radius
    assert float(np.median(error(B11.refine_contours_subpixel_4x([arc(122.0)], ridge)[0]))) < 0.5 * 2.0
    # No probability gradient: nothing moves. Rows within 6 px of the tile edge are cut, the order is kept.
    flat = np.zeros_like(ridge)
    straight = np.column_stack([np.arange(100.0, 300.0), np.full(200, 77.25)])
    slanted = np.column_stack([np.linspace(20.0, 220.0, 260), np.linspace(1.0, 60.0, 260)])
    still = B11.refine_contours_subpixel_4x([straight, slanted], flat)
    assert len(still) == 2 and np.allclose(still[0], straight, atol=1e-6)
    assert float(still[1].min()) >= 6.0 and 100 < len(still[1]) < len(geometry.resample_open(slanted))
    both = B11.refine_contours_subpixel_4x([arc(121.0), straight], ridge)
    assert len(both) == 2 and abs(float(both[1][:, 1].mean()) - 77.25) < 1e-6
    assert B11.refine_contours_subpixel_4x([], ridge) == []

    # filter_om_by_support: interior margin or an inward IM partner.
    line = np.column_stack([np.arange(100.0, 300.0), np.full(200, 200.0)])
    up = np.column_stack([np.zeros(200), -np.ones(200)])
    step = (4.0 * y4 + 1.5 > 200.0).astype(np.float32)
    assert B11.filter_om_by_support(line, up, step, 0.0) is True
    assert B11.filter_om_by_support(line, up, flat, 0.0) is False
    assert B11.filter_om_by_support(line, up, flat, 0.02) is True
    assert B11.filter_om_by_support(line, up, 0.07 * step, 0.0) is False
    assert B11.filter_om_by_support(line, up, 0.07 * step, 0.0, ori_min=0.05) is True
    assert B11.filter_om_by_support(line[:0], up[:0], step, 0.0) is False
    partner = line + [0.0, 12.0]                                    # 12 px on the interior side of the line
    kept = B11.supported_om_contours([line, line + [0.0, 150.0]], [], step)
    assert len(kept) == 1 and np.array_equal(kept[0], line)         # the second line has no interior margin
    assert len(B11.supported_om_contours([line], [partner], flat)) == 0      # no side is defined: no inward ray
    assert len(B11.supported_om_contours([line], [partner], 0.07 * step)) == 1   # weak margin, but an IM partner
    assert len(B11.supported_om_contours([line], [line - [0.0, 12.0]], 0.07 * step)) == 0   # IM on the outer side

    # The arm. An OM fringe with a weak interior margin (0.07) and no IM passes B1.1-B and is rejected by B1.1-C;
    # with a clear margin B1.1-C keeps it.
    rng = np.random.default_rng(8)
    yy = np.mgrid[0:size, 0:size][0]
    fringe = (rng.normal(0.0, 0.25, (size, size)) - 2.0 * np.exp(-(yy - 200.0) ** 2 / 4.5)).astype(np.float32)
    om_bnd = np.exp(-((4.0 * y4 + 1.5 - 200.0) / 4.0) ** 2 / (2.0 * 0.9 ** 2)).astype(np.float32)
    weak = {"om_int": 0.07 * step, "om_bnd": om_bnd, "im_bnd": flat}
    injected = {"OM": [line + [0.0, 1.0]], "IM": []}
    passed = B11.snap_b1_1_b(fringe, weak, 0.5, 0.3, stage1=injected)
    assert passed["counts"]["rows_om"] > 150 and passed["contours"]["IM"] == [] and passed["snaps"] == []
    rejected = B11.snap_b1_1_c(fringe, weak, 0.5, 0.3, stage1=injected)
    assert rejected["counts"]["pieces_rejected"] == 1 and rejected["contours"] == {"OM": [], "IM": []}
    clear = B11.snap_b1_1_c(fringe, dict(weak, om_int=step), 0.5, 0.3, stage1=injected)
    assert clear["counts"]["pieces_rejected"] == 0 and clear["counts"]["rows_om"] > 150
    assert float(np.median(np.abs(_b11_points(clear["contours"]["OM"])[:, 1] - 200.0))) < 1.0
    # On the full scene: an unsupported short Stage-1 OM line survives B1.1-B (union) and is rejected by B1.1-C,
    # which still snaps the cell, keeps the OM-only fringe as OM and invents no IM for it.
    tile, prob, cell = b11_scene()
    stage1 = B11.stage1_contours(prob, 0.5, 0.3)
    noise = np.column_stack([np.arange(40.0, 68.0), np.full(28, 40.0)])
    extra = {"OM": list(stage1["OM"]) + [noise], "IM": list(stage1["IM"])}
    in_b = _b11_points(B11.snap_b1_1_b(tile, prob, 0.5, 0.3, stage1=extra)["contours"]["OM"])
    result = B11.snap_b1_1_c(tile, prob, 0.5, 0.3, stage1=extra)
    om, im = _b11_points(result["contours"]["OM"]), _b11_points(result["contours"]["IM"])
    assert (in_b[:, 1] < 60.0).sum() == 28 and (om[:, 1] < 60.0).sum() == 0
    assert result["counts"]["short_om_rejected"] == 1 and result["arm"] == "B1.1-C"
    assert ((np.abs(om[:, 1] - 500.0) < 2.0) & (om[:, 0] > 100) & (om[:, 0] < 540)).sum() > 300
    assert len(im) > 500 and float(im[:, 1].max()) < 400.0
    assert float(np.median(np.abs(_b11_radius(om[om[:, 1] < 400.0], cell) - 120.0))) < 1.5
    assert all(s["quality"]["max_abs_offset"] <= 4 and float(s["separation_px"].min()) >= 3.0
               for s in result["snaps"])
    contours, snaps = B11.contours_and_snaps_b1_1("B1.1-C", tile, prob, 0.5, 0.3, stage1=extra)
    assert all(np.array_equal(a, b) for a, b in zip(contours["OM"], result["contours"]["OM"]))
    assert len(snaps) == len(result["snaps"]) and len(contours["IM"]) == len(result["contours"]["IM"])


# ---------------------------------------------------------------- 5b. role-scoped cache hashing, audit addenda

_B11_PROBE_ROLES = _B11_PROBE_HEAD + r"""
import numpy as np
from types import SimpleNamespace
V = mod.V
tune = sorted(GEO.S.TUNE_IDS)
roles = V.fold_roles_v11(0)
root = tmp / "cache_root"
cache, local, sub = root / GEO.CACHE_SUBDIR, root / GEO.LOCAL_SUBDIR, GEO.CACHE_SUBDIR
cache.mkdir(parents=True)
local.mkdir()
cache_text, real_sha, events = str(cache), GEO.base.sha256_file, []
for m in tune:                                          # a real, tiny cache of all ten tune SearchMaps
    np.save(cache / f"feats_4x_{m}.npy", np.zeros((1, 2, 8, 8), np.float16))
    np.savez_compressed(cache / f"sup_4x_{m}.npz", **{k: np.zeros((1, 8, 8), np.uint8) for k in V.SUP_KEYS})
    (cache / f"refs_1x_{m}.json").write_text(json.dumps({
        "map": m, "tiles": ["Tile_0"], "annotated": ["Tile_0"], "arcs": [], "media": "r2a", "defocus_um": -5.0,
        "refs": {"Tile_0": {"cells": [], "quads": []}}}))
    np.save(local / f"tiles_1x_{m}.npy", np.zeros((1, 8, 8), np.float16))
(cache / "cache_manifest.json").write_text(json.dumps({
    "maps": tune, "forbidden_maps": [], "media": {m: "r2a" for m in tune}, "max_tiles_per_map": None}))
names = sorted(p.name for p in cache.iterdir())
(cache / "allowlist_manifest.json").write_text(json.dumps({
    "allowed_maps": tune, "members": [f"{sub}/{n}" for n in names + ["allowlist_manifest.json"]],
    "files_sha256": {f"{sub}/{n}": real_sha(cache / n) for n in names}}))
# The local native stacks are authenticated against their own manifest, which lives in the local folder only.
native_rows = [{"map": m, "tiles": ["Tile_0"], "annotated": ["Tile_0"]} for m in tune]
GEO.write_native_manifest(local, cache, native_rows, split_sha="0" * 64,
                          cache_manifest_sha=real_sha(cache / "cache_manifest.json"))

def spy_sha(path, *args, **kwargs):
    if Path(path).parent == cache:
        events.append(["hash", Path(path).name])
    elif Path(path).parent == local:
        events.append(["native_hash", Path(path).name])
    return real_sha(path, *args, **kwargs)

def audit(event, args):
    if event != "open" or not args:
        return
    try:
        name = os.fspath(args[0])
    except TypeError:
        return
    if isinstance(name, str) and os.path.dirname(name) == cache_text:
        events.append(["file", os.path.basename(name)])

class SpyMapData(GEO.MapData):
    def __init__(self, cache, local, m):
        events.append(["open", m])
        super().__init__(cache, local, m)

def fake_select(early, probs, limit, local, pool=None):
    events.append(["select_start", [d.map for d in early]])
    picked = {arm: {"t_int": 0.5, "t_bnd": 0.3} for arm in B.ARMS}
    events.append(["select_done", None])
    return {arm: [] for arm in B.ARMS}, picked

def fake_evaluate(data, probs, selected, limit, local, pool=None):
    events.append(["evaluate", data.map])
    return {arm: {} for arm in B.ARMS}, {}, {arm: {} for arm in B.ARMS}

# The cache checks and MapData are the real ones; the network, Stage 2, the scoring and the writers are stand-ins.
pooled = {"BF1_5px": 0.0, "precision_5px": 0.0, "border_closures": 0, "ordering_error": 0.0}
GEO.base.sha256_file = spy_sha
sys.addaudithook(audit)
GEO.MapData = SpyMapData
GEO.load_reused_checkpoint = lambda path, k, roles, split_tune=None: (None, {"epoch": 3})
GEO.predict_map = lambda model, data, *a: events.append(["predict", data.map]) or {}
mod.select_thresholds = fake_select
mod.evaluate_map = fake_evaluate
GEO.add_to_bag = lambda bag, *a, **k: bag
GEO.collect_tile_outputs = lambda *a, **k: None
GEO.score_autonomous_arm = lambda bag, media=None: {"pooled": dict(pooled)}
GEO.s0_baseline = lambda args, maps: {}
GEO.promotion_gate_5fold = lambda *a, **k: {"status": "STAND_IN", "passed": False}
GEO.write_contours = lambda out, store, per_fold: {}
GEO.summarise_autonomous_morphometry = lambda *a, **k: {"status": "STAND_IN"}
mod.relabel_contour_index = lambda out: None
mod.comparison_rows = lambda summary: []
weights = tmp / "weights"
weights.mkdir()
(weights / "b1_fold_0.pt").write_bytes(b"stand-in weights")
paths = {0: weights / "b1_fold_0.pt"}
digests = {0: real_sha(paths[0])}
args = SimpleNamespace(b1_summary=str(repo / "bench" / "results" / "2026-12-17-1-19-v11-b1-5fold" / "b1_summary.json"),
                       max_tiles_per_map=None, folds="0", tta=1, s0_summary="none.json")
results = tmp / "results"
results.mkdir()

def attempt(tamper=None, mutate=None):
    restore = None
    if tamper:
        path = cache / tamper
        raw = path.read_bytes()
        path.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))         # same size, one byte changed
        restore = lambda: path.write_bytes(raw)
    if mutate:
        restore = mutate()
    del events[:]
    message, selected = None, None
    try:
        summary = mod.run_b1_1(args, root, results, "cpu", paths, digests, None)
        selected = sorted(summary["per_fold"][0]["selected"])
    except mod.TS.Refusal as exc:
        message = str(exc)
    seen = [list(e) for e in events]
    if restore:
        restore()
    return {"refusal": message, "events": seen, "selected": selected}

early, held, train = roles["early_stop"][0], roles["eval"], roles["train"]
out = {"roles": roles, "clean": attempt(),
       "eval_refs": attempt(f"refs_1x_{held[1]}.json"), "eval_feats": attempt(f"feats_4x_{held[0]}.npy"),
       "early_feats": attempt(f"feats_4x_{early}.npy"), "train_sup": attempt(f"sup_4x_{train[0]}.npz"),
       "eval_sup": attempt(f"sup_4x_{held[0]}.npz"), "restored": attempt()["refusal"]}
print(json.dumps(mod.base.clean(out)))
"""


def test_v11_b1_1_role_scoped_hashing_and_tamper_refusal(tmp_path):
    """One fold of ``run_b1_1`` on a real synthetic cache: every SHA-256 check and every ``MapData`` open of an
    eval SearchMap comes after ``select_thresholds`` returned, and an altered eval payload refuses the run."""
    out = _b11_probe(_B11_PROBE_ROLES, tmp_path)
    roles = out["roles"]
    early, held, train = roles["early_stop"], roles["eval"], roles["train"]
    manifests = {"cache_manifest.json", "allowlist_manifest.json"}

    def payload(maps):
        return {f"{kind}_{m}.{ext}" for m in maps for kind, ext in (("feats_4x", "npy"), ("refs_1x", "json"))}

    def touches(events, maps):
        return [(i, e) for i, e in enumerate(events) if e[0] in ("file", "hash", "open", "predict", "evaluate")
                and any(m in str(e[1]) for m in maps)]

    clean = out["clean"]
    events = clean["events"]
    assert clean["refusal"] is None and clean["selected"] == sorted(B11.ARMS) and out["restored"] is None
    done = events.index(["select_done", None])
    assert events.index(["select_start", early]) < done
    # Before the selection finished: the manifests and the early_stop features / reference file, nothing else.
    before = [e for e in events[:done] if e[0] in ("file", "hash")]
    assert {e[1] for e in before} == manifests | payload(early)
    # (The receipts of the run also record the digest of the allowlist manifest; no payload byte is involved.)
    assert {e[1] for e in before if e[0] == "hash"} == manifests | payload(early)
    assert [e[1] for e in events[:done] if e[0] == "open"] == early
    # Every hash, file open, MapData open, prediction and evaluation of an eval SearchMap comes after it.
    eval_touches = touches(events, held)
    assert eval_touches and min(i for i, _ in eval_touches) > done
    assert {e[1] for _, e in eval_touches if e[0] == "hash"} == payload(held)
    assert [e[1] for e in events if e[0] == "open"] == early + held
    for m in held:                                      # verified first, then opened, then used
        opened_at = events.index(["open", m])
        hashed = [i for i, e in touches(events, [m]) if e[0] == "hash"]
        assert len(hashed) == 2 and max(hashed) < opened_at < events.index(["predict", m])
    assert events.index(["evaluate", held[0]]) < events.index(["hash", f"feats_4x_{held[1]}.npy"])
    # The native stack of a SearchMap is authenticated when it is opened: after its cache payload was hashed and
    # before it is used; the stack of an eval SearchMap only after the selection, and no train stack at all.
    native = [(i, e[1]) for i, e in enumerate(events) if e[0] == "native_hash"]
    assert [name for _, name in native] == [f"tiles_1x_{m}.npy" for m in early + held]
    assert native[0][0] < events.index(["select_start", early]) and min(i for i, _ in native[1:]) > done
    for (at, _), m in zip(native[1:], held):
        assert events.index(["open", m]) < at < events.index(["predict", m])
    # No supervision file and no train SearchMap is read by this zero-retraining run.
    assert not [e for e in events if e[0] in ("file", "hash") and e[1].startswith("sup_4x_")]
    assert touches(events, train) == []
    # An altered eval reference file: the selection ran, the first eval SearchMap was scored, the second one is
    # refused before it is opened.
    case = out["eval_refs"]
    assert "SHA-256 mismatch" in case["refusal"] and f"refs_1x_{held[1]}.json" in case["refusal"]
    assert ["select_done", None] in case["events"] and ["evaluate", held[0]] in case["events"]
    assert ["open", held[1]] not in case["events"] and ["predict", held[1]] not in case["events"]
    # Altered eval features: detected after the selection, before any eval SearchMap is opened.
    case = out["eval_feats"]
    assert "SHA-256 mismatch" in case["refusal"] and f"feats_4x_{held[0]}.npy" in case["refusal"]
    assert ["select_done", None] in case["events"]
    assert [e[1] for e in case["events"] if e[0] == "open"] == early
    assert case["events"].index(["hash", f"feats_4x_{held[0]}.npy"]) > case["events"].index(["select_done", None])
    # Altered early_stop features: refused before anything is opened or selected.
    case = out["early_feats"]
    assert "SHA-256 mismatch" in case["refusal"] and f"feats_4x_{early[0]}.npy" in case["refusal"]
    assert not [e for e in case["events"] if e[0] in ("open", "predict", "select_start")]
    # Files outside the roles of this run are not read, so their bytes cannot change its result.
    assert out["train_sup"]["refusal"] is None and out["eval_sup"]["refusal"] is None
    # The same order is written into the geometry script for train-b1.
    source = GEOM_SCRIPT.read_text(encoding="utf-8")
    body = source[source.index("def train_b1("):source.index("def b0_decomp(")]
    assert "manifest = load_manifest(cache, verify_hashes=True, verify_maps=[])" in body
    order = [body.index(text) for text in (
        'verify_map_payload_hashes(cache, m, kinds=("feats_4x", "refs_1x"))\n        early = [MapData(',
        'verify_map_payload_hashes(cache, m, kinds=("feats_4x", "sup_4x", "refs_1x"))\n            tiles = [',
        "chosen = max(grid,",
        'verify_map_payload_hashes(cache, m, kinds=("feats_4x", "refs_1x"))\n            data = MapData(')]
    assert order == sorted(order)
    script = B11_SCRIPT.read_text(encoding="utf-8")
    body = script[script.index("def run_b1_1("):script.index("def render_notes(")]
    order = [body.index(text) for text in (
        "GEO.load_manifest(cache, verify_hashes=True, verify_maps=[])",
        'GEO.verify_map_payload_hashes(cache, m, kinds=("feats_4x", "refs_1x"))\n        early = [GEO.MapData(',
        "grids, selected = select_thresholds(early, probs, limit, local, pool)",
        'GEO.verify_map_payload_hashes(cache, m, kinds=("feats_4x", "refs_1x"))\n            data = GEO.MapData(')]
    assert order == sorted(order)


_B11_PROBE_NATIVE = _B11_PROBE_ROLES + r"""
# ---- native stack authentication (the roles fixture above is clean again at this point)
m0, m_eval = early, held[0]
man_path = local / GEO.NATIVE_MANIFEST

def keep(path):
    raw = path.read_bytes()
    return lambda: path.write_bytes(raw)

def drop_manifest():
    undo = keep(man_path)
    man_path.unlink()
    return undo

def flip_stack(m):
    def run():
        path = local / f"tiles_1x_{m}.npy"
        undo = keep(path)
        raw = path.read_bytes()
        path.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))          # same size, one byte changed
        return undo
    return run

def edit_manifest(change):
    def run():
        undo = keep(man_path)
        data = json.loads(man_path.read_text())
        change(data)
        man_path.write_text(json.dumps(data))
        return undo
    return run

def link_stack(m):
    def run():
        path, aside = local / f"tiles_1x_{m}.npy", local / f"aside_{m}.npy"
        path.rename(aside)
        os.symlink(aside, path)
        def undo():
            path.unlink()
            aside.rename(path)
        return undo
    return run

def wrong_tiles(m):
    return edit_manifest(lambda d: d["per_map"][m].update(tiles=["Tile_other"]))

native = {"clean": attempt()["refusal"]}
runs = {"missing_manifest": drop_manifest, "tampered_early": flip_stack(m0), "tampered_eval": flip_stack(m_eval),
        "tiles_mismatch": wrong_tiles(m_eval), "symlink": link_stack(m_eval)}
for label, mutate in runs.items():
    case = attempt(mutate=mutate)
    native[label] = {"refusal": case["refusal"], "selected": ["select_done", None] in case["events"],
                     "opened": [e[1] for e in case["events"] if e[0] == "open"],
                     "predicted": [e[1] for e in case["events"] if e[0] == "predict"],
                     "evaluated": [e[1] for e in case["events"] if e[0] == "evaluate"]}
native["restored"] = attempt()["refusal"]

# A second, two-tile fixture for the direct checks of verify_native_stack and MapData.
root2 = tmp / "cache_root_2"
cache2, local2 = root2 / GEO.CACHE_SUBDIR, root2 / GEO.LOCAL_SUBDIR
cache2.mkdir(parents=True)
local2.mkdir()
m2, other = tune[0], tune[1]
names2 = ["Tile_0", "Tile_1"]
np.save(cache2 / f"feats_4x_{m2}.npy", np.zeros((2, 2, 8, 8), np.float16))
(cache2 / f"refs_1x_{m2}.json").write_text(json.dumps({
    "map": m2, "tiles": names2, "annotated": ["Tile_0"], "arcs": [], "media": "r2a", "defocus_um": -5.0,
    "refs": {"Tile_0": {"cells": [], "quads": []}}}))
(cache2 / "cache_manifest.json").write_text(json.dumps({"maps": [m2]}))
stack2 = local2 / f"tiles_1x_{m2}.npy"
planes = np.stack([np.full((8, 8), 1.0), np.full((8, 8), 2.0)]).astype(np.float16)
np.save(stack2, planes)
man2 = local2 / GEO.NATIVE_MANIFEST
rows2 = [{"map": m2, "tiles": names2, "annotated": ["Tile_0"]}]
written = GEO.write_native_manifest(local2, cache2, rows2, split_sha="s" * 64,
                                    cache_manifest_sha=real_sha(cache2 / "cache_manifest.json"))
sound_manifest, sound_stack = man2.read_bytes(), stack2.read_bytes()

def check(expected="default"):
    tiles = names2 if expected == "default" else expected
    return refusal(lambda: GEO.verify_native_stack(local2, cache2, m2, expected_tiles=tiles))

def with_manifest(change, expected="default"):
    data = json.loads(sound_manifest)
    change(data)
    man2.write_text(json.dumps(data))
    try:
        return check(expected)
    finally:
        man2.write_bytes(sound_manifest)

def with_stack(array, resign):
    np.save(stack2, array)
    def change(data):
        if resign:                       # digest and length follow the new bytes; only the header check is left
            data["per_map"][m2].update(sha256=real_sha(stack2), bytes=stack2.stat().st_size)
    try:
        return with_manifest(change)
    finally:
        stack2.write_bytes(sound_stack)

direct = {"entry": written["per_map"][m2], "schema": written["schema"], "maps": written["maps"],
          "receipts": [written["split_1_19_v2_sha256"], written["cache_manifest_sha256"]],
          "returned": str(GEO.verify_native_stack(local2, cache2, m2, expected_tiles=names2)) == str(stack2),
          "clean": check(), "clean_from_refs": check(None),
          "not_tune": refusal(lambda: GEO.verify_native_stack(local2, cache2, "20200101_000000")),
          "expected_swapped": check(names2[::-1]), "expected_short": check(names2[:1]),
          "manifest_swapped": with_manifest(lambda d: d["per_map"][m2].update(tiles=names2[::-1])),
          "manifest_swapped_refs": with_manifest(lambda d: d["per_map"][m2].update(tiles=names2[::-1]), None),
          "wrong_schema": with_manifest(lambda d: d.update(schema="other")),
          "no_entry": with_manifest(lambda d: d["per_map"].pop(m2)),
          "not_in_maps": with_manifest(lambda d: d.update(maps=[other])),
          "wrong_file": with_manifest(lambda d: d["per_map"][m2].update(file=f"tiles_1x_{other}.npy")),
          "wrong_bytes": with_manifest(lambda d: d["per_map"][m2].update(bytes=d["per_map"][m2]["bytes"] + 1)),
          "wrong_sha": with_manifest(lambda d: d["per_map"][m2].update(sha256="0" * 64)),
          "wrong_cache_manifest": with_manifest(lambda d: d.update(cache_manifest_sha256="0" * 64)),
          "no_cache_manifest_digest": with_manifest(lambda d: d.update(cache_manifest_sha256=None)),
          "no_cache_manifest_key": with_manifest(lambda d: d.pop("cache_manifest_sha256")),
          "short_cache_manifest_digest": with_manifest(lambda d: d.update(cache_manifest_sha256="0" * 63)),
          "expected_empty": check([]), "expected_not_a_list": check("Tile_0"),
          "wrong_shape": with_manifest(lambda d: d["per_map"][m2].update(shape=[2, 8, 9])),
          "wrong_dtype": with_manifest(lambda d: d["per_map"][m2].update(dtype="float32")),
          "header_fortran": with_stack(np.asfortranarray(planes), True),
          "header_rank": with_stack(planes.reshape(2, 64), True),
          "header_planes": with_stack(planes[:1], True),
          "resaved_unsigned": with_stack(planes[::-1].copy(), False)}
# The consumption boundary never skips a check: no refs file means no tile order, no cache manifest means no cache.
refs2, cman2 = cache2 / f"refs_1x_{m2}.json", cache2 / "cache_manifest.json"
sound_refs, sound_cman = refs2.read_bytes(), cman2.read_bytes()
refs2.rename(tmp / "refs_aside.json")
direct["refs_missing"] = check(None)
direct["refs_missing_expected_given"] = check()         # the caller's tile order is enough
os.symlink(tmp / "refs_aside.json", refs2)
direct["refs_link"] = check(None)
refs2.unlink()
refs2.write_text("{not json")
direct["refs_invalid"] = check(None)
refs2.write_text(json.dumps({"map": m2}))
direct["refs_without_tiles"] = check(None)
refs2.write_text(json.dumps({"map": m2, "tiles": []}))
direct["refs_empty_tiles"] = check(None)
refs2.unlink()
(tmp / "refs_aside.json").rename(refs2)
assert refs2.read_bytes() == sound_refs
cman2.rename(tmp / "cman_aside.json")
direct["cache_manifest_missing"] = check()
os.symlink(tmp / "cman_aside.json", cman2)
direct["cache_manifest_link"] = check()
cman2.unlink()
(tmp / "cman_aside.json").rename(cman2)
assert cman2.read_bytes() == sound_cman
direct["clean_after_restore"] = [check(), check(None)]
man2.write_text("{not json")
direct["invalid_json"] = check()
man2.unlink()
direct["missing_manifest"] = check()
direct["mapdata_missing_manifest"] = refusal(lambda: GEO.MapData(cache2, local2, m2))
os.symlink(tmp / "nowhere.json", man2)
direct["manifest_link"] = check()
man2.unlink()
man2.write_bytes(sound_manifest)
raw = bytearray(sound_stack)
raw[-1] ^= 1
stack2.write_bytes(bytes(raw))
direct["tampered"] = check()
direct["mapdata_tampered"] = refusal(lambda: GEO.MapData(cache2, local2, m2))
# A worker authenticates the stack before it maps it; the job carries the cache folder and the tile order.
job = (str(local2), str(cache2), tuple(names2), m2, 1, "Tile_1", {}, (), ())
direct["worker_tampered"] = refusal(lambda: mod.tile_task(job))
stack2.write_bytes(sound_stack)
mod._NATIVE.clear()
direct["worker_clean"] = [mod.tile_task(job)[0], float(mod._NATIVE[(str(local2), m2)][1, 0, 0])]
mod._NATIVE.clear()
direct["worker_swapped"] = refusal(lambda: mod.tile_task(job[:2] + (tuple(names2[::-1]),) + job[3:]))
swapped = json.loads(sound_manifest)
swapped["per_map"][m2]["tiles"] = names2[::-1]
man2.write_text(json.dumps(swapped))
direct["mapdata_swapped"] = refusal(lambda: GEO.MapData(cache2, local2, m2))
man2.write_bytes(sound_manifest)
aside = local2 / "aside.npy"
stack2.rename(aside)
os.symlink(aside, stack2)
direct["stack_link"] = check()
direct["mapdata_stack_link"] = refusal(lambda: GEO.MapData(cache2, local2, m2))
stack2.unlink()
direct["stack_missing"] = check()
absent = GEO.MapData(cache2, local2, m2)                # no stack and no link: nothing to authenticate
direct["absent"] = [absent.native is None, absent.native_verified]
direct["stage2_without_native"] = refusal(lambda: GEO.stage2_snaps(absent, {}, {}))
direct["run_tiles_without_native"] = refusal(lambda: list(mod.run_tiles(absent, local2, {}, [], ())))
aside.rename(stack2)
data2 = GEO.MapData(cache2, local2, m2)
direct["loaded"] = [data2.native_verified, list(data2.native.shape), float(data2.native[1, 0, 0])]

class InProcessPool:
    def imap(self, task, jobs, chunksize=1):
        return (task(j) for j in jobs)

mod._NATIVE.clear()
direct["pool_run"] = [t for t, _ in mod.run_tiles(data2, local2, {"Tile_1": {}, "Tile_0": {}}, [], (),
                                                  InProcessPool())]
late = GEO.MapData.__new__(GEO.MapData)                  # a view built without __init__ is checked by Stage 2
late.map, late.cache, late.local, late.refs, late.native = m2, cache2, local2, data2.refs, data2.native
stack2.write_bytes(bytes(raw))
direct["stage2_late_tampered"] = refusal(lambda: GEO.stage2_snaps(late, {}, {}))
stack2.write_bytes(sound_stack)
direct["stage2_late_clean"] = [GEO.stage2_snaps(late, {}, {}), late.native_verified]


def view(*keep):
    # An unverified view built without __init__ that carries only the named attributes besides map and native.
    made = GEO.MapData.__new__(GEO.MapData)
    made.map, made.native = m2, data2.native
    for key in keep:
        setattr(made, key, {"cache": cache2, "local": local2, "refs": data2.refs}[key])
    return made


direct["stage2_unverified_bare"] = refusal(lambda: GEO.stage2_snaps(view(), {}, {}))
direct["stage2_unverified_no_cache"] = refusal(lambda: GEO.stage2_snaps(view("local", "refs"), {}, {}))
direct["stage2_unverified_no_local"] = refusal(lambda: GEO.stage2_snaps(view("cache", "refs"), {}, {}))
flagged = view()
flagged.native_verified = False
direct["stage2_flag_false_bare"] = refusal(lambda: GEO.stage2_snaps(flagged, {}, {}))
one = {"Tile_1": {}}
direct["serial_unverified_bare"] = refusal(lambda: list(mod.run_tiles(view(), local2, one, [], ())))
direct["serial_unverified_no_cache"] = refusal(lambda: list(mod.run_tiles(view("local", "refs"), local2, one, [], ())))
direct["serial_unverified_no_refs"] = refusal(lambda: list(mod.run_tiles(view("cache", "local"), local2, one, [], ())))
direct["pool_unverified_bare"] = refusal(lambda: list(mod.run_tiles(view(), local2, one, [], (), InProcessPool())))
serial = view("cache", "local", "refs")
stack2.write_bytes(bytes(raw))
direct["serial_unverified_tampered"] = refusal(lambda: list(mod.run_tiles(serial, local2, one, [], ())))
direct["serial_tampered_flag"] = getattr(serial, "native_verified", False)
stack2.write_bytes(sound_stack)
direct["serial_unverified_clean"] = [[t for t, _ in mod.run_tiles(serial, local2, one, [], ())],
                                     serial.native_verified]
link_root = tmp / "local_link"
os.symlink(local2, link_root)
direct["local_link"] = refusal(lambda: GEO.verify_native_stack(link_root, cache2, m2, expected_tiles=names2))
direct["cache_clean"] = sorted(p.name for p in cache2.iterdir())
direct["packed_names"] = sorted(n for n in GEO.expected_cache_members(tune) if "native" in n or "tiles_1x" in n)
direct["n_members"] = len(GEO.expected_cache_members(tune))
print(json.dumps(mod.base.clean({"native": native, "direct": direct, "early": m0, "held": held})))
"""


def test_v11_native_stack_authentication_fails_closed(tmp_path):
    """``tiles_1x_<m>.npy`` is read only after it matched ``native_manifest.json``: a missing manifest, an altered
    byte, another tile order and a link each refuse ``verify_native_stack``, ``MapData`` and ``run_b1_1``."""
    out = _b11_probe(_B11_PROBE_NATIVE, tmp_path)
    native, direct, early, held = out["native"], out["direct"], out["early"], out["held"]
    assert native["clean"] is None and native["restored"] is None
    # run_b1_1, one fold. A fault on the early_stop stack (or no manifest at all) stops before any selection.
    case = native["missing_manifest"]
    assert "native_manifest.json is missing" in case["refusal"] and not case["selected"] and case["opened"] == [early]
    assert case["predicted"] == [] and case["evaluated"] == []
    case = native["tampered_early"]
    assert "SHA-256 mismatch" in case["refusal"] and f"tiles_1x_{early}.npy" in case["refusal"]
    assert not case["selected"] and case["predicted"] == []
    # A fault on an eval stack is found when that SearchMap is opened: after the selection, before its inference.
    for label, text in (("tampered_eval", "SHA-256 mismatch"), ("tiles_mismatch", "tile order"),
                        ("symlink", "not a regular file")):
        case = native[label]
        assert text in case["refusal"], label
        assert case["selected"] and case["opened"] == [early, held[0]], label
        assert case["predicted"] == [early] and case["evaluated"] == [], label
    # verify_native_stack itself.
    entry = direct["entry"]
    assert direct["schema"] == "tb_1_19_v11_native_manifest_v1" and direct["maps"] == [TUNE_A]
    assert entry["file"] == f"tiles_1x_{TUNE_A}.npy" and entry["shape"] == [2, 8, 8] and entry["dtype"] == "float16"
    assert entry["tiles"] == ["Tile_0", "Tile_1"] and entry["annotated"] == ["Tile_0"]
    assert len(entry["sha256"]) == 64 and entry["bytes"] > 2 * 8 * 8 * 2
    assert direct["receipts"][0] == "s" * 64 and len(direct["receipts"][1]) == 64
    assert direct["returned"] is True and direct["clean"] is None and direct["clean_from_refs"] is None
    assert direct["clean_after_restore"] == [None, None] and direct["refs_missing_expected_given"] is None
    unverified = "was not authenticated"
    expected = {"not_tune": "outside the canonical tune set", "expected_swapped": "tile order",
                "no_cache_manifest_digest": "cache_manifest_sha256", "no_cache_manifest_key": "cache_manifest_sha256",
                "short_cache_manifest_digest": "cache_manifest_sha256",
                "expected_empty": "no expected tile order", "expected_not_a_list": "no expected tile order",
                "refs_missing": f"refs_1x_{TUNE_A}.json is missing or not a regular file",
                "refs_link": f"refs_1x_{TUNE_A}.json is missing or not a regular file",
                "refs_invalid": "is not a JSON object", "refs_without_tiles": "no expected tile order",
                "refs_empty_tiles": "no expected tile order",
                "cache_manifest_missing": "cache_manifest.json is missing or not a regular file",
                "cache_manifest_link": "cache_manifest.json is missing or not a regular file",
                "stage2_unverified_bare": unverified, "stage2_unverified_no_cache": unverified,
                "stage2_unverified_no_local": unverified, "stage2_flag_false_bare": unverified,
                "serial_unverified_bare": unverified, "serial_unverified_no_cache": unverified,
                "serial_unverified_no_refs": unverified, "pool_unverified_bare": unverified,
                "serial_unverified_tampered": "SHA-256 mismatch",
                "expected_short": "tile order", "manifest_swapped": "tile order",
                "manifest_swapped_refs": "tile order", "wrong_schema": "does not carry the schema",
                "no_entry": "holds no entry", "not_in_maps": "holds no entry", "wrong_file": "names another file",
                "wrong_bytes": "byte length mismatch", "wrong_sha": "SHA-256 mismatch",
                "wrong_cache_manifest": "another cache_manifest.json", "wrong_shape": "array header differs",
                "wrong_dtype": "array header differs", "header_fortran": "array header differs",
                "header_rank": "array header differs", "header_planes": "array header differs",
                "resaved_unsigned": "SHA-256 mismatch", "invalid_json": "not valid JSON",
                "missing_manifest": "native_manifest.json is missing",
                "mapdata_missing_manifest": "native_manifest.json is missing",
                "manifest_link": "native_manifest.json is missing or not a regular file",
                "tampered": "SHA-256 mismatch", "mapdata_tampered": "SHA-256 mismatch",
                "worker_tampered": "SHA-256 mismatch", "worker_swapped": "tile order",
                "mapdata_swapped": "tile order", "stack_link": "not a regular file",
                "mapdata_stack_link": "not a regular file", "stack_missing": "not a regular file",
                "stage2_without_native": "is not loaded", "run_tiles_without_native": "is not loaded",
                "stage2_late_tampered": "SHA-256 mismatch", "local_link": "not a regular folder"}
    for key, text in expected.items():
        assert direct[key] and text in direct[key], (key, direct[key])
    # Without a stack (Stage-1-only use) nothing is authenticated; a sound stack is loaded and marked verified.
    assert direct["absent"] == [True, False] and direct["loaded"] == [True, [2, 8, 8], 2.0]
    assert direct["worker_clean"] == ["Tile_1", 2.0] and direct["pool_run"] == ["Tile_1", "Tile_0"]
    assert direct["stage2_late_clean"] == [{}, True]
    # A serial run on an unverified view authenticates the stack first; a failed check leaves it unverified.
    assert direct["serial_tampered_flag"] is False and direct["serial_unverified_clean"] == [["Tile_1"], True]
    stage2 = GEOM_SCRIPT.read_text(encoding="utf-8")
    stage2 = stage2[stage2.index("def stage2_snaps("):stage2.index("# ====", stage2.index("def stage2_snaps("))]
    assert stage2.index('raise TS.Refusal(f"the native tile stack of {getattr(data, \'map\', \'?\')} was not') \
        < stage2.index("verify_native_stack(data.local, data.cache, data.map,") < stage2.index("data.native[")
    runner = B11_SCRIPT.read_text(encoding="utf-8")
    runner = runner[runner.index("def run_tiles("):runner.index("def select_thresholds(")]
    assert runner.index("GEO.verify_native_stack(Path(local), Path(data.cache), data.map,") \
        < runner.index("if pool is None:") < runner.index("data.native[")
    # The manifest lives in the local folder only: the cache folder and the packed member set never name it.
    assert "native_manifest.json" not in direct["cache_clean"] and direct["packed_names"] == []
    assert direct["n_members"] == 32
    source = GEOM_SCRIPT.read_text(encoding="utf-8")
    assert 'NATIVE_MANIFEST = "native_manifest.json"' in source
    assert 'NATIVE_MANIFEST_SCHEMA = "tb_1_19_v11_native_manifest_v1"' in source
    build = source[source.index("def build_cache("):source.index("class MapData:")]
    assert build.index('base.write_json(cache / "cache_manifest.json", manifest)') < build.index(
        "write_native_manifest(local, cache, per_map,") < build.index("packed = pack_cache(root)")
    opened = source[source.index("class MapData:"):source.index("def predict_map(")]
    assert opened.index("os.path.lexists(path)") < opened.index(
        'verify_native_stack(local, cache, m, expected_tiles=self.refs["tiles"])') < opened.index(
        'np.load(path, mmap_mode="r")')
    check = source[source.index("def verify_native_stack("):source.index("def member_allowed(")]
    assert check.index("base.sha256_file(path) != entry.get(\"sha256\")") < check.index("_npy_header(path)")
    worker = B11_SCRIPT.read_text(encoding="utf-8")
    worker = worker[worker.index("def tile_task("):worker.index("def run_tiles(")]
    assert worker.index("GEO.verify_native_stack(Path(local), Path(cache), m, expected_tiles=expected_tiles)") \
        < worker.index("np.load(path, mmap_mode=\"r\")")
    al_source = AL_SCRIPT.read_text(encoding="utf-8")
    stage2 = al_source[al_source.index("def run_stage2("):al_source.index("def merge(")]
    assert "GEO.verify_native_stack(local, cache, m, expected_tiles=opened.refs[\"tiles\"])" in stage2
    assert "Stage 2 cannot run" in stage2


AL_RESULTS = REPO / "bench" / "results" / "2026-12-17-1-19-v11-al"
B11_RESULTS = REPO / "bench" / "results" / "2026-12-17-1-19-v11-b1-1"
ADDENDUM_JSON, ADDENDUM_HEADING = "notes_addendum_sha256.json", "## 2026-12-17 Audit Disclosure Addendum"

_PROBE_WORDING = _PROBE_HEAD + r"""
paths = [Path(p) for p in sys.argv[6:]]
print(json.dumps({"banned": mod.base.banned_hits(paths), "internal": mod.internal_token_hits(paths)}))
"""


def _sha256(path: Path) -> str:
    import hashlib
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_v11_audit_addenda_digests_and_public_wording(tmp_path):
    """The dated disclosure addenda: the committed outputs are untouched, the companion digest files match the
    final notes, and neither the notes nor the edited sources carry a banned or internal word."""
    notes = {AL_RESULTS: ("762ca692268040d229e7431f339ca3c33003c8014a4b9f27e82606ddd9352c19", 148,
                          ["al_fold_0.json", "al_fold_1.json", "al_summary.json", "run_record.json"]),
             B11_RESULTS: ("17cfaf962b9a73a2abc01fe439bc85cadcb42992e3e03feff55b7fdfeeac08be", 131,
                           ["b1_1_summary.json", "autonomous_contours.npz", "autonomous_contours_index.json",
                            "autonomous_morphometry.json", "run_record.json"])}
    import hashlib
    for folder, (original, n_lines, kept) in notes.items():
        record = json.loads((folder / "run_record.json").read_text(encoding="utf-8"))
        addendum = json.loads((folder / ADDENDUM_JSON).read_text(encoding="utf-8"))
        text = (folder / "NOTES.md").read_text(encoding="utf-8")
        # run_record.json still carries the digest of the notes as the run wrote them: the first n_lines lines.
        assert record["outputs_sha256"]["NOTES.md"] == original == addendum["original_run_record_notes_sha256"]
        head = "".join(text.splitlines(keepends=True)[:n_lines])
        assert hashlib.sha256(head.encode("utf-8")).hexdigest() == original, folder.name
        assert ADDENDUM_JSON not in record["outputs_sha256"]
        assert addendum["schema"] == "tb_1_19_notes_addendum_sha256_v1" and addendum["notes_file"] == "NOTES.md"
        assert addendum["final_notes_sha256"] == _sha256(folder / "NOTES.md") != original
        assert sorted(addendum["unchanged_files_sha256"]) == sorted(kept)
        # A clean public clone leaves the three large B1.1 files out; their digests are still checked for form
        # and against the run record. Every file that is present is hashed, and the compact files must be present.
        left_out = {"autonomous_contours.npz", "autonomous_contours_index.json", "autonomous_morphometry.json"}
        for name, digest in addendum["unchanged_files_sha256"].items():
            assert re.fullmatch(r"[0-9a-f]{64}", digest), (folder.name, name)
            present = (folder / name).is_file()
            assert present or (folder == B11_RESULTS and name in left_out), (folder.name, name)
            if present:
                assert digest == _sha256(folder / name), (folder.name, name)
            if name != "run_record.json":                         # the same bytes the run recorded
                assert record["outputs_sha256"][name] == digest, (folder.name, name)
        assert text.count(ADDENDUM_HEADING) == 1 and text.index(ADDENDUM_HEADING) > len(head)
        assert "notes_addendum_sha256.json" in text and original in text
    al_text = (AL_RESULTS / "NOTES.md").read_text(encoding="utf-8")
    al_addendum = json.loads((AL_RESULTS / ADDENDUM_JSON).read_text(encoding="utf-8"))
    prior = "1e625fbe1ad48d946fcf10b86a4ae58ccfcd5a91257a6f98c6708037ffd8b9fc"
    assert al_addendum["prior_committed_notes_sha256"] == prior and prior in al_text
    assert hashlib.sha256("".join(al_text.splitlines(keepends=True)[:153]).encode("utf-8")).hexdigest() == prior
    tail = al_text[al_text.index(ADDENDUM_HEADING):]
    for phrase in ("attempted AMP steps", "was not logged and remains unverified", "all 30 cache payload files",
                   "`LabelVault.reveal`", "preserved unmodified"):
        assert phrase in tail, phrase
    b_text = (B11_RESULTS / "NOTES.md").read_text(encoding="utf-8")
    tail = b_text[b_text.index(ADDENDUM_HEADING):]
    for phrase in ("all 30 cache payload files", "only after the threshold selection of its fold", "`517c191`",
                   "e99ed17637f81374e4e1faade20f830467ea639555ee87235c4304738f66d65d",
                   "65cbc3c89cf6ee5e988961735eb613d552d4de688d2aa28de6341ec8763d2652", "zero algorithmic change"):
        assert phrase in tail, phrase
    # The pre-locked-gate subsection: appended below everything else, the earlier bytes untouched (their digest
    # is kept beside the digest of the final file), one level below the single audit addendum heading.
    stage = "### 2026-12-17 Pre-Locked-Gate Disclosure Addendum"
    earlier = {AL_RESULTS: ("prior_r3_addendum_notes_sha256", 161,
                            "9c19f89b50277c32aec0066e4fa461498ba39cd735ee254e9ae87e22af295ea7"),
               B11_RESULTS: ("prior_r2_addendum_notes_sha256", 139,
                             "c43b74b4a0a66b33bc1dcc996ba4f37a37141ae9cd07bb4bb5c9cfed2e004a85")}
    for folder, (key, n_lines, digest) in earlier.items():
        text = (folder / "NOTES.md").read_text(encoding="utf-8")
        addendum = json.loads((folder / ADDENDUM_JSON).read_text(encoding="utf-8"))
        rows = text.splitlines(keepends=True)
        assert hashlib.sha256("".join(rows[:n_lines]).encode("utf-8")).hexdigest() == digest, folder.name
        assert addendum[key] == digest != addendum["final_notes_sha256"] == _sha256(folder / "NOTES.md")
        assert len({addendum["original_run_record_notes_sha256"], digest, addendum["final_notes_sha256"]}) == 3
        assert text.count(stage) == 1 and rows[n_lines + 1] == stage + "\n" and rows[n_lines] == "\n"
        assert text.index(ADDENDUM_HEADING) < text.index(stage) and text.endswith("`notes_addendum_sha256.json`, "
                                                                                 "next to the digest of the final "
                                                                                 "file.\n")
        assert sum(row.startswith("## ") and "Addendum" in row for row in rows) == 1
        assert digest in text[text.index(stage):] and f"(lines 1-{n_lines})" in text[text.index(stage):]
        assert "No line above and no committed numeric output was changed." in text[text.index(stage):]
    assert "prior_r3_addendum_notes_sha256" not in json.loads((B11_RESULTS / ADDENDUM_JSON).read_text("utf-8"))
    tail = al_text[al_text.index(stage):]
    for phrase in ("`n_nonfinite_losses = 0`", "does NOT guarantee zero skipped CUDA AMP optimizer updates",
                   "`GradScaler` skips the update when a gradient is non-finite", "remain attempted steps",
                   "predated the lazy `LabelVault`", "`npz[k]` transiently decompresses the whole-map array",
                   "Physical row-level isolation is therefore NOT claimed for the historical run", "`44083df`",
                   "`per_tile_v2` per-tile ZIP members", "`d_peri_abs_error_nm`", "`-1.034 nm`", "`K = 16, 24, 40`",
                   "`5/6` (seed, fold) units", "strictly exploratory",
                   "does not change the `3/6` `MEASURED_LEARNING_CURVES_ONLY` verdict"):
        assert phrase in tail, phrase
    tail = b_text[b_text.index(stage):]
    for phrase in ("`git_head = 032da84`", "?? scripts/tb_1_19_v11_b1_1.py",
                   "?? src/mic_agent/tilebac_1_19/geometry_b1_1.py", "untracked at execution time", "`cc36056`",
                   '`b1_1_summary.json["fixed_parameters"]`', "lived in code rather than in the prose of Protocol "
                   "Amendment 3b", "second-pass `selection_biased_tune_oof`", "`+0.0048`", "`+0.0071`",
                   "`min_per_map`", "not a confirmatory estimate", "`B1.1-C` (`0.7548`), is retained",
                   "`B1.1-B` scored higher (`0.7607`); no post-hoc arm switch was made",
                   "Fold 1 of `B1.1-C` selected `t_bnd = 0.55`, the upper edge of its threshold grid",
                   "`0.7548` (precision `0.8444`)", "`0.6408` (precision `0.6040`)", "`+21%`",
                   "`|kappa|@102nm`: `0.00381` against `0.00315`", "`+0.00066/nm`", "`+0.39 nm`",
                   "`30.65` against `30.26 nm`", "evidence-supported paired rows on differing supports"):
        assert phrase in tail, phrase
    # Every value the subsections quote is the committed one (the numeric outputs themselves are untouched).
    b_summary = json.loads((B11_RESULTS / "b1_1_summary.json").read_text(encoding="utf-8"))
    b_record = json.loads((B11_RESULTS / "run_record.json").read_text(encoding="utf-8"))
    assert b_record["git_head"].startswith("032da84") and b_record["code_git_status"] == [
        "?? scripts/tb_1_19_v11_b1_1.py", "?? src/mic_agent/tilebac_1_19/geometry_b1_1.py"]
    for name in b_summary["fixed_parameters"]:
        assert name == "note" or f"`{name}`" in tail, name
    assert len(b_summary["fixed_parameters"]) == 19 and b_summary["label"] == "selection_biased_tune_oof"
    gate, arm_c = b_summary["promotion_gate_5fold"], b_summary["arms"]["B1.1-C"]["pooled"]
    assert b_summary["primary_arm"] == "B1.1-C" and f"{gate['values']['BF1_5px']:.4f}" == "0.7548"
    assert f"{gate['values']['BF1_5px'] - gate['thresholds']['official_bf1_5px_min']:+.4f}" == "+0.0048"
    assert f"{gate['values']['min_per_map_BF1_5px'] - gate['thresholds']['per_map_bf1_5px_min']:+.4f}" == "+0.0071"
    assert f"{b_summary['arms']['B1.1-B']['pooled']['BF1_5px']:.4f}" == "0.7607"
    selected = b_summary["per_fold"][1]["selected"]["B1.1-C"]
    assert b_summary["per_fold"][1]["fold"] == 1 and selected["t_bnd"] == 0.55 == max(selected["t_bnd_grid"])
    assert [f"{arm_c[k]:.4f}" for k in ("precision_5px", "strict_pointwise_bf1_5px",
                                        "strict_pointwise_precision_5px")] == ["0.8444", "0.6408", "0.6040"]
    rows = b_summary["autonomous_morphometry"]["comparison_S0_M23"]["rows"]
    kappa, d_peri = rows["kappa_abs_102_median_per_nm"], rows["d_peri_median_nm"]
    assert [f"{kappa['autonomous']:.5f}", f"{kappa['S0_M23']:.5f}", f"{kappa['difference']:+.5f}"] == [
        "0.00381", "0.00315", "+0.00066"]
    assert f"{kappa['difference'] / kappa['S0_M23']:+.0%}" == "+21%"
    assert [f"{d_peri['autonomous']:.2f}", f"{d_peri['S0_M23']:.2f}",
            f"{d_peri['autonomous'] - d_peri['S0_M23']:+.2f}"] == ["30.65", "30.26", "+0.39"]
    assert b_summary["autonomous_morphometry"]["comparison_S0_M23"]["comparable"] is False
    al_summary = json.loads((AL_RESULTS / "al_summary.json").read_text(encoding="utf-8"))["curves"]
    delta = al_summary["paired_delta"]["d_peri_abs_error_nm"]["mean_over_k_16_24_40"]
    assert f"{delta['mean']:.3f}" == "-1.034" and delta["n"] == 6
    assert sum(unit["mean_delta_d_peri_abs_error_nm"] < 0 for unit in al_summary["per_unit"]) == 5
    assert al_summary["status"] == "MEASURED_LEARNING_CURVES_ONLY" and al_summary["win_criterion_met"] is False
    assert al_summary["wins_positive_mean_delta"] == 3 and al_summary["n_units"] == 6
    for name in ("al_fold_0.json", "al_fold_1.json"):
        text = (AL_RESULTS / name).read_text(encoding="utf-8")
        assert text.count('"n_nonfinite_losses": 0') == text.count('"n_nonfinite_losses"') == 21, name
    # The digests named in the frozen-bundle note are the ones on disk (the frozen manifest itself is not edited).
    m3_bundle = REPO / "bench" / "results" / "2026-12-16-1-19-rd-m3-freeze-v4" / "frozen_bundle.json"
    if not m3_bundle.is_file():                       # a clean public clone ships the sanitized derivative only
        m3_bundle = REPO / "bench" / "results" / "2026-12-16-1-19-rd-m5-export-dryrun" / "frozen_bundle_m3_public.json"
    frozen = json.loads(m3_bundle.read_text(encoding="utf-8"))
    init = "src/mic_agent/tilebac_1_19/__init__.py"
    assert "e99ed17637f81374e4e1faade20f830467ea639555ee87235c4304738f66d65d" in json.dumps(frozen)
    assert _sha256(REPO / init) == "65cbc3c89cf6ee5e988961735eb613d552d4de688d2aa28de6341ec8763d2652"
    # Wording: no banned term, no internal identifier, no private word, in the notes, the digest files and the
    # edited sources; the B1.1 runner keeps its 120-column limit.
    documents = [folder / name for folder in notes for name in ("NOTES.md", ADDENDUM_JSON)]
    sources = [AL_MODULE, AL_SCRIPT, B11_SCRIPT, GEOM_SCRIPT]
    done = subprocess.run([sys.executable, "-c", _PROBE_WORDING, str(GEOM_SCRIPT), str(tmp_path), TUNE_A, TUNE_B,
                           NOT_TUNE] + [str(p) for p in documents + sources], capture_output=True, text=True,
                          timeout=600, cwd=REPO, env=_child_env())
    assert done.returncode == 0, done.stderr[-4000:]
    assert json.loads(done.stdout.strip().splitlines()[-1]) == {"banned": [], "internal": []}
    words, place = _rd_private_words(), "oka" "yama"
    assert len(words) >= 14
    for path in documents + sources:
        text = path.read_text(encoding="utf-8")
        assert [w for w in words if w in text] == [], path
        assert place not in text.replace("Okayama University", "").lower(), path
    for path in (AL_MODULE, AL_SCRIPT, B11_SCRIPT):
        text = path.read_text(encoding="utf-8")
        assert text.startswith("# Copyright (c) 2026 Okayama University\n# SPDX-License-Identifier: MIT\n"), path.name
        assert max(len(row) for row in text.splitlines()) <= 120, path.name


# ---------------------------------------------------------------- 6. licence header, wording, firewall, freeze


def test_v11_b1_1_licence_header_private_tokens_and_zero_retraining_source():
    words = _rd_private_words()
    assert len(words) >= 10
    place = "oka" "yama"
    for path in (B11_MODULE, B11_SCRIPT):
        text = path.read_text(encoding="utf-8")
        assert text.startswith("# Copyright (c) 2026 Okayama University\n# SPDX-License-Identifier: MIT\n"), path.name
        assert [w for w in words if w in text] == [], path.name
        assert place not in text.replace("Okayama University", "").lower(), path.name
        assert max(len(row) for row in text.splitlines()) <= 120, path.name
    module, script = B11_MODULE.read_text(encoding="utf-8"), B11_SCRIPT.read_text(encoding="utf-8")
    # The geometry module never loads torch and reads no annotation or reference structure.
    imported = {name for node in ast.walk(ast.parse(module)) if isinstance(node, (ast.Import, ast.ImportFrom))
                for name in ([a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""])}
    assert imported <= {"__future__", "numpy", "scipy", "scipy.spatial", "", "schema"}
    names = {getattr(node, "id", None) or getattr(node, "attr", None) or getattr(node, "arg", None)
             for node in ast.walk(ast.parse(module))} - {None}
    assert len(names) > 100
    assert not [n for n in names for w in ("refs", "reference", "annot", "MapData", "TuneIndex", "build_cells", "truth", "label")
                if w.lower() in n.lower()]
    # The runner: firewall locked before numpy, no training entry point, helpers reused from the geometry script.
    lock = script.index("isolation.lock_firewall_permanently()")
    assert script.index('isolation.install_audit_hook("TUNE_ONLY"') < lock < script.index("import numpy")
    assert lock < script.index("import tb_1_19_v11_geometry")
    for banned in ("train_b1_fold", "CropSet4x", "torch.save", "optim", ".backward(", "--epochs", "--checkpoint-dir"):
        assert banned not in script, banned
    assert "GEO.load_manifest(cache, verify_hashes=True)" not in script                            # role-scoped
    assert script.count('GEO.verify_map_payload_hashes(cache, m, kinds=("feats_4x", "refs_1x"))') == 2
    assert "sup_4x" not in script
    for reused in ("GEO.load_manifest(cache, verify_hashes=True, verify_maps=[])", "GEO.load_frozen_split_tune_ids",
                   "GEO.load_reused_checkpoint", "GEO.predict_map", "GEO.add_to_bag", "GEO.score_autonomous_arm",
                   "GEO.promotion_gate_5fold", "GEO.summarise_autonomous_morphometry", "GEO.write_contours",
                   "GEO.s0_baseline", "GEO.new_bag", "GEO.collect_tile_outputs"):
        assert reused in script, reused
    assert "def promotion_gate_5fold" not in script and "def add_to_bag" not in script
    usage = subprocess.run([sys.executable, str(B11_SCRIPT), "--help"], capture_output=True, text=True, timeout=300,
                           cwd=REPO, env=_child_env())
    assert usage.returncode == 0 and "--ckpt-dirs" in usage.stdout and "--b1-summary" in usage.stdout
    # Additive change: the committed Stage-2 module is byte-identical to HEAD (checked where git is available).
    inside = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--is-inside-work-tree"], capture_output=True,
                            text=True, timeout=60)
    if inside.returncode == 0 and inside.stdout.strip() == "true":
        # (The geometry script gained the role-scoped hash check and is no longer compared with HEAD here.)
        same = subprocess.run(["git", "-C", str(REPO), "diff", "--quiet", "HEAD", "--",
                               "src/mic_agent/tilebac_1_19/geometry_v11.py", "src/mic_agent/tilebac_1_19/geometry.py"],
                              capture_output=True, timeout=60)
        assert same.returncode == 0


# ====================================================================== 7. locked-dev re-read driver and freeze
# (Protocol Amendment 3c). Nothing here opens a real locked-dev or sealed file: the live path runs on a synthetic
# data root and a synthetic repository copy below ``tmp_path``, in a child process that installs the real firewall.

REREAD_SCRIPT = REPO / "scripts" / "tb_1_19_v11_locked_reread.py"
FREEZE_SCRIPT = REPO / "scripts" / "tb_1_19_v11_freeze.py"
FREEZE_DIR = REPO / "bench" / "results" / "2026-12-17-1-19-v11-freeze"
AMENDMENT_3C_PINNED_REL = "knowledge/handoff/protocol_amendment_3c_locked_reread_2026_12_17.md"
AMENDMENT_3C_SHA256 = "a4b8441dba018c4b110b1137cd4da809dcc55a0ee3af123b750a3a9f24605c54"
AMENDMENT_3C = REPO / AMENDMENT_3C_PINNED_REL
if not AMENDMENT_3C.is_file():                        # a clean public clone carries the same bytes under docs/
    AMENDMENT_3C = REPO / "docs" / "protocols" / "protocol_amendment_3c_locked_reread_2026_12_17.md"
REREAD_LABEL = "prior_exposed_reread (falsification comparison vs v0.1.0 4d57361)"
LOCKED_A, SEALED_A = sorted(S.LOCKED_IDS)[0], sorted(S.SEALED_IDS)[0]


def _module_constant(path: Path, name: str):
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError(f"{name} was not found in {path.name}")


def _module_constant_paths(path: Path) -> list:
    """``V0_LIBRARY_PATHS`` of the freeze generator (built by an expression, so it is evaluated, not read)."""
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "V0_LIBRARY_PATHS" for t in node.targets):
            return list(eval(compile(ast.Expression(node.value), path.name, "eval"), {"tuple": tuple,
                                                                                      "sorted": sorted}))
    raise AssertionError(f"V0_LIBRARY_PATHS was not found in {path.name}")


def test_v11_reread_and_freeze_pin_the_same_thirteen_code_files():
    paths = _module_constant(REREAD_SCRIPT, "V11_CODE_PATHS")
    assert paths == _module_constant(FREEZE_SCRIPT, "V11_CODE_PATHS")
    assert len(paths) == 13 and list(paths) == sorted(set(paths))
    assert "scripts/tb_1_19_v11_freeze.py" in paths and "scripts/tb_1_19_v11_locked_reread.py" in paths
    assert all((REPO / rel).is_file() for rel in paths)
    # Every v1.1.0 script, driver and library module is pinned; nothing else is. A release script written after
    # the freeze is not part of the frozen method and is listed here by name.
    POST_FREEZE_RELEASE_SCRIPTS = frozenset({"scripts/tb_1_19_v11_export_kit.py"})
    found = sorted([f"scripts/{p.name}" for p in (REPO / "scripts").glob("tb_1_19_v11_*.py")
                    if f"scripts/{p.name}" not in POST_FREEZE_RELEASE_SCRIPTS]
                   + ["scripts/tb_1_19_dashboard_v11.py"]
                   + [f"colab/{p.name}" for p in (REPO / "colab").glob("run_1_19_v11_*.py")]
                   + [f"src/mic_agent/tilebac_1_19/{p.name}"
                      for p in (REPO / "src" / "mic_agent" / "tilebac_1_19").glob("*.py")
                      if p.stem.endswith("_v11") or p.stem == "geometry_b1_1"])
    assert found == list(paths)
    for name in ("LABEL", "AMENDMENT_REL", "V0_EVALUATOR_PATHS"):
        assert _module_constant(REREAD_SCRIPT, name) == _module_constant(FREEZE_SCRIPT, name)
    assert _module_constant(REREAD_SCRIPT, "V0_EVALUATOR_PATHS") == ("src/mic_agent/tilebac_1_19/locked_eval.py",)
    assert _module_constant(REREAD_SCRIPT, "LABEL") == REREAD_LABEL
    schema = _module_constant(REREAD_SCRIPT, "BUNDLE_SCHEMA")
    assert schema == "tb_1_19_v11_frozen_bundle_v1"
    assert f'SCHEMA, VERSION = "{schema}", "v1.1.0-pre-locked-freeze"' in FREEZE_SCRIPT.read_text(encoding="utf-8")
    assert _module_constant(REREAD_SCRIPT, "BAR") == {"delta_bf1_min": 0.03, "maps_won_min": 5, "n_locked_maps": 6,
                                                      "border_closures_max": 0, "ordering_error_max": 0.02}
    words, place = _rd_private_words(), "oka" "yama"
    for path in (REREAD_SCRIPT, FREEZE_SCRIPT, AMENDMENT_3C):
        text = path.read_text(encoding="utf-8")
        assert [w for w in words if w in text] == [], path.name
        assert place not in text.replace("Okayama University", "").lower(), path.name
        if path.suffix == ".py":
            assert text.startswith("# Copyright (c) 2026 Okayama University\n# SPDX-License-Identifier: MIT\n")
            assert max(len(row) for row in text.splitlines()) <= 120, path.name
    # The re-read module has no import side effect: the firewall is installed by main(), before numpy loads.
    source = REREAD_SCRIPT.read_text(encoding="utf-8")
    head = source[:source.index("def install_firewall(")]
    assert "import numpy" not in head and "import torch" not in head and "install_audit_hook" not in head
    main = source[source.index("def main(argv=None)"):]
    assert main.index("lexical_refusal(args)") < main.index("install_firewall()") < main.index("load_libraries()") \
        < main.index("preflight(args)")
    phase2 = source[source.index("def run_phase2("):source.index("def side_by_side(")]
    assert phase2.index("verify_predictions(out)") < phase2.index("release_references()") \
        < phase2.index("LE.LockedDevIndex(")
    assert source.count("release_references()") == 1 + 1            # the definition and the single call in phase 2


_PACKAGE, _PACKAGE_DIR = "mic_agent.tilebac_1_19", "src/mic_agent/tilebac_1_19"


def _package_imports(path: Path, inside: bool) -> set:
    """Repository paths of the ``mic_agent.tilebac_1_19`` modules that ``path`` imports, at any depth of its code
    (``inside``: ``path`` is itself a module of the package, so its relative imports count)."""
    found = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found |= {a.name[len(_PACKAGE) + 1:].split(".")[0] for a in node.names
                      if a.name.startswith(_PACKAGE + ".")}
            found |= {"__init__" for a in node.names if a.name == _PACKAGE}
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if node.level == 0 and module == _PACKAGE or (inside and node.level == 1 and not module):
                found |= {a.name for a in node.names} | {"__init__"}
            elif node.level == 0 and module.startswith(_PACKAGE + "."):
                found.add(module[len(_PACKAGE) + 1:].split(".")[0])
            elif inside and node.level == 1:
                found.add(module.split(".")[0])
    known = {name for name in found if (REPO / _PACKAGE_DIR / f"{name}.py").is_file()}
    assert known == found, sorted(found - known)          # every name resolved to a module file of the package
    return {f"{_PACKAGE_DIR}/{name}.py" for name in known}


def test_v11_every_package_module_the_reread_driver_imports_is_pinned():
    """Every ``mic_agent.tilebac_1_19`` module that the re-read driver imports, directly or through another module
    of the package, is pinned by the frozen bundle and re-hashed by the preflight; ``locked_eval.py`` is pinned
    under ``v0_1_0_evaluator_hashes``."""
    direct = _package_imports(REREAD_SCRIPT, inside=False)
    evaluator = "src/mic_agent/tilebac_1_19/locked_eval.py"
    assert {evaluator, f"{_PACKAGE_DIR}/isolation.py", f"{_PACKAGE_DIR}/geometry_b1_1.py"} <= direct
    closure, queue = set(direct), sorted(direct)
    while queue:
        for rel in sorted(_package_imports(REPO / queue.pop(), inside=True) - closure):
            closure.add(rel)
            queue.append(rel)
    assert f"{_PACKAGE_DIR}/__init__.py" in closure and len(closure) > len(direct)
    library = set(_module_constant(REREAD_SCRIPT, "V11_CODE_PATHS")) | set(
        _module_constant(REREAD_SCRIPT, "V0_EVALUATOR_PATHS"))
    freeze_source = ast.parse(FREEZE_SCRIPT.read_text(encoding="utf-8"))
    names = {node.targets[0].id for node in freeze_source.body if isinstance(node, ast.Assign)
             and isinstance(node.targets[0], ast.Name)}
    assert {"V11_CODE_PATHS", "V0_LIBRARY_PATHS", "V0_EVALUATOR_PATHS"} <= names
    bundle = json.loads((FREEZE_DIR / "frozen_bundle.json").read_text(encoding="utf-8"))
    groups = [bundle["code_hashes"], bundle["v0_1_0_library_hashes"], bundle["v0_1_0_evaluator_hashes"]]
    pinned = set().union(*groups)
    assert sum(len(g) for g in groups) == len(pinned) == 13 + 23 + 1            # no path is pinned twice
    assert sorted(bundle["v0_1_0_evaluator_hashes"]) == [evaluator] and evaluator not in direct - pinned
    assert closure - pinned == set(), sorted(closure - pinned)
    assert library <= pinned and len(bundle["v0_1_0_library_hashes"]) == 23
    for rel in sorted(closure):
        digest = {**groups[0], **groups[1], **groups[2]}[rel]
        assert _sha256(REPO / rel) == digest, rel
    # The preflight re-hashes all three groups, each against its own expected inventory.
    source = REREAD_SCRIPT.read_text(encoding="utf-8")
    preflight = source[source.index("def preflight("):source.index("# ====", source.index("def preflight("))]
    assert preflight.index("LE.verify_frozen_code_hashes(bundle, REPO, expected_paths=V11_CODE_PATHS)") \
        < preflight.index("expected_paths=LE.FROZEN_M3_PATHS)") \
        < preflight.index("expected_paths=V0_EVALUATOR_PATHS)") < preflight.index("verify_checkpoints(")
    assert 'LE.verify_frozen_code_hashes({"code_hashes": bundle.get("v0_1_0_evaluator_hashes")}, REPO,' in preflight
    # The bundle is authenticated by the independent digest before it is parsed.
    assert preflight.index("bundle_digest_refusal(authorized)") < preflight.index("read_pinned(bundle_path,") \
        < preflight.index("sha256_bytes(bundle_raw) != authorized") < preflight.index("parse_object(bundle_raw,") \
        < preflight.index("validate_bundle(bundle)")
    assert "_RefusingParser(description=__doc__.splitlines()[0], allow_abbrev=False)" in source


def test_v11_wording_of_reread_freeze_and_amendment(tmp_path):
    documents = [REREAD_SCRIPT, FREEZE_SCRIPT, AMENDMENT_3C, FREEZE_DIR / "frozen_bundle.json", FREEZE_DIR / "NOTES.md"]
    assert all(p.is_file() for p in documents)
    words, place = _rd_private_words(), "oka" "yama"
    for path in documents[3:]:
        text = path.read_text(encoding="utf-8")
        assert [w for w in words if w in text] == [], path.name
        assert place not in text.replace("Okayama University", "").lower(), path.name
        assert str(REPO) not in text and path.stat().st_size < 10 * 2 ** 20, path.name
    done = subprocess.run([sys.executable, "-c", _PROBE_WORDING, str(GEOM_SCRIPT), str(tmp_path), TUNE_A, TUNE_B,
                           NOT_TUNE] + [str(p) for p in documents], capture_output=True, text=True, timeout=600,
                          cwd=REPO, env=_child_env())
    assert done.returncode == 0, done.stderr[-4000:]
    assert json.loads(done.stdout.strip().splitlines()[-1]) == {"banned": [], "internal": []}


# ---------------------------------------------------------------- 7a. scoring parity with the tune scorer

_PROBE_REREAD_PARITY = _PROBE_HEAD + r"""
import math
import numpy as np
spec = importlib.util.spec_from_file_location("v11_reread_parity",
                                              Path(sys.argv[1]).with_name("tb_1_19_v11_locked_reread.py"))
rr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rr)
rr.load_libraries()                                    # libraries only: no firewall of its own, no file access
rng = np.random.default_rng(1119)


def line(x0, x1, y):
    x = np.arange(float(x0), float(x1) + 1.0)
    return np.column_stack([x, np.full(len(x), float(y))])


def reference(y, quads):
    om, im = line(200, 1200, y), line(200, 1200, y + 12)
    normal = np.column_stack([np.zeros(len(om)), -np.ones(len(om))])
    return {"cells": [{"cell": "c0", "OM": om, "IM": im, "normal": normal}], "quads": quads,
            "annotated_xy": np.vstack([om, im])}


def jitter(points, sd):
    return points + rng.normal(0.0, sd, points.shape)


shift = np.array([-150.0, 4.0])
refs, traced, media = {}, {}, {tune_a: "r2a", tune_b: "lb"}
for m, y, sd in ((tune_a, 1000.0, 3.0), (tune_b, 700.0, 1.0)):
    first = reference(y, [[0, 0]])
    om, im = first["cells"][0]["OM"], first["cells"][0]["IM"]
    second = reference(y + 300.0, [[0, 0], [0, 1]])
    arcs = [{"earlier": "T1", "later": "T2", "cell": "c0", "rows": [100, 500], "shift_xy": list(shift),
             "OM": om[100:500], "IM": im[100:500]},
            {"earlier": "T1", "later": "T3", "cell": "c0", "rows": [600, 800], "shift_xy": [0.0, 0.0],
             "OM": om[600:800], "IM": im[600:800]}]                     # T3 was never traced: the arc is skipped
    annotated = ["T1"] if m == tune_a else ["T1", "T2"]
    refs[m] = {"tiles": ["T1", "T2", "T3"], "annotated": annotated, "arcs": arcs,
               "refs": {"T1": first, "T2": second}}
    t1 = {"OM": [jitter(om[:700], sd), jitter(om[720:], 2 * sd), om[100:700] + np.array([0.0, -60.0]),
                 om[300:500] + np.array([0.0, -12.0]), line(2300, 2900, y)],
          "IM": [jitter(im[:600], sd)]}
    t2 = {"OM": [jitter(om[100:500] + shift, 2.0), jitter(second["cells"][0]["OM"][:400], sd)],
          "IM": [] if m == tune_a else [jitter(second["cells"][0]["IM"], 6.0)]}
    traced[m] = {"T1": t1, "T2": t2}

bag_a, bag_b = mod.new_bag(), rr.new_bag()
for m in (tune_a, tune_b):
    data = mod.MapData.__new__(mod.MapData)
    data.map, data.media, data.native, data.refs = m, media[m], None, refs[m]
    mod.add_to_bag(bag_a, data, traced[m])
    rr.add_to_bag(bag_b, m, refs[m], traced[m])
tune, reread = mod.score_autonomous_arm(bag_a, media), rr.score_arm(bag_b, media)


def flat(value, prefix=""):
    if isinstance(value, dict):
        for key in sorted(value, key=str):
            yield from flat(value[key], f"{prefix}/{key}")
    elif isinstance(value, (list, tuple)):
        for i, item in enumerate(value):
            yield from flat(item, f"{prefix}[{i}]")
    else:
        yield prefix, value


a, b = dict(flat(tune)), dict(flat(reread))
labels = [a.pop("/label"), b.pop("/label")]
worst, n_float, n_nan, unequal = 0.0, 0, 0, []
for key in sorted(set(a) & set(b)):
    x, y = a[key], b[key]
    if isinstance(x, (float, np.floating)) or isinstance(y, (float, np.floating)):
        x, y = float(x), float(y)
        if math.isnan(x) or math.isnan(y):
            n_nan += 1
            if not (math.isnan(x) and math.isnan(y)):
                unequal.append(key)
            continue
        n_float += 1
        worst = max(worst, abs(x - y))
    elif x != y:
        unequal.append(key)
same_bag = all(len(bag_a[k]) == len(bag_b[k]) and all(
    row_a["membrane"] == row_b["membrane"] and row_a["map"] == row_b["map"]
    and np.array_equal(row_a["pred_xy"], row_b["pred_xy"], equal_nan=True)
    and np.array_equal(row_a["ref_xy"], row_b["ref_xy"]) for row_a, row_b in zip(bag_a[k], bag_b[k]))
    for k in ("curves", "false_pos", "raw", "paired"))
keys = ("BF1_5px", "precision_5px", "recall_5px", "strict_pointwise_bf1_5px", "strict_pointwise_precision_5px",
        "strict_pointwise_recall_5px", "n_false_positive_points", "paired_bf1_5px", "coverage")
out.update(only_tune=sorted(set(a) - set(b)), only_reread=sorted(set(b) - set(a)), unequal=unequal, worst=worst,
           n_values=len(a), n_float=n_float, n_nan=n_nan, labels=labels, same_bag=same_bag,
           same_strict=bag_a["strict"] == bag_b["strict"], counts=[bag_a["n_arcs"], bag_b["n_arcs"], bag_a["tiles"],
                                                                 bag_b["tiles"], len(bag_b["strict"])],
           pooled={k: reread["pooled"][k] for k in keys},
           strata=[sorted(reread), sorted(reread["per_map"]), sorted(reread["by_media"])],
           constants=[[rr.MATCH_PX, rr.PAIR_SLACK_PX, rr.STRICT_TOLERANCE_PX, rr.REFERENCE_KIND, list(rr.MEMBRANES)],
                      [mod.TS.MATCH_PX, mod.TS.PAIR_SLACK_PX, mod.STRICT_TOLERANCE_PX, mod.REFERENCE_KIND,
                       list(mod.MEMBRANES)]],
           strata_def=[[list(map(list, map(lambda s: (s[0], list(s[1])), rr.STRATA)))],
                       [list(map(list, map(lambda s: (s[0], list(s[1])), mod.STRATA)))]])
print(json.dumps(mod.base.clean(out)))
"""


def test_v11_locked_reread_scoring_parity_with_the_tune_scorer(tmp_path):
    """``add_to_bag`` + ``score_arm`` of the re-read driver give the values of the tune scorer
    (``tb_1_19_v11_geometry.score_autonomous_arm``) on the same synthetic tiles: official false-positive-penalised
    and strict point-wise metrics, every stratum, to 1e-12."""
    out = _probe(_PROBE_REREAD_PARITY, tmp_path)
    assert out["only_tune"] == [] and out["only_reread"] == [] and out["unequal"] == []
    assert out["worst"] < 1e-12 and out["n_float"] >= 80 and out["n_values"] >= 150
    assert out["same_bag"] is True and out["same_strict"] is True
    assert out["counts"] == [2, 2, 4, 4, 6]                          # one arc per map scored, one skipped
    assert out["labels"][1] == REREAD_LABEL != out["labels"][0]
    assert out["constants"][0] == out["constants"][1] and out["strata_def"][0] == out["strata_def"][1]
    assert out["strata"] == [sorted(["pooled", "OM", "IM", "per_map", "by_media", "n_tiles", "n_arcs", "maps",
                                     "label"]), sorted([TUNE_A, TUNE_B]), ["lb", "r2a"]]
    pooled = out["pooled"]
    # The synthetic case is not degenerate: both scorers see misses, and the two metrics differ.
    assert 0.3 < pooled["BF1_5px"] < 0.99 and 0.3 < pooled["strict_pointwise_bf1_5px"] < 0.99
    assert pooled["n_false_positive_points"] >= 2 * 601
    assert pooled["strict_pointwise_precision_5px"] < pooled["precision_5px"] < 1.0
    assert pooled["recall_5px"] < 1.0 and 0.0 < pooled["paired_bf1_5px"] <= 1.0 and 0.0 < pooled["coverage"] < 1.0


# ---------------------------------------------------------------- 7b. refusals of the command line


def _reread_cli(*args):
    return subprocess.run([sys.executable, str(REREAD_SCRIPT), *map(str, args)], capture_output=True, text=True,
                          timeout=600, cwd=REPO, env=_child_env())


def _tree(root: Path) -> dict:
    return {str(p.relative_to(root)): (p.read_bytes() if p.is_file() else None) for p in sorted(root.rglob("*"))}


def test_v11_locked_reread_cli_refuses_before_anything_is_written(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    ckpt, out = work / "ckpt", work / "out"
    ckpt.mkdir()
    before = _tree(work)

    def refused(*args, text):
        done = _reread_cli(*args)
        assert done.returncode == 2, (args, done.returncode, done.stderr[-2000:])
        assert done.stderr.startswith("REFUSED: ") and text in done.stderr, (args, done.stderr[-2000:])
        assert done.stdout == "" and _tree(work) == before, args
        return done.stderr

    base = ("--ckpt-dirs", ckpt, "--out", out)
    confirm = "--confirm-human-reread-authorization"
    # 1. No human authorization: refused before the firewall, before any library and before any path is examined.
    stderr = refused(*base, text=confirm)
    assert "a human decision" in stderr and "--dry-run" in stderr
    refused(*base, "--with-ablation-b", "--device", "cpu", text=confirm)
    # 2. The sealed partition, a sealed SearchMap or a tune SearchMap in any path argument or in --maps.
    part = "sealed" "_test"
    for flag in ("--data-root", "--frozen-bundle", "--baseline-summary", "--split-path"):
        refused(*base, confirm, flag, work / part / "x", text=f"{flag} is refused: it names the sealed partition")
        refused(*base, "--dry-run", flag, work / part.upper(), text="it names the sealed partition")
        refused(*base, confirm, flag, work / f"{SEALED_A}.json", text=f"{flag} is refused: it names a sealed")
        refused(*base, confirm, flag, work / TUNE_A, text=f"{flag} is refused: it names a tune SearchMap")
    refused("--ckpt-dirs", ckpt, "--out", work / part / "out", confirm, text="--out is refused")
    refused("--ckpt-dirs", ckpt, "--out", work / TUNE_A, confirm, text="--out is refused: it names a tune")
    refused("--ckpt-dirs", ckpt, work / SEALED_A, "--out", out, confirm, text="--ckpt-dirs[1] is refused")
    refused("--ckpt-dirs", f"{ckpt},{work / TUNE_B}", "--out", out, confirm, text="--ckpt-dirs[1] is refused")
    locked = sorted(S.LOCKED_IDS)
    refused(*base, confirm, "--maps", *locked[:5], SEALED_A, text="--maps is refused: it names a sealed SearchMap")
    refused(*base, confirm, "--maps", *locked, TUNE_A, text="--maps is refused: it names a tune SearchMap")
    refused(*base, "--dry-run", "--maps", *locked[:5], text="--maps must be exactly the six locked-dev SearchMaps")
    refused(*base, confirm, "--maps", *locked, NOT_TUNE, text="--maps must be exactly the six")
    # 3. Malformed requests.
    refused(*base, confirm, "--workers", "0", text="--workers must be within 1..24")
    refused(*base, confirm, "--tta", "8", text="invalid arguments")
    refused("--out", out, confirm, text="invalid arguments")                   # no --ckpt-dirs
    refused(*base, confirm, "--allow-sealed", text="invalid arguments")
    # 4. --out exists (empty or not): refused under the locked firewall, and the folder is left as it was.
    empty, full = work / "empty_out", work / "full_out"
    empty.mkdir()
    full.mkdir()
    (full / "earlier.json").write_text('{"kept": true}', encoding="utf-8")
    (work / "file_out").write_text("x", encoding="utf-8")
    before = _tree(work)
    digest = ("--bundle-sha256", _sha256(FREEZE_DIR / "frozen_bundle.json"))
    for mode in (confirm, "--dry-run"):
        for target in (empty, full):
            refused("--ckpt-dirs", ckpt, "--out", target, mode, *digest, text="--out already exists")
        refused("--ckpt-dirs", ckpt, "--out", work / "file_out", mode, *digest,
                text="--out refused (NotADirectoryError)")
    refused("--ckpt-dirs", ckpt, "--out", work / "file_out" / "below", confirm, *digest, text="--out refused")
    os.symlink(empty, work / "link_out")
    before = _tree(work)
    refused("--ckpt-dirs", ckpt, "--out", work / "link_out" / "new", confirm, *digest, text="--out refused")
    refused("--ckpt-dirs", ckpt, "--out", work / "link_out", confirm, *digest, text="--out refused")
    # 5. The independent bundle digest: absent, malformed or another bundle's, in a live run and in a dry run.
    good = digest[1]
    for mode in (confirm, "--dry-run"):
        refused(*base, mode, text="--bundle-sha256 is required")
        for bad in (good.upper(), good[:63], good + "0", "g" * 64, "", "sha256:" + good[:57], f" {good[:63]}"):
            refused(*base, mode, f"--bundle-sha256={bad}", text="--bundle-sha256 is not a SHA-256 digest")
        refused(*base, mode, "--bundle-sha256", text="invalid arguments")           # the option without a value
        # A well-formed digest of other bytes: the committed bundle is refused before it is parsed.
        stderr = refused(*base, mode, "--bundle-sha256", "0" * 64, text="SHA-256 differs from --bundle-sha256")
        assert "not the authorized frozen bundle" in stderr and "hold no b1_fold" not in stderr
    # 6. No option may be abbreviated: a prefix of an option name is an unknown argument.
    for mode in (confirm, "--dry-run"):
        for short in ("--con", "--conf", "--confirm", "--confirm-human-reread-authorizatio"):
            refused(*base, short, *digest, text="invalid arguments")
            refused(*base, short, "--dry-run", *digest, text="invalid arguments")
        for short in ("--dry", "--dr", "--dry-ru"):
            refused(*base, short, *digest, text="invalid arguments")
            refused(*base, confirm, short, *digest, text="invalid arguments")
        for short in ("--bun", "--bundle", "--bundle-sha", "--bundle-sha25"):
            refused(*base, mode, short, good, text="invalid arguments")
        refused(*base, mode, *digest, "--with-ablation", text="invalid arguments")
        refused("--ckpt", ckpt, "--out", out, mode, *digest, text="invalid arguments")
        refused(*base, mode, *digest, "--frozen", FREEZE_DIR / "frozen_bundle.json", text="invalid arguments")
    # The usage text states the dry run, the authorization flag and the bundle digest.
    usage = _reread_cli("--help")
    assert usage.returncode == 0 and confirm in usage.stdout and "--dry-run" in usage.stdout
    assert "--bundle-sha256 SHA256" in usage.stdout


# ---------------------------------------------------------------- 7c. synthetic repository, data root, checkpoints

_REREAD_DRIVER_HEAD = r"""
import contextlib, hashlib, importlib.util, io, json, os, shutil, struct, sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

script, freeze_script, tmp, repo = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


mod, fr = load("v11_reread_probe", script), load("v11_freeze_probe", freeze_script)
from mic_agent.tilebac_1_19 import geometry_b1_1 as B
from mic_agent.tilebac_1_19 import geometry_v11 as V
from mic_agent.tilebac_1_19 import isolation, locked_eval
from mic_agent.tilebac_1_19 import schema as S

LOCKED, TUNE, SEALED = sorted(S.LOCKED_IDS), sorted(S.TUNE_IDS), sorted(S.SEALED_IDS)
SIZE, CY, SHIFT = 640, 250.0, 100.0
CX = {"t1": 300.0, "t2": 300.0 - SHIFT}                # t2 images the same cell, 100 px further left
CHANNELS = (8, 8, 16, 16, 16)
fake = tmp / "repo"                                    # a synthetic repository copy: the pinned files only
data_root = fake / mod.DEFAULT_DATA_ROOT
ckpt_dir = fake / "ckpt"
out = {}


def scene(cx, seed):
    # An elliptical cell with an OM fringe (radius 120) and an IM fringe (radius 108); analytic Stage-1 maps.
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    radius = np.hypot((xx - cx) / 1.25, yy - CY)
    rng = np.random.default_rng(seed)
    tile = (rng.normal(0.0, 0.25, (SIZE, SIZE)) - 2.0 * np.exp(-(radius - 120.0) ** 2 / 4.5)
            - 2.0 * np.exp(-(radius - 108.0) ** 2 / 4.5))
    y4, x4 = np.mgrid[0:SIZE // 4, 0:SIZE // 4]
    radius_4x = np.hypot((4.0 * x4 + 1.5 - cx) / 1.25, 4.0 * y4 + 1.5 - CY)

    def ridge(distance_1x):
        return np.exp(-(distance_1x / 4.0) ** 2 / (2.0 * 0.9 ** 2)).astype(np.float32)

    from scipy import ndimage
    prob = {"om_int": ndimage.gaussian_filter((radius_4x < 120.0).astype(np.float32), 0.7),
            "om_bnd": ridge(radius_4x - 120.0), "im_bnd": ridge(radius_4x - 108.0)}
    return np.clip(np.rint(400.0 * tile), -32768, 32767).astype("<i2"), prob


def write_mrc(path, data):
    ny, nx = data.shape
    header = bytearray(1024)
    struct.pack_into("<4i", header, 0, nx, ny, 1, 1)                               # nx, ny, nz, mode 1 (int16)
    struct.pack_into("<3i", header, 28, nx, ny, 1)
    struct.pack_into("<3f", header, 40, nx * S.PIXEL_NM * 10, ny * S.PIXEL_NM * 10, 10.0)
    struct.pack_into("<3f", header, 52, 90.0, 90.0, 90.0)
    struct.pack_into("<3i", header, 64, 1, 2, 3)
    struct.pack_into("<3f", header, 76, float(data.min()), float(data.max()), float(data.mean()))
    struct.pack_into("<2i", header, 88, 0, 0)
    struct.pack_into("<i", header, 108, 20140)
    header[208:212] = b"MAP "
    header[212:216] = bytes([0x44, 0x44, 0x00, 0x00])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(header) + np.ascontiguousarray(data, dtype="<i2").tobytes())


def ring(cx, a, b):
    t = np.linspace(0.0, 2.0 * np.pi, 360, endpoint=False)
    return [[round(float(cx + a * np.cos(v)), 3), round(float(CY + b * np.sin(v)), 3)] for v in t]


def tile_rel(m, t):
    return f"raw/uldm_tiles/{m}/shared_{t}.mrc"


IMAGES = {t: scene(CX[t], seed) for t, seed in (("t1", 11), ("t2", 12))}
METADATA_COLUMNS = ["searchmap_id", "kind", "media", "dev_fold", "tile_stem", "acq_order_idx", "mrc_rel", "nx", "ny",
                    "mode", "nsymbt", "mrc_pixel_size_nm_x", "dmin", "dmax", "dmean", "defocus_um",
                    "applied_defocus_um", "dose_e_per_A2"]


def metadata_rows(change=None):
    decoy, rows = TUNE[0], []
    for m in LOCKED + [decoy]:
        fold = 0 if m == decoy else 2 if LOCKED.index(m) < 3 else 3
        media = "r2a" if m == decoy or LOCKED.index(m) % 2 == 0 else "lb"
        for i, t in enumerate(("t1", "t2")):
            rel = tile_rel(m, t) if m != decoy else "raw/uldm_tiles/decoy_absent.mrc"
            rows.append(dict(zip(METADATA_COLUMNS, [m, "tile", media, fold, t, i, rel, SIZE, SIZE, 1, 0, S.PIXEL_NM,
                                                    -900.0, 400.0, -10.0, -5.0, -5.0, 1.0])))
        rows.append(dict(zip(METADATA_COLUMNS, [m, "stitched_montage", media, fold, "", 0, "", 2 * SIZE, SIZE, 1, 0,
                                                S.PIXEL_NM, 0.0, 0.0, 0.0, -5.0, -5.0, 1.0])))
    return change(rows) if change else rows


def write_metadata(change=None):
    rows = metadata_rows(change)
    text = "\n".join([",".join(METADATA_COLUMNS)] + [",".join(str(r[c]) for c in METADATA_COLUMNS) for r in rows])
    (data_root / "index" / "mrc_metadata_dev.csv").write_text(text + "\n", encoding="utf-8")


def build_data():
    decoy = TUNE[0]
    for sub in ("index", "aligned", "annotations"):
        (data_root / sub).mkdir(parents=True, exist_ok=True)
    for m in LOCKED:
        for t in ("t1", "t2"):
            write_mrc(data_root / tile_rel(m, t), IMAGES[t][0])
    split = {m: {"media": "r2a" if i % 2 == 0 else "lb", "dev_fold": 2 if i < 3 else 3} for i, m in enumerate(LOCKED)}
    split[decoy] = {"media": "r2a", "dev_fold": 0}
    (data_root / "index" / "split_audit.json").write_text(json.dumps({"dev_searchmaps": split}), encoding="utf-8")
    write_metadata()

    def seam(neighbor, x0, x1):
        return {"neighbor_tile": neighbor, "overlap_x0_native": x0, "overlap_x1_native": x1, "overlap_y0_native": 0,
                "overlap_y1_native": SIZE, "seam_mid_x_native": 630.0, "seam_mid_y_native": SIZE / 2.0}

    pair = {"t1": [seam("t2", SHIFT, SIZE)], "t2": [seam("t1", 0, SIZE - SHIFT)]}
    (data_root / "aligned" / "seam_geometry_dev.json").write_text(
        json.dumps({m: {"tiles": pair} for m in LOCKED + [decoy]}), encoding="utf-8")
    columns = ["searchmap_id", "media", "dev_fold", "tile_a", "tile_b", "earlier_tile", "later_tile",
               "overlap_w_native_px", "overlap_h_native_px", "shift_b_to_a_dx_native_px",
               "shift_b_to_a_dy_native_px", "ncc_montage_init", "ncc_refined"]
    rows = [",".join(columns)] + [",".join(map(str, [m, split[m]["media"], split[m]["dev_fold"], "t1", "t2", "t1",
                                                     "t2", SIZE - SHIFT, SIZE, SHIFT, 0.0, 0.85, 0.9]))
                                  for m in LOCKED + [decoy]]
    (data_root / "index" / "tile_overlaps_dev.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    lines = [json.dumps({"searchmap_id": m, "dev_fold": split[m]["dev_fold"], "tile_stem": "t1", "quad_rc": [0, 0],
                         "source_patch": f"{m}_t1_q00",
                         "instances": [{"ann_id": 1, "boundary": "OM",
                                        "segmentation_native_xy": [ring(CX["t1"], 150.0, 120.0)]},
                                       {"ann_id": 2, "boundary": "IM",
                                        "segmentation_native_xy": [ring(CX["t1"], 135.0, 108.0)]}]})
             for m in LOCKED + [decoy]]
    (data_root / "annotations" / mod.ANNOTATION_NAME).write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_checkpoints(folder, half=()):
    folder.mkdir(parents=True, exist_ok=True)
    for k in range(5):
        torch.manual_seed(100 + k)
        state = V.RegionRimUNet4x(2, CHANNELS).state_dict()
        if k in half:
            state = {name: value.half() for name, value in state.items()}
        torch.save({"state_dict": state, "fold": k, "arch": "RegionRimUNet4x", "train": TUNE[:6],
                    "early_stop": [TUNE[6]], "in_channels": 2, "channels": list(CHANNELS)},
                   folder / f"b1_fold_{k}.pt")


def pin_checkpoints(folder):
    # Point the freeze generator and the pinned digests at the synthetic checkpoints of ``folder``.
    files = {k: folder / f"b1_fold_{k}.pt" for k in range(5)}
    fr.CHECKPOINTS = {k: (str(p.relative_to(fake)), p.stat().st_size, hashlib.sha256(p.read_bytes()).hexdigest())
                      for k, p in files.items()}
    fr.TOTAL_BYTES = sum(v[1] for v in fr.CHECKPOINTS.values())
    B.FROZEN_B1_CKPT_SHA256.clear()
    B.FROZEN_B1_CKPT_SHA256.update({k: v[2] for k, v in fr.CHECKPOINTS.items()})


def baseline_summary(pooled=0.5):
    def metrics(value):
        return {"BF1_5px": value, "precision_5px": 0.9, "recall_5px": 0.4, "coverage": 0.5, "median_disp_px": 2.0,
                "ordering_error": 0.0, "border_closures": 0, "n_eligible_rows": 1000,
                "reference_kind": "prior_contour"}
    return {"label": "synthetic_baseline", "split": "synthetic", "s0": {
        "pooled": {"metrics": metrics(pooled)},
        "per_map": {m: {"pooled": metrics(0.45 + 0.01 * i)} for i, m in enumerate(LOCKED)}}}


def write_bundle(verification=None):
    argv = ["--out", str(fake / fr.OUT_REL)]
    if verification is not None:
        (tmp / "verification.json").write_text(json.dumps(verification), encoding="utf-8")
        argv += ["--verification", str(tmp / "verification.json")]
    stdout, stderr = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        code = fr.main(argv)
    return code, stdout.getvalue(), stderr.getvalue()


def build_repo():
    assert tuple(fr.V0_LIBRARY_PATHS) == tuple(locked_eval.FROZEN_M3_PATHS)
    assert tuple(fr.V0_EVALUATOR_PATHS) == tuple(mod.V0_EVALUATOR_PATHS)
    for rel in list(mod.V11_CODE_PATHS) + list(fr.V0_LIBRARY_PATHS) + list(fr.V0_EVALUATOR_PATHS) + [
            fr.SPLIT_REL, fr.AMENDMENT_REL]:
        (fake / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(repo / rel, fake / rel)
    (fake / fr.BASELINE_REL).parent.mkdir(parents=True, exist_ok=True)
    (fake / fr.BASELINE_REL).write_text(json.dumps(baseline_summary()), encoding="utf-8")
    write_checkpoints(ckpt_dir)
    mod.REPO = fr.REPO = fake
    fr.git = lambda *a: SimpleNamespace(returncode=1, stdout="", stderr="")     # not a Git tree: nothing is tracked
    note = {"command": "synthetic repository copy: no Git history"}
    fr.zero_diff_check = lambda: {"head": None, "ok": True, "frozen_result_folders": note,
                                  "frozen_v0_1_0_modules": note, "frozen_v0_1_0_evaluator": note,
                                  "untouched_v1_1_0": note}
    pin_checkpoints(ckpt_dir)


def run_main(*args):
    # ``main`` of the re-read driver in this process: (exit code or exception name, stdout, stderr).
    stdout, stderr = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        try:
            code = mod.main([str(a) for a in args])
        except BaseException as exc:
            code = type(exc).__name__
    return [code, stdout.getvalue(), stderr.getvalue()]


def tree(root):
    return sorted(str(p.relative_to(root)) for p in root.rglob("*"))


def bundle_digest():
    # ``--bundle-sha256`` of the bundle file as it is on disk now (what a human who authorizes it would pass).
    return ["--bundle-sha256", hashlib.sha256(bundle_path.read_bytes()).hexdigest()]


build_repo()
build_data()
bundle_path = fake / fr.OUT_REL / "frozen_bundle.json"
"""


def _reread_driver(tail: str, tmp_path, timeout=1800) -> dict:
    done = subprocess.run([sys.executable, "-c", _REREAD_DRIVER_HEAD + tail, str(REREAD_SCRIPT), str(FREEZE_SCRIPT),
                           str(tmp_path), str(REPO)], capture_output=True, text=True, timeout=timeout, cwd=REPO,
                          env=_child_env())
    assert done.returncode == 0, done.stderr[-6000:]
    lines = [row for row in done.stdout.splitlines() if row.startswith("RESULT ")]
    assert len(lines) == 1, done.stdout[-2000:]
    return json.loads(lines[0][len("RESULT "):])


# ---------------------------------------------------------------- 7d. freeze generator and fail-closed preflight

_REREAD_DRIVER_REFUSALS = r"""
# ---- the freeze generator on the synthetic repository
first = write_bundle()
raw = bundle_path.read_bytes()
notes = (bundle_path.parent / "NOTES.md").read_text(encoding="utf-8")
bundle = json.loads(raw)
again = write_bundle()
out["freeze"] = {
    "code": [first[0], again[0]], "printed": json.loads(first[1]), "sha256": hashlib.sha256(raw).hexdigest(),
    "deterministic": bundle_path.read_bytes() == raw, "files": tree(bundle_path.parent),
    "code_paths": sorted(bundle["code_hashes"]), "n_library": len(bundle["v0_1_0_library_hashes"]),
    "evaluator_paths": sorted(bundle["v0_1_0_evaluator_hashes"]),
    "evaluator_in_library": sorted(set(bundle["v0_1_0_evaluator_hashes"]) & (
        set(bundle["v0_1_0_library_hashes"]) | set(bundle["code_hashes"]))),
    "notes_evaluator": "`v0_1_0_evaluator_hashes`: 1 frozen `v0.1.0` evaluator module "
                       "(`src/mic_agent/tilebac_1_19/locked_eval.py`)" in notes,
    "notes_digest": "`--bundle-sha256 " + hashlib.sha256(raw).hexdigest() + "`" in notes,
    "hashes_match": all(hashlib.sha256((fake / rel).read_bytes()).hexdigest() == digest
                        for rel, digest in {**bundle["code_hashes"], **bundle["v0_1_0_library_hashes"],
                                            **bundle["v0_1_0_evaluator_hashes"]}.items()),
    "bundle": {k: bundle[k] for k in ("schema", "version", "label", "primary_arm", "optional_ablation_arm",
                                      "ensemble_rule", "tta", "thresholds", "sealed_test_excluded", "verification",
                                      "training_epochs_on_locked_dev", "falsification_bar", "reread_driver",
                                      "checkpoints_total_bytes", "gpu_h", "colab_calls", "reruns")},
    "checkpoints": bundle["checkpoints"], "notes_names_sha": hashlib.sha256(raw).hexdigest() in notes,
    "notes_not_accessed": "**`locked_dev` and `sealed_test` were NOT accessed.**" in notes,
    "notes_verification": "- not recorded" in notes}
verified = write_bundle({"commands": [{"command": "pytest -q", "result": "0 failed"}], "status": "recorded"})
with_verification = json.loads(bundle_path.read_bytes())
out["freeze"]["verification"] = [verified[0], with_verification["verification"],
                                 "| `pytest -q` | 0 failed |" in (bundle_path.parent / "NOTES.md").read_text("utf-8"),
                                 {k: v for k, v in with_verification.items() if k != "verification"}
                                 == {k: v for k, v in bundle.items() if k != "verification"}]
write_bundle()
assert bundle_path.read_bytes() == raw

# A refusal of the generator writes nothing.
target = ckpt_dir / "b1_fold_3.pt"
blob = target.read_bytes()
target.write_bytes(blob[:-1] + bytes([blob[-1] ^ 1]))
refused = write_bundle()
out["freeze"]["tampered_checkpoint"] = [refused[0], refused[2], bundle_path.read_bytes() == raw]
target.write_bytes(blob)
fr.git = lambda *a: SimpleNamespace(returncode=0, stdout="", stderr="")
refused = write_bundle()
out["freeze"]["tracked_checkpoint"] = [refused[0], refused[2], bundle_path.read_bytes() == raw]
fr.git = lambda *a: SimpleNamespace(returncode=1, stdout="", stderr="")
(fake / fr.AMENDMENT_REL).rename(tmp / "amendment.md")
refused = write_bundle()
out["freeze"]["missing_amendment"] = [refused[0], refused[2], bundle_path.read_bytes() == raw]
(tmp / "amendment.md").rename(fake / fr.AMENDMENT_REL)

# ---- the re-read driver: dry run and fail-closed preflight under the real LOCKED_DEV_ONCE firewall
target_out = tmp / "reread_out"
base = ["--ckpt-dirs", ckpt_dir, "--out", target_out]
events = []


def watch(event, args):                                    # every open below the data root, allowed or not
    if event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
        text = os.path.abspath(os.fsdecode(os.fspath(args[0])))
        if text.startswith(str(data_root)):
            events.append(os.path.basename(text))


sys.addaudithook(watch)
dry = run_main(*base, "--dry-run", *bundle_digest())
out["dry"] = {"code": dry[0], "report": json.loads(dry[1]) if dry[0] == 0 else dry[2], "data_opens": list(events),
              "out_exists": os.path.lexists(target_out), "mode": isolation.current_mode(),
              "locked": isolation.is_locked()}
out["dry_ablation"] = json.loads(run_main(*base, "--dry-run", "--with-ablation-b", *bundle_digest())[1])["arms"]
cases = {}
SOUND = hashlib.sha256(raw).hexdigest()                 # the digest of the sound, authorized bundle


def case(name, *args, mode="--dry-run", digest="on_disk"):
    # ``digest``: "on_disk" authorizes the bundle file as it is now (so the checks after the digest are reached),
    # None passes no --bundle-sha256, any other text is passed as it is.
    extra = [] if digest is None else ["--bundle-sha256", digest] if digest != "on_disk" else (
        bundle_digest() if bundle_path.is_file() else ["--bundle-sha256", SOUND])
    code, stdout, stderr = run_main(*(args or base), mode, *extra)
    cases[name] = {"code": code, "stderr": stderr.strip(), "stdout": stdout, "out_exists": os.path.lexists(target_out)}


def with_bundle(name, change, mode="--dry-run", digest="on_disk"):
    edited = json.loads(raw)
    change(edited)
    bundle_path.write_text(json.dumps(edited, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    try:
        case(name, mode=mode, digest=digest)
    finally:
        bundle_path.write_bytes(raw)


def with_file(name, path, new_bytes, mode="--dry-run"):
    kept = path.read_bytes() if path.exists() else None
    if new_bytes is None:
        path.rename(tmp / "set_aside")
    else:
        path.write_bytes(new_bytes)
    try:
        case(name, mode=mode)
    finally:
        if new_bytes is None:
            (tmp / "set_aside").rename(path)
        else:
            path.write_bytes(kept)


confirm = "--confirm-human-reread-authorization"
case("no_authorization", *base, mode="--device=cpu")
own = "scripts/tb_1_19_v11_locked_reread.py"
with_bundle("code_hash_tampered", lambda b: b["code_hashes"].update({own: "0" * 64}))
with_bundle("code_hash_tampered_live", lambda b: b["code_hashes"].update({own: "0" * 64}), mode=confirm)
with_bundle("code_hash_swapped", lambda b: b["code_hashes"].update(
    {own: b["code_hashes"]["scripts/tb_1_19_v11_freeze.py"]}))
with_bundle("code_path_dropped", lambda b: b["code_hashes"].pop("scripts/tb_1_19_v11_freeze.py"))
with_bundle("code_path_added", lambda b: b["code_hashes"].update({"scripts/tb_1_19_freeze.py": "0" * 64}))
with_bundle("library_hash_tampered", lambda b: b["v0_1_0_library_hashes"].update(
    {"src/mic_agent/tilebac_1_19/isolation.py": "f" * 64}))
with_bundle("no_code_hashes", lambda b: b.pop("code_hashes"))
with_file("code_file_changed", fake / own, (fake / own).read_bytes() + b"\n# changed after the freeze\n")
with_file("library_file_changed", fake / "src/mic_agent/tilebac_1_19/unet.py", b"# replaced\n")
with_file("code_file_absent", fake / "colab/run_1_19_v11_geom.py", None)
# The frozen v0.1.0 evaluator module is pinned on its own and re-hashed like every other code file.
evaluator_rel = "src/mic_agent/tilebac_1_19/locked_eval.py"
with_bundle("evaluator_hash_tampered", lambda b: b["v0_1_0_evaluator_hashes"].update({evaluator_rel: "0" * 64}))
with_bundle("evaluator_hash_tampered_live", lambda b: b["v0_1_0_evaluator_hashes"].update({evaluator_rel: "0" * 64}),
            mode=confirm)
with_bundle("evaluator_hash_swapped", lambda b: b["v0_1_0_evaluator_hashes"].update(
    {evaluator_rel: b["v0_1_0_library_hashes"]["src/mic_agent/tilebac_1_19/isolation.py"]}))
with_bundle("evaluator_hashes_missing", lambda b: b.pop("v0_1_0_evaluator_hashes"))
with_bundle("evaluator_hashes_missing_live", lambda b: b.pop("v0_1_0_evaluator_hashes"), mode=confirm)
with_bundle("evaluator_hashes_empty", lambda b: b.update(v0_1_0_evaluator_hashes={}))
with_bundle("evaluator_path_added", lambda b: b["v0_1_0_evaluator_hashes"].update(
    {"src/mic_agent/tilebac_1_19/isolation.py": b["v0_1_0_library_hashes"]["src/mic_agent/tilebac_1_19/isolation.py"]}))
with_bundle("evaluator_path_replaced", lambda b: b.update(v0_1_0_evaluator_hashes={
    "src/mic_agent/tilebac_1_19/isolation.py": b["v0_1_0_library_hashes"]["src/mic_agent/tilebac_1_19/isolation.py"]}))
with_file("evaluator_file_changed", fake / evaluator_rel, (fake / evaluator_rel).read_bytes() + b"\n# changed\n")
with_file("evaluator_file_absent", fake / evaluator_rel, None)
# The independent digest: absent, malformed, and a bundle that is not the authorized one. A substituted bundle is
# refused on its digest, before it is parsed: its own (self-consistent or edited) pins are never looked at.
case("no_bundle_digest", digest=None)
case("no_bundle_digest_live", mode=confirm, digest=None)
case("bundle_digest_upper", digest=SOUND.upper())
case("bundle_digest_short", digest=SOUND[:63])
case("bundle_digest_not_hex", digest="z" * 64, mode=confirm)
case("bundle_digest_other", digest="0" * 64)
case("bundle_digest_other_live", digest="0" * 64, mode=confirm)
assert write_bundle({"commands": [], "status": "another valid bundle"})[0] == 0
other_raw = bundle_path.read_bytes()
assert other_raw != raw and json.loads(other_raw)["code_hashes"] == bundle["code_hashes"]
case("bundle_substituted_valid", digest=SOUND)
case("bundle_substituted_valid_live", digest=SOUND, mode=confirm)
case("bundle_substituted_valid_own_digest_ok")           # the same file under its own digest verifies
bundle_path.write_bytes(raw)
with_bundle("bundle_substituted_bad_code_pin", lambda b: b["code_hashes"].update({own: "0" * 64}), digest=SOUND)
with_bundle("bundle_substituted_lower_bar", lambda b: b["falsification_bar"].update(delta_bf1_min=0.0),
            digest=SOUND, mode=confirm)
with_bundle("bundle_substituted_other_checkpoint", lambda b: b["checkpoints"]["2"].update(sha256="0" * 64),
            digest=SOUND)
bundle_path.write_bytes(b"{not json")
case("bundle_substituted_not_json", digest=SOUND)
bundle_path.write_bytes(raw)
with_bundle("wrong_schema", lambda b: b.update(schema="tb_1_19_v11_frozen_bundle_v0"))
with_bundle("other_primary_arm", lambda b: b.update(primary_arm="B1.1-B"))
with_bundle("other_thresholds", lambda b: b["thresholds"].update(t_bnd=0.40))
with_bundle("extra_threshold", lambda b: b["thresholds"].update(t_im=0.5))
with_bundle("lower_bar", lambda b: b["falsification_bar"].update(delta_bf1_min=0.01))
with_bundle("fewer_maps_needed", lambda b: b["falsification_bar"].update(maps_won_min=4))
with_bundle("sealed_not_excluded", lambda b: b.update(sealed_test_excluded=False))
with_bundle("other_ensemble", lambda b: b.update(ensemble_rule="best_single_fold"))
with_bundle("baseline_value_edited", lambda b: b["falsification_bar"].update(v0_1_0_baseline_pooled_bf1_5px=0.4))
with_bundle("split_pin_edited", lambda b: b["split_1_19_v2"].update(sha256="0" * 64))
with_bundle("amendment_pin_edited", lambda b: b["protocol_amendment_3c"].update(sha256="0" * 64))
with_bundle("baseline_pin_other_path", lambda b: b["v0_1_0_locked_summary"].update(path="other/summary.json"))
with_bundle("pin_absolute_path", lambda b: b["split_1_19_v2"].update(path=str(fake / fr.SPLIT_REL)))
with_file("bundle_not_json", bundle_path, b"{not json")
with_file("bundle_absent", bundle_path, None)
with_file("baseline_changed", fake / fr.BASELINE_REL, json.dumps(baseline_summary(0.4)).encode())
with_file("amendment_changed", fake / fr.AMENDMENT_REL, (fake / fr.AMENDMENT_REL).read_bytes() + b"\nlater edit\n")
with_file("split_changed", fake / fr.SPLIT_REL, (fake / fr.SPLIT_REL).read_bytes() + b" ")
# Checkpoints: absent, altered (same length), truncated, pinned elsewhere, twice, through a link.
with_file("checkpoint_absent", ckpt_dir / "b1_fold_3.pt", None)
with_file("checkpoint_absent_live", ckpt_dir / "b1_fold_3.pt", None, mode=confirm)
with_file("checkpoint_wrong_sha", ckpt_dir / "b1_fold_3.pt", blob[:-1] + bytes([blob[-1] ^ 1]))
with_file("checkpoint_wrong_sha_live", ckpt_dir / "b1_fold_3.pt", blob[:-1] + bytes([blob[-1] ^ 1]), mode=confirm)
with_file("checkpoint_truncated", ckpt_dir / "b1_fold_0.pt", (ckpt_dir / "b1_fold_0.pt").read_bytes()[:-8])
with_bundle("checkpoint_bundle_sha_edited", lambda b: b["checkpoints"]["2"].update(sha256="0" * 64))
with_bundle("checkpoint_not_fp32_in_bundle", lambda b: b["checkpoints"]["2"].update(dtype="float16"))
with_bundle("checkpoint_in_git", lambda b: b["checkpoints"]["2"].update(in_git=True))
with_bundle("checkpoint_total_edited", lambda b: b.update(checkpoints_total_bytes=1))
with_bundle("four_checkpoints", lambda b: b["checkpoints"].pop("4"))
kept_pin = B.FROZEN_B1_CKPT_SHA256[1]
B.FROZEN_B1_CKPT_SHA256[1] = "0" * 64                    # the bundle agrees with the file, the library pin does not
case("checkpoint_library_pin_differs")
B.FROZEN_B1_CKPT_SHA256[1] = kept_pin
case("checkpoint_empty_folder", "--ckpt-dirs", tmp, "--out", target_out)
case("checkpoint_folder_absent", "--ckpt-dirs", tmp / "no_such_folder", "--out", target_out)
second = tmp / "second"
second.mkdir()
shutil.copyfile(ckpt_dir / "b1_fold_4.pt", second / "b1_fold_4.pt")
case("checkpoint_twice", "--ckpt-dirs", ckpt_dir, second, "--out", target_out)
linked = tmp / "linked"
linked.mkdir()
for k in range(5):
    os.symlink(ckpt_dir / f"b1_fold_{k}.pt", linked / f"b1_fold_{k}.pt")
case("checkpoint_link", "--ckpt-dirs", linked, "--out", target_out)
os.symlink(ckpt_dir, tmp / "linked_folder")
case("checkpoint_folder_link", "--ckpt-dirs", tmp / "linked_folder", "--out", target_out)
split_dir = tmp / "split_ckpt"
split_dir.mkdir()
(ckpt_dir / "b1_fold_4.pt").rename(split_dir / "b1_fold_4.pt")
case("checkpoint_two_folders_ok", "--ckpt-dirs", f"{ckpt_dir},{split_dir}", "--out", target_out)
(split_dir / "b1_fold_4.pt").rename(ckpt_dir / "b1_fold_4.pt")

# A half-precision checkpoint that the bundle and the library pin both name is still refused (fp32 only).
half_dir = fake / "ckpt_half"
write_checkpoints(half_dir, half=(2,))
pin_checkpoints(half_dir)
write_bundle()
half_bundle = json.loads(bundle_path.read_bytes())
case("checkpoint_float16", "--ckpt-dirs", half_dir, "--out", target_out)
case("checkpoint_float16_live", "--ckpt-dirs", half_dir, "--out", target_out, mode=confirm)
half_raw = (half_dir / "b1_fold_2.pt").read_bytes()
out["half"] = {"storage": mod.checkpoint_storage_types(half_raw),
               "storage_fp32": mod.checkpoint_storage_types((half_dir / "b1_fold_1.pt").read_bytes()),
               "pinned_in_bundle": half_bundle["checkpoints"]["2"]["sha256"] == hashlib.sha256(half_raw).hexdigest(),
               "tensor_problems": len(mod.tensor_dtype_problems(torch.load(io.BytesIO(half_raw))["state_dict"])),
               "tensor_problems_fp32": mod.tensor_dtype_problems(
                   torch.load(ckpt_dir / "b1_fold_1.pt")["state_dict"]),
               "mixed": mod.tensor_dtype_problems({"a": torch.zeros(2), "b": torch.zeros(2, dtype=torch.float64),
                                                   "c": torch.zeros(2, dtype=torch.int64), "d": [0.0]})}
# verify_checkpoints called directly, and load_models on a file that changes after it was verified.
pin_checkpoints(ckpt_dir)
bundle_path.write_bytes(raw)


def refusal(call):
    try:
        call()
    except mod.Refused as exc:
        return str(exc)
    except BaseException as exc:
        return "OTHER " + type(exc).__name__
    return None


verified_files = mod.verify_checkpoints([str(ckpt_dir)], bundle)
out["verify"] = {
    "ok": [sorted(verified_files), sorted({tuple(v["storage_types"]) for v in verified_files.values()}),
           all(v["sha256"] == bundle["checkpoints"][str(k)]["sha256"] for k, v in verified_files.items())],
    "half": refusal(lambda: mod.verify_checkpoints([str(half_dir)], half_bundle,
                                                   {k: v["sha256"] for k, v in map(
                                                       lambda kv: (int(kv[0]), kv[1]),
                                                       half_bundle["checkpoints"].items())})),
    "real_pins": refusal(lambda: mod.verify_checkpoints([str(ckpt_dir)], bundle, {
        0: "97b3d34dac5c7877afc5f9c0ff2d2b2cff10128100f9901c9c07b572ffb51ab9", **{
            k: B.FROZEN_B1_CKPT_SHA256[k] for k in range(1, 5)}})),
    "no_folder": refusal(lambda: mod.verify_checkpoints([], bundle)),
    "not_a_zip": None}
plain = tmp / "plain"
plain.mkdir()
for k in range(5):
    (plain / f"b1_fold_{k}.pt").write_bytes(bytes([65 + k]) * 512)
plain_bundle = json.loads(raw)
for k in range(5):
    plain_bundle["checkpoints"][str(k)].update(bytes=512, sha256=hashlib.sha256(bytes([65 + k]) * 512).hexdigest())
plain_bundle["checkpoints_total_bytes"] = 5 * 512
out["verify"]["not_a_zip"] = refusal(lambda: mod.verify_checkpoints(
    [str(plain)], plain_bundle, {k: plain_bundle["checkpoints"][str(k)]["sha256"] for k in range(5)}))
models = mod.load_models(verified_files, "cpu")
out["verify"]["loaded"] = [sorted(models), type(models[0]).__name__, list(models[0].channels),
                           sorted({str(p.dtype) for m in models.values() for p in m.parameters()})]
target.write_bytes(blob[:-1] + bytes([blob[-1] ^ 1]))
out["verify"]["changed_after_check"] = refusal(lambda: mod.load_models(verified_files, "cpu"))
target.write_bytes(blob)
payload = torch.load(ckpt_dir / "b1_fold_0.pt")
swaps = {"other_fold": dict(payload, fold=1), "other_arch": dict(payload, arch="UNet"),
         "locked_training_map": dict(payload, train=TUNE[:5] + [LOCKED[0]]), "no_roles": dict(payload, train=[],
                                                                                              early_stop=[]),
         "no_state": {k: v for k, v in payload.items() if k != "state_dict"},
         "misfit": dict(payload, channels=[8, 8, 8, 8, 8])}
out["verify"]["payload"] = {}
for name, changed in swaps.items():
    buffer = io.BytesIO()
    torch.save(changed, buffer)
    (ckpt_dir / "b1_fold_0.pt").write_bytes(buffer.getvalue())
    entry = dict(verified_files[0], sha256=hashlib.sha256(buffer.getvalue()).hexdigest())
    out["verify"]["payload"][name] = refusal(lambda: mod.load_models({**verified_files, 0: entry}, "cpu"))
torch.save(payload, ckpt_dir / "b1_fold_0.pt")
assert hashlib.sha256((ckpt_dir / "b1_fold_0.pt").read_bytes()).hexdigest() == verified_files[0]["sha256"]

# ---- the reference guard and the tile list (the firewall of this process is LOCKED_DEV_ONCE and locked)
annotation = data_root / "annotations" / mod.ANNOTATION_NAME


def blocked(call, kind=PermissionError):
    try:
        call()
    except kind as exc:
        return type(exc).__name__
    except BaseException as exc:
        return "OTHER " + type(exc).__name__
    return "NOT_BLOCKED"


out["guard"] = {
    "released": bool(mod._STAGE["references_released"]), "installed": bool(mod._STAGE["guard_installed"]),
    "open": blocked(lambda: open(annotation, "rb").close()),
    "open_text": blocked(lambda: open(str(annotation), encoding="utf-8").close()),
    "read_bytes": blocked(lambda: annotation.read_bytes()),
    "os_open": blocked(lambda: os.close(os.open(annotation, os.O_RDONLY))),
    "np_load": blocked(lambda: np.load(annotation)),
    "index": blocked(lambda: locked_eval.LockedDevIndex(data_root)),
    "other_file": blocked(lambda: open(data_root / "index" / "split_audit.json", "rb").close()),
    "subclass": issubclass(mod.ReferenceGuardViolation, PermissionError)
    and not issubclass(mod.ReferenceGuardViolation, isolation.SealedAccessViolation)}
tiles = mod.list_locked_tiles(data_root)
out["tiles"] = {"n": len(tiles), "maps": sorted({t["map"] for t in tiles}) == LOCKED,
                "keys": [tiles[0]["key"], tiles[-1]["key"]], "media": sorted({t["media"] for t in tiles}),
                "names_decoy": TUNE[0] in json.dumps(tiles), "shape": list(mod.read_tile(data_root, tiles[0]).shape)}


def edit(key, value, tile="t1", m=LOCKED[1]):
    def change(rows):
        for row in rows:
            if row["searchmap_id"] == m and row["tile_stem"] == tile and row["kind"] == "tile":
                row[key] = value
        return rows
    return change


def listing(change):
    write_metadata(change)
    try:
        return blocked(lambda: mod.list_locked_tiles(data_root))
    finally:
        write_metadata()


part = "sealed" "_test"
out["index"] = {
    "rel_names_tune_map": listing(edit("mrc_rel", f"raw/uldm_tiles/{LOCKED[1]}/{TUNE[1]}_t1.mrc")),
    "rel_names_sealed_map": listing(edit("mrc_rel", f"raw/uldm_tiles/{LOCKED[1]}/{SEALED[0]}_t1.mrc")),
    "rel_in_sealed_partition": listing(edit("mrc_rel", f"raw/{part}/{LOCKED[1]}/shared_t1.mrc")),
    "rel_other_map": listing(edit("mrc_rel", tile_rel(LOCKED[0], "t1"))),
    "rel_outside_raw": listing(edit("mrc_rel", f"index/{LOCKED[1]}.mrc")),
    "rel_parent": listing(edit("mrc_rel", f"raw/../raw/uldm_tiles/{LOCKED[1]}/shared_t1.mrc")),
    "rel_absent": listing(edit("mrc_rel", f"raw/uldm_tiles/{LOCKED[1]}/shared_t9.mrc")),
    "tune_fold": listing(edit("dev_fold", 0)),
    "tile_twice": listing(edit("tile_stem", "t2")),
    "map_without_tiles": listing(lambda rows: [r for r in rows if r["searchmap_id"] != LOCKED[5]]),
    "clean_again": blocked(lambda: mod.list_locked_tiles(data_root))}
link_target = data_root / tile_rel(LOCKED[2], "t2")
link_target.rename(tmp / "moved.mrc")
os.symlink(tmp / "moved.mrc", link_target)
out["index"]["tile_link"] = blocked(lambda: mod.list_locked_tiles(data_root))
link_target.unlink()
(tmp / "moved.mrc").rename(link_target)
out["index"]["restored"] = blocked(lambda: mod.list_locked_tiles(data_root))

# A live run on an index that names a tune SearchMap: stopped in the prediction phase, references never released.
write_metadata(edit("mrc_rel", f"raw/uldm_tiles/{LOCKED[1]}/{TUNE[1]}_t1.mrc"))
requests_before = events.count(mod.ANNOTATION_NAME)
live = run_main(*base, "--workers", "1", confirm, *bundle_digest())
write_metadata()
out["live_bad_index"] = {"code": live[0], "files": tree(target_out) if target_out.is_dir() else None,
                         "failure": json.loads((target_out / "reread_failure.json").read_text())
                         if (target_out / "reread_failure.json").is_file() else None,
                         "released": bool(mod._STAGE["references_released"]),
                         "annotation_requests": events.count(mod.ANNOTATION_NAME) - requests_before}
after = run_main(*base, "--workers", "1", confirm, *bundle_digest())    # the folder of the failed run is not reused
out["live_reuse"] = [after[0], after[2].strip()]
out["cases"] = cases
out["selftest_probes"] = out["dry"]["report"]["firewall_selftest"] if out["dry"]["code"] == 0 else None
print("RESULT " + json.dumps(mod.clean(out)))
"""


@needs_torch
def test_v11_freeze_generator_and_reread_preflight_fail_closed(tmp_path):
    """The freeze generator and every fail-closed check of the re-read driver, on a synthetic repository copy with
    five small fp32 ``RegionRimUNet4x`` checkpoints, in a child process under the real ``LOCKED_DEV_ONCE``
    firewall. A refused request exits with code 2 and never creates ``--out``."""
    out = _reread_driver(_REREAD_DRIVER_REFUSALS, tmp_path)
    # ---- freeze generator
    freeze = out["freeze"]
    assert freeze["code"] == [0, 0] and freeze["deterministic"] is True
    assert freeze["files"] == ["NOTES.md", "frozen_bundle.json"]
    assert freeze["printed"]["sha256"] == freeze["sha256"]
    assert freeze["printed"]["frozen_bundle"] == "bench/results/2026-12-17-1-19-v11-freeze/frozen_bundle.json"
    assert freeze["code_paths"] == sorted(_module_constant(REREAD_SCRIPT, "V11_CODE_PATHS")) and len(
        freeze["code_paths"]) == 13 and "scripts/tb_1_19_v11_freeze.py" in freeze["code_paths"]
    assert freeze["n_library"] == 23 and freeze["hashes_match"] is True
    assert freeze["evaluator_paths"] == ["src/mic_agent/tilebac_1_19/locked_eval.py"]
    assert freeze["evaluator_in_library"] == [] and freeze["notes_evaluator"] and freeze["notes_digest"]
    bundle = freeze["bundle"]
    assert bundle["schema"] == "tb_1_19_v11_frozen_bundle_v1" and bundle["version"] == "v1.1.0-pre-locked-freeze"
    assert bundle["label"] == REREAD_LABEL and bundle["primary_arm"] == "B1.1-C"
    assert bundle["optional_ablation_arm"] == "B1.1-B" and bundle["tta"] == 4
    assert bundle["ensemble_rule"] == "equal_1_over_5_inverse_tta4_fp32"
    assert bundle["thresholds"] == {"t_int": 0.5, "t_bnd": 0.35} and bundle["sealed_test_excluded"] is True
    assert bundle["training_epochs_on_locked_dev"] == 0 and bundle["verification"] == {"status": "not recorded"}
    assert [bundle[k] for k in ("gpu_h", "colab_calls", "reruns")] == [0, 0, 0]
    bar = bundle["falsification_bar"]
    assert bar["delta_bf1_min"] == 0.03 and bar["maps_won_min"] == 5 and bar["n_locked_maps"] == 6
    assert bar["border_closures_max"] == 0 and bar["ordering_error_max"] == 0.02
    assert bar["v0_1_0_baseline_pooled_bf1_5px"] == 0.5 and bar["pooled_bf1_5px_needed"] == pytest.approx(0.53)
    assert sorted(bar["v0_1_0_baseline_per_map_bf1_5px"]) == sorted(S.LOCKED_IDS)
    assert bundle["reread_driver"] == {"script": "scripts/tb_1_19_v11_locked_reread.py", "executed": False,
                                       "live_run_needs": "--confirm-human-reread-authorization",
                                       "bundle_authentication": "--bundle-sha256 <sha256 of this file>, required "
                                                                "for a live run and for --dry-run",
                                       "locked_dev_accessed": False, "sealed_test_accessed": False}
    assert sorted(freeze["checkpoints"]) == ["0", "1", "2", "3", "4"]
    for entry in freeze["checkpoints"].values():
        assert entry["dtype"] == "float32" and entry["in_git"] is False and len(entry["sha256"]) == 64
    assert bundle["checkpoints_total_bytes"] == sum(v["bytes"] for v in freeze["checkpoints"].values())
    assert freeze["notes_names_sha"] and freeze["notes_not_accessed"] and freeze["notes_verification"]
    code, verification, in_notes, rest_equal = freeze["verification"]
    assert code == 0 and verification["status"] == "recorded" and in_notes is True and rest_equal is True
    for name, text in (("tampered_checkpoint", "differs from its pin"), ("tracked_checkpoint", "tracked by Git"),
                       ("missing_amendment", "is missing")):
        code, stderr, untouched = freeze[name]
        assert code == 2 and stderr.startswith("REFUSED: ") and text in stderr and untouched is True, name
    # ---- dry run: every frozen input verified, nothing below the data root opened, nothing written
    dry = out["dry"]
    assert dry["code"] == 0, dry["report"]
    report = dry["report"]
    assert report["status"] == "DRY_RUN_OK" and report["dry_run"] is True and report["data_reads"] == 0
    assert report["out_created"] is False and report["data_root_examined"] is False
    # The only requests below the data root were the two self-test probes, and both were refused.
    assert dry["data_opens"] == [f"{SEALED_A}.mrc", "dev_native_annotations.jsonl"] and dry["out_exists"] is False
    assert dry["mode"] == "LOCKED_DEV_ONCE" and dry["locked"] is True
    assert report["code_hashes_checked"] == 13 and report["library_hashes_checked"] == 23
    assert report["evaluator_hashes_checked"] == 1
    assert report["label"] == REREAD_LABEL and report["arms"] == ["B1.1-C"] and report["sealed_test_touched"] is False
    assert out["dry_ablation"] == ["B1.1-C", "B1.1-B"]
    assert report["frozen_bundle_sha256"] == freeze["sha256"] == report["authorized_bundle_sha256"]
    assert report["live_run_needs"] == "--confirm-human-reread-authorization --bundle-sha256 <sha256>"
    assert report["thresholds"] == {"t_int": 0.5, "t_bnd": 0.35} and report["tta"] == 4
    assert report["v0_1_0_pooled_bf1_5px"] == 0.5 and report["pooled_bf1_5px_needed"] == pytest.approx(0.53)
    assert sorted(report["pins_verified"]) == ["protocol_amendment_3c", "split_1_19_v2", "v0_1_0_locked_summary"]
    assert {v["storage_types"][0] for v in report["checkpoints"].values()} == {"FloatStorage"}
    selftest = report["firewall_selftest"]
    assert selftest["ok"] is True and selftest["failed"] == [] and len(selftest["probes"]) == 8
    assert set(selftest["probes"].values()) == {"blocked"}
    assert {"stat_sealed_partition", "open_sealed_searchmap", "request_tune_searchmap", "request_sealed_searchmap",
            "downgrade_to_TUNE_ONLY", "open_annotations_before_predictions"} <= set(selftest["probes"])
    # ---- every refusal: exit code 2, a REFUSED line, no output folder
    differs = "--frozen-bundle: SHA-256 differs from --bundle-sha256; this is not the authorized frozen bundle"
    expected = {
        "no_authorization": "--confirm-human-reread-authorization",
        "code_hash_tampered": "a pinned v1.1.0 code hash does not match",
        "code_hash_tampered_live": "a pinned v1.1.0 code hash does not match",
        "code_hash_swapped": "a pinned v1.1.0 code hash does not match",
        "code_path_dropped": "missing_from_bundle", "code_path_added": "extra_in_bundle",
        "library_hash_tampered": "a pinned v0.1.0 library hash does not match",
        "no_code_hashes": "a pinned v1.1.0 code hash does not match",
        "code_file_changed": "a pinned v1.1.0 code hash does not match",
        "library_file_changed": "a pinned v0.1.0 library hash does not match",
        "code_file_absent": "a pinned v1.1.0 code hash does not match",
        "evaluator_hash_tampered": "a pinned v0.1.0 evaluator hash does not match",
        "evaluator_hash_tampered_live": "a pinned v0.1.0 evaluator hash does not match",
        "evaluator_hash_swapped": "a pinned v0.1.0 evaluator hash does not match",
        "evaluator_hashes_missing": "a pinned v0.1.0 evaluator hash does not match",
        "evaluator_hashes_missing_live": "a pinned v0.1.0 evaluator hash does not match",
        "evaluator_hashes_empty": "a pinned v0.1.0 evaluator hash does not match",
        "evaluator_path_added": "a pinned v0.1.0 evaluator hash does not match",
        "evaluator_path_replaced": "a pinned v0.1.0 evaluator hash does not match",
        "evaluator_file_changed": "a pinned v0.1.0 evaluator hash does not match",
        "evaluator_file_absent": "a pinned v0.1.0 evaluator hash does not match",
        "no_bundle_digest": "--bundle-sha256 is required", "no_bundle_digest_live": "--bundle-sha256 is required",
        "bundle_digest_upper": "--bundle-sha256 is not a SHA-256 digest",
        "bundle_digest_short": "--bundle-sha256 is not a SHA-256 digest",
        "bundle_digest_not_hex": "--bundle-sha256 is not a SHA-256 digest",
        "bundle_digest_other": differs, "bundle_digest_other_live": differs,
        "bundle_substituted_valid": differs, "bundle_substituted_valid_live": differs,
        "bundle_substituted_bad_code_pin": differs, "bundle_substituted_lower_bar": differs,
        "bundle_substituted_other_checkpoint": differs, "bundle_substituted_not_json": differs,
        "wrong_schema": "does not declare the frozen rule", "other_primary_arm": "does not declare the frozen rule",
        "other_thresholds": "['thresholds']", "extra_threshold": "['thresholds']",
        "lower_bar": "['falsification_bar']", "fewer_maps_needed": "['falsification_bar']",
        "sealed_not_excluded": "does not declare the frozen rule", "other_ensemble": "['ensemble_rule']",
        "baseline_value_edited": "baseline values of the frozen bundle differ",
        "split_pin_edited": "--split-path: SHA-256 differs", "amendment_pin_edited": "the amendment text: SHA-256",
        "baseline_pin_other_path": "--baseline-summary is not the file pinned",
        "pin_absolute_path": "not repository-relative", "bundle_not_json": "the frozen bundle is not valid JSON",
        "bundle_absent": "--frozen-bundle refused", "baseline_changed": "--baseline-summary: SHA-256 differs",
        "amendment_changed": "the amendment text: SHA-256 differs", "split_changed": "--split-path: SHA-256 differs",
        "checkpoint_absent": "hold no b1_fold_<k>.pt for folds [3]",
        "checkpoint_absent_live": "hold no b1_fold_<k>.pt for folds [3]",
        "checkpoint_wrong_sha": "fold 3: checkpoint SHA-256", "checkpoint_wrong_sha_live": "fold 3: checkpoint SHA-256",
        "checkpoint_truncated": "fold 0: checkpoint byte length",
        "checkpoint_bundle_sha_edited": "fold 2: checkpoint SHA-256",
        "checkpoint_not_fp32_in_bundle": "fold 2: the frozen bundle does not record an fp32 checkpoint",
        "checkpoint_in_git": "fold 2: the frozen bundle does not record an fp32 checkpoint outside Git",
        "checkpoint_total_edited": "checkpoint byte total differs",
        "four_checkpoints": "does not pin exactly the checkpoints of folds 0..4",
        "checkpoint_library_pin_differs": "fold 1: checkpoint SHA-256",
        "checkpoint_empty_folder": "hold no b1_fold_<k>.pt for folds [0, 1, 2, 3, 4]",
        "checkpoint_folder_absent": "--ckpt-dirs refused (FileNotFoundError)",
        "checkpoint_twice": "more than one b1_fold_<k>.pt for folds [4]",
        "checkpoint_link": "checkpoint of fold 0 refused (PermissionError)",
        "checkpoint_folder_link": "--ckpt-dirs refused (PermissionError)",
        "checkpoint_float16": "fold 2: the checkpoint is not float32 only (storage types ['HalfStorage'])",
        "checkpoint_float16_live": "fold 2: the checkpoint is not float32 only"}
    cases = out["cases"]
    for name in ("checkpoint_two_folders_ok", "bundle_substituted_valid_own_digest_ok"):
        ok = cases.pop(name)
        assert ok["code"] == 0 and json.loads(ok["stdout"])["status"] == "DRY_RUN_OK" and ok["out_exists"] is False
    for name, key in (("evaluator_hashes_missing", "missing_from_bundle"), ("evaluator_path_added", "extra_in_bundle"),
                      ("evaluator_path_replaced", "missing_from_bundle"), ("evaluator_hash_tampered", "mismatches"),
                      ("evaluator_file_absent", '"missing"')):
        assert key in cases[name]["stderr"], (name, cases[name]["stderr"])
    for name in expected:                               # a substituted bundle is refused on its digest alone
        if name.startswith("bundle_substituted") or name.startswith("bundle_digest_other"):
            assert "code hash" not in cases[name]["stderr"] and "frozen rule" not in cases[name]["stderr"], name
            assert "checkpoint" not in cases[name]["stderr"] and "not valid JSON" not in cases[name]["stderr"], name
    assert set(cases) == set(expected)
    for name, text in expected.items():
        got = cases[name]
        assert got["code"] == 2, (name, got)
        assert got["stderr"].startswith("REFUSED: ") and text in got["stderr"], (name, got["stderr"])
        assert got["stdout"] == "" and got["out_exists"] is False, name
    # ---- half precision is recognised from the archive (no unpickling) and from the tensors
    half = out["half"]
    assert half["storage"] == ["HalfStorage"]
    assert half["storage_fp32"] == ["FloatStorage"] and half["pinned_in_bundle"] is True
    assert half["tensor_problems"] > 10 and half["tensor_problems_fp32"] == [] and half["mixed"] == ["b", "c", "d"]
    verify = out["verify"]
    assert verify["ok"] == [[0, 1, 2, 3, 4], [["FloatStorage"]], True]
    assert "fold 2: the checkpoint is not float32 only" in verify["half"]
    assert "fold 0: checkpoint SHA-256" in verify["real_pins"]            # stand-in files against a real pin
    assert "hold no b1_fold_<k>.pt" in verify["no_folder"]
    assert "fold 0: the checkpoint archive cannot be inspected" in verify["not_a_zip"]
    assert verify["loaded"] == [[0, 1, 2, 3, 4], "_RegionRimUNet4x", [8, 8, 16, 16, 16], ["torch.float32"]]
    assert "fold 3: the checkpoint changed after it was verified" in verify["changed_after_check"]
    wanted = {"other_fold": "records another fold or architecture", "other_arch": "another fold or architecture",
              "locked_training_map": "was not trained on tune SearchMaps only",
              "no_roles": "was not trained on tune SearchMaps only", "no_state": "holds no state_dict",
              "misfit": "does not fit RegionRimUNet4x"}
    assert {k: (text in verify["payload"][k]) for k, text in wanted.items()} == {k: True for k in wanted}
    # ---- the annotation file cannot be opened before the predictions are persisted
    guard = out["guard"]
    assert guard["released"] is False and guard["installed"] is True and guard["subclass"] is True
    for form in ("open", "open_text", "read_bytes", "os_open", "np_load", "index"):
        assert guard[form] == "ReferenceGuardViolation", (form, guard[form])
    assert guard["other_file"] == "NOT_BLOCKED"
    # ---- the tile list: locked-dev rows only; a row that names another partition stops the run
    assert out["tiles"] == {"n": 12, "maps": True, "keys": ["t00000", "t00011"], "media": ["lb", "r2a"],
                            "names_decoy": False, "shape": [640, 640]}
    index = out["index"]
    assert index.pop("clean_again") == "NOT_BLOCKED" and index.pop("restored") == "NOT_BLOCKED"
    assert index.pop("rel_absent") == "OTHER FileNotFoundError"
    assert index.pop("rel_names_sealed_map") in ("PermissionError", "SealedAccessViolation")
    assert index.pop("rel_in_sealed_partition") in ("PermissionError", "SealedAccessViolation")
    assert set(index.values()) == {"PermissionError"}, index
    assert len(index) == 8
    live = out["live_bad_index"]
    assert live["code"] == "PermissionError" and live["files"] == ["reread_failure.json"]
    assert live["failure"] == {"label": REREAD_LABEL, "status": "FAILED", "exception": "PermissionError",
                               "references_released": False, "sealed_test_touched": False}
    assert live["released"] is False and live["annotation_requests"] == 1     # the refused self-test probe only
    assert out["live_reuse"][0] == 2 and "--out already exists" in out["live_reuse"][1]


# ---------------------------------------------------------------- 7e. two-stage separation, end to end

_REREAD_DRIVER_LIVE = r"""
code, printed, stderr = write_bundle()
assert code == 0, stderr
target_out = tmp / "reread_out"
annotation = data_root / "annotations" / mod.ANNOTATION_NAME
digest_file, primary_file = target_out / mod.DIGEST_JSON, target_out / mod.PREDICTION_FILES[mod.PRIMARY_ARM]
opens, probes, network = [], [], []
PROBS = {}


def watch(event, args):
    # Installed before main(): it also sees the requests that the reference guard then refuses.
    if event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
        text = os.fsdecode(os.fspath(args[0]))
        if os.path.basename(text) == mod.ANNOTATION_NAME:
            opens.append({"released": bool(mod._STAGE["references_released"]),
                          "digest_on_disk": os.path.lexists(digest_file),
                          "predictions_on_disk": os.path.lexists(primary_file),
                          "mode": isolation.current_mode()})


def predict(model, feat, device="cpu", tta=4):
    # The loaded network really runs (inverse TTA-4, fp32); the Stage-1 maps handed on are the analytic ones of
    # the synthetic scene, because five untrained networks trace nothing.
    real = V.predict_tile_4x(model, feat, device=device, tta=tta)
    key = hashlib.sha256(np.ascontiguousarray(feat).tobytes()).hexdigest()
    try:
        open(annotation, "rb").close()
        seen = "NOT_BLOCKED"
    except mod.ReferenceGuardViolation:
        seen = "blocked"
    probes.append([seen, os.path.lexists(digest_file), bool(mod._STAGE["references_released"])])
    network.append([sorted(real), [str(v.dtype) for v in real.values()],
                    bool(all(np.isfinite(v).all() for v in real.values())), list(real["om_bnd"].shape), int(tta),
                    type(model).__name__, next(model.parameters()).dtype == torch.float32])
    return PROBS[key]


original = mod.load_libraries


def load_libraries():
    original()
    pin_checkpoints(ckpt_dir)                           # the library pins are replaced after the firewall is locked
    for image, prob in IMAGES.values():
        feat = mod.features_4x(image.astype(np.float32))
        PROBS[hashlib.sha256(np.ascontiguousarray(feat).tobytes()).hexdigest()] = prob
    mod.PREDICT = predict


mod.load_libraries = load_libraries
sys.addaudithook(watch)
run = run_main("--ckpt-dirs", ckpt_dir, "--out", target_out, "--workers", "1", "--device", "cpu", "--with-ablation-b",
               "--confirm-human-reread-authorization", *bundle_digest())
if run[0] != 0:
    print("RESULT " + json.dumps({"code": run[0], "stderr": run[2][-3000:], "files": tree(target_out)
                                  if target_out.is_dir() else None, "probes": probes[:3], "opens": opens[:3]}))
    sys.exit(0)


def read(name):
    return json.loads((target_out / name).read_text(encoding="utf-8"))


digest, index, morph = read(mod.DIGEST_JSON), read(mod.INDEX_JSON), read(mod.MORPH_JSON)
summary, record = read(mod.SUMMARY_JSON), read(mod.RECORD_JSON)
on_disk = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in target_out.iterdir()}
with np.load(primary_file) as data:
    arrays = sorted(data.files)
    n_points = {mem: int(sum(len(data[k]) for k in data.files if k.endswith("_" + mem))) for mem in ("om", "im")}
    first = np.asarray(data["t00000_om"], float)
radius = np.hypot((first[:, 0] - CX["t1"]) / 1.25, first[:, 1] - CY) if len(first) else np.zeros(0)
verified = sorted(mod.verify_predictions(target_out))
blob = primary_file.read_bytes()
primary_file.write_bytes(blob[:-1] + bytes([blob[-1] ^ 1]))
try:
    mod.verify_predictions(target_out)
    tampered = None
except mod.Refused as exc:
    tampered = str(exc)
primary_file.write_bytes(blob)
segments = morph.pop("segments")
out = {"code": run[0], "printed": json.loads(run[1].strip().splitlines()[-1]), "stderr": run[2][-2000:],
       "files": tree(target_out), "opens": opens, "probes": probes, "network": network, "digest": digest,
       "index": {k: v for k, v in index.items() if k != "tiles"}, "index_tiles": index["tiles"], "morph": morph,
       "n_segments": len(segments), "segment_keys": sorted(segments[0]) if segments else [],
       "segment_maps": sorted({s["map"] for s in segments}), "summary": summary, "record": record,
       "on_disk": on_disk, "arrays": arrays[:4], "n_arrays": len(arrays), "n_points": n_points,
       "radius": [float(radius.min()), float(radius.max()), float(np.median(radius))] if len(radius) else None,
       "verified": verified, "tampered": tampered, "notes": (target_out / mod.NOTES_MD).read_text(encoding="utf-8"),
       "bundle_sha256": hashlib.sha256(bundle_path.read_bytes()).hexdigest(),
       "checkpoint_sha256": {str(k): v[2] for k, v in fr.CHECKPOINTS.items()},
       "mode": [isolation.current_mode(), isolation.is_locked()],
       "blocked_after": [isolation.violation(str(data_root / ("sealed" "_test")), "LOCKED_DEV_ONCE") is not None,
                         isolation.violation(str(data_root / SEALED[0]), "LOCKED_DEV_ONCE") is not None]}
print("RESULT " + json.dumps(mod.clean(out)))
"""


@needs_torch
def test_v11_locked_reread_synthetic_two_stage_end_to_end(tmp_path):
    """The live path on a synthetic locked fixture (six synthetic SearchMaps of two native MRC tiles each, index
    files, annotations, five small fp32 ``RegionRimUNet4x`` checkpoints, a synthetic frozen bundle and baseline):
    the predictions and their digests are on disk before the annotation file can be opened, and the summary
    carries the label, the side-by-side official and strict point-wise values, the verdict of the falsification
    bar and the annotation-free ``M23`` morphometry."""
    out = _reread_driver(_REREAD_DRIVER_LIVE, tmp_path)
    assert out["code"] == 0, out
    locked = sorted(S.LOCKED_IDS)
    # ---- phase order: predictions and digests first, references second
    assert len(out["probes"]) == 12 * 5 and len(out["network"]) == 60          # 12 tiles x 5 checkpoints
    assert {tuple(p) for p in out["probes"]} == {("blocked", False, False)}
    refused, allowed = ([o for o in out["opens"] if o["released"] is flag] for flag in (False, True))
    assert len(refused) >= 60 + 1                       # the 60 probes above and the firewall self-test
    assert all(not o["digest_on_disk"] and not o["predictions_on_disk"] for o in refused)
    assert len(allowed) >= 1 and all(o["digest_on_disk"] and o["predictions_on_disk"] for o in allowed)
    assert {o["mode"] for o in out["opens"]} == {"LOCKED_DEV_ONCE"}
    flags = [o["released"] for o in out["opens"]]
    assert flags == sorted(flags)                       # no refused request after the release, no early release
    for keys, dtypes, finite, shape, tta, kind, fp32 in out["network"]:
        assert {"om_int", "om_bnd", "im_bnd"} <= set(keys) and set(dtypes) == {"float32"} and finite
        assert shape == [160, 160] and tta == 4 and kind == "_RegionRimUNet4x" and fp32 is True
    # ---- files
    assert out["files"] == sorted(["NOTES.md", "locked_reread_summary.json", "predictions_b1_1_b.npz",
                                   "predictions_b1_1_c.npz", "predictions_index.json",
                                   "predictions_morphometry.json", "predictions_sha256.json", "run_record.json"])
    digest = out["digest"]
    assert digest["predictions_persisted_before_reference_open"] is True and digest["references_released"] is False
    assert digest["label"] == REREAD_LABEL
    assert sorted(digest["files"]) == ["predictions_b1_1_b.npz", "predictions_b1_1_c.npz", "predictions_index.json",
                                       "predictions_morphometry.json"]
    for name, entry in digest["files"].items():
        assert entry["sha256"] == out["on_disk"][name], name
    assert out["verified"] == sorted(digest["files"])
    assert "predictions_b1_1_c.npz differs from predictions_sha256.json; nothing is scored" in out["tampered"]
    index = out["index"]
    assert index["label"] == REREAD_LABEL and index["arms"] == ["B1.1-C", "B1.1-B"] and index["n_tiles"] == 12
    assert index["primary_arm"] == "B1.1-C" and index["thresholds"] == {"t_int": 0.5, "t_bnd": 0.35}
    assert index["ensemble_rule"] == "equal_1_over_5_inverse_tta4_fp32" and index["folds"] == [0, 1, 2, 3, 4]
    assert index["checkpoint_sha256"] == out["checkpoint_sha256"]
    assert index["frozen_bundle_sha256"] == out["bundle_sha256"] and "no annotation was opened" in index["inputs"]
    assert [(t["map"], t["tile"]) for t in out["index_tiles"]] == [(m, t) for m in locked for t in ("t1", "t2")]
    assert out["n_arrays"] == 12 * 4 and out["arrays"][:2] == ["t00000_im", "t00000_im_len"]
    assert out["n_points"]["om"] > 12 * 500 and out["n_points"]["im"] > 12 * 400
    low, high, middle = out["radius"]
    assert 117.0 < low and high < 123.0 and abs(middle - 120.0) < 1.5          # the traced OM is the OM fringe
    # ---- annotation-free M23 morphometry of every predicted tile
    morph = out["morph"]
    assert morph["label"] == REREAD_LABEL and morph["arm"] == "B1.1-C" and morph["config"] == "M23"
    assert "no annotation enters the measurement" in morph["inputs"] and "annotated or not" in morph["support"]
    den = morph["pooled"]["denominators"]
    assert den["n_tiles"] == 12 and den["n_maps"] == 6 and den["n_tiles_with_stage2_run"] == 12
    assert den["n_runs_measured"] >= 12 and den["n_segments_valid"] == out["n_segments"] >= 12 * 4
    assert sorted(morph["per_map"]) == locked and sorted(morph["by_media"]) == ["lb", "r2a"]
    assert out["segment_maps"] == locked and {"d_peri_nm", "H_d", "kappa_abs_102", "tile", "media"} <= set(
        out["segment_keys"])
    d_peri = morph["pooled"]["segments"]["d_peri_nm"]
    assert d_peri["n_maps"] == 6 and 20.0 < d_peri["median"] < 36.0            # 12 to 15 px between the fringes
    # ---- summary: label, side-by-side official and strict values, falsification bar
    summary = out["summary"]
    assert summary["schema"] == "tb_1_19_v11_locked_reread_summary_v1" and summary["label"] == REREAD_LABEL
    assert summary["sealed_test_touched"] is False and summary["tune_touched"] is False
    assert summary["training_epochs"] == 0 and summary["predictions_persisted_before_reference_open"] is True
    assert summary["primary_arm"] == "B1.1-C" and summary["arms_run"] == ["B1.1-C", "B1.1-B"]
    assert "declared ablation row" in summary["ablation_note"] and summary["n_tiles_predicted"] == 12
    assert summary["predictions_sha256"] == {k: v["sha256"] for k, v in digest["files"].items()}
    assert summary["frozen_bundle_sha256"] == out["bundle_sha256"] == summary["authorized_bundle_sha256"]
    assert summary["checkpoint_sha256"] == out["checkpoint_sha256"] and summary["device"] == "cpu"
    assert sorted(summary["reference_counts"]) == locked
    for counts in summary["reference_counts"].values():
        assert counts["annotated_tiles"] == 1 and counts["scored_tiles"] == 2 and counts["paired_arcs"] >= 1
        assert counts["eligible_rows"] > 500
    for arm in ("B1.1-C", "B1.1-B"):
        score = summary["arms"][arm]
        assert sorted(score["per_map"]) == locked and score["maps"] == locked and score["label"] == REREAD_LABEL
        assert sorted(score["by_media"]) == ["lb", "r2a"] and score["n_tiles"] == 12 and score["n_arcs"] >= 6
        for stratum in (score["pooled"], score["OM"], score["IM"], *score["per_map"].values()):
            for key in ("BF1_5px", "precision_5px", "recall_5px", "strict_pointwise_bf1_5px",
                        "strict_pointwise_precision_5px", "strict_pointwise_recall_5px", "paired_bf1_5px"):
                assert 0.9 < stratum[key] <= 1.0, (arm, key, stratum[key])
            assert stratum["border_closures"] == 0 and stratum["ordering_error"] <= 0.02
            assert stratum["reference_kind"] == "autonomous_vs_prior_contour"
    rows = summary["side_by_side"]
    assert [r["method"] for r in rows] == ["v0.1.0 4d57361 S0", "B1.1-C", "B1.1-B"]
    assert rows[0]["BF1_5px"] == 0.5 and rows[0]["precision_5px"] == 0.9 and rows[0]["recall_5px"] == 0.4
    assert rows[0]["strict_pointwise_bf1_5px"] is None and rows[0]["strict_pointwise_precision_5px"] is None
    pooled = summary["arms"]["B1.1-C"]["pooled"]
    for key in ("BF1_5px", "precision_5px", "recall_5px", "coverage", "strict_pointwise_bf1_5px",
                "strict_pointwise_precision_5px", "strict_pointwise_recall_5px"):
        assert rows[1][key] == pooled[key], key
    assert "annotation-free" in rows[1]["kind"] and "not promotable" in rows[2]["kind"]
    old = summary["v0_1_0_4d57361"]
    assert old["pooled_bf1_5px"] == 0.5 and old["strict_pointwise"] is None and old["label"] == "synthetic_baseline"
    assert old["source"]["path"] == "bench/results/2026-12-16-1-19-rd-m4-locked/locked_read_summary.json"
    assert sorted(old["per_map_bf1_5px"]) == locked
    verdict = summary["falsification"]
    assert verdict["thresholds"]["delta_bf1_min"] == 0.03 and verdict["thresholds"]["maps_won_min"] == 5
    assert verdict["thresholds"]["n_locked_maps"] == 6 and verdict["thresholds"]["border_closures_max"] == 0
    assert verdict["thresholds"]["ordering_error_max"] == 0.02
    assert verdict["thresholds"]["pooled_bf1_5px_min"] == pytest.approx(0.53)
    assert sorted(verdict["checks"]) == ["border_closures==0", "delta_pooled_bf1_5px>=0.03", "maps_won>=5/6",
                                         "ordering_error<=0.02"]
    assert verdict["passed"] is True and set(verdict["checks"].values()) == {True}
    assert verdict["status"] == "FALSIFICATION_BAR_MET" and "nothing is promoted by this script" in verdict[
        "consequence"]
    values = verdict["values"]
    assert values["pooled_bf1_5px"] == pooled["BF1_5px"] and values["v0_1_0_pooled_bf1_5px"] == 0.5
    assert values["delta_pooled_bf1_5px"] == pytest.approx(pooled["BF1_5px"] - 0.5) and values["maps_won"] == 6
    assert sorted(verdict["per_map"]) == locked
    for i, m in enumerate(locked):
        row = verdict["per_map"][m]
        assert row["v0_1_0_bf1_5px"] == pytest.approx(0.45 + 0.01 * i) and row["won"] is True
        assert row["delta"] == pytest.approx(row["bf1_5px"] - row["v0_1_0_bf1_5px"])
        assert row["strict_pointwise_bf1_5px"] > 0.9 and row["v0_1_0_strict_pointwise_bf1_5px"] is None
    auto = summary["autonomous_morphometry"]
    assert auto["file"] == "predictions_morphometry.json" and auto["config"] == "M23" and auto["arm"] == "B1.1-C"
    assert auto["pooled"]["denominators"] == den
    # ---- what the command printed, the notes and the record
    assert out["printed"] == {"label": REREAD_LABEL, "status": "FALSIFICATION_BAR_MET", "checks": verdict["checks"],
                              "values": values, "sealed_test_touched": False}
    notes = out["notes"]
    assert f"- Label: `{REREAD_LABEL}`." in notes and "**FALSIFICATION_BAR_MET**" in notes
    assert "written and hashed before the annotation index was opened" in notes and "| `B1.1-C` |" in notes
    assert "`predictions_morphometry.json`" in notes and "6 of 6 SearchMaps higher" in notes
    record = out["record"]
    assert record["label"] == REREAD_LABEL and record["human_reread_authorization_confirmed"] is True
    assert record["sealed_test_touched"] is False and record["tune_touched"] is False
    assert record["predictions_persisted_before_reference_open"] is True and record["training_epochs"] == 0
    assert record["status"] == "FALSIFICATION_BAR_MET" and record["banned_term_hits"] == []
    assert record["oversize_files"] == [] and record["device"] == "cpu" and record["workers"] == 1
    assert "--confirm-human-reread-authorization" in record["argv"] and str(tmp_path) not in json.dumps(record)
    assert record["frozen_bundle_sha256"] == out["bundle_sha256"] and len(record["code_sha256"]) == 13
    assert record["authorized_bundle_sha256"] == out["bundle_sha256"] and record["evaluator_hashes_checked"] == 1
    assert record["argv"][record["argv"].index("--bundle-sha256") + 1] == out["bundle_sha256"]
    assert record["firewall_selftest"]["ok"] is True
    assert {k: v for k, v in record["outputs_sha256"].items()} == {
        k: v for k, v in out["on_disk"].items() if k != "run_record.json"}
    assert out["mode"] == ["LOCKED_DEV_ONCE", True] and out["blocked_after"] == [True, True]


def test_v11_falsification_verdict_needs_every_check():
    """The pre-declared bar on synthetic numbers: +0.03 pooled, 5 of 6 SearchMaps, no border closure, ordering
    error at most 0.02. An undefined value fails its check."""
    spec = importlib.util.spec_from_file_location("v11_reread_inprocess", REREAD_SCRIPT)
    rr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rr)                         # no import side effect: no firewall, no library
    from mic_agent.tilebac_1_19 import isolation
    assert isolation.current_mode() is None and rr.np is None and rr._STAGE == {
        "references_released": False, "guard_installed": False}
    locked = sorted(S.LOCKED_IDS)
    baseline = {"pooled_bf1_5px": 0.60, "per_map_bf1_5px": {m: 0.60 for m in locked}}

    def arm(pooled=0.64, per_map=None, closures=0, ordering=0.0):
        values = dict.fromkeys(locked, 0.65) if per_map is None else per_map
        return {"pooled": {"BF1_5px": pooled, "border_closures": closures, "ordering_error": ordering},
                "per_map": {m: {"BF1_5px": v, "strict_pointwise_bf1_5px": 0.5} for m, v in values.items()}}

    met = rr.falsification_verdict(arm(), baseline)
    assert met["passed"] is True and met["status"] == "FALSIFICATION_BAR_MET" and met["values"]["maps_won"] == 6
    assert met["values"]["delta_pooled_bf1_5px"] == pytest.approx(0.04)
    five = dict.fromkeys(locked, 0.65) | {locked[0]: 0.60}                       # a tie is not a win
    assert rr.falsification_verdict(arm(per_map=five), baseline)["passed"] is True
    assert rr.falsification_verdict(arm(pooled=0.63), baseline)["checks"]["delta_pooled_bf1_5px>=0.03"] is True
    failing = {
        "delta_pooled_bf1_5px>=0.03": [arm(pooled=0.6299), arm(pooled=0.55), arm(pooled=math.nan),
                                       arm(pooled=None)],
        "maps_won>=5/6": [arm(per_map=five | {locked[1]: 0.59}), arm(per_map=five | {locked[1]: math.nan}),
                          arm(per_map={m: 0.65 for m in locked[:4]})],             # two SearchMaps unscored
        "border_closures==0": [arm(closures=1), arm(closures=None)],
        "ordering_error<=0.02": [arm(ordering=0.0201), arm(ordering=math.nan), arm(ordering=None)]}
    for check, arms in failing.items():
        for case in arms:
            verdict = rr.falsification_verdict(case, baseline)
            assert verdict["checks"][check] is False and verdict["passed"] is False, (check, case["pooled"])
            assert verdict["status"] == "FALSIFICATION_BAR_NOT_MET"
            assert verdict["consequence"] == "published as measured; v0.1.0 ships unchanged"
            assert sum(not ok for ok in verdict["checks"].values()) == 1, check
    assert rr.forbidden_text(f"x/{SEALED_A}/y") == "it names a sealed SearchMap"
    assert rr.forbidden_text("x/SEALED" "_TEST/y") == "it names the sealed partition"
    assert rr.forbidden_text(f"x/{TUNE_A}.json") == "it names a tune SearchMap"
    assert rr.forbidden_text(f"x/{LOCKED_A}/t.mrc") is None
    assert rr.split_ckpt_dirs(["a,b", "c"]) == ["a", "b", "c"]
    assert isolation.current_mode() is None             # the pytest process is left without a firewall


# ---------------------------------------------------------------- 7f. dry run against the committed frozen bundle


def test_v11_locked_reread_dry_run_against_the_committed_frozen_bundle(tmp_path):
    """``--dry-run`` on the committed ``frozen_bundle.json`` and the external fp32 checkpoints: every pin verifies,
    no file below the data folder is opened and nothing is written. Skipped only where the checkpoints, which are
    never committed, are absent."""
    bundle_path = FREEZE_DIR / "frozen_bundle.json"
    assert bundle_path.is_file(), "the committed frozen bundle is missing"
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    assert sorted(bundle["code_hashes"]) == sorted(_module_constant(REREAD_SCRIPT, "V11_CODE_PATHS"))
    assert len(bundle["code_hashes"]) == 13 and len(bundle["v0_1_0_library_hashes"]) == 23
    assert bundle["label"] == REREAD_LABEL and bundle["sealed_test_excluded"] is True
    assert bundle["reread_driver"]["executed"] is False and bundle["reread_driver"]["locked_dev_accessed"] is False
    assert bundle["falsification_bar"]["delta_bf1_min"] == 0.03 and bundle["falsification_bar"]["maps_won_min"] == 5
    assert bundle["checkpoints_total_bytes"] == 66237432
    assert {int(k): v["sha256"] for k, v in bundle["checkpoints"].items()} == dict(B11.FROZEN_B1_CKPT_SHA256)
    notes = (FREEZE_DIR / "NOTES.md").read_text(encoding="utf-8")
    assert _sha256(bundle_path) in notes and "**`locked_dev` and `sealed_test` were NOT accessed.**" in notes
    assert f"`--bundle-sha256 {_sha256(bundle_path)}`" in notes
    # Every tracked file the bundle pins is compared with its bytes on disk here, before the skip below, so a
    # clone without the external weights still fails on a stale bundle.
    evaluator = _module_constant(REREAD_SCRIPT, "V0_EVALUATOR_PATHS")
    assert sorted(bundle["v0_1_0_library_hashes"]) == sorted(_module_constant_paths(FREEZE_SCRIPT))
    assert sorted(bundle["v0_1_0_evaluator_hashes"]) == sorted(evaluator) == [
        "src/mic_agent/tilebac_1_19/locked_eval.py"]
    checked = {}
    for group in ("code_hashes", "v0_1_0_library_hashes", "v0_1_0_evaluator_hashes"):
        for rel, digest in bundle[group].items():
            path = REPO / rel
            assert path.is_file() and not path.is_symlink(), (group, rel)
            assert re.fullmatch(r"[0-9a-f]{64}", digest) and _sha256(path) == digest, (group, rel)
        checked[group] = len(bundle[group])
    assert checked == {"code_hashes": 13, "v0_1_0_library_hashes": 23, "v0_1_0_evaluator_hashes": 1}
    pins = {"split_1_19_v2": "bench/results/2026-12-16-1-19-rd-m0/split_1_19_v2.json",
            "protocol_amendment_3c": AMENDMENT_3C_PINNED_REL,
            "v0_1_0_locked_summary": "bench/results/2026-12-16-1-19-rd-m4-locked/locked_read_summary.json"}
    for key, rel in pins.items():
        # The bundle pins the amendment by its original path; a clean public clone holds the same bytes elsewhere.
        on_disk = AMENDMENT_3C if key == "protocol_amendment_3c" else REPO / rel
        assert bundle[key]["path"] == rel and on_disk.is_file(), key
        assert _sha256(on_disk) == bundle[key]["sha256"], key
    assert bundle["protocol_amendment_3c"]["sha256"] == AMENDMENT_3C_SHA256 == _sha256(AMENDMENT_3C)
    assert bundle["reread_driver"]["bundle_authentication"].startswith("--bundle-sha256 ")
    files = [REPO / entry["path"] for entry in bundle["checkpoints"].values()]
    assert not any(str(p.relative_to(REPO)).startswith("bench/") for p in files)
    if not all(p.is_file() for p in files):
        pytest.skip("the external fp32 checkpoints are not present in this clone (they are never committed)")
    out = tmp_path / "never_created"
    done = _reread_cli("--dry-run", "--ckpt-dirs", *sorted({str(p.parent) for p in files}), "--out", out,
                       "--bundle-sha256", _sha256(bundle_path))
    assert done.returncode == 0, done.stderr[-4000:]
    report = json.loads(done.stdout.strip().splitlines()[-1])
    assert report["status"] == "DRY_RUN_OK" and report["dry_run"] is True and report["data_reads"] == 0
    assert report["out_created"] is False and not os.path.lexists(out) and report["sealed_test_touched"] is False
    assert report["code_hashes_checked"] == 13 and report["library_hashes_checked"] == 23
    assert report["evaluator_hashes_checked"] == 1 and report["authorized_bundle_sha256"] == _sha256(bundle_path)
    assert report["frozen_bundle_sha256"] == _sha256(bundle_path) and report["label"] == REREAD_LABEL
    assert report["checkpoints_total_bytes"] == 66237432
    assert {int(k): v["sha256"] for k, v in report["checkpoints"].items()} == dict(B11.FROZEN_B1_CKPT_SHA256)
    assert {tuple(v["storage_types"]) for v in report["checkpoints"].values()} == {("FloatStorage",)}
    assert report["firewall_selftest"]["ok"] is True and report["live_run_needs"] == \
        "--confirm-human-reread-authorization --bundle-sha256 <sha256>"
    assert report["v0_1_0_pooled_bf1_5px"] == bundle["falsification_bar"]["v0_1_0_baseline_pooled_bf1_5px"]
