#!/usr/bin/env python3
# Copyright (c) 2026 Okayama University
# SPDX-License-Identifier: MIT
"""Standalone single-tile inference CLI for Challenge 1.19 (TileBac v1.1.1).

Runs the frozen v1.1.0 autonomous two-stage bacterial envelope geometry pipeline
(5-fold float32 whole-cell U-Net ensemble with 4-way dihedral TTA + evidence-gated
coupled physics dynamic programming, zero manual contour prior at inference) on a
single native 4096x4096 TileBac cryo-EM tile (.mrc, .npy, .tif, or .png), or runs a
self-contained deterministic synthetic CPU demo (--demo-synthetic, no PyTorch or
downloads required).

Writes all judge-facing outputs to --out DIR:
  - overlay.png       Colorblind-safe cryo-EM micrograph with OM/IM contours & scale bar
  - contours.json     Sub-pixel OM/IM polylines and paired run metadata
  - contours.csv      Tabular (trace_id, membrane, point_idx, x_px, y_px)
  - morphometry.csv   Per-segment apparent d_peri (nm), H_d, and multi-scale |kappa|
  - summary.json      Structured metrics, D_m(L) detectability ceiling, A1-A5 categories,
                      reason-coded unavailable biological break counts, and AL score
  - provenance.json   Model identifiers, SHA-256 verified checkpoints, and run metadata
  - metrics.json      Optional mask-evaluated primary & strict BF1@5px (only when masks
                      are provided; masks are opened strictly after predictions are saved)

Usage:
  # 1. Instant zero-download CPU demo (verifies full output contract without PyTorch):
  python scripts/tb_1_19_infer.py --demo-synthetic --out runs/infer_demo

  # 2. Native TileBac cryo-EM micrograph with the 5 verified MIT checkpoints:
  python scripts/tb_1_19_infer.py \\
      --image /path/to/native_tile.mrc \\
      --weights runs/1_19_v11/checkpoints/v11_ensemble \\
      --device cpu \\
      --out runs/my_tile
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from mic_agent.tilebac_1_19 import geometry as G  # noqa: E402
from mic_agent.tilebac_1_19 import geometry_b1_1 as B  # noqa: E402
from mic_agent.tilebac_1_19 import geometry_v11 as V  # noqa: E402
from mic_agent.tilebac_1_19 import glrt as GL  # noqa: E402
from mic_agent.tilebac_1_19 import isolation  # noqa: E402
from mic_agent.tilebac_1_19 import morphometry as M  # noqa: E402
from mic_agent.tilebac_1_19 import schema as S  # noqa: E402
from mic_agent.tilebac_1_19 import unet as U  # noqa: E402

SCHEMA_SUMMARY = "tb_1_19_infer_summary_v1"
SCHEMA_PROVENANCE = "tb_1_19_infer_provenance_v1"
T_INT_FIXED = 0.50
T_BND_FIXED = 0.35
DEFAULT_TTA = 4
FOLDS = (0, 1, 2, 3, 4)
PROB_KEYS = ("om_int", "om_bnd", "im_bnd")
D_PRIME_CRITERION = 2.58
MORPH_CONFIG = "M23"
MORPH_SMOOTH_SIGMA = 8.0
MORPH_OFFSET_SIGMA = 8.0
MORPH_EXTRA_MARGIN = 8
MORPH_KAPPA_NM = (102, 204, 408)
SUPPORTED_TILE_PX = S.TILE_PX  # 4096
PIXEL_NM_DEFAULT = float(M.PIXEL_NM)  # 2.12815
PIXEL_NM_TOL = 0.25


class InferRefused(RuntimeError):
    """Fail-closed validation error (unsupported input, sealed path, or unverified weights)."""


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _clean_json(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean_json(v) for v in value]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.floating, float)):
        v = float(value)
        return None if not math.isfinite(v) else round(v, 6)
    if isinstance(value, (np.integer, int)):
        return int(value)
    return value


def _finite_stat(values, reducer) -> float | None:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(reducer(arr)) if len(arr) else None


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(_clean_json(payload), indent=2) + "\n", encoding="utf-8")


# ------------------------------------------------------------------ input loading
def load_micrograph(image_path: Path, pixel_nm_override: float | None = None) -> tuple[np.ndarray, float, dict[str, Any]]:
    """Load one 2D native TileBac micrograph (.mrc, .npy, .png, .tif/.tiff) with fail-closed validation."""
    isolation.assert_not_sealed(str(image_path))
    if not image_path.is_file():
        raise InferRefused(f"Image file not found: {image_path}")
    suffix = image_path.suffix.lower()
    meta: dict[str, Any] = {"format": suffix.lstrip("."), "filename": image_path.name}

    if suffix == ".mrc":
        header, arr = G.read_mrc_plane(image_path)
        img = np.asarray(arr, dtype=np.float32)
        hdr_px = float(np.mean(header.pixel_nm)) if isinstance(header.pixel_nm, (tuple, list, np.ndarray)) else float(header.pixel_nm)
        px_nm = float(pixel_nm_override) if pixel_nm_override is not None else hdr_px
        meta.update(mrc_mode=int(header.mode), header_pixel_nm=hdr_px)
    elif suffix == ".npy":
        arr = np.load(image_path, allow_pickle=False)
        img = np.asarray(arr, dtype=np.float32)
        px_nm = float(pixel_nm_override) if pixel_nm_override is not None else PIXEL_NM_DEFAULT
    elif suffix in (".png", ".tif", ".tiff"):
        raw_img = plt.imread(str(image_path))
        arr = np.asarray(raw_img, dtype=np.float32)
        if arr.ndim == 3 and arr.shape[2] in (3, 4):
            arr = arr[..., :3].mean(axis=2)
        img = arr
        px_nm = float(pixel_nm_override) if pixel_nm_override is not None else PIXEL_NM_DEFAULT
    else:
        raise InferRefused(f"Unsupported image format {suffix!r}; expected .mrc, .npy, .tif, or .png")

    if img.ndim != 2:
        raise InferRefused(f"Expected a 2D micrograph plane, got shape {img.shape}")
    ny, nx = img.shape
    if (ny, nx) != (SUPPORTED_TILE_PX, SUPPORTED_TILE_PX):
        raise InferRefused(
            f"Unsupported image dimensions {ny}x{nx}: this standalone CLI is validated on native "
            f"{SUPPORTED_TILE_PX}x{SUPPORTED_TILE_PX} TileBac tiles (~{PIXEL_NM_DEFAULT:.3f} nm/px). "
            "Stitched montages must be tiled to native 4096x4096 tiles before inference."
        )
    if not math.isfinite(px_nm) or abs(px_nm - PIXEL_NM_DEFAULT) > PIXEL_NM_TOL:
        raise InferRefused(
            f"Pixel size {px_nm:.4f} nm/px is outside the validated TileBac sampling range "
            f"({PIXEL_NM_DEFAULT:.3f} +/- {PIXEL_NM_TOL:.2f} nm/px)."
        )
    if not np.isfinite(img).all():
        raise InferRefused("Input micrograph contains NaN or infinite pixels")
    meta.update(shape=[int(ny), int(nx)], pixel_nm=float(px_nm))
    return img, px_nm, meta


def make_synthetic_demo_tile(seed: int = 119) -> tuple[np.ndarray, dict[str, np.ndarray], float]:
    """Generate a deterministic 1024x1024 synthetic bacterial cryo-EM demo tile + Stage-1 probability maps.

    Runs in < 2 s on pure CPU without PyTorch or downloaded data so any reviewer can verify the exact
    Stage-2 coupled DP, morphometry, detectability ceiling, overlay rendering, and output schema.
    """
    rng = np.random.default_rng(seed)
    size = 1024
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cx, cy = 512.0, 512.0
    # Rod-shaped bacterium (capsule / stadium distance field): half-length 170 px, OM radius 135 px, IM radius 121 px
    dx = np.abs(xx - cx)
    dy = np.abs(yy - cy)
    seg_x = np.maximum(dx - 150.0, 0.0)
    dist = np.hypot(seg_x, dy)
    r_om = 138.0
    r_im = 124.0  # ~14 px = ~29.8 nm periplasmic separation

    # Cytoplasm density step + dark CTF underfocus fringes at OM and IM + correlated amorphous-ice shot noise
    cytoplasm = -0.35 * (1.0 / (1.0 + np.exp(np.clip((dist - r_om) / 3.0, -40.0, 40.0))))
    om_fringe = -1.15 * np.exp(-0.5 * ((dist - r_om) / 2.2) ** 2) + 0.42 * np.exp(-0.5 * ((dist - (r_om + 5.5)) / 3.0) ** 2)
    im_fringe = -0.95 * np.exp(-0.5 * ((dist - r_im) / 2.2) ** 2) + 0.32 * np.exp(-0.5 * ((dist - (r_im + 5.0)) / 2.8) ** 2)
    noise = ndimage.gaussian_filter(rng.normal(0.0, 1.0, (size, size)).astype(np.float32), sigma=0.95)
    noise = noise / max(float(noise.std()), 1e-6) * 0.95
    tile = (cytoplasm + om_fringe + im_fringe + noise).astype(np.float32)

    # Matching 4x coarse probability maps (256x256)
    s4 = size // 4
    y4, x4 = np.mgrid[0:s4, 0:s4].astype(np.float32) * 4.0 + 1.5
    d4 = np.hypot(np.maximum(np.abs(x4 - cx) - 150.0, 0.0), np.abs(y4 - cy))
    om_int = (1.0 / (1.0 + np.exp(np.clip((d4 - r_om) / 5.0, -40.0, 40.0)))).astype(np.float32)
    om_bnd = np.exp(-0.5 * ((d4 - r_om) / 5.5) ** 2).astype(np.float32)
    im_bnd = np.exp(-0.5 * ((d4 - r_im) / 5.5) ** 2).astype(np.float32)
    return tile, {"om_int": om_int, "om_bnd": om_bnd, "im_bnd": im_bnd}, PIXEL_NM_DEFAULT


# ------------------------------------------------------------------ model loading & Stage 1
def load_verified_ensemble(weights_dir: Path, device: str) -> tuple[dict[int, Any], list[dict[str, Any]]]:
    """Verify all 5 checkpoints against pinned SHA-256 digests and load as float32 RegionRimUNet4x."""
    if not weights_dir.is_dir():
        raise InferRefused(f"Weights directory not found: {weights_dir}")
    try:
        import torch
    except ImportError as exc:
        raise InferRefused(
            "PyTorch is required for neural checkpoint inference. Install it with `pip install torch` "
            "(or run `--demo-synthetic` for pure-CPU pipeline verification without PyTorch)."
        ) from exc

    if device == "cuda" and not torch.cuda.is_available():
        raise InferRefused("--device cuda requested, but CUDA is unavailable; pass --device cpu")

    models: dict[int, Any] = {}
    records: list[dict[str, Any]] = []
    for k in FOLDS:
        path = weights_dir / f"b1_fold_{k}.pt"
        if not path.is_file() or path.is_symlink():
            raise InferRefused(f"Missing or non-regular checkpoint: {path}")
        raw = path.read_bytes()
        digest = _sha256_bytes(raw)
        problem = B.checkpoint_digest_problem(k, digest)
        if problem is not None:
            raise InferRefused(f"Checkpoint verification failed: {problem}")
        payload = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        if not isinstance(payload, dict) or not isinstance(payload.get("state_dict"), dict):
            raise InferRefused(f"fold {k}: invalid checkpoint payload")
        if payload.get("fold") != k or payload.get("arch") != "RegionRimUNet4x":
            raise InferRefused(f"fold {k}: unexpected fold or architecture")
        bad_dtypes = [name for name, t in payload["state_dict"].items() if getattr(t, "dtype", None) != torch.float32]
        if bad_dtypes:
            raise InferRefused(f"fold {k}: non-float32 tensors found ({bad_dtypes[0]})")
        model = V.RegionRimUNet4x(
            int(payload.get("in_channels", 2)),
            tuple(payload.get("channels") or V.CHANNELS_4X),
        )
        model.load_state_dict(payload["state_dict"])
        models[k] = model.float().eval().to(device)
        records.append({"fold": k, "filename": path.name, "bytes": len(raw), "sha256": digest})
    return models, records


def predict_ensemble_4x(models: dict[int, Any], raw_tile: np.ndarray, device: str, tta: int) -> dict[str, np.ndarray]:
    """Run equal-weight 1/5 inverse-TTA probability average across all 5 verified folds."""
    feat = V.build_4x_features(raw_tile, quantum=V.FEATURE_QUANTUM).astype(np.float16)
    total: dict[str, np.ndarray] | None = None
    for k in FOLDS:
        prob = V.predict_tile_4x(models[k], feat, device=device, tta=tta)
        maps = {key: np.asarray(prob[key], dtype=np.float32) for key in PROB_KEYS}
        total = maps if total is None else {key: total[key] + maps[key] for key in PROB_KEYS}
    assert total is not None
    return {key: (total[key] / np.float32(len(FOLDS))).astype(np.float32) for key in PROB_KEYS}


def partition_artefact_rows(near_border: np.ndarray, valid: np.ndarray) -> tuple[int, int, int]:
    """Mutually exclusive per-row geometry partition: A1 (border) -> A2 (non-border invalid) -> A5 (non-border valid)."""
    nb = np.asarray(near_border, dtype=bool).reshape(-1)
    vl = np.asarray(valid, dtype=bool).reshape(-1)
    if nb.shape != vl.shape:
        raise ValueError(f"Mismatched mask shapes: near_border={nb.shape}, valid={vl.shape}")
    a1 = int(nb.sum())
    a2 = int(((~nb) & (~vl)).sum())
    a5 = int(((~nb) & vl).sum())
    return a1, a2, a5


# ------------------------------------------------------------------ morphometry, ceiling, atlas & AL
def analyze_snaps(tile_norm: np.ndarray, snaps: list[dict[str, Any]], pixel_nm: float) -> dict[str, Any]:
    """Compute morphometry (EO4), spatial polar/lateral summary (EO3), D_m(L) ceiling (EO1/EO2), and A1-A5 shares."""
    unit, floor = S.LENGTHS_NM[204], M.MIN_UNIT_ROWS
    template_om = GL.estimate_template_ctf_informed(width=33, defocus_um=-5.0, pixel_nm=pixel_nm, polarity=-1)
    template_im = GL.estimate_template_ctf_informed(width=33, defocus_um=-5.0, pixel_nm=pixel_nm, polarity=-1)

    run_records: list[dict[str, Any]] = []
    seg_rows: list[dict[str, Any]] = []
    all_dperi: list[float] = []
    all_hd: list[float] = []
    all_k: dict[int, list[float]] = {nm: [] for nm in MORPH_KAPPA_NM}
    all_fw_om: list[float] = []
    all_fw_im: list[float] = []
    dm_vals: dict[str, dict[int, list[float]]] = {"OM": {204: [], 306: [], 408: []}, "IM": {204: [], 306: [], 408: []}}
    dm_errors: list[str] = []
    polar_dperi: list[float] = []
    lateral_dperi: list[float] = []
    n_total_rows = 0
    n_valid_rows = 0
    a1_rows = 0
    a2_rows = 0
    a5_rows = 0
    n_abstained_runs = 0
    n_order_err = 0
    overlay_segments: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    ny, nx = tile_norm.shape
    for j, snap in enumerate(snaps):
        om = np.asarray(snap["OM"], np.float64).reshape(-1, 2)
        im = np.asarray(snap["IM"], np.float64).reshape(-1, 2)
        sep = np.asarray(snap["separation_px"], np.float64).reshape(-1)
        closed, n = bool(snap["closed"]), len(om)
        n_total_rows += n

        near_border = (om[:, 0] < 32.0) | (om[:, 0] > nx - 33.0) | (om[:, 1] < 32.0) | (om[:, 1] > ny - 33.0)

        if n < floor:
            r_a1, r_a2, r_a5 = partition_artefact_rows(near_border, np.zeros(n, dtype=bool))
            a1_rows += r_a1
            a2_rows += r_a2
            a5_rows += r_a5
            n_abstained_runs += 1
            run_records.append({"run_id": j, "n_rows": n, "closed": closed, "status": "ABSTAINED_SHORT_RUN"})
            continue

        xy = G.smooth_curve(om, closed, sigma=MORPH_SMOOTH_SIGMA)
        normal = G.outward_normals(xy, closed)
        if float(np.mean(((om - im) * normal).sum(axis=1))) < 0:
            xy, om, im, sep = xy[::-1].copy(), om[::-1], im[::-1], sep[::-1]
            near_border = near_border[::-1]
            normal = G.outward_normals(xy, closed)
        offset = ndimage.gaussian_filter1d(
            ((im - xy) * normal).sum(axis=1),
            MORPH_OFFSET_SIGMA,
            mode="wrap" if closed else "nearest",
        )
        offset = np.minimum(offset, -float(M.MIN_SEPARATION_PX))

        try:
            stack = G.lwo_crop_stack(tile_norm, xy, normal, offset, extra_margin=MORPH_EXTRA_MARGIN)
            meas = M.measure_envelope(stack.om, stack.im, xy, normal, offset, MORPH_CONFIG, closed=closed, pixel_nm=pixel_nm)
        except (ValueError, FloatingPointError):
            r_a1, r_a2, r_a5 = partition_artefact_rows(near_border, np.zeros(n, dtype=bool))
            a1_rows += r_a1
            a2_rows += r_a2
            a5_rows += r_a5
            n_abstained_runs += 1
            run_records.append({"run_id": j, "n_rows": n, "closed": closed, "status": "ABSTAINED_MEASURE_FAILED"})
            continue

        valid = np.asarray(meas["valid"], bool)
        n_valid_rows += int(valid.sum())
        r_a1, r_a2, r_a5 = partition_artefact_rows(near_border, valid)
        a1_rows += r_a1
        a2_rows += r_a2
        a5_rows += r_a5
        if not valid.any():
            n_abstained_runs += 1
        if meas.get("ordering_error_fraction") and math.isfinite(float(meas["ordering_error_fraction"])):
            n_order_err += int(round(float(meas["ordering_error_fraction"]) * max(1, int(valid.sum()))))

        d_peri_arr = np.asarray(meas["d_peri_nm"], dtype=float)
        overlay_segments.append((om, im, d_peri_arr))

        if meas.get("d_peri_median_nm") is not None and math.isfinite(float(meas["d_peri_median_nm"])):
            all_dperi.append(float(meas["d_peri_median_nm"]))
        if meas.get("H_d") is not None and math.isfinite(float(meas["H_d"])):
            all_hd.append(float(meas["H_d"]))
        fw_dict = meas.get("fringe_width_nm")
        if isinstance(fw_dict, dict):
            for mem_key, bucket in (("OM", all_fw_om), ("IM", all_fw_im)):
                if mem_key in fw_dict:
                    v_fw = _finite_stat(fw_dict[mem_key], np.median)
                    if v_fw is not None:
                        bucket.append(v_fw)

        kappa: dict[int, np.ndarray] = {}
        for nm in MORPH_KAPPA_NM:
            if nm in meas["kappa_per_nm"]:
                kappa[nm] = np.asarray(meas["kappa_per_nm"][nm], float)
            else:
                curve = M.signed_curvature(meas["snapped_om_xy"], S.LENGTHS_NM[nm], closed) / pixel_nm
                kappa[nm] = np.where(valid, curve, np.nan)
            kv = _finite_stat(np.abs(kappa[nm]), np.median)
            if kv is not None:
                all_k[nm].append(kv)

        # Polar vs lateral when run is a complete closed envelope (EO3)
        pf = M.polar_frame(xy, complete=closed)
        if pf.get("complete") and pf.get("region") is not None:
            reg = np.asarray(pf["region"], dtype=object)
            p_mask = (reg == "polar") & valid
            l_mask = (reg == "lateral") & valid
            if p_mask.sum() >= 12 and l_mask.sum() >= 12:
                pv = _finite_stat(d_peri_arr[p_mask], np.median)
                lv = _finite_stat(d_peri_arr[l_mask], np.median)
                if pv is not None and lv is not None:
                    polar_dperi.append(pv)
                    lateral_dperi.append(lv)

        # Step-orthogonal whitened CTF detectability ceiling D_m(L) (EO1/EO2)
        if int(valid.sum()) >= 120:
            for mem, rib, tmpl in (("OM", stack.om, template_om), ("IM", stack.im, template_im)):
                try:
                    dp_res = GL.analytic_d_prime(rib, valid=valid, rows=(96, 144, 192), template=tmpl)
                    for nm_key, row_key in ((204, 96), (306, 144), (408, 192)):
                        by_len = dp_res.get("by_length") or dp_res
                        entry = by_len.get(row_key) or by_len.get(str(row_key))
                        if isinstance(entry, dict):
                            val = entry.get("median_d_prime", entry.get("d_prime_median", entry.get("d_prime")))
                        else:
                            val = entry
                        if val is not None and math.isfinite(float(val)):
                            dm_vals[mem][nm_key].append(float(val))
                except Exception as exc:
                    dm_errors.append(f"run_{j}_{mem}:{type(exc).__name__}")

        starts = [s for s in range(0, n, unit) if min(s + unit, n) - s >= floor]
        for seg_idx, start in enumerate(starts):
            rows = np.arange(start, min(start + unit, n))
            s = M.summarise_rows(meas, rows)
            if s["n_finite"] < floor:
                continue
            seg_rows.append(
                {
                    "run_id": j,
                    "segment_id": seg_idx,
                    "start_row": int(start),
                    "n_rows": int(len(rows)),
                    "n_valid_rows": int(s["n_finite"]),
                    "d_peri_nm": s["d_peri_nm"],
                    "H_d": s["H_d"],
                    "kappa_abs_102_per_nm": _finite_stat(np.abs(kappa[102][rows]), np.median),
                    "kappa_abs_204_per_nm": _finite_stat(np.abs(kappa[204][rows]), np.median),
                    "kappa_abs_408_per_nm": _finite_stat(np.abs(kappa[408][rows]), np.median),
                }
            )
        run_records.append(
            {
                "run_id": j,
                "n_rows": n,
                "n_valid_rows": int(valid.sum()),
                "closed": closed,
                "status": "MEASURED" if valid.any() else "ABSTAINED_NO_VALID_ROW",
                "d_peri_median_nm": meas["d_peri_median_nm"],
                "H_d": meas["H_d"],
            }
        )

    dm_summary = {
        mem: {f"{nm}nm": _finite_stat(dm_vals[mem][nm], np.median) for nm in (204, 306, 408)}
        for mem in ("OM", "IM")
    }
    dm_408_om = dm_summary["OM"]["408nm"]
    dm_408_im = dm_summary["IM"]["408nm"]
    meets_ceiling = bool(
        dm_408_om is not None and dm_408_im is not None
        and dm_408_om >= D_PRIME_CRITERION and dm_408_im >= D_PRIME_CRITERION
    )

    # Mutually exclusive per-row geometry partition (single-tile CLI diagnostic; distinct from cohort taxonomy.py).
    # A3 and A4 remain inactive (null) until a qualified biological break detector is calibrated.
    assert a1_rows + a2_rows + a5_rows == n_total_rows
    denom = max(1, n_total_rows)
    atlas = {
        "scope": "single_tile_geometry_partition_not_cohort_taxonomy",
        "definitions": {
            "A1": "Tiling, seam, or tile-border hazard (row within 32 px of tile edge)",
            "A2": "Non-border row with contour drift, abstained run, or insufficient local fringe support",
            "A3": "Unconfirmed single-view break candidate (inactive: no calibrated biological detector)",
            "A4": "Replicated multi-view break candidate (inactive: no qualified overlap registration)",
            "A5": "Non-border row with valid local fringe support (unresolved single-view noise-limited interval)",
        },
        "total_paired_rows": int(n_total_rows),
        "n_abstained_runs": int(n_abstained_runs),
        "populated_categories": ["A1", "A2", "A5"],
        "inactive_categories": ["A3", "A4"],
        "counts": {"A1": int(a1_rows), "A2": int(a2_rows), "A3": None, "A4": None, "A5": int(a5_rows)},
        "shares": {
            "A1": round(a1_rows / denom, 4) if n_total_rows else 0.0,
            "A2": round(a2_rows / denom, 4) if n_total_rows else 0.0,
            "A3": None,
            "A4": None,
            "A5": round(a5_rows / denom, 4) if n_total_rows else 0.0,
        },
    }

    polar_measured = bool(polar_dperi and lateral_dperi)
    polar_summary: dict[str, Any] = {
        "polar_lateral_status": "MEASURED" if polar_measured else "NA_NO_COMPLETE_ENVELOPE",
        "n_complete_envelopes": len(polar_dperi),
        "polar_d_peri_median_nm": _finite_stat(polar_dperi, np.median),
        "lateral_d_peri_median_nm": _finite_stat(lateral_dperi, np.median),
        "delta_polar_minus_lateral_nm": (
            round(float(np.median(polar_dperi) - np.median(lateral_dperi)), 4)
            if polar_measured else None
        ),
        "im_om_break_colocalization": None,
        "im_om_break_colocalization_status": "NA_NO_QUALIFIED_DETECTOR",
    }

    dm_status = (
        "MEASURED" if (dm_408_om is not None and dm_408_im is not None)
        else ("COMPUTE_ERROR" if dm_errors else "INSUFFICIENT_SUPPORT")
    )

    return {
        "runs": run_records,
        "segments": seg_rows,
        "overlay_segments": overlay_segments,
        "morphometry": {
            "note": "Apparent CTF defocus-fringe spacing and widths at 2.128 nm/px (Nyquist 4.26 nm); not lipid-bilayer thickness.",
            "n_paired_runs": len(snaps),
            "n_measured_runs": sum(1 for r in run_records if r["status"] == "MEASURED"),
            "n_measured_segments": len(seg_rows),
            "n_valid_rows": int(n_valid_rows),
            "valid_row_fraction": round(n_valid_rows / denom, 4) if n_total_rows else 0.0,
            "ordering_error_fraction": round(n_order_err / max(1, n_valid_rows), 6),
            "d_peri_median_nm": _finite_stat([s["d_peri_nm"] for s in seg_rows] or all_dperi, np.median),
            "d_peri_iqr_nm": (
                float(np.percentile([s["d_peri_nm"] for s in seg_rows if s["d_peri_nm"] is not None], 75)
                      - np.percentile([s["d_peri_nm"] for s in seg_rows if s["d_peri_nm"] is not None], 25))
                if len([s for s in seg_rows if s["d_peri_nm"] is not None]) >= 2 else None
            ),
            "H_d_median": _finite_stat([s["H_d"] for s in seg_rows] or all_hd, np.median),
            "apparent_fringe_width_om_nm": _finite_stat(all_fw_om, np.median),
            "apparent_fringe_width_im_nm": _finite_stat(all_fw_im, np.median),
            "kappa_abs_median_per_nm": {f"{nm}nm": _finite_stat(all_k[nm], np.median) for nm in MORPH_KAPPA_NM},
        },
        "spatial_characterization": polar_summary,
        "detectability_and_breaks": {
            "criterion_d_prime": D_PRIME_CRITERION,
            "detectability_status": dm_status,
            "detectability_errors": dm_errors[:5],
            "modeled_single_view_d_prime": dm_summary,
            "meets_408nm_criterion": meets_ceiling,
            "break_detection_status": "unresolved" if not meets_ceiling else "above_single_view_criterion_uncalibrated",
            "break_count": None,
            "missing_length_nm": None,
            "biological_continuity": None,
            "break_colocalization": None,
            "reason": (
                "Median modeled single-view detectability at 408 nm did not reach the predefined 2.58 criterion "
                "(or no qualified biological break detector is calibrated at this dose); biological break counts "
                "and continuity are withheld rather than reporting zeros."
            ),
        },
        "artefact_atlas_a1_a5": atlas,
    }


def compute_al_priority(prob_4x: dict[str, np.ndarray], morph_summary: dict[str, Any]) -> dict[str, Any]:
    """Structure-aware unlabeled sample-selection features for expert annotation triage (EO7)."""
    eps = 1e-6
    p_bnd = np.clip(0.5 * (prob_4x["om_bnd"] + prob_4x["im_bnd"]), eps, 1.0 - eps)
    ent = -(p_bnd * np.log(p_bnd) + (1.0 - p_bnd) * np.log(1.0 - p_bnd))
    active = prob_4x["om_int"] >= 0.15
    mean_ent = float(ent[active].mean()) if active.any() else float(ent.mean())
    abstention = 1.0 - float(morph_summary.get("valid_row_fraction") or 0.0)
    priority = round(0.6 * mean_ent + 0.4 * abstention, 4)
    return {
        "mode": "structure_aware_unlabeled_acquisition_score",
        "boundary_entropy_nats": round(mean_ent, 4),
        "morphometry_abstention_fraction": round(abstention, 4),
        "priority_score": priority,
        "note": "Higher priority_score flags envelopes with higher boundary uncertainty or abstention for targeted expert review.",
    }


# ------------------------------------------------------------------ optional mask scoring (EO6)
def _mask_to_boundary_points(mask_path: Path, expected_shape: tuple[int, int]) -> np.ndarray:
    isolation.assert_not_sealed(str(mask_path))
    if not mask_path.is_file():
        raise InferRefused(f"Mask file not found: {mask_path}")
    arr = np.load(mask_path, allow_pickle=False) if mask_path.suffix.lower() == ".npy" else plt.imread(str(mask_path))
    arr = np.asarray(arr)
    if arr.ndim == 3:
        arr = arr[..., 0]
    if arr.shape != expected_shape:
        raise InferRefused(f"Mask shape {arr.shape} does not match image shape {expected_shape}")
    binary = arr > 0
    eroded = ndimage.binary_erosion(binary)
    edge = binary & ~eroded
    ys, xs = np.nonzero(edge)
    return np.column_stack([xs.astype(float), ys.astype(float)]) if len(xs) else np.zeros((0, 2), float)


def evaluate_against_masks(
    contours: dict[str, list[np.ndarray]],
    shape: tuple[int, int],
    om_mask: Path | None,
    im_mask: Path | None,
    tolerance_px: float = 5.0,
    pixel_nm: float = PIXEL_NM_DEFAULT,
) -> dict[str, Any]:
    """Compute primary & strict point-wise BF1@5px (10.64 nm tolerance) after predictions are persisted."""
    out: dict[str, Any] = {"tolerance_px": tolerance_px, "tolerance_nm": round(tolerance_px * pixel_nm, 2), "membranes": {}}
    f1s = []
    for mem, mpath in (("OM", om_mask), ("IM", im_mask)):
        if mpath is None:
            continue
        ref_pts = _mask_to_boundary_points(mpath, shape)
        pred_pts = np.vstack(contours[mem]) if contours[mem] else np.zeros((0, 2), float)
        if not len(ref_pts) or not len(pred_pts):
            out["membranes"][mem] = {"strict_pointwise_bf1_5px": 0.0, "precision_5px": 0.0, "recall_5px": 0.0}
            f1s.append(0.0)
            continue
        d_pred = cKDTree(ref_pts).query(pred_pts)[0]
        d_ref = cKDTree(pred_pts).query(ref_pts)[0]
        prec = float((d_pred <= tolerance_px).mean())
        rec = float((d_ref <= tolerance_px).mean())
        bf1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        med_disp = float(np.median(d_ref[d_ref <= tolerance_px])) if (d_ref <= tolerance_px).any() else None
        out["membranes"][mem] = {
            "strict_pointwise_bf1_5px": round(bf1, 4),
            "strict_precision_5px": round(prec, 4),
            "recall_5px": round(rec, 4),
            "median_displacement_px": round(med_disp, 3) if med_disp is not None else None,
            "n_pred_points": int(len(pred_pts)),
            "n_ref_boundary_points": int(len(ref_pts)),
        }
        f1s.append(bf1)
    out["mean_strict_pointwise_bf1_5px"] = round(float(np.mean(f1s)), 4) if f1s else None
    return out


# ------------------------------------------------------------------ visualization (EO5)
def render_overlay(
    tile_norm: np.ndarray,
    contours: dict[str, list[np.ndarray]],
    overlay_segments: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    summary: dict[str, Any],
    pixel_nm: float,
    out_png: Path,
) -> None:
    """Render a colorblind-safe Okabe-Ito overlay directly on the input cryo-EM micrograph."""
    ny, nx = tile_norm.shape
    all_pts = [p for mem in ("OM", "IM") for p in contours[mem] if len(p)]
    if all_pts:
        stacked = np.vstack(all_pts)
        pad = max(96, int(0.08 * min(ny, nx)))
        x0 = max(0, int(np.floor(stacked[:, 0].min())) - pad)
        x1 = min(nx, int(np.ceil(stacked[:, 0].max())) + pad)
        y0 = max(0, int(np.floor(stacked[:, 1].min())) - pad)
        y1 = min(ny, int(np.ceil(stacked[:, 1].max())) + pad)
        # Keep crop reasonably square and at least 384 px wide
        if x1 - x0 < 384:
            mid = (x0 + x1) // 2
            x0, x1 = max(0, mid - 192), min(nx, mid + 192)
        if y1 - y0 < 384:
            mid = (y0 + y1) // 2
            y0, y1 = max(0, mid - 192), min(ny, mid + 192)
    else:
        x0, y0, x1, y1 = 0, 0, nx, ny

    crop = tile_norm[y0:y1, x0:x1]
    lo, hi = np.percentile(crop, [2.0, 98.0])
    fig, ax = plt.subplots(figsize=(8.0, 7.2), dpi=200, facecolor="#0B1220")
    ax.set_facecolor("#0B1220")
    ax.imshow(crop, cmap="gray", vmin=lo, vmax=hi, origin="upper")

    # Plot all detected OM / IM lines first (base layer)
    for idx, line in enumerate(contours["OM"]):
        ax.plot(line[:, 0] - x0, line[:, 1] - y0, color="#E69F00", lw=1.4, alpha=0.85,
                label="Autonomous OM (zero prior)" if idx == 0 else None)
    for idx, line in enumerate(contours["IM"]):
        ax.plot(line[:, 0] - x0, line[:, 1] - y0, color="#56B4E9", lw=1.4, alpha=0.90,
                label="Autonomous IM (zero prior)" if idx == 0 else None)

    # Color measured OM segments by apparent d_peri (nm)
    sc = None
    for om, _im, dp in overlay_segments:
        ok = np.isfinite(dp)
        if ok.any():
            sc = ax.scatter(
                om[ok, 0] - x0, om[ok, 1] - y0, c=np.clip(dp[ok], 18.0, 46.0),
                cmap="plasma", s=2.2, vmin=20.0, vmax=44.0, zorder=4,
            )
    if sc is not None:
        cb = fig.colorbar(sc, ax=ax, fraction=0.042, pad=0.02)
        cb.set_label("Apparent OM–IM spacing d_peri (nm)", color="#E2E8F0", fontsize=8.5)
        cb.ax.yaxis.set_tick_params(color="#CBD5E1", labelcolor="#CBD5E1", labelsize=8)

    # 200 nm scale bar
    bar_px = 200.0 / pixel_nm
    bx = (x1 - x0) * 0.05
    by = (y1 - y0) * 0.93
    ax.plot([bx, bx + bar_px], [by, by], color="#FFFFFF", lw=3.0)
    ax.text(bx + bar_px * 0.5, by - (y1 - y0) * 0.025, "200 nm", color="#FFFFFF",
            fontsize=8.5, fontweight="bold", ha="center", va="bottom",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="#0B1220", alpha=0.75, edgecolor="none"))

    morph = summary["morphometry"]
    dp_med = morph.get("d_peri_median_nm")
    dp_str = f"{dp_med:.2f} nm" if dp_med is not None else "abstained"
    brk = summary["detectability_and_breaks"]["break_detection_status"]
    ax.set_title(
        f"Autonomous Cryo-EM Envelope Overlay · Apparent d_peri: {dp_str} · Breaks: {brk}",
        color="#F8FAFC", fontsize=9.8, fontweight="bold", pad=10,
    )
    if all_pts:
        leg = ax.legend(loc="upper right", fontsize=8.0, facecolor="#0B1220", edgecolor="#334155", labelcolor="#F8FAFC")
        leg.set_zorder(10)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(out_png, dpi=200, facecolor="#0B1220", bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


# ------------------------------------------------------------------ export writers
def write_contours_outputs(contours: dict[str, list[np.ndarray]], out_dir: Path) -> None:
    payload = {
        "schema": "tb_1_19_contours_v1",
        "OM": [np.round(line, 3).tolist() for line in contours["OM"]],
        "IM": [np.round(line, 3).tolist() for line in contours["IM"]],
        "counts": {"n_om_traces": len(contours["OM"]), "n_im_traces": len(contours["IM"])},
    }
    _write_json(out_dir / "contours.json", payload)

    with (out_dir / "contours.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["membrane", "trace_id", "point_idx", "x_px", "y_px"])
        for mem in ("OM", "IM"):
            for tid, line in enumerate(contours[mem]):
                for pidx, (x, y) in enumerate(line):
                    w.writerow([mem, tid, pidx, f"{float(x):.3f}", f"{float(y):.3f}"])


def write_morphometry_csv(segments: list[dict[str, Any]], out_dir: Path) -> None:
    cols = [
        "run_id", "segment_id", "start_row", "n_rows", "n_valid_rows",
        "d_peri_nm", "H_d", "kappa_abs_102_per_nm", "kappa_abs_204_per_nm", "kappa_abs_408_per_nm",
    ]
    with (out_dir / "morphometry.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for row in segments:
            w.writerow({c: _clean_json(row.get(c)) for c in cols})


# ------------------------------------------------------------------ main CLI
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--image", type=Path, help="Native 4096x4096 TileBac cryo-EM tile (.mrc, .npy, .tif, or .png)")
    mode.add_argument("--demo-synthetic", action="store_true",
                      help="Run a deterministic 1024x1024 synthetic bacterial cryo-EM demo on CPU without PyTorch or weights")
    p.add_argument("--weights", type=Path, default=None,
                   help="Directory holding the 5 verified Stage-1 checkpoints (b1_fold_0.pt .. b1_fold_4.pt)")
    p.add_argument("--out", type=Path, required=True, help="Output folder for overlay, contours, morphometry, and summary JSON")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="Inference device (default: cpu)")
    p.add_argument("--tta", type=int, choices=(1, 4), default=DEFAULT_TTA, help="Dihedral test-time augmentation views (default: 4)")
    p.add_argument("--pixel-nm", type=float, default=None, help="Override pixel spacing in nm/px (default: 2.12815 or MRC header)")
    p.add_argument("--om-mask", type=Path, default=None, help="Optional OM reference mask (evaluated strictly after inference)")
    p.add_argument("--im-mask", type=Path, default=None, help="Optional IM reference mask (evaluated strictly after inference)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    t0 = time.perf_counter()
    args = parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    try:
        if args.demo_synthetic:
            tile_norm, prob_4x, px_nm = make_synthetic_demo_tile(seed=119)
            input_meta: dict[str, Any] = {
                "mode": "demo_synthetic_cpu",
                "shape": list(tile_norm.shape),
                "pixel_nm": px_nm,
                "note": "Deterministic synthetic cryo-EM capsule verifying Stage-2 DP, morphometry, detectability ceiling, and overlay export without PyTorch.",
            }
            ckpt_records: list[dict[str, Any]] = []
            device_used = "cpu"
        else:
            if args.weights is None:
                raise InferRefused("--weights DIR is required when running --image (fetch with scripts/fetch_v11_weights.py)")
            raw_tile, px_nm, input_meta = load_micrograph(args.image, pixel_nm_override=args.pixel_nm)
            input_meta["mode"] = "native_tile_autonomous_5fold"
            models, ckpt_records = load_verified_ensemble(args.weights, args.device)
            prob_4x = predict_ensemble_4x(models, raw_tile, args.device, args.tta)
            tile_norm = U.robust_normalize_tile(raw_tile).astype(np.float16).astype(np.float32)
            device_used = args.device

        # Stage 2: frozen evidence-gated coupled physics DP (B1.1-C at fixed 0.50 / 0.35)
        stage1 = B.stage1_contours(prob_4x, T_INT_FIXED, T_BND_FIXED)
        snapped = B.snap_b1_1_c(tile_norm, prob_4x, T_INT_FIXED, T_BND_FIXED, stage1=stage1)
        contours = {
            mem: [np.asarray(line, dtype=np.float64).reshape(-1, 2) for line in snapped["contours"][mem]]
            for mem in ("OM", "IM")
        }

        analysis = analyze_snaps(tile_norm, snapped["snaps"], pixel_nm=px_nm)
        al_score = compute_al_priority(prob_4x, analysis["morphometry"])

        summary = {
            "schema": SCHEMA_SUMMARY,
            "input": input_meta,
            "localization": {
                "arm": B.PRIMARY_ARM,
                "thresholds": {"t_int": T_INT_FIXED, "t_bnd": T_BND_FIXED},
                "zero_annotation_prior": True,
                "n_om_traces": len(contours["OM"]),
                "n_im_traces": len(contours["IM"]),
                "n_om_points": int(sum(len(line) for line in contours["OM"])),
                "n_im_points": int(sum(len(line) for line in contours["IM"])),
                "stage2_counts": snapped["counts"],
            },
            "morphometry": analysis["morphometry"],
            "spatial_characterization": analysis["spatial_characterization"],
            "detectability_and_breaks": analysis["detectability_and_breaks"],
            "artefact_atlas_a1_a5": analysis["artefact_atlas_a1_a5"],
            "active_learning_triage": al_score,
        }

        # Persist autonomous outputs BEFORE opening any optional reference masks
        write_contours_outputs(contours, args.out)
        write_morphometry_csv(analysis["segments"], args.out)
        _write_json(args.out / "summary.json", summary)
        render_overlay(tile_norm, contours, analysis["overlay_segments"], summary, px_nm, args.out / "overlay.png")

        wall_s = round(time.perf_counter() - t0, 3)
        provenance = {
            "schema": SCHEMA_PROVENANCE,
            "version": "1.1.1",
            "mode": input_meta["mode"],
            "architecture": "5-fold RegionRimUNet4x + evidence-gated coupled physics DP (B1.1-C)",
            "device": device_used,
            "tta": int(args.tta) if not args.demo_synthetic else 0,
            "thresholds": {"t_int": T_INT_FIXED, "t_bnd": T_BND_FIXED},
            "checkpoints_verified": ckpt_records,
            "wall_seconds": wall_s,
            "outputs": sorted(p.name for p in args.out.iterdir() if p.is_file()),
        }
        _write_json(args.out / "provenance.json", provenance)

        # Optional reference evaluation (strictly post-prediction)
        if args.om_mask is not None or args.im_mask is not None:
            metrics = evaluate_against_masks(
                contours, tile_norm.shape, args.om_mask, args.im_mask, tolerance_px=5.0, pixel_nm=px_nm
            )
            _write_json(args.out / "metrics.json", metrics)

    except InferRefused as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    except isolation.SealedAccessViolation as exc:
        print(f"REFUSED (sealed split protection): {exc}", file=sys.stderr)
        return 2

    print(
        f"INFER_OK mode={input_meta['mode']} out={args.out} "
        f"om_traces={len(contours['OM'])} im_traces={len(contours['IM'])} "
        f"d_peri_nm={summary['morphometry']['d_peri_median_nm']} "
        f"breaks={summary['detectability_and_breaks']['break_detection_status']} "
        f"wall={wall_s:.2f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
