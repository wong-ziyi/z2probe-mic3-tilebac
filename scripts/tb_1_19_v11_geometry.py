# Copyright (c) 2026 Okayama University
# SPDX-License-Identifier: MIT
"""v1.1.0 geometry arms on the tune SearchMaps: autonomous two-stage envelope detection and its controls.

Four steps, each under the ``TUNE_ONLY`` firewall (installed and locked before numpy, scipy or torch load):

* ``--step build-cache`` reads the ten tune SearchMaps once and writes ``cache_4x_v11/`` (two-channel 4x features,
  4x supervision, native reference curves and overlap arcs, manifests), the local-only ``tiles_1x_local/`` stack
  of normalised native tiles and ``v11_tune_4x_cache.tar.gz`` packed from ``cache_4x_v11/`` only.
* ``--step train-b1`` trains the Stage-1 network per fold on ``fit + calibration``, selects the epoch and the
  thresholds on the ``early_stop`` SearchMap with the full-tile boundary F1, then scores ``B1_stage1_only`` and
  ``B1_two_stage_dp`` on the unseen ``eval`` SearchMaps and evaluates the kill gate B-R1 and the 5-fold promotion
  gate. ``min_path_score`` is fixed to ``None``. With ``--reuse-checkpoints DIR`` the folds of ``--reuse-folds``
  (default: 0 and 1) are not trained: each ``b1_fold_<k>.pt`` must exist in ``DIR`` (a missing one refuses the
  run), is verified against the fold roles, loaded read-only and only re-evaluated. A run that is truncated
  (tile limit, fewer than 60 epochs, tile-limited cache) can never pass the promotion gate. New weights go to
  ``--checkpoint-dir`` (outside the results folder). Beside the official scorer
  the step reports the supplementary strict point-wise precision / recall / BF1, and it writes the out-of-fold
  per-tile contours (``autonomous_contours.npz`` + index) and the annotation-free ``autonomous_morphometry.json``.
  Every reading step first checks the cache against the canonical tune ids, the frozen ``split_1_19_v2.json`` and
  the SHA-256 digests recorded in ``allowlist_manifest.json``.
* ``--step b0-decomp`` re-scores frozen ``S11`` checkpoints on their eval tiles: crop-level validation F1 against
  full-tile matched-only and false-positive-penalised F1, per medium, and the single-path tracer against the
  multi-branch tracer on the same probability maps.
* ``--step b2-s0r`` (CPU) runs the coupled DP over every contiguous eligible run of each annotated cell. This arm
  starts from the annotation and is labelled ``annotation_conditioned_refiner_NOT_autonomous``.

Every number is tagged ``selection_biased_tune_oof`` and uses ``morphometry.compute_s0_boundary_metrics``.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_name] = "1"
os.environ["NUMBA_CACHE_DIR"] = "/tmp/numba_cache_1_19_rd"

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]

from mic_agent.tilebac_1_19 import isolation  # noqa: E402

isolation.install_audit_hook("TUNE_ONLY", repo_root=REPO)
isolation.lock_firewall_permanently()

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import multiprocessing as mp  # noqa: E402
import re  # noqa: E402
import tarfile  # noqa: E402
import time  # noqa: E402
from collections import Counter  # noqa: E402

import numpy as np  # noqa: E402
from scipy import ndimage  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

import tb_1_19_track_s as TS  # noqa: E402  (same firewall mode; the official curve collection and S0 helpers)
from mic_agent.tilebac_1_19 import geometry as G  # noqa: E402
from mic_agent.tilebac_1_19 import geometry_v11 as V  # noqa: E402
from mic_agent.tilebac_1_19 import morphometry as M  # noqa: E402
from mic_agent.tilebac_1_19 import schema as S  # noqa: E402
from mic_agent.tilebac_1_19 import unet as U  # noqa: E402

base = TS.base
TAG = TS.TAG
MEMBRANES, STRATA = TS.MEMBRANES, TS.STRATA
STEPS = ("build-cache", "train-b1", "b0-decomp", "b2-s0r")
CACHE_SUBDIR, LOCAL_SUBDIR, TAR_NAME = "cache_4x_v11", "tiles_1x_local", "v11_tune_4x_cache.tar.gz"
TAR_LIMIT_BYTES = 400 * 2 ** 20
CKPT_LIMIT_BYTES = 15 * 2 ** 20
REFERENCE_KIND = "autonomous_vs_prior_contour"
KILL_GATE_B_R1 = {"official_bf1_5px_min": 0.69, "official_precision_5px_min": 0.80, "border_closures_max": 0,
                  "ordering_error_max": 0.02}
DP_SCORE_GRID = (None,)                 # fixed before Phase 2: min_path_score = None (no DP score filter)
SPLIT_PATH = REPO / "bench" / "results" / "2026-12-16-1-19-rd-m0" / "split_1_19_v2.json"
SPLIT_SCHEMA = "split_1_19_v2"
SPLIT_ROLE_KEYS = ("calibration", "denoiser_train", "early_stop", "eval", "fit")
STRICT_TOLERANCE_PX = 5.0
CONTOUR_NPZ, CONTOUR_INDEX, MORPH_JSON = ("autonomous_contours.npz", "autonomous_contours_index.json",
                                          "autonomous_morphometry.json")
CONTOUR_LIMIT_BYTES = 10 * 2 ** 20      # 10 MiB = 10,485,760 bytes
CONTOUR_QUANTA_PX = (0.125, 0.25, 0.5)  # coordinate rounding tried in this order until the archive fits
PRIMARY_ARM, ABLATION_ARM = "B1_two_stage_dp", "B1_stage1_only"
PROMOTION_GATE_5FOLD = {"official_bf1_5px_min": 0.75, "coverage_min": 0.70, "median_disp_px_max": 5.0,
                        "ordering_error_max": 0.02, "border_closures_max": 0, "bf1_gain_over_matched_s0_min": 0.03,
                        "per_map_bf1_5px_min": 0.60}
# Autonomous morphometry (fixed before any Phase-2 run; the frozen M23 fringe-centre method on image-only contours).
AUTO_MORPH_CONFIG = "M23"
AUTO_MORPH_SMOOTH_SIGMA = 4.0           # px along the arc: smoothing of the snapped OM path before normals are taken
AUTO_MORPH_OFFSET_SIGMA = 8.0           # px along the arc: smoothing of the IM offset used to centre the IM ribbon
AUTO_MORPH_EXTRA_MARGIN = 8             # ribbon margin, as in the frozen morphometry step
AUTO_MORPH_UNIT_ROWS = S.LENGTHS_NM[204]            # 96-row segments (204 nm), as in the frozen morphometry step
AUTO_MORPH_KAPPA_NM = (102, 204, 408)
AUTO_MORPH_BIOMARKERS = ("d_peri_nm", "d_peri_dp_nm", "H_d", "kappa_102", "kappa_204", "kappa_408",
                         "kappa_abs_102", "kappa_abs_204", "kappa_abs_408")
S0R_ARM_TYPE = "annotation_conditioned_refiner_NOT_autonomous"
S0R_NOTE = ("S0-R starts from the annotated prior contour and moves it by at most the DP search range. It is never "
            "directly comparable with annotation-free autonomous detection.")
S0R_MIN_RUN, S0R_SEARCH, S0R_FILTER_PX = 24, 8, 6
PAYLOAD_KINDS = (("feats_4x", "npy"), ("sup_4x", "npz"), ("refs_1x", "json"))     # each prefix has one extension
SUP_LAYOUT = "per_tile_v2"          # ``sup_4x_<m>.npz`` holds one member per (annotated tile, supervision key)
NATIVE_MANIFEST = "native_manifest.json"            # local only: never in ``cache_4x_v11/`` and never packed
NATIVE_MANIFEST_SCHEMA = "tb_1_19_v11_native_manifest_v1"
_MEMBER_RE = re.compile(r"^%s/(?:feats_4x_(\d{8}_\d{6})\.npy|sup_4x_(\d{8}_\d{6})\.npz|refs_1x_(\d{8}_\d{6})\.json|"
                        r"cache_manifest\.json|allowlist_manifest\.json)$" % CACHE_SUBDIR)
_ID_RE = re.compile(r"\d{8}_\d{6}")
_INTERNAL_TOKENS = ("AGENTS" ".md", "LLM" "-Wiki", "member" "1", "member" "2", "/mnt" "/", "/home" "/", "DEC" "-",
                    "CSP" "-")
PROVENANCE_FILES = ("scripts/tb_1_19_v11_geometry.py", "src/mic_agent/tilebac_1_19/geometry_v11.py") + tuple(
    TS.PROVENANCE_FILES)
INDEX, CACHE, LOCAL, LIMIT = None, None, None, None
_LAST_TICK = [time.time()]


def tick(message: str, every: float = 30.0, force: bool = False) -> None:
    """Progress line at most every ``every`` seconds (keeps a remote runner alive)."""
    if force or time.time() - _LAST_TICK[0] >= every:
        _LAST_TICK[0] = time.time()
        print(f"[v11-geom] {message}", flush=True)


def public_path(path) -> str:
    """A path as written into the outputs: relative to the repository, else its last component only."""
    p = Path(path)
    try:
        return str(p.resolve().relative_to(REPO))
    except ValueError:
        return f"<external>/{p.name}"


def public_argv(argv) -> list:
    return [f"<external>/{Path(a).name}" if a.startswith("/") else a for a in argv]


def internal_token_hits(paths) -> list:
    return sorted({f"{p.name}:{t}" for p in paths for t in _INTERNAL_TOKENS if t in p.read_text("utf-8")})


# ====================================================================== --step build-cache (forkserver workers)


def sup_member_name(sup_idx: int, key: str) -> str:
    """Name of the ``sup_4x`` archive member of supervision ``key`` of the annotated tile at row ``sup_idx``."""
    return f"tile_{int(sup_idx):04d}__{key}"


def init_worker(data_root, maps, cache, local, limit):
    global INDEX, CACHE, LOCAL, LIMIT
    assert isolation.current_mode() == "TUNE_ONLY" and isolation.is_locked()
    INDEX, CACHE, LOCAL, LIMIT = G.TuneIndex(data_root, maps=maps), Path(cache), Path(local), limit
    TS.INDEX = INDEX


def cache_map_task(m) -> dict:
    """Write ``feats_4x_<m>.npy``, ``sup_4x_<m>.npz``, ``refs_1x_<m>.json`` and the local ``tiles_1x_<m>.npy``."""
    annotated = sorted(t for mm, t in INDEX.annotations if mm == m)[:LIMIT]
    built = {}

    def cells_of(tile):
        if tile not in built:
            built[tile] = G.build_cells(INDEX, m, tile)
        return built[tile]

    arcs = TS.overlap_arcs(m, annotated, cells_of)
    names = annotated + sorted({a["later"] for a in arcs} - set(annotated))
    feats = np.lib.format.open_memmap(CACHE / f"feats_4x_{m}.npy", "w+", np.float16,
                                      (len(names), 2, V.TILE_4X, V.TILE_4X))
    local = np.lib.format.open_memmap(LOCAL / f"tiles_1x_{m}.npy", "w+", np.float16,
                                      (len(names), S.TILE_PX, S.TILE_PX))
    sup_members, sup_idx = {}, 0
    refs, counts = {}, Counter()
    for i, tile in enumerate(names):
        raw = np.asarray(INDEX.load_tile(m, tile)[1], dtype=np.float32)
        local[i] = U.robust_normalize_tile(raw).astype(np.float16)
        feats[i] = V.build_4x_features(raw, quantum=V.FEATURE_QUANTUM)
        if tile not in annotated:
            continue
        cells, quads = cells_of(tile), sorted(INDEX.quads[(m, tile)])
        items = INDEX.annotations.get((m, tile), [])
        target = V.build_4x_supervision(cells, items, quads)
        for k in V.SUP_KEYS:          # one independently addressable member per tile and key (``SUP_LAYOUT``)
            sup_members[sup_member_name(sup_idx, k)] = target[k].astype(
                np.float16 if k in V.FLOAT_SUP_KEYS else np.uint8)
        sup_idx += 1
        points, owner = G.annotated_points(INDEX, m, tile)
        cell_refs = []
        for c in cells:
            eligible = G.row_partition(INDEX, c, points, owner)["REST"] & ~G.duplicate_rows(INDEX, c)
            cell_refs.append({"cell": c.cell_id, "OM": np.round(c.xy[eligible], 2),
                              "IM": np.round(c.im_xy[eligible], 2), "normal": np.round(c.normal[eligible], 4)})
            counts["eligible_rows"] += int(eligible.sum())
        every = [points] + [np.vstack([c.xy[::4], c.im_xy[::4]]) for c in cells]
        refs[tile] = {"cells": cell_refs, "quads": quads, "annotated_xy": np.round(np.vstack(every), 1)}
        incomplete = any(not c.closed for c in cells) or any(
            np.logical_or(*G.border_flags(G.resample_closed(it["xy"]), it["quad"])).any() for it in items)
        counts.update(cells=len(cells), raw_polygons=len(items), tiles_with_incomplete_cell=int(incomplete),
                      verified_px_4x=int(target["int_valid"].sum()), interior_px_4x=int(target["int_om"].sum()))
    feats.flush()
    local.flush()
    np.savez_compressed(CACHE / f"sup_4x_{m}.npz", **sup_members)
    base.write_json(CACHE / f"refs_1x_{m}.json", {"map": m, "tiles": names, "annotated": annotated, "refs": refs,
                                                  "arcs": arcs, "media": INDEX.media[m],
                                                  "defocus_um": float(INDEX.defocus_um[m])})
    # ``tiles`` and ``annotated`` are tile names only (no annotation, polygon or reference curve): they let a reader
    # index ``feats_4x_<m>.npy`` and ``sup_4x_<m>.npz`` from ``cache_manifest.json`` without opening ``refs_1x``.
    return dict(counts, map=m, media=INDEX.media[m], defocus_um=float(INDEX.defocus_um[m]), tiles_cached=len(names),
                tiles_annotated=len(annotated), arcs=len(arcs), tiles=list(names), annotated=list(annotated))


def _regular_file(path: Path) -> bool:
    """Whether ``path`` is a regular file that is not a link."""
    return not os.path.islink(path) and os.path.isfile(path)


def _npy_header(path: Path) -> tuple:
    """``(shape, fortran_order, dtype)`` of a ``.npy`` file, from its header only."""
    with open(path, "rb") as stream:
        version = np.lib.format.read_magic(stream)
        if version == (1, 0):
            return np.lib.format.read_array_header_1_0(stream)
        if version == (2, 0):
            return np.lib.format.read_array_header_2_0(stream)
        raise ValueError(f"unsupported .npy version {version}")


def write_native_manifest(local: Path, cache: Path, per_map: list, split_sha: str | None = None,
                          cache_manifest_sha: str | None = None) -> dict:
    """Write ``native_manifest.json`` beside the local native tile stacks and return it.

    One entry per row of ``per_map`` (the rows of ``cache_manifest.json``): the file name, SHA-256, byte length,
    shape and dtype of ``tiles_1x_<m>.npy`` and the ordered tile names its rows stand for. The manifest lives in
    the local folder only; ``cache`` is named for the caller's layout and nothing is written into it."""
    local, entries, maps = Path(local), {}, []
    for r in per_map:
        m = r["map"]
        if m not in S.TUNE_IDS:
            raise TS.Refusal(f"SearchMap {m} is outside the canonical tune set; no native manifest entry is written")
        p = local / f"tiles_1x_{m}.npy"
        if not _regular_file(p):
            raise TS.Refusal(f"{p.name} is not a regular file; the native manifest cannot be written")
        arr = np.load(p, mmap_mode="r")
        shape, dtype = list(arr.shape), str(arr.dtype)
        del arr
        if len(shape) != 3 or shape[0] != len(r["tiles"]):
            raise TS.Refusal(f"{p.name}: shape {shape} does not hold one plane per cached tile")
        entries[m] = {"file": p.name, "sha256": base.sha256_file(p), "bytes": p.stat().st_size, "shape": shape,
                      "dtype": dtype, "tiles": list(r["tiles"]), "annotated": list(r.get("annotated") or [])}
        maps.append(m)
    manifest = {"schema": NATIVE_MANIFEST_SCHEMA, "maps": maps, "per_map": entries,
                "split_1_19_v2_sha256": split_sha, "cache_manifest_sha256": cache_manifest_sha}
    base.write_json(local / NATIVE_MANIFEST, manifest)
    return manifest


def verify_native_stack(local: Path, cache: Path, m: str, expected_tiles=None) -> Path:
    """Authenticate ``tiles_1x_<m>.npy`` against ``native_manifest.json`` and return its path, or ``Refusal``.

    Checked, in this order: ``m`` is a canonical tune id; the local folder, the manifest and the stack are regular
    and no link; the manifest is a JSON object of the expected schema that names ``m``; its ordered tile names
    equal ``expected_tiles`` (or, when none is given, the ``tiles`` of ``refs_1x_<m>.json``, which must then be
    a regular file), a non-empty list in either case; ``cache_manifest.json`` in ``cache`` is a regular file whose
    SHA-256 is the 64-hex digest recorded in the manifest (a missing digest is refused); the stack has the recorded
    name, byte length and SHA-256; and, read only after the digest matched, its ``.npy`` header is a C-ordered
    three-dimensional array with one plane per tile and the recorded shape and dtype."""
    local, cache = Path(local), Path(cache)
    name = f"tiles_1x_{m}.npy"
    if m not in S.TUNE_IDS:
        raise TS.Refusal(f"SearchMap {m} is outside the canonical tune set; its native tiles are not read")
    if os.path.islink(local) or not os.path.isdir(local):
        raise TS.Refusal(f"{LOCAL_SUBDIR} is not a regular folder; the native tiles are not read")
    manifest_path, path = local / NATIVE_MANIFEST, local / name
    if not _regular_file(manifest_path):
        raise TS.Refusal(f"{LOCAL_SUBDIR}/{NATIVE_MANIFEST} is missing or not a regular file; {name} cannot be "
                         "authenticated (run --step build-cache again)")
    if not _regular_file(path):
        raise TS.Refusal(f"{LOCAL_SUBDIR}/{name} is missing or not a regular file")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise TS.Refusal(f"{LOCAL_SUBDIR}/{NATIVE_MANIFEST} is not valid JSON") from exc
    if not isinstance(manifest, dict) or manifest.get("schema") != NATIVE_MANIFEST_SCHEMA:
        raise TS.Refusal(f"{LOCAL_SUBDIR}/{NATIVE_MANIFEST} does not carry the schema {NATIVE_MANIFEST_SCHEMA}")
    per_map, maps = manifest.get("per_map"), manifest.get("maps")
    entry = per_map.get(m) if isinstance(per_map, dict) else None
    if not isinstance(entry, dict) or not isinstance(maps, list) or m not in maps:
        raise TS.Refusal(f"{NATIVE_MANIFEST} holds no entry for SearchMap {m}")
    tiles = entry.get("tiles")
    if not isinstance(tiles, list):
        raise TS.Refusal(f"{NATIVE_MANIFEST}: the entry of {m} lists no tiles")
    if expected_tiles is None:
        refs_path = cache / f"refs_1x_{m}.json"
        if not _regular_file(refs_path):
            raise TS.Refusal(f"{CACHE_SUBDIR}/{refs_path.name} is missing or not a regular file; the tile order of "
                             f"{m} cannot be authenticated")
        try:
            expected_tiles = json.loads(refs_path.read_text(encoding="utf-8")).get("tiles")
        except (ValueError, AttributeError, OSError) as exc:
            raise TS.Refusal(f"{CACHE_SUBDIR}/{refs_path.name} is not a JSON object") from exc
    if not isinstance(expected_tiles, (list, tuple)) or not expected_tiles:
        raise TS.Refusal(f"no expected tile order of {m} is known; the tile order of {NATIVE_MANIFEST} cannot be "
                         "authenticated")
    if list(expected_tiles) != tiles:
        raise TS.Refusal(f"{NATIVE_MANIFEST}: the tile order of {m} differs from the cached tile order")
    recorded = manifest.get("cache_manifest_sha256")
    if not isinstance(recorded, str) or not re.fullmatch(r"[0-9a-f]{64}", recorded):
        raise TS.Refusal(f"{NATIVE_MANIFEST} records no cache_manifest_sha256; the cache it was written for cannot "
                         "be authenticated")
    if not _regular_file(cache / "cache_manifest.json"):
        raise TS.Refusal(f"{CACHE_SUBDIR}/cache_manifest.json is missing or not a regular file")
    if base.sha256_file(cache / "cache_manifest.json") != recorded:
        raise TS.Refusal(f"{NATIVE_MANIFEST} was written for another cache_manifest.json (cache_manifest_sha256)")
    if entry.get("file") != name:
        raise TS.Refusal(f"{NATIVE_MANIFEST}: the entry of {m} names another file")
    if os.path.getsize(path) != entry.get("bytes"):
        raise TS.Refusal(f"byte length mismatch for {LOCAL_SUBDIR}/{name}; the native stack was altered")
    tick(f"verifying {LOCAL_SUBDIR}/{name}")
    if base.sha256_file(path) != entry.get("sha256"):
        raise TS.Refusal(f"SHA-256 mismatch for {LOCAL_SUBDIR}/{name}; the native stack was altered")
    try:
        shape, fortran_order, dtype = _npy_header(path)
    except (ValueError, OSError) as exc:
        raise TS.Refusal(f"{LOCAL_SUBDIR}/{name} carries no readable .npy header") from exc
    recorded_shape = entry.get("shape")
    if (fortran_order or len(shape) != 3 or shape[0] != len(tiles) or not isinstance(recorded_shape, list)
            or tuple(shape) != tuple(recorded_shape) or str(dtype) != str(entry.get("dtype"))):
        raise TS.Refusal(f"{LOCAL_SUBDIR}/{name}: the array header differs from {NATIVE_MANIFEST}")
    return path


def member_allowed(name: str, allowed_maps) -> bool:
    """Whether ``name`` is one of the two manifests or one of the three payload files (prefix and extension bound
    together: ``feats_4x_<id>.npy``, ``sup_4x_<id>.npz``, ``refs_1x_<id>.json``) of an allowed SearchMap."""
    found = _MEMBER_RE.match(name)
    if not found:
        return False
    searchmap = next((g for g in found.groups() if g is not None), None)
    return searchmap is None or searchmap in set(allowed_maps)


def expected_cache_members(maps) -> set:
    """The exact member set of a cache of ``maps``: the two manifests and one ``feats_4x_<id>.npy``,
    ``sup_4x_<id>.npz`` and ``refs_1x_<id>.json`` per SearchMap. Nothing else may be packed, listed or read."""
    return ({f"{CACHE_SUBDIR}/cache_manifest.json", f"{CACHE_SUBDIR}/allowlist_manifest.json"}
            | {f"{CACHE_SUBDIR}/{prefix}_{m}.{ext}" for m in maps for prefix, ext in PAYLOAD_KINDS})


def payload_set_problems(names, maps, label: str) -> list:
    """Reasons ``names`` is not exactly ``expected_cache_members(maps)`` (empty when it is)."""
    names, expected = set(names), expected_cache_members(maps)
    problems = []
    if names - expected:
        problems.append(f"{label} outside the expected payload set: {sorted(names - expected)[:5]}")
    if expected - names:
        problems.append(f"expected payload missing from {label}: {sorted(expected - names)[:5]}")
    return problems


def cache_member_problems(cache: Path, allowed_maps, manifest_maps) -> list:
    """Reasons the folder ``cache`` may not be packed or read (empty when it is clean). Checked against the
    canonical ``schema.TUNE_IDS``, never against a list the cache supplies itself: every SearchMap named by the
    manifests, and every entry of the folder (a regular file, no link, an allowlisted name whose SearchMap id is a
    tune id, no native tile stack). The folder must also hold exactly ``expected_cache_members`` of the manifest
    maps: no payload file is missing and no further file is present, whatever a manifest lists."""
    problems = []
    allowed, named = set(allowed_maps), set(manifest_maps)
    if not allowed <= S.TUNE_IDS:
        problems.append(f"allowed_maps outside the canonical tune set: {sorted(allowed - S.TUNE_IDS)}")
    if not named <= S.TUNE_IDS:
        problems.append(f"cache manifest maps outside the canonical tune set: {sorted(named - S.TUNE_IDS)}")
    if not named <= allowed:
        problems.append(f"cache manifest maps outside allowed_maps: {sorted(named - allowed)}")
    entries = sorted(cache.iterdir())
    forbidden = TS.forbidden_maps(sorted(allowed | named) + [p.name for p in entries])
    if forbidden:
        problems.append(f"a locked or sealed SearchMap is named: {forbidden}")
    for p in entries:
        if p.is_symlink() or not p.is_file():
            problems.append(f"{p.name}: not a regular file")
        elif "tiles_1x" in p.name:
            problems.append(f"{p.name}: native tiles may not be in the cache folder")
        elif not member_allowed(f"{CACHE_SUBDIR}/{p.name}", S.TUNE_IDS & allowed):
            problems.append(f"{p.name}: name outside the tune allowlist")
    return problems + payload_set_problems([f"{CACHE_SUBDIR}/{p.name}" for p in entries], named, "cache files")


def load_frozen_split_tune_ids(split_path: Path = SPLIT_PATH) -> tuple:
    """``(tune ids, SHA-256 of the file)`` of the frozen split file ``split_1_19_v2.json``.

    The file has no ``tune`` list of its own. The tune SearchMaps are the members of its ``groups`` (five pairs),
    and every fold of ``folds`` must assign exactly these ids to its roles (``calibration``, ``denoiser_train``,
    ``early_stop``, ``eval``, ``fit``). ``counts.tune`` must equal their number and none may appear in
    ``locked_dev`` or ``sealed_test``. The result must equal ``schema.TUNE_IDS`` exactly. A missing or unreadable
    file, a wrong ``schema`` or any disagreement raises ``Refusal``. The digest is taken from the bytes that
    were parsed."""
    path = Path(split_path)
    if path.is_symlink() or not path.is_file():
        raise TS.Refusal(f"the frozen split file {public_path(path)} is missing; the tune ids cannot be verified")
    raw = path.read_bytes()
    try:
        split = json.loads(raw.decode("utf-8"))
    except ValueError as exc:
        raise TS.Refusal(f"the frozen split file {public_path(path)} is not valid JSON") from exc
    if not isinstance(split, dict) or split.get("schema") != SPLIT_SCHEMA:
        raise TS.Refusal(f"the frozen split file {public_path(path)} does not have schema {SPLIT_SCHEMA}")

    def id_list(value) -> bool:
        return isinstance(value, list) and bool(value) and all(isinstance(m, str) for m in value)

    groups, folds = split.get("groups"), split.get("folds")
    if not isinstance(groups, list) or not groups or not all(id_list(g) for g in groups):
        raise TS.Refusal("the frozen split file holds no usable 'groups' (the tune SearchMap pairs)")
    if not isinstance(folds, list) or not folds or not all(
            isinstance(f, dict) and all(id_list(f.get(key)) for key in SPLIT_ROLE_KEYS) for f in folds):
        raise TS.Refusal("the frozen split file holds no usable 'folds' roles")
    listed = [m for g in groups for m in g]
    tune = set(listed)
    problems = []
    if len(listed) != len(tune):
        problems.append("a SearchMap is in two groups")
    if any({m for key in SPLIT_ROLE_KEYS for m in f[key]} != tune for f in folds):
        problems.append("the fold roles and the groups name different SearchMaps")
    if (split.get("counts") or {}).get("tune") != len(tune):
        problems.append("counts.tune disagrees with the groups")
    others = [split.get(key) if isinstance(split.get(key), list) else [] for key in ("locked_dev", "sealed_test")]
    if tune & {m for part in others for m in part}:
        problems.append("a tune SearchMap is also listed as locked or sealed")
    if tune != set(S.TUNE_IDS):
        problems.append("the tune ids differ from the canonical schema.TUNE_IDS")
    if problems:
        raise TS.Refusal("the frozen split file fails verification: " + "; ".join(problems))
    return frozenset(tune), hashlib.sha256(raw).hexdigest()


def split_membership_problems(cache: Path, allowed_maps, manifest_maps, split_tune) -> list:
    """Reasons the cache is not a subset of the frozen split tune ids (empty when it is): the allowlist, the cache
    manifest and every SearchMap id found in a file name of the folder are each checked against ``split_tune``."""
    named = {"allowed_maps": set(allowed_maps), "cache manifest maps": set(manifest_maps),
             "cache file names": {i for p in cache.iterdir() for i in _ID_RE.findall(p.name)}}
    return [f"{label} outside the frozen split tune ids: {sorted(ids - set(split_tune))}"
            for label, ids in named.items() if not ids <= set(split_tune)]


def cache_receipts(cache: Path, maps) -> dict:
    """Digests written into the receipts of a step that reads the cache: the frozen split file (re-verified here,
    with ``maps`` required to lie within its tune ids) and the two cache manifests."""
    split_tune, split_sha = load_frozen_split_tune_ids(SPLIT_PATH)
    if not set(maps) <= split_tune:
        raise TS.Refusal(f"cached SearchMaps outside the frozen split tune ids: {sorted(set(maps) - split_tune)}")

    def digest(name):
        return base.sha256_file(cache / name) if (cache / name).is_file() else None

    return {"split_1_19_v2": public_path(SPLIT_PATH), "split_1_19_v2_sha256": split_sha,
            "allowlist_manifest_sha256": digest("allowlist_manifest.json"),
            "cache_manifest_sha256": digest("cache_manifest.json")}


RECEIPT_KEYS = ("split_1_19_v2", "split_1_19_v2_sha256", "allowlist_manifest_sha256", "cache_manifest_sha256")


def pack_cache(root: Path) -> dict:
    """Pack ``cache_4x_v11/`` (and nothing else). Order: (1) remove any earlier archive; (2) verify the frozen
    split file and check the manifests and every file of the folder against its tune ids
    (``split_membership_problems``) and against the canonical tune set (``cache_member_problems``), and refuse
    on any problem, before an archive exists; (3) hash every file except ``allowlist_manifest.json`` and write the
    digests as ``files_sha256`` (with the member list) into ``allowlist_manifest.json``; (4) write the archive;
    (5) read the archive back and compare every member name, type and SHA-256 with the manifest. A failure of
    (5) deletes the archive and raises."""
    cache, tar_path = root / CACHE_SUBDIR, root / TAR_NAME
    tar_path.unlink(missing_ok=True)
    for name in ("allowlist_manifest.json", "cache_manifest.json"):
        if not (cache / name).is_file() or (cache / name).is_symlink():
            raise TS.Refusal(f"{CACHE_SUBDIR}/{name} is missing; nothing was packed")
    allow = json.loads((cache / "allowlist_manifest.json").read_text())
    manifest = json.loads((cache / "cache_manifest.json").read_text())
    split_tune, split_sha = load_frozen_split_tune_ids(SPLIT_PATH)
    problems = split_membership_problems(cache, allow.get("allowed_maps") or [], manifest.get("maps") or [],
                                         split_tune)
    problems += cache_member_problems(cache, allow.get("allowed_maps") or [], manifest.get("maps") or [])
    if manifest.get("forbidden_maps"):
        problems.append("the cache manifest records forbidden maps")
    if problems:
        raise TS.Refusal("the cache folder fails the tune allowlist, nothing was packed: " + "; ".join(problems[:5]))
    files = sorted(cache.iterdir())
    digests = {}
    for p in files:
        if p.name != "allowlist_manifest.json":
            tick(f"hashing {p.name}")
            digests[f"{CACHE_SUBDIR}/{p.name}"] = base.sha256_file(p)
    allow = dict(allow, schema="tb_1_19_v11_allowlist_v2", allowed_maps=sorted(allow["allowed_maps"]),
                 members=sorted(f"{CACHE_SUBDIR}/{p.name}" for p in files), files_sha256=digests,
                 hash_note="SHA-256 of every member except this file, computed before the archive was written")
    base.write_json(cache / "allowlist_manifest.json", allow)
    allow = json.loads((cache / "allowlist_manifest.json").read_text())
    with tarfile.open(tar_path, "w:gz", compresslevel=6) as tar:
        for p in files:
            tick(f"packing {p.name}")
            tar.add(p, arcname=f"{CACHE_SUBDIR}/{p.name}", recursive=False)
    members, mismatched = [], []
    with tarfile.open(tar_path, "r:gz") as tar:
        for member in tar:
            members.append(member.name)
            if not member.isfile():
                mismatched.append(member.name)
            elif member.name in digests:
                digest = hashlib.sha256()
                with tar.extractfile(member) as stream:
                    for chunk in iter(lambda: stream.read(1 << 20), b""):
                        digest.update(chunk)
                if digest.hexdigest() != digests[member.name]:
                    mismatched.append(member.name)
    bad = [n for n in members if not member_allowed(n, S.TUNE_IDS & set(allow["allowed_maps"]))]
    native = [n for n in members if "tiles_1x" in n]
    matches = (sorted(members) == sorted(allow["members"]) and len(members) == len(set(members))
               and set(members) == expected_cache_members(manifest["maps"]))
    if bad or native or mismatched or not matches:
        tar_path.unlink(missing_ok=True)
        raise RuntimeError(f"the packed archive failed its read-back check and was deleted: outside allowlist "
                           f"{bad[:3]}, native {native[:3]}, digest or type mismatch {mismatched[:3]}, "
                           f"members match manifest {matches}")
    size = tar_path.stat().st_size
    return {"tar": TAR_NAME, "bytes": size, "limit_bytes": TAR_LIMIT_BYTES, "under_limit": size < TAR_LIMIT_BYTES,
            "members": len(members), "members_outside_allowlist": bad, "members_match_manifest": matches,
            "native_tiles_in_tar": native, "payload_sha256_verified": len(digests),
            "maps_equal_canonical_tune": set(manifest["maps"]) == set(S.TUNE_IDS),
            "maps_within_split_tune": set(manifest["maps"]) <= split_tune,
            "split_1_19_v2": public_path(SPLIT_PATH), "split_1_19_v2_sha256": split_sha,
            "allowlist_manifest_sha256": base.sha256_file(cache / "allowlist_manifest.json"),
            "sha256": base.sha256_file(tar_path)}


def build_cache(args, root: Path, data_root: Path, record: dict) -> dict:
    maps = sorted(S.TUNE_IDS)
    G.TuneIndex(data_root, maps=maps).assert_tune_only()
    cache, local = root / CACHE_SUBDIR, root / LOCAL_SUBDIR
    cache.mkdir(parents=True, exist_ok=True)
    local.mkdir(parents=True, exist_ok=True)
    initargs = (str(data_root), maps, str(cache), str(local), args.max_tiles_per_map)
    per_map = []
    with mp.get_context("forkserver").Pool(min(args.workers, len(maps)), init_worker, initargs) as pool:
        for row in pool.imap_unordered(cache_map_task, maps, chunksize=1):
            per_map.append(row)
            tick(f"cached {row['map']} ({len(per_map)}/{len(maps)})", force=True)
    per_map.sort(key=lambda r: r["map"])
    files = sorted(p for p in cache.iterdir() if p.is_file())
    folds = [V.fold_roles_v11(k) for k in range(5)]
    manifest = dict(record, schema="tb_1_19_v11_cache_4x_v1", label=TAG, maps=maps, per_map=per_map,
                    media={r["map"]: r["media"] for r in per_map}, folds=folds, bin_factor=V.BIN_FACTOR,
                    center_offset_px=V.CENTER_OFFSET, feature_quantum=V.FEATURE_QUANTUM, sup_keys=list(V.SUP_KEYS),
                    sup_layout=SUP_LAYOUT, max_tiles_per_map=args.max_tiles_per_map,
                    eligible_rows_total=sum(r["eligible_rows"] for r in per_map),
                    tiles_annotated_total=sum(r["tiles_annotated"] for r in per_map),
                    tiles_with_incomplete_cell=sum(r["tiles_with_incomplete_cell"] for r in per_map),
                    forbidden_maps=TS.forbidden_maps(maps + [p.name for p in files]),
                    files_sha256={p.name: base.sha256_file(p) for p in files},
                    files_bytes={p.name: p.stat().st_size for p in files})
    base.write_json(cache / "cache_manifest.json", manifest)
    # The local native stacks get their own manifest (local folder only; it is never a cache member or packed).
    write_native_manifest(local, cache, per_map, split_sha=load_frozen_split_tune_ids(SPLIT_PATH)[1],
                          cache_manifest_sha=base.sha256_file(cache / "cache_manifest.json"))
    names = sorted(p.name for p in cache.iterdir() if p.is_file()) + ["allowlist_manifest.json"]
    base.write_json(cache / "allowlist_manifest.json", {
        "schema": "tb_1_19_v11_allowlist_v2", "allowed_maps": maps,
        "members": sorted(f"{CACHE_SUBDIR}/{n}" for n in set(names))})
    packed = pack_cache(root)       # validates against the canonical tune set, then adds files_sha256, then packs
    base.write_json(root / "tar_record.json", packed)
    return dict(manifest, tar=packed)


# ====================================================================== cache readers


class MapData:
    """Lazy view of one cached SearchMap."""

    def __init__(self, cache: Path, local: Path, m: str):
        self.map = m
        self.cache, self.local = Path(cache), Path(local)
        self.refs = json.loads((cache / f"refs_1x_{m}.json").read_text())
        self.feats = np.load(cache / f"feats_4x_{m}.npy", mmap_mode="r")
        self.sup_path = cache / f"sup_4x_{m}.npz"
        path = local / f"tiles_1x_{m}.npy"
        self.native, self.native_verified = None, False
        if os.path.lexists(path):       # a native stack (or a link in its place) is authenticated before it is read
            verify_native_stack(local, cache, m, expected_tiles=self.refs["tiles"])
            self.native, self.native_verified = np.load(path, mmap_mode="r"), True
        self.media = self.refs.get("media")
        self.defocus_um = self.refs.get("defocus_um")

    def queue(self, limit=None, pairs=True) -> tuple:
        wanted = self.refs["annotated"][:limit]
        arcs = [a for a in self.refs["arcs"] if a["earlier"] in wanted] if pairs else []
        return wanted, arcs, wanted + sorted({a["later"] for a in arcs} - set(wanted))

    def index(self, tile) -> int:
        return self.refs["tiles"].index(tile)

    def training_tiles(self, limit=None) -> list:
        wanted = self.refs["annotated"][:limit]
        with np.load(self.sup_path) as data:
            if sup_member_name(0, V.SUP_KEYS[0]) in data.files:           # ``per_tile_v2``: one member per tile
                sups = [{k: np.array(data[sup_member_name(j, k)], copy=True) for k in V.SUP_KEYS}
                        for j in range(len(wanted))]
            else:                                                         # stacked arrays of an older cache
                stacks = {k: data[k] for k in V.SUP_KEYS} if wanted else {}
                sups = [{k: stacks[k][j] for k in V.SUP_KEYS} for j in range(len(wanted))]
        return [{"map": self.map, "tile": tile, "media": self.media, "feat": np.array(self.feats[self.index(tile)]),
                 "sup": sups[j]} for j, tile in enumerate(wanted)]


def predict_map(model, data: MapData, device, tta, limit=None, pairs=True) -> dict:
    """Stage-1 probability maps (float16) of the queued tiles of one SearchMap."""
    out = {}
    for tile in data.queue(limit, pairs)[2]:
        prob = V.predict_tile_4x(model, data.feats[data.index(tile)], device=device, tta=tta)
        out[tile] = {k: prob[k].astype(np.float16) for k in ("om_int", "om_bnd", "im_bnd")}
        tick(f"stage 1 on {data.map} ({len(out)} tiles)")
    return out


def stage1_contours(probs: dict, t_int: float, t_bnd: float) -> dict:
    return {tile: V.contours_from_probabilities_4x({k: v.astype(np.float32) for k, v in p.items()}, t_int, t_bnd)
            for tile, p in probs.items()}


def stage2_snaps(data: MapData, probs: dict, stage1: dict) -> dict:
    """``snap_autonomous_contours_1x`` on every traced tile (needs the local native tiles, authenticated against
    ``native_manifest.json``: by ``MapData`` when it opened them, else here)."""
    if getattr(data, "native", None) is None:
        raise TS.Refusal(f"the native tile stack of {getattr(data, 'map', '?')} is not loaded; Stage 2 cannot run")
    if not getattr(data, "native_verified", False):
        if not all(hasattr(data, k) for k in ("cache", "local", "refs")):
            raise TS.Refusal(f"the native tile stack of {getattr(data, 'map', '?')} was not authenticated and its "
                             "cache and local folders are unknown; Stage 2 cannot run")
        verify_native_stack(data.local, data.cache, data.map, expected_tiles=data.refs["tiles"])
        data.native_verified = True
    out = {}
    for tile, contours in stage1.items():
        out[tile] = V.snap_autonomous_contours_1x(data.native[data.index(tile)], contours["OM"], contours["IM"],
                                                  probs[tile]["om_int"].astype(np.float32))
        tick(f"stage 2 on {data.map} ({len(out)} tiles)")
    return out


# ====================================================================== scoring (official S0 metric code)


def new_bag() -> dict:
    return {"curves": [], "false_pos": [], "raw": [], "paired": [], "strict": [], "n_arcs": 0, "tiles": 0}


STRICT_COUNT_KEYS = ("strict_hit_p", "strict_n_pred_ver", "strict_hit_r", "strict_n_ref")


def strict_pointwise_counts(ref: dict, contours: dict, tolerance_px: float = STRICT_TOLERANCE_PX) -> dict:
    """Supplementary strict point-wise counts of one tile, per membrane (the official scorer is not touched).

    Precision side: ``P_ver`` is every traced point of the membrane that lies in a verified (annotated) quadrant
    of the tile. ``strict_n_pred_ver = len(P_ver)`` and ``strict_hit_p`` counts the points of ``P_ver`` within
    ``tolerance_px`` of the same-membrane reference ``R`` (the eligible reference rows of all cells of the tile).
    No point is exempt, so a traced point 8 to 24 px from the annotation, which the official scorer neither
    matches nor counts as a false positive, is a miss here.

    Recall side: ``strict_n_ref = len(R)`` and ``strict_hit_r`` counts the reference rows within ``tolerance_px``
    of any traced point of the membrane on the whole tile (``P``, not only ``P_ver``: a reference row next to a
    quadrant edge may be matched by a point just across it).

    ``R`` holds eligible rows only, so a traced point that follows an annotated but non-eligible stretch of a
    membrane is a miss. The strict precision is therefore a conservative lower bound."""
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
    """Pooled strict point-wise precision, recall and BF1 at 5 px of ``strict_pointwise_counts`` rows."""
    total = {key: int(sum(row[key] for row in rows)) for key in STRICT_COUNT_KEYS}
    precision = total["strict_hit_p"] / total["strict_n_pred_ver"] if total["strict_n_pred_ver"] else math.nan
    recall = total["strict_hit_r"] / total["strict_n_ref"] if total["strict_n_ref"] else math.nan
    if math.isfinite(precision) and math.isfinite(recall):
        bf1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    else:
        bf1 = math.nan
    return dict(total, strict_pointwise_precision_5px=precision, strict_pointwise_recall_5px=recall,
                strict_pointwise_bf1_5px=bf1)


def add_to_bag(bag: dict, data: MapData, traced: dict, limit=None, pairs=True) -> dict:
    """Append the curves of one SearchMap with ``tb_1_19_track_s.tile_curves``, its paired overlap arcs and the
    supplementary ``strict_pointwise_counts`` rows (one per annotated tile and membrane)."""
    m = data.map
    wanted, arcs, _ = data.queue(limit, pairs)
    for tile in wanted:
        if tile in traced:
            TS.tile_curves(data.refs["refs"][tile], traced[tile], bag, m)
            for mem, counts in strict_pointwise_counts(data.refs["refs"][tile], traced[tile]).items():
                bag["strict"].append(dict(counts, membrane=mem, map=m, tile=tile))
    for arc in arcs:
        if arc["earlier"] not in traced or arc["later"] not in traced:
            continue
        shift = np.asarray(arc["shift_xy"], float)
        for mem in MEMBRANES:
            rows = np.asarray(arc[mem], float)
            first = TS.near(traced[arc["earlier"]][mem], rows, TS.MATCH_PX)
            second = TS.near(traced[arc["later"]][mem], rows + shift, TS.MATCH_PX + TS.PAIR_SLACK_PX) - shift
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


def score_autonomous_arm(bag: dict, media: dict = None) -> dict:
    """Official metrics of one autonomous arm: per stratum the false-positive-penalised ``BF1_5px`` /
    ``precision_5px`` / ``recall_5px`` (``compute_s0_boundary_metrics`` over the matched rows plus every traced
    point in a verified quadrant away from all annotations), ``matched_only``, coverage, displacement, ordering
    error, border closures and the paired-exposure ``paired_bf1_5px``; then ``per_map`` and ``by_media``. Every
    stratum also carries the supplementary ``strict_pointwise_*`` values (``strict_pointwise_counts``), which are
    reported beside the official ones and enter no gate."""
    out = {name: _stratum(bag, members) for name, members in STRATA}
    maps = sorted({c["map"] for c in bag["curves"]} | {c["map"] for c in bag["raw"]})
    out["per_map"] = {m: _stratum(bag, MEMBRANES, {m}) for m in maps}
    groups = {}
    for m in maps:
        groups.setdefault((media or {}).get(m) or "unknown", set()).add(m)
    out["by_media"] = {name: dict(_stratum(bag, MEMBRANES, ms), maps=sorted(ms)) for name, ms in sorted(groups.items())}
    out.update(n_tiles=bag["tiles"], n_arcs=bag["n_arcs"], maps=maps, label=TAG)
    return out


def official_bf1(bag) -> float:
    value = _stratum(bag, MEMBRANES)["BF1_5px"]
    return float(value) if value is not None and math.isfinite(value) else 0.0


def kill_gate_b_r1(pooled: dict) -> dict:
    """Kill gate B-R1 on the pooled stratum of one arm; a missing value fails its check."""
    def ok(value, test):
        return bool(value is not None and math.isfinite(value) and test(value))
    checks = {
        "official_bf1_5px>=0.69": ok(pooled["BF1_5px"], lambda v: v >= KILL_GATE_B_R1["official_bf1_5px_min"]),
        "official_precision_5px>=0.80": ok(pooled["precision_5px"],
                                           lambda v: v >= KILL_GATE_B_R1["official_precision_5px_min"]),
        "border_closures==0": pooled["border_closures"] == KILL_GATE_B_R1["border_closures_max"],
        "ordering_error<=0.02": ok(pooled["ordering_error"], lambda v: v <= KILL_GATE_B_R1["ordering_error_max"]),
    }
    return {"checks": checks, "passed": all(checks.values()), "thresholds": KILL_GATE_B_R1,
            "values": {k: pooled[k] for k in ("BF1_5px", "precision_5px", "border_closures", "ordering_error")}}


# ====================================================================== --step train-b1


def _payload_kinds(kinds, default) -> tuple:
    """The requested payload prefixes (``default`` when ``kinds`` is ``None``); an unknown one is refused."""
    known = dict(PAYLOAD_KINDS)
    chosen = tuple(default) if kinds is None else tuple(kinds)
    unknown = [k for k in chosen if k not in known]
    if unknown:
        raise TS.Refusal(f"unknown cache payload kinds {unknown}; the kinds are {sorted(known)}")
    return chosen


def _read_cache_json(cache: Path, name: str) -> dict:
    path = cache / name
    if path.is_symlink() or not path.is_file():
        raise TS.Refusal(f"{public_path(cache)} holds no regular {name}; run --step build-cache again")
    try:
        data = json.loads(path.read_text())
    except ValueError as exc:
        raise TS.Refusal(f"{CACHE_SUBDIR}/{name} is not valid JSON") from exc
    if not isinstance(data, dict):
        raise TS.Refusal(f"{CACHE_SUBDIR}/{name} is not a JSON object")
    return data


def _validate_map_hash_state(cache: Path, m: str) -> tuple:
    """``(manifest, digests)`` once the hash state of SearchMap ``m`` is sound: both manifests are regular JSON
    objects, ``m`` is a canonical tune id named by both, ``files_sha256`` covers exactly the cache members and
    ``cache_manifest.json`` matches its recorded SHA-256. No payload byte is read here. ``Refusal`` otherwise."""
    allow = _read_cache_json(cache, "allowlist_manifest.json")
    manifest = _read_cache_json(cache, "cache_manifest.json")
    if m not in S.TUNE_IDS:
        raise TS.Refusal(f"SearchMap {m} is outside the canonical tune set; its payload is not read")
    if m not in set(allow.get("allowed_maps") or []) or m not in set(manifest.get("maps") or []):
        raise TS.Refusal(f"SearchMap {m} is not named by both cache manifests; its payload is not read")
    digests = allow.get("files_sha256")
    if not isinstance(digests, dict) or not digests:
        raise TS.Refusal("allowlist_manifest.json records no files_sha256; run --step build-cache again")
    if set(digests) != expected_cache_members(manifest.get("maps") or []) - {
            f"{CACHE_SUBDIR}/allowlist_manifest.json"}:
        raise TS.Refusal("files_sha256 does not cover exactly the cache members")
    name = f"{CACHE_SUBDIR}/cache_manifest.json"
    if digests[name] != base.sha256_file(cache / "cache_manifest.json"):
        raise TS.Refusal(f"SHA-256 mismatch for {name}; the cache was altered after it was built")
    return manifest, digests


def verify_map_payload_hashes(cache: Path, m: str, kinds=None) -> None:
    """Verify the SHA-256 of the payload files of ONE SearchMap, just before its role reads them.

    ``kinds`` names the payload prefixes to hash (default: all three, ``feats_4x``, ``sup_4x``, ``refs_1x``). Only
    ``cache_manifest.json`` and the requested ``<kind>_<m>.<ext>`` files are hashed; no byte of another SearchMap
    or of an unrequested kind is read. ``Refusal`` when ``m`` is not a canonical tune id named by both manifests,
    when ``files_sha256`` is missing or does not cover the cache members, or when a digest is missing or differs."""
    _, digests = _validate_map_hash_state(cache, m)
    chosen, ext = _payload_kinds(kinds, [prefix for prefix, _ in PAYLOAD_KINDS]), dict(PAYLOAD_KINDS)
    for prefix in chosen:
        name = f"{CACHE_SUBDIR}/{prefix}_{m}.{ext[prefix]}"
        path = cache / Path(name).name
        if path.is_symlink() or not path.is_file():
            raise TS.Refusal(f"{name} is not a regular file")
        tick(f"verifying {name}")
        if name not in digests or base.sha256_file(path) != digests[name]:
            raise TS.Refusal(f"SHA-256 mismatch for {name}; the cache was altered after it was built")


def read_verified_payload_bytes(cache: Path, m: str, kind: str) -> bytes:
    """The bytes of ``<kind>_<m>.<ext>``, read ONCE and returned only when their SHA-256 matches ``files_sha256``.

    The caller parses the returned bytes in memory, so the bytes that were hashed are exactly the bytes that are
    decoded: the file is not opened a second time and a change on disk between the check and the read cannot
    reach the caller. ``Refusal`` on the conditions of ``verify_map_payload_hashes`` and on an unknown ``kind``."""
    chosen = _payload_kinds((kind,), (kind,))[0]
    _, digests = _validate_map_hash_state(cache, m)
    path = cache / f"{chosen}_{m}.{dict(PAYLOAD_KINDS)[chosen]}"
    name = f"{CACHE_SUBDIR}/{path.name}"
    if path.is_symlink() or not path.is_file():
        raise TS.Refusal(f"{name} is not a regular file")
    tick(f"verifying {name}")
    raw = path.read_bytes()
    if name not in digests or hashlib.sha256(raw).hexdigest() != digests[name]:
        raise TS.Refusal(f"SHA-256 mismatch for {name}; the cache was altered after it was built")
    return raw


def load_manifest(cache: Path, verify_hashes: bool = True, verify_maps=None, verify_kinds=None) -> dict:
    """The cache manifest, after the integrity checks (``Refusal`` on any failure): both manifests exist; the
    frozen ``split_1_19_v2.json`` verifies and every SearchMap the cache names lies within its tune ids; every
    SearchMap they name is in the canonical ``schema.TUNE_IDS`` and none is locked or sealed; every entry of the
    folder is a regular, allowlisted file listed in ``allowlist_manifest.json`` and every listed member exists;
    the files present and the listed members are both exactly ``expected_cache_members`` of the manifest maps;
    and, with ``verify_hashes``, every file has a recorded SHA-256 in ``files_sha256`` that matches its bytes.

    Role-scoped hashing: with ``verify_maps`` (a list, possibly empty) only ``cache_manifest.json`` and the payload
    files of these SearchMaps (of ``verify_kinds``, default all three kinds) are hashed here. The payload bytes of
    every other SearchMap stay unread; a caller hashes them with ``verify_map_payload_hashes`` at the moment its
    role is allowed to read them. ``verify_maps=None`` hashes every file, as before."""
    if not (cache / "cache_manifest.json").is_file():
        raise TS.Refusal(f"{public_path(cache)} holds no cache_manifest.json; run --step build-cache first")
    if not (cache / "allowlist_manifest.json").is_file():
        raise TS.Refusal(f"{public_path(cache)} holds no allowlist_manifest.json; run --step build-cache again")
    manifest = json.loads((cache / "cache_manifest.json").read_text())
    allow = json.loads((cache / "allowlist_manifest.json").read_text())
    if manifest.get("forbidden_maps") or TS.forbidden_maps(p.name for p in cache.iterdir()):
        raise TS.Refusal("the cache names a locked or sealed SearchMap")
    if not set(manifest.get("maps") or []) <= S.TUNE_IDS or not set(allow.get("allowed_maps") or []) <= S.TUNE_IDS:
        raise TS.Refusal("the cache names a SearchMap outside the tune set")
    split_tune, _ = load_frozen_split_tune_ids(SPLIT_PATH)
    problems = split_membership_problems(cache, allow.get("allowed_maps") or [], manifest.get("maps") or [],
                                         split_tune)
    problems += cache_member_problems(cache, allow.get("allowed_maps") or [], manifest.get("maps") or [])
    if problems:
        raise TS.Refusal("the cache fails the tune allowlist: " + "; ".join(problems[:5]))
    present = {f"{CACHE_SUBDIR}/{p.name}" for p in cache.iterdir()}
    members = allow.get("members")
    if not isinstance(members, list) or len(members) != len(set(members)):
        raise TS.Refusal("allowlist_manifest.json holds no usable member list")
    listed = set(members)
    exact = payload_set_problems(listed, manifest.get("maps") or [], "listed members")
    exact += payload_set_problems(present, manifest.get("maps") or [], "cache files")
    if exact:
        raise TS.Refusal("the cache is not exactly the expected payload set: " + "; ".join(exact[:5]))
    if present - listed:
        raise TS.Refusal(f"unexpected files in the cache: {sorted(present - listed)[:5]}")
    if listed - present:
        raise TS.Refusal(f"cache members are missing: {sorted(listed - present)[:5]}")
    if verify_hashes:
        digests = allow.get("files_sha256")
        if not isinstance(digests, dict) or not digests:
            raise TS.Refusal("allowlist_manifest.json records no files_sha256; run --step build-cache again")
        if set(digests) != listed - {f"{CACHE_SUBDIR}/allowlist_manifest.json"}:
            raise TS.Refusal("files_sha256 does not cover exactly the cache members")
        if verify_maps is None:
            wanted = sorted(digests)
        else:
            scoped = set(verify_maps)
            if not scoped <= set(manifest.get("maps") or []) & S.TUNE_IDS:
                raise TS.Refusal("verify_maps names a SearchMap that is not a cached tune SearchMap")
            ext = dict(PAYLOAD_KINDS)
            kinds = _payload_kinds(verify_kinds, [prefix for prefix, _ in PAYLOAD_KINDS])
            wanted = [f"{CACHE_SUBDIR}/cache_manifest.json"] + [
                f"{CACHE_SUBDIR}/{prefix}_{m}.{ext[prefix]}" for m in sorted(scoped) for prefix in kinds]
        for name in wanted:
            tick(f"verifying {name}")
            if name not in digests or base.sha256_file(cache / Path(name).name) != digests[name]:
                raise TS.Refusal(f"SHA-256 mismatch for {name}; the cache was altered after it was built")
    return manifest


def native_available(local: Path, maps) -> bool:
    """Whether the local native tile stack of every named SearchMap exists (a path check; nothing is opened)."""
    return all((local / f"tiles_1x_{m}.npy").is_file() for m in maps)


def checkpoint_refusal(ckpt_dir: Path, folds):
    """Reason ``--checkpoint-dir`` cannot be used, else ``None``. An existing checkpoint is never overwritten."""
    if os.path.lexists(ckpt_dir) and (ckpt_dir.is_symlink() or not ckpt_dir.is_dir()):
        return "--checkpoint-dir exists and is not a folder"
    taken = [f"b1_fold_{k}.pt" for k in folds if os.path.lexists(ckpt_dir / f"b1_fold_{k}.pt")]
    return f"--checkpoint-dir already holds {taken}; pass a new folder" if taken else None


def parse_folds(text, default) -> list:
    folds = [int(x) for x in text.split(",")] if text else list(default)
    if any(k not in range(5) for k in folds):
        raise TS.Refusal("folds must lie within 0..4")
    return folds


def s0_baseline(args, maps) -> dict:
    """Classical ``S0`` on the same eval SearchMaps, read from the morphometry summary (annotation-conditioned)."""
    path = TS.repo_path(args.s0_summary)
    if not path.is_file():
        return {"available": False, "reason": "no S0 summary file was found"}
    found = TS.s0_matched_eval_maps(json.loads(path.read_text()).get("s0") or {}, maps)
    keep = ("BF1_5px", "precision_5px", "recall_5px", "coverage", "median_disp_px", "ordering_error",
            "border_closures")
    strata = found.get("strata") or {}
    per_map = {m: {k: v["pooled"].get(k) for k in keep} for m, v in (found.get("per_map") or {}).items()}
    return {"available": bool(found["available"]), "exact": bool(found["exact"]), "source": found["source"],
            "maps": found["maps"], "arm_type": "annotation_conditioned_classical_S0",
            "strata": {n: {k: v.get(k) for k in keep} for n, v in strata.items()} or None, "per_map": per_map,
            "note": "S0 snaps the annotated prior contour; it is shown as the simple baseline, not as a like-for-like "
                    "competitor of an annotation-free arm"}


def reuse_plan(reuse_dir, ckpt_dir: Path, folds, reuse_folds=None) -> dict:
    """``{fold: path}`` of the folds that are reused from ``--reuse-checkpoints`` instead of being trained. It
    fails closed: the reused folds are exactly the required ones (``--reuse-folds``, by default folds 0 and 1
    where they are among ``folds``), and every one of them must have a regular, non-link ``b1_fold_<k>.pt`` in
    the folder. A missing file is a ``Refusal``, never a silent retraining, and a fold that is not required is
    always trained even if a file for it exists. The folder must exist and differ from ``--checkpoint-dir``, so
    no new weight can ever be written next to a reused one. Without ``--reuse-checkpoints`` nothing is reused."""
    if reuse_dir is None:
        if reuse_folds is not None:
            raise TS.Refusal("--reuse-folds needs --reuse-checkpoints")
        return {}
    reuse_dir = Path(reuse_dir)
    if reuse_dir.is_symlink() or not reuse_dir.is_dir():
        raise TS.Refusal("--reuse-checkpoints is not a folder")
    if reuse_dir.resolve() == Path(ckpt_dir).resolve():
        raise TS.Refusal("--reuse-checkpoints and --checkpoint-dir must be different folders")
    default = [k for k in (0, 1) if k in set(folds)]
    try:
        required = sorted(set(parse_folds(reuse_folds, default) if reuse_folds is not None else default))
    except ValueError as exc:
        raise TS.Refusal("--reuse-folds must be comma-separated fold numbers") from exc
    if not required:
        raise TS.Refusal("--reuse-checkpoints was given but no fold is to be reused; name them with --reuse-folds")
    if not set(required) <= set(folds):
        raise TS.Refusal(f"--reuse-folds {required} are not all among the requested folds {sorted(folds)}")
    plan = {}
    for k in required:
        path = reuse_dir / f"b1_fold_{k}.pt"
        if path.is_symlink():
            raise TS.Refusal(f"fold {k}: the checkpoint under --reuse-checkpoints is a link")
        if not path.is_file():
            raise TS.Refusal(f"fold {k}: b1_fold_{k}.pt is missing under --reuse-checkpoints; the fold is required "
                             "to be reused and is not retrained instead")
        plan[int(k)] = path
    return plan


def load_reused_checkpoint(path: Path, k: int, roles: dict, *, split_tune=None) -> tuple:
    """``(model, payload)`` of an existing Stage-1 checkpoint, after its provenance is verified against the roles
    of fold ``k`` (``Refusal`` otherwise). ``train_b1_fold`` stores the roles at the top level of the payload:
    ``fold``, ``train``, ``early_stop`` and ``train_roles_used`` (and ``eval`` since Amendment 3a round 3). The
    recorded ``train`` and ``early_stop`` SearchMaps must not touch the ``eval`` SearchMaps of the fold and must
    equal the fold roles exactly. The eval identity is verified too: the tune SearchMaps (``split_tune``, default
    ``schema.TUNE_IDS``) that the checkpoint neither trained nor early-stopped on must be exactly the ``eval``
    SearchMaps of the fold, and a recorded ``eval`` list must equal them. The file is opened read-only with
    ``weights_only=True`` and is never written."""
    import torch
    isolation.assert_allowed_path(path, "TUNE_ONLY")
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:                                     # any unreadable or unsafe file is refused
        raise TS.Refusal(f"fold {k}: the reused checkpoint cannot be read ({type(exc).__name__})") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("state_dict"), dict):
        raise TS.Refusal(f"fold {k}: the reused checkpoint holds no state_dict")

    def ids(key) -> set:
        value = payload.get(key)
        if not isinstance(value, (list, tuple)) or not value or not all(isinstance(m, str) for m in value):
            raise TS.Refusal(f"fold {k}: the reused checkpoint records no '{key}' SearchMaps, so its provenance "
                             "cannot be verified")
        return set(value)

    fold = payload.get("fold")
    if isinstance(fold, bool) or not isinstance(fold, int) or fold != int(k):
        raise TS.Refusal(f"fold {k}: the reused checkpoint records fold {fold!r} (fold mismatch)")
    train, early = ids("train"), ids("early_stop")
    if (train | early) & set(roles["eval"]):
        raise TS.Refusal(f"fold {k}: the reused checkpoint was trained or early-stopped on an eval SearchMap of "
                         "this fold")
    if train != set(roles["train"]):
        raise TS.Refusal(f"fold {k}: the 'train' SearchMaps of the reused checkpoint differ from the fold roles")
    if early != set(roles["early_stop"]):
        raise TS.Refusal(f"fold {k}: the 'early_stop' SearchMaps of the reused checkpoint differ from the fold "
                         "roles")
    universe = set(split_tune) if split_tune else set(S.TUNE_IDS)
    if not (train | early) <= universe:
        raise TS.Refusal(f"fold {k}: the reused checkpoint names a SearchMap outside the tune set")
    if universe - (train | early) != set(roles["eval"]):
        raise TS.Refusal(f"fold {k}: the tune SearchMaps the reused checkpoint never saw are not the eval "
                         "SearchMaps of this fold (eval provenance mismatch)")
    if "eval" in payload and ids("eval") != set(roles["eval"]):
        raise TS.Refusal(f"fold {k}: the 'eval' SearchMaps recorded in the reused checkpoint differ from the fold "
                         "roles (eval provenance mismatch)")
    if payload.get("train_roles_used") != V.TRAIN_ROLES_USED:
        raise TS.Refusal(f"fold {k}: the reused checkpoint records train_roles_used "
                         f"{payload.get('train_roles_used')!r}")
    if payload.get("arch") != "RegionRimUNet4x":
        raise TS.Refusal(f"fold {k}: the reused checkpoint is not a RegionRimUNet4x")
    epoch = payload.get("epoch")
    if isinstance(epoch, bool) or not isinstance(epoch, int):
        raise TS.Refusal(f"fold {k}: the reused checkpoint records no selected epoch")
    try:
        model = V.RegionRimUNet4x(int(payload.get("in_channels", 2)),
                                  tuple(payload.get("channels") or V.CHANNELS_4X))
        model.load_state_dict(payload["state_dict"])
    except (RuntimeError, KeyError, TypeError, ValueError) as exc:
        raise TS.Refusal(f"fold {k}: the reused state_dict does not fit RegionRimUNet4x "
                         f"({type(exc).__name__})") from exc
    return model.eval(), payload


def kept_snaps(snaps, min_path_score=None) -> list:
    """The Stage-2 runs that ``geometry_v11.snapped_contours`` keeps for ``min_path_score`` (all for ``None``)."""
    return [s for s in snaps if min_path_score is None
            or (s["quality"]["path_score_per_row"] is not None
                and s["quality"]["path_score_per_row"] >= min_path_score)]


# ====================================================================== autonomous morphometry (image + contours)


def _finite_stat(values, reducer) -> float:
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    return float(reducer(v)) if len(v) else math.nan


def autonomous_morphometry_tile(tile_1x, snaps) -> list:
    """Morphometry of the Stage-2 runs of one tile, one record per run. The only inputs are the native tile and
    the output of ``snap_autonomous_contours_1x``: no annotation, reference curve or SearchMap label is an
    argument, so the result cannot depend on one.

    Per run (rows are 1 px apart): the snapped OM path is smoothed along the arc (``AUTO_MORPH_SMOOTH_SIGMA``) to
    give the contour ``xy``. Its ``geometry.outward_normals`` are made to point outward by reversing the
    traversal when the snapped IM lies on their positive side. The IM ribbon is centred at the projection of the
    snapped IM onto those normals (minus the DP separation up to the smoothing), smoothed along the arc and kept
    at or below ``-MIN_SEPARATION_PX``. ``geometry.lwo_crop_stack`` cuts the ribbons and
    ``morphometry.measure_envelope(..., config="M23")`` locates the fringe centres, exactly as the frozen
    morphometry step does for an annotated cell. ``d_peri_nm`` is that M23 fringe-centre separation;
    ``d_peri_dp_nm`` is the Stage-2 DP separation times ``PIXEL_NM`` on the same valid rows. Curvature is signed
    (positive where the envelope is convex) at 102 / 204 nm from ``measure_envelope`` and at 408 nm from
    ``morphometry.signed_curvature`` on the same snapped curve.

    A run shorter than ``MIN_UNIT_ROWS`` or one that cannot be measured abstains (``status``). Measured runs are
    cut into 96-row segments; a segment needs ``MIN_UNIT_ROWS`` valid rows, else it abstains."""
    unit, floor = AUTO_MORPH_UNIT_ROWS, M.MIN_UNIT_ROWS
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
        xy = G.smooth_curve(om, closed, sigma=AUTO_MORPH_SMOOTH_SIGMA)
        normal = G.outward_normals(xy, closed)
        if float(np.mean(((om - im) * normal).sum(axis=1))) < 0:        # the IM lies inside: reverse the traversal
            xy, om, im, sep = xy[::-1].copy(), om[::-1], im[::-1], sep[::-1]
            normal = G.outward_normals(xy, closed)
        offset = ndimage.gaussian_filter1d(((im - xy) * normal).sum(axis=1), AUTO_MORPH_OFFSET_SIGMA,
                                           mode="wrap" if closed else "nearest")
        offset = np.minimum(offset, -float(M.MIN_SEPARATION_PX))
        if image is None:
            image = np.asarray(tile_1x, np.float32)
        try:
            stack = G.lwo_crop_stack(image, xy, normal, offset, extra_margin=AUTO_MORPH_EXTRA_MARGIN)
            meas = M.measure_envelope(stack.om, stack.im, xy, normal, offset, AUTO_MORPH_CONFIG, closed=closed)
        except (ValueError, FloatingPointError):
            rec["status"] = "ABSTAINED_MEASURE_FAILED"
            continue
        valid = np.asarray(meas["valid"], bool)
        dp_nm = np.where(valid, sep * M.PIXEL_NM, np.nan)
        kappa = {}
        for nm in AUTO_MORPH_KAPPA_NM:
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
    """Median, IQR, P10 and P90 of the finite values, with the number of segments and of SearchMaps behind them."""
    v = np.asarray(values, float)
    ok = np.isfinite(v)
    if not ok.any():
        return {"n_segments": 0, "n_maps": 0, "median": math.nan, "IQR": math.nan, "P25": math.nan,
                "P75": math.nan, "P10": math.nan, "P90": math.nan}
    p10, p25, p50, p75, p90 = (float(q) for q in np.percentile(v[ok], [10, 25, 50, 75, 90]))
    return {"n_segments": int(ok.sum()), "n_maps": len({m for m, keep in zip(maps, ok) if keep}), "median": p50,
            "IQR": p75 - p25, "P25": p25, "P75": p75, "P10": p10, "P90": p90}


def _morph_stratum(tiles) -> dict:
    """Denominators, abstention rates and segment distributions of the tile records ``tiles``."""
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
    for nm in AUTO_MORPH_KAPPA_NM:
        runs_out[f"kappa_abs_{nm}"] = _distribution([r["kappa_abs_median_per_nm"][nm] for _, r in measured], run_maps)
    for value in runs_out.values():
        value["n_runs"] = value.pop("n_segments")
    return {"denominators": den,
            "segments": {key: _distribution([s[key] for _, s in segments], maps) for key in AUTO_MORPH_BIOMARKERS},
            "runs": runs_out}


def s0_m23_reference(path: Path) -> dict:
    """The stored cohort record of the frozen ``M23`` method on annotated cells (classical ``S0`` support)."""
    if not path.is_file():
        return {"available": False, "reason": "no S0 summary file was found"}
    cohort = ((json.loads(path.read_text()).get("e2") or {}).get("cohort_by_config") or {}).get(AUTO_MORPH_CONFIG)
    if not isinstance(cohort, dict):
        return {"available": False, "reason": "the S0 summary holds no M23 cohort record"}
    keep = ("n_cells", "n_maps", "n_units", "n_valid_rows", "d_peri_median_nm", "d_peri_cell_iqr_nm", "H_d_median",
            "coverage_median", "ordering_error_fraction_median", "kappa_abs_median_per_nm")
    return dict({k: cohort.get(k) for k in keep}, available=True, source=public_path(path),
                support="annotated cells of the ten tune SearchMaps, rows that pass the classical S0 status")


def summarise_autonomous_morphometry(store: dict, media: dict, s0_path: Path, folds, ran: bool) -> dict:
    """``autonomous_morphometry.json``: pooled, per-SearchMap and per-medium denominators, abstention rates and
    distributions of the ``B1_two_stage_dp`` morphometry, the comparison with the stored ``S0`` ``M23`` cohort
    and the segment table."""
    head = {"schema": "tb_1_19_v11_autonomous_morphometry_v1", "label": TAG, "arm": PRIMARY_ARM,
            "config": AUTO_MORPH_CONFIG, "folds": list(folds), "pixel_nm": M.PIXEL_NM,
            "split": "tune eval SearchMaps, out-of-fold"}
    if not ran:
        return dict(head, status="NOT_RUN", reason="the native tile stack (tiles_1x_local) is not present")
    tiles = store["tiles"]
    maps = sorted({t["map"] for t in tiles})
    groups = {}
    for m in maps:
        groups.setdefault((media or {}).get(m) or "unknown", set()).add(m)
    pooled = _morph_stratum(tiles)
    reference = s0_m23_reference(s0_path)
    comparison = {"S0_M23": reference, "comparable": False,
                  "note": "descriptive only: S0 M23 is centred on the annotated prior contour of annotated cells "
                          "over the ten tune SearchMaps (medians over cells); the autonomous values are centred "
                          "on image-only Stage-2 runs of the evaluated tiles (medians over runs). The supports "
                          "differ, so the differences are not an accuracy estimate"}
    if reference.get("available"):
        runs = pooled["runs"]
        pairs = {"d_peri_median_nm": (runs["d_peri_median_nm"]["median"], reference.get("d_peri_median_nm")),
                 "H_d_median": (runs["H_d"]["median"], reference.get("H_d_median"))}
        for nm in AUTO_MORPH_KAPPA_NM:
            pairs[f"kappa_abs_{nm}_median_per_nm"] = (
                runs[f"kappa_abs_{nm}"]["median"], (reference.get("kappa_abs_median_per_nm") or {}).get(str(nm)))
        comparison["rows"] = {
            key: {"autonomous": a, "S0_M23": b,
                  "difference": a - b if isinstance(b, (int, float)) and math.isfinite(a) else None}
            for key, (a, b) in pairs.items()}
    table = [dict(seg, fold=t["fold"], map=t["map"], media=t["media"], tile=t["tile"], envelope=r["envelope"])
             for t in tiles for r in (t.get("morph") or []) for seg in r["segments"]]
    return dict(
        head, status="RAN",
        inputs="native tiles (robustly normalised, as cached locally) and the Stage-2 contours of the same tiles; "
               "no annotation, reference curve or label enters the measurement",
        parameters={"smooth_sigma_px": AUTO_MORPH_SMOOTH_SIGMA, "offset_sigma_px": AUTO_MORPH_OFFSET_SIGMA,
                    "extra_margin_px": AUTO_MORPH_EXTRA_MARGIN, "segment_rows": AUTO_MORPH_UNIT_ROWS,
                    "min_valid_rows_per_segment": M.MIN_UNIT_ROWS, "kappa_windows_nm": list(AUTO_MORPH_KAPPA_NM),
                    "min_path_score": None},
        definitions={"d_peri_nm": "segment median of the M23 fringe-centre IM-OM separation (nm)",
                     "d_peri_dp_nm": "segment median of the Stage-2 DP separation x pixel_nm on the same valid rows",
                     "H_d": "1.4826 MAD / median of d_peri over the valid rows of the segment",
                     "kappa_<nm>": "segment mean of the signed curvature (1 / nm, positive where convex)",
                     "kappa_abs_<nm>": "segment median of the absolute curvature (1 / nm)",
                     "abstention": "a run abstains when it is shorter than the minimum or cannot be measured; a "
                                   "segment abstains with fewer valid rows than the minimum; a tile abstains "
                                   "without any valid segment"},
        pooled=pooled, per_map={m: _morph_stratum([t for t in tiles if t["map"] == m]) for m in maps},
        by_media={name: dict(_morph_stratum([t for t in tiles if t["map"] in ms]), maps=sorted(ms))
                  for name, ms in sorted(groups.items())},
        comparison_S0_M23=comparison, segments=table,
        caveats=["Values are selection-biased tune out-of-fold values.",
                 "The evaluated tiles are the cached tiles of each eval SearchMap (annotated tiles and their paired "
                 "second exposures); a cell seen in two exposures gives two sets of segments, so segments are not "
                 "independent.",
                 "kappa at 408 nm is undefined within 96 rows of the end of an open run, so its support is smaller.",
                 "The fringe-centre separation is an image measurement on defocused projections; it is not "
                 "calibrated against an independent standard here."])


# ====================================================================== per-tile contours (out-of-fold)


def collect_tile_outputs(store: dict, fold: int, data, stage1: dict, snaps, media) -> None:
    """Keep the Stage-1 polylines and, when Stage 2 ran (``snaps`` is not ``None``), the Stage-2 runs and their
    autonomous morphometry of every evaluated tile of one eval SearchMap."""
    for tile, contours in stage1.items():
        rec = {"fold": int(fold), "map": data.map, "tile": tile, "media": media, "stage2": None, "morph": None,
               "stage1": {mem: [np.asarray(line, np.float64).reshape(-1, 2) for line in contours[mem]]
                          for mem in MEMBRANES}}
        if snaps is not None:
            kept = snaps.get(tile, [])
            rec["stage2"] = [{"OM": np.asarray(s["OM"], np.float64), "IM": np.asarray(s["IM"], np.float64),
                              "separation_px": np.asarray(s["separation_px"], np.float64),
                              "closed": bool(s["closed"]), "source": s.get("source"),
                              "quality": dict(s.get("quality") or {})} for s in kept]
            rec["morph"] = autonomous_morphometry_tile(data.native[data.index(tile)], kept) if kept else []
            tick(f"morphometry on {data.map} ({tile})")
        store["tiles"].append(rec)


def pack_contours(store: dict, quantum: float) -> tuple:
    """``(arrays, tiles)``: the arrays of the archive and the per-tile index. Coordinates are native pixels
    ``(x, y)`` rounded to ``quantum`` px and stored as float32; separations are float16. The polylines of one
    tile, arm and membrane are stacked into one ``[N, 2]`` array and split again by the ``lengths`` of the index."""
    def coords(parts):
        xy = np.vstack(parts) if parts else np.zeros((0, 2))
        return (np.round(xy / quantum) * quantum).astype(np.float32)

    arrays, tiles = {}, {}
    for i, rec in enumerate(store["tiles"]):
        key, name = f"t{i:04d}", f"{rec['map']}/{rec['tile']}"
        if name in tiles:
            raise RuntimeError(f"tile {name} was evaluated twice")
        entry = {"fold": rec["fold"], "map": rec["map"], "tile": rec["tile"], "media": rec["media"],
                 ABLATION_ARM: {}, PRIMARY_ARM: None}
        for mem in MEMBRANES:
            arrays[f"{key}_s1_{mem.lower()}"] = coords(rec["stage1"][mem])
            entry[ABLATION_ARM][mem] = {"array": f"{key}_s1_{mem.lower()}",
                                        "lengths": [int(len(line)) for line in rec["stage1"][mem]]}
        if rec["stage2"] is not None:
            runs = rec["stage2"]
            arrays[f"{key}_s2_om"] = coords([s["OM"] for s in runs])
            arrays[f"{key}_s2_im"] = coords([s["IM"] for s in runs])
            arrays[f"{key}_s2_sep"] = (np.concatenate([s["separation_px"] for s in runs]) if runs
                                       else np.zeros(0)).astype(np.float16)
            morph = rec["morph"] or [{}] * len(runs)
            entry[PRIMARY_ARM] = {
                "OM": f"{key}_s2_om", "IM": f"{key}_s2_im", "separation_px": f"{key}_s2_sep",
                "runs": [{"rows": int(len(s["OM"])), "closed": s["closed"], "source": s["source"],
                          "quality": s["quality"],
                          "morphometry": {k: v for k, v in m.items() if k not in ("segments", "envelope")}}
                         for s, m in zip(runs, morph)]}
        tiles[name] = entry
    return arrays, tiles


def write_contours(out: Path, store: dict, per_fold) -> dict:
    """Write ``autonomous_contours.npz`` (compressed) and ``autonomous_contours_index.json``. The coordinate
    rounding starts at 1/8 px and is coarsened only if the archive would not stay under 10 MiB; an archive that
    still does not fit is removed and reported (``written`` False). The archive is read back and its array names
    and row counts are compared with the index."""
    path, written, quantum, size, tiles = out / CONTOUR_NPZ, False, None, None, {}
    for quantum in CONTOUR_QUANTA_PX:
        arrays, tiles = pack_contours(store, quantum)
        np.savez_compressed(path, **arrays)
        size = path.stat().st_size
        if size < CONTOUR_LIMIT_BYTES:
            written = True
            break
    if written:
        with np.load(path) as back:
            same = sorted(back.files) == sorted(arrays) and all(back[k].shape == arrays[k].shape for k in arrays)
        if not same:
            raise RuntimeError("autonomous_contours.npz failed its read-back check")
    else:
        path.unlink(missing_ok=True)
    info = {"file": CONTOUR_NPZ, "written": written, "bytes": size if written else None,
            "attempted_bytes": size, "limit_bytes": CONTOUR_LIMIT_BYTES, "under_limit": written,
            "sha256": base.sha256_file(path) if written else None, "coordinate_quantum_px": quantum,
            "n_tiles": len(tiles), "n_arrays": len(arrays)}
    base.write_json(out / CONTOUR_INDEX, {
        "schema": "tb_1_19_v11_autonomous_contours_v1", "label": TAG,
        "split": "tune eval SearchMaps, out-of-fold", "archive": info,
        "layout": {"coordinates": "native pixels (x, y), float32, rounded to coordinate_quantum_px",
                   "separation_px": "float16, one value per Stage-2 row (IM-to-OM distance from the coupled DP)",
                   ABLATION_ARM: "per membrane one stacked [N, 2] array; split it by 'lengths' into polylines",
                   PRIMARY_ARM: "row-aligned OM, IM and separation_px arrays; split them by runs[*].rows",
                   "note": "metrics in b1_summary.json are computed on the unrounded contours"},
        "folds": [{"fold": f["fold"], "eval": f["roles"]["eval"], "selected": f["selected"],
                   "checkpoint_sha256": f["checkpoint_sha256"], "reused_checkpoint": f["reused_checkpoint"]}
                  for f in per_fold],
        "tiles": tiles})
    return info


# ====================================================================== 5-fold promotion gate


def promotion_gate_5fold(arm: dict, s0: dict, folds, eval_maps, *, smoke: bool = False) -> dict:
    """The seven-part promotion gate on one arm: pooled official BF1@5px >= 0.75, coverage >= 0.70, median
    displacement <= 5 px, ordering error <= 2 %, no border closure, BF1 at least 0.03 above the classical ``S0``
    on exactly the same SearchMaps, and every SearchMap at BF1 >= 0.60. A missing value fails its check. The
    gate is ``passed`` only on the complete design (folds 0..4, all ten tune SearchMaps evaluated); on fewer
    folds the checks are shown as ``PROVISIONAL_PARTIAL_FOLDS`` and nothing is promoted. A ``smoke`` run
    (tile-limited evaluation or cache, or shortened training) is never complete, whatever folds and SearchMaps
    it covers: its status is ``INCOMPLETE_SMOKE_TRUNCATED`` and it cannot pass."""
    g = PROMOTION_GATE_5FOLD
    smoke = bool(smoke)
    pooled = arm.get("pooled") if isinstance(arm, dict) else None
    complete = (not smoke) and sorted(folds) == [0, 1, 2, 3, 4] and set(eval_maps) == set(S.TUNE_IDS)
    if not isinstance(pooled, dict):
        return {"passed": False, "status": "NOT_RUN", "complete_5fold": bool(complete), "smoke": smoke,
                "thresholds": g}

    def ok(value, test):
        return bool(isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
                    and test(value))

    def number(value):
        return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None

    s0_pooled = ((s0.get("strata") or {}).get("pooled") or {}) if s0.get("available") and s0.get("exact") else {}
    s0_bf1, bf1 = number(s0_pooled.get("BF1_5px")), number(pooled.get("BF1_5px"))
    gain = bf1 - s0_bf1 if ok(bf1, lambda v: True) and ok(s0_bf1, lambda v: True) else None
    per_map = {m: number((v or {}).get("BF1_5px")) for m, v in (arm.get("per_map") or {}).items()}
    finite = [v for v in per_map.values() if ok(v, lambda x: True)]
    worst = min(finite) if finite and len(finite) == len(per_map) == len(set(eval_maps)) else None
    checks = {
        "official_bf1_5px>=0.75": ok(bf1, lambda v: v >= g["official_bf1_5px_min"]),
        "coverage>=0.70": ok(pooled.get("coverage"), lambda v: v >= g["coverage_min"]),
        "median_disp_px<=5.0": ok(pooled.get("median_disp_px"), lambda v: v <= g["median_disp_px_max"]),
        "ordering_error<=0.02": ok(pooled.get("ordering_error"), lambda v: v <= g["ordering_error_max"]),
        "border_closures==0": pooled.get("border_closures") == g["border_closures_max"],
        "bf1_minus_matched_S0>=0.03": ok(gain, lambda v: v >= g["bf1_gain_over_matched_s0_min"]),
        "min_per_map_bf1_5px>=0.60": ok(worst, lambda v: v >= g["per_map_bf1_5px_min"]),
    }
    met = all(checks.values())
    status = "INCOMPLETE_SMOKE_TRUNCATED" if smoke else (
        ("PASS" if met else "FAIL") if complete else "PROVISIONAL_PARTIAL_FOLDS")
    return {"passed": bool(complete and met and not smoke), "status": status, "complete_5fold": bool(complete),
            "smoke": smoke,
            "all_checks_met_on_evaluated_folds": bool(met), "checks": checks, "thresholds": g,
            "values": {"BF1_5px": bf1, "coverage": number(pooled.get("coverage")),
                       "median_disp_px": number(pooled.get("median_disp_px")),
                       "ordering_error": number(pooled.get("ordering_error")),
                       "border_closures": pooled.get("border_closures"), "matched_S0_BF1_5px": s0_bf1,
                       "bf1_minus_matched_S0": gain, "min_per_map_BF1_5px": worst, "per_map_BF1_5px": per_map,
                       "matched_S0_source": s0.get("source") if s0_pooled else None},
            "folds": sorted(folds), "eval_maps": sorted(eval_maps),
            "note": "official scorer only; the strict point-wise values are supplementary and enter no gate"}


def train_b1(args, root: Path, out: Path, device: str) -> dict:
    cache, local = root / CACHE_SUBDIR, root / LOCAL_SUBDIR
    # Structure, allowlist, split and the manifest digest now; the payload of a SearchMap is hashed per role below.
    manifest = load_manifest(cache, verify_hashes=True, verify_maps=[])
    receipts = cache_receipts(cache, manifest["maps"])          # the split file again, before any training
    media, limit = manifest.get("media") or {}, args.max_tiles_per_map
    folds = parse_folds(args.folds, (0, 1))
    ckpt_dir = TS.repo_path(args.checkpoint_dir)
    reuse_dir = getattr(args, "reuse_checkpoints", None)
    # Fail closed: every required reused fold must be present, checked before --checkpoint-dir is looked at.
    plan = reuse_plan(TS.repo_path(reuse_dir) if reuse_dir else None, ckpt_dir, folds,
                      getattr(args, "reuse_folds", None))
    reason = checkpoint_refusal(ckpt_dir, [k for k in folds if k not in plan])
    if reason:
        raise TS.Refusal(reason)
    split_tune = load_frozen_split_tune_ids(SPLIT_PATH)[0]
    smoke_reasons = [text for flag, text in (
        (limit is not None, "--max-tiles-per-map limits the evaluated tiles"),
        (args.epochs < 60, "fewer than 60 epochs"),
        (manifest.get("max_tiles_per_map") is not None, "the cache was built with a tile limit")) if flag]
    smoke = bool(limit is not None or args.epochs < 60 or manifest.get("max_tiles_per_map") is not None)
    bags = {ABLATION_ARM: new_bag(), PRIMARY_ARM: new_bag()}
    store = {"tiles": []}
    per_fold, two_stage_ran, t0 = [], True, time.time()
    deadline = None if args.time_budget_min is None else t0 + 60.0 * args.time_budget_min
    for position, k in enumerate(folds):
        roles = V.fold_roles_v11(k)
        if not set(roles["train"] + roles["early_stop"] + roles["eval"]) <= set(manifest["maps"]):
            raise TS.Refusal(f"fold {k} names a SearchMap that is not cached")
        for m in roles["early_stop"]:
            verify_map_payload_hashes(cache, m, kinds=("feats_4x", "refs_1x"))
        early = [MapData(cache, local, m) for m in roles["early_stop"]]

        def early_score(model, t_int=0.50, t_bnd=0.30, probs=None):
            bag = new_bag()
            for i, data in enumerate(early):
                p = probs[i] if probs is not None else predict_map(model, data, device, args.tta, limit, False)
                add_to_bag(bag, data, stage1_contours(p, t_int, t_bnd), limit, False)
            return official_bf1(bag)

        reuse_path = plan.get(k)
        if reuse_path is not None:                               # zero training epochs; the file is only read
            sha_before = base.sha256_file(reuse_path)
            model, payload = load_reused_checkpoint(reuse_path, k, roles, split_tune=split_tune)
            ckpt, n_tiles = reuse_path, None
            fit = {"history": [], "best_epoch": int(payload["epoch"]),
                   "best_early_stop_score": payload.get("early_stop_score"), "epochs_run": 0, "timed_out": False,
                   "batch_size": None, "steps_per_epoch": None, "model_size_mb": V.model_size_mb(model),
                   "n_parameters": sum(p.numel() for p in model.parameters()), "seed": payload.get("seed")}
            tick(f"fold {k}: reusing {public_path(reuse_path)} (epoch {fit['best_epoch']}), no training", force=True)
        else:
            for m in roles["train"]:
                verify_map_payload_hashes(cache, m, kinds=("feats_4x", "sup_4x", "refs_1x"))
            tiles = [t for m in roles["train"] for t in MapData(cache, local, m).training_tiles(limit)]
            tick(f"fold {k}: {len(tiles)} training tiles from {len(roles['train'])} SearchMaps", force=True)
            train_set = V.CropSet4x(tiles, seed=args.seed + k, samples_per_epoch=args.samples_per_epoch)
            fold_deadline = None if deadline is None else t0 + (deadline - t0) * (position + 1) / len(folds) * 0.8
            ckpt, sha_before = ckpt_dir / f"b1_fold_{k}.pt", None
            fit = V.train_b1_fold(train_set, early_score, device=device, epochs=args.epochs,
                                  batch_size=args.batch_size, eval_every=args.eval_every,
                                  eval_from=min(args.eval_from, max(args.epochs - 1, 0)), seed=args.seed + k,
                                  ckpt_path=ckpt, deadline=fold_deadline, log=lambda line: print(line, flush=True),
                                  meta={"fold": k, "train": roles["train"], "early_stop": roles["early_stop"],
                                        "eval": roles["eval"], "train_roles_used": V.TRAIN_ROLES_USED})
            model = fit.pop("model")
            fit["seed"] = args.seed + k
            n_tiles = len(tiles)
            del train_set, tiles
        probs = [predict_map(model, data, device, args.tta, limit, False) for data in early]
        grid = [{"t_int": ti, "t_bnd": tb, "early_stop_bf1_5px": early_score(model, ti, tb, probs)}
                for ti in V.T_INT_GRID for tb in V.T_BND_GRID]
        chosen = max(grid, key=lambda g: (g["early_stop_bf1_5px"], -abs(g["t_int"] - 0.5), -g["t_bnd"]))
        t_int, t_bnd = chosen["t_int"], chosen["t_bnd"]
        dp_grid, dp_score = [], None
        # A path check only: no eval SearchMap is opened before the selection on early_stop is finished.
        have_native = native_available(local, roles["early_stop"] + roles["eval"])
        two_stage_ran &= have_native
        if have_native:
            snaps = [stage2_snaps(d, p, stage1_contours(p, t_int, t_bnd)) for d, p in zip(early, probs)]
            for threshold in DP_SCORE_GRID:                      # (None,): the filter is fixed, this is a record
                bag = new_bag()
                for d, s in zip(early, snaps):
                    add_to_bag(bag, d, {t: V.snapped_contours(v, threshold) for t, v in s.items()}, limit, False)
                dp_grid.append({"min_path_score": threshold, "early_stop_bf1_5px": official_bf1(bag)})
            dp_score = max(dp_grid, key=lambda g: g["early_stop_bf1_5px"])["min_path_score"]
            del snaps
        del probs
        fold_bags = {name: new_bag() for name in bags}
        for m in roles["eval"]:                                  # hashed and opened only after the selection above
            verify_map_payload_hashes(cache, m, kinds=("feats_4x", "refs_1x"))
            data = MapData(cache, local, m)
            p = predict_map(model, data, device, args.tta, limit, True)
            first = stage1_contours(p, t_int, t_bnd)
            add_to_bag(fold_bags[ABLATION_ARM], data, first, limit, True)
            kept = None
            if have_native:
                kept = {t: kept_snaps(v, dp_score) for t, v in stage2_snaps(data, p, first).items()}
                add_to_bag(fold_bags[PRIMARY_ARM], data, {t: V.snapped_contours(v) for t, v in kept.items()},
                           limit, True)
            collect_tile_outputs(store, k, data, first, kept, media.get(m) or getattr(data, "media", None))
        del model
        for name in bags:
            for key in bags[name]:
                bags[name][key] += fold_bags[name][key]
        if sha_before is not None and base.sha256_file(ckpt) != sha_before:
            raise RuntimeError(f"fold {k}: the reused checkpoint changed while it was in use")
        size = ckpt.stat().st_size
        draws = fit["steps_per_epoch"] * fit["batch_size"] if fit["steps_per_epoch"] and fit["batch_size"] else None
        per_fold.append(dict(
            fit, fold=k, roles=roles, train_media=dict(Counter(media.get(m, "unknown") for m in roles["train"])),
            n_training_tiles=n_tiles, crop_draws_per_epoch=draws,
            reused_checkpoint=reuse_path is not None, retrained=reuse_path is None,
            checkpoint=public_path(ckpt), checkpoint_bytes=size, checkpoint_under_15mb=size < CKPT_LIMIT_BYTES,
            checkpoint_sha256=base.sha256_file(ckpt), threshold_grid=grid,
            selected={"t_int": t_int, "t_bnd": t_bnd, "min_path_score": dp_score, "selected_on": "early_stop only",
                      "min_path_score_fixed": True},
            dp_score_grid=dp_grid,
            arms={name: score_autonomous_arm(fold_bags[name], media) for name in bags
                  if name == ABLATION_ARM or have_native}))
        tick(f"fold {k} done: stage-1 BF1@5px {per_fold[-1]['arms'][ABLATION_ARM]['pooled']['BF1_5px']}",
             force=True)
    eval_maps = sorted({m for f in per_fold for m in f["roles"]["eval"]})
    baseline = s0_baseline(args, eval_maps)
    arms, gate, promotion = {}, {}, {}
    for name in bags:
        if name == PRIMARY_ARM and not two_stage_ran:
            arms[name] = {"status": "NOT_RUN", "reason": "the native tile stack (tiles_1x_local) is not present"}
            gate[name] = {"passed": False, "status": "NOT_RUN"}
        else:
            arms[name] = score_autonomous_arm(bags[name], media)
            gate[name] = kill_gate_b_r1(arms[name]["pooled"])
        promotion[name] = promotion_gate_5fold(arms[name], baseline, folds, eval_maps, smoke=smoke)
    contours = write_contours(out, store, per_fold)
    morph = summarise_autonomous_morphometry(store, media, TS.repo_path(args.s0_summary), folds, two_stage_ran)
    base.write_json(out / MORPH_JSON, morph)
    return {"schema": "tb_1_19_v11_b1_summary_v2", "label": TAG, "split": "tune eval SearchMaps, out-of-fold",
            "folds": folds, "eval_maps": eval_maps, "train_roles_used": V.TRAIN_ROLES_USED,
            "train_roles_caveat": "every fold trains on 7 tune SearchMaps (fit + calibration): the conformal "
                                  "calibration role is spent, and a comparison with a 5-map model mixes data "
                                  "volume with the architecture and sampling changes; the early_stop SearchMap "
                                  "is r2a in all five folds",
            **receipts,
            "checkpoint_dir": public_path(ckpt_dir),
            "reuse_checkpoints": public_path(TS.repo_path(reuse_dir)) if reuse_dir else None,
            "folds_reused": sorted(plan), "folds_retrained": [k for k in folds if k not in plan],
            "checkpoint_note": "new weights are written to --checkpoint-dir, outside the results folder; a fold "
                               "required from --reuse-checkpoints (--reuse-folds, default 0 and 1) must be "
                               "present, is verified (fold, train, early_stop and eval SearchMaps), loaded "
                               "read-only and not trained; a missing one refuses the run; "
                               "per_fold records the path, size and SHA-256 of each",
            "selection_protocol": "the epoch (kept as recorded for a reused checkpoint) and (t_int, t_bnd) are "
                                  "selected on the early_stop SearchMap of each fold with the "
                                  "false-positive-penalised BF1@5px; the DP score filter is fixed to "
                                  "min_path_score = None; eval SearchMaps are read once, after selection "
                                  "(native-tile availability is a path check that opens no eval file)",
            "threshold_grid": {"t_int": list(V.T_INT_GRID), "t_bnd": list(V.T_BND_GRID),
                               "min_path_score": list(DP_SCORE_GRID),
                               "note": "frozen before Phase 2; 0.40 is the upper edge of the t_bnd grid"},
            "metric": "morphometry.compute_s0_boundary_metrics on tb_1_19_track_s.tile_curves curves",
            "strict_pointwise_metric": "supplementary: every traced point in a verified quadrant is a hit only "
                                       "within 5 px of the same-membrane eligible reference rows (precision); "
                                       "reference rows within 5 px of any traced point (recall); it enters no "
                                       "gate and is a conservative lower bound on precision",
            "reference_kind": REFERENCE_KIND, "primary_arm": PRIMARY_ARM, "ablation_arm": ABLATION_ARM,
            "arms": arms, "kill_gate_B_R1": gate,
            "promotion_gate_5fold": dict(promotion[PRIMARY_ARM], primary_arm=PRIMARY_ARM,
                                         ablation={ABLATION_ARM: promotion[ABLATION_ARM]}),
            "baseline_S0": baseline, "per_fold": per_fold,
            "autonomous_contours": dict(contours, index=CONTOUR_INDEX),
            "autonomous_morphometry": {"file": MORPH_JSON, "status": morph["status"],
                                       "pooled": morph.get("pooled"),
                                       "comparison_S0_M23": morph.get("comparison_S0_M23")},
            "epochs": args.epochs,
            "smoke": smoke, "smoke_reasons": smoke_reasons, "max_tiles_per_map": limit,
            "cache_max_tiles_per_map": manifest.get("max_tiles_per_map"), "tta": args.tta,
            "wall_s": round(time.time() - t0, 1)}


# ====================================================================== --step b0-decomp


def b0_tracers(prob: dict) -> dict:
    """The three tracers on one set of ``S11`` probability maps (native resolution)."""
    kw = dict(scale=1.0, offset=0.0, t_bnd=TS.CONTOUR_THRESHOLD, t_int=0.5, border_strip=TS.BORDER_STRIP_PX,
              min_component=24, max_component=U.MAX_COMPONENT_PX, min_arc=24.0, spur_px=16.0, smooth_sigma=4.0,
              edge_trim_1x=6.0)
    out = {"single_path": {}, "multi_branch": {}, "multi_branch_interior_gated": {}}
    for mem in MEMBRANES:
        band = prob[f"{mem.lower()}_bnd"]
        out["single_path"][mem] = U.extract_open_contours(band, threshold=TS.CONTOUR_THRESHOLD,
                                                          border_strip_px=TS.BORDER_STRIP_PX)
        out["multi_branch"][mem] = V.trace_multi_branch(band, None, gate_iterations=0, **kw)
        out["multi_branch_interior_gated"][mem] = V.trace_multi_branch(band, prob["om_int"], gate_iterations=20, **kw)
    return out


B0_DECOMPOSITION_STATUS = "INCOMPLETE_non_identical_predictions"
B0_DECOMPOSITION_DISCLAIMER = (
    "This is a descriptive comparison, not the exact scorer decomposition on identical predictions. "
    "crop_val_bf1_5px is the crop-level value stored in the checkpoint when it was trained: it was computed on "
    "validation crops of the early_stop SearchMap with the crop-band scorer. The full-tile values are computed "
    "now, from predictions newly inferred by this step on whole tiles of the eval SearchMaps. The two sides "
    "therefore differ in SearchMaps, in pixels predicted and in the inference run as well as in the scorer, so "
    "their difference cannot be attributed to the scorer alone. No stored historical prediction is re-scored. "
    "The exact decomposition (one fixed set of predictions under both scorers) remains incomplete.")


def checkpoint_roles(payload, k) -> dict:
    """The ``fit`` and ``early_stop`` SearchMaps recorded in a checkpoint. A checkpoint that does not record both
    as non-empty lists of tune ids is refused: without them its independence from the eval SearchMaps cannot be
    verified."""
    out = {}
    for role in ("fit", "early_stop"):
        value = payload.get(role) if isinstance(payload, dict) else None
        if not isinstance(value, (list, tuple)) or not value or not all(isinstance(m, str) for m in value):
            raise TS.Refusal(f"fold {k}: the checkpoint records no '{role}' SearchMaps, so its provenance cannot "
                             "be verified")
        if not set(value) <= S.TUNE_IDS:
            raise TS.Refusal(f"fold {k}: the checkpoint '{role}' role names a SearchMap outside the tune set")
        out[role] = list(value)
    return out


def b0_decomp(args, root: Path, device: str) -> dict:
    import torch
    cache, local = root / CACHE_SUBDIR, root / LOCAL_SUBDIR
    manifest = load_manifest(cache)
    media, limit, t0 = manifest.get("media") or {}, args.max_tiles_per_map, time.time()
    ckpt_dir = TS.repo_path(args.s11_ckpt_dir)
    folds = parse_folds(args.folds, (0, 1))
    names = ("single_path", "multi_branch", "multi_branch_interior_gated")
    bags, per_fold = {n: new_bag() for n in names}, []
    for k in folds:
        path = ckpt_dir / f"fold_{k}.pt"
        if not path.is_file():
            raise TS.Refusal(f"no S11 checkpoint fold_{k}.pt under --s11-ckpt-dir")
        isolation.assert_allowed_path(path, "TUNE_ONLY")
        payload = torch.load(path, map_location="cpu", weights_only=True)
        held = list(S.tune_fold(k)["eval"])
        roles = checkpoint_roles(payload, k)
        if set(held) & (set(roles["fit"]) | set(roles["early_stop"])):
            raise TS.Refusal(f"fold {k}: the checkpoint was trained on one of its eval SearchMaps")
        model = U.build_unet(payload.get("arm", "S11"))
        model.load_state_dict(payload["state_dict"])
        fold_bags = {n: new_bag() for n in names}
        for m in held:
            data = MapData(cache, local, m)
            if data.native is None:
                raise TS.Refusal("b0-decomp needs the local native tile stack (tiles_1x_local)")
            traced = {n: {} for n in names}
            for tile in data.queue(limit, True)[2]:
                prob = U.predict_tile_probabilities(model, np.asarray(data.native[data.index(tile)], np.float32),
                                                    device=device, batch_size=args.batch_size, normalize=False)
                for n, contours in b0_tracers(prob).items():
                    traced[n][tile] = contours
                tick(f"S11 fold {k} on {m} ({len(traced[names[0]])} tiles)")
            for n in names:
                add_to_bag(fold_bags[n], data, traced[n], limit, True)
        for n in names:
            for key in bags[n]:
                bags[n][key] += fold_bags[n][key]
        scored = {n: score_autonomous_arm(fold_bags[n], media) for n in names}
        per_fold.append({"fold": k, "eval": held, "arm": payload.get("arm", "S11"),
                         "checkpoint_fit": roles["fit"], "checkpoint_early_stop": roles["early_stop"],
                         "checkpoint_epoch": payload.get("epoch"), "crop_val_bf1_5px": payload.get("val_bf1_5px"),
                         "checkpoint_sha256": base.sha256_file(path), "tracers": scored,
                         "decomposition": decomposition_row(payload.get("val_bf1_5px"), scored["single_path"])})
        tick(f"S11 fold {k} done", force=True)
    pooled = {n: score_autonomous_arm(bags[n], media) for n in names}
    crop = [f["crop_val_bf1_5px"] for f in per_fold if f["crop_val_bf1_5px"] is not None]
    return {"schema": "tb_1_19_v11_b0_decomp_v1", "label": TAG, "split": "tune eval SearchMaps, out-of-fold",
            "folds": folds, "eval_maps": sorted({m for f in per_fold for m in f["eval"]}),
            "reference_kind": REFERENCE_KIND, "tracers": pooled, "per_fold": per_fold,
            "decomposition_status": B0_DECOMPOSITION_STATUS, "decomposition_disclaimer": B0_DECOMPOSITION_DISCLAIMER,
            "non_identical_predictions_note": B0_DECOMPOSITION_DISCLAIMER,
            "decomposition": decomposition_row(float(np.mean(crop)) if crop else None, pooled["single_path"]),
            "tracer_comparison": {n: {k: pooled[n]["pooled"][k] for k in (
                "BF1_5px", "precision_5px", "recall_5px", "coverage", "n_false_positive_points", "n_polylines",
                "border_closures")} for n in names},
            "note": "all tracers read the same S11 probability maps; crop_val_bf1_5px is the crop-level early-stop "
                    "value stored in the checkpoint (mean over folds in the pooled row)",
            "max_tiles_per_map": limit, "smoke": limit is not None, "wall_s": round(time.time() - t0, 1)}


def decomposition_row(crop_bf1, scored: dict) -> dict:
    pooled, by_media = scored["pooled"], scored["by_media"]
    return {"crop_val_bf1_5px": crop_bf1, "full_tile_matched_only_bf1": pooled["matched_only"]["BF1_5px"],
            "full_tile_official_bf1": pooled["BF1_5px"], "n_false_positive_points": pooled["n_false_positive_points"],
            "mopsglu_bf1": (by_media.get(V.MOPS_MEDIA) or {}).get("BF1_5px"),
            "r2a_bf1": (by_media.get("r2a") or {}).get("BF1_5px")}


# ====================================================================== --step b2-s0r (CPU, forkserver workers)


def init_s0r_worker(data_root, maps):
    global INDEX
    assert isolation.current_mode() == "TUNE_ONLY" and isolation.is_locked()
    INDEX = G.TuneIndex(data_root, maps=maps)


def s0r_tile_task(key) -> list:
    """Coupled DP over every contiguous eligible run (>= 24 rows) of each cell of one tile. One record per cell:
    per variant and membrane the snapped rows on the eligible rows (NaN where no run covers a row)."""
    m, tile = key
    image = np.asarray(INDEX.load_tile(m, tile)[1], dtype=np.float32)
    points, owner = G.annotated_points(INDEX, m, tile)
    out = []
    for cell in G.build_cells(INDEX, m, tile):
        eligible = G.row_partition(INDEX, cell, points, owner)["REST"] & ~G.duplicate_rows(INDEX, cell)
        n = len(cell)
        pred = {v: {mem: np.full((n, 2), np.nan) for mem in MEMBRANES} for v in ("full_run", "offset_le_6")}
        sep = {v: np.full(n, np.nan) for v in pred}
        spans = G.runs(eligible, S0R_MIN_RUN)
        stack = G.lwo_crop_stack(image, cell.xy, cell.normal, cell.im_offset, extra_margin=S0R_SEARCH) if spans \
            else None
        failed = 0
        for a, b in spans:
            rows = np.arange(a, b)
            prior = np.maximum(-cell.im_offset[rows], 0.5)
            try:
                dp = G.dp_cut_ribbon(np.asarray(stack.om[rows], np.float64), None, search_half=S0R_SEARCH,
                                     partner=np.asarray(stack.im[rows], np.float64), separation=prior,
                                     min_separation=3.0)
            except (ValueError, FloatingPointError):
                failed += 1
                continue
            if dp.quality["dp_failed"]:
                failed += 1
                continue
            moved = {"OM": (cell.xy[rows] + dp.offset[:, None] * cell.normal[rows], dp.offset),
                     "IM": (cell.xy[rows] + (cell.im_offset[rows] + dp.partner_offset)[:, None] * cell.normal[rows],
                            dp.partner_offset)}
            distance = prior + dp.offset - dp.partner_offset
            ok = {mem: np.abs(moved[mem][1]) <= S0R_FILTER_PX for mem in MEMBRANES}
            for mem in MEMBRANES:
                pred["full_run"][mem][rows] = moved[mem][0]
                pred["offset_le_6"][mem][rows[ok[mem]]] = moved[mem][0][ok[mem]]
            sep["full_run"][rows] = distance
            sep["offset_le_6"][rows[ok["OM"] & ok["IM"]]] = distance[ok["OM"] & ok["IM"]]
        out.append({"map": m, "cell": cell.cell_id, "eligible_rows": int(eligible.sum()), "runs": len(spans),
                    "runs_failed": failed, "rows_in_runs": int(sum(b - a for a, b in spans)),
                    "ref": {"OM": cell.xy[eligible], "IM": cell.im_xy[eligible]},
                    "pred": {v: {mem: pred[v][mem][eligible] for mem in MEMBRANES} for v in pred},
                    "sep": {v: sep[v][eligible] for v in sep}})
    return out


def s0r_metrics(cells, variant, maps=None) -> dict:
    out = {}
    for name, members in STRATA:
        curves = [{"pred_xy": c["pred"][variant][mem], "ref_xy": c["ref"][mem], "separation_px": c["sep"][variant]}
                  for c in cells if maps is None or c["map"] in maps for mem in members if len(c["ref"][mem])]
        out[name] = M.compute_s0_boundary_metrics(curves, reference_kind="prior_contour_eligible_rows")
    return out


def b2_s0r(args, data_root: Path) -> dict:
    maps, t0 = sorted(S.TUNE_IDS), time.time()
    index = G.TuneIndex(data_root, maps=maps)
    index.assert_tune_only()
    keys = [key for m in maps for key in sorted(k for k in index.annotations if k[0] == m)[:args.max_tiles_per_map]]
    cells = []
    with mp.get_context("forkserver").Pool(args.workers, init_s0r_worker, (str(data_root), maps)) as pool:
        for i, part in enumerate(pool.imap_unordered(s0r_tile_task, keys, chunksize=1)):
            cells += part
            tick(f"S0-R tiles {i + 1}/{len(keys)}")
    cells.sort(key=lambda c: (c["map"], c["cell"]))
    eval_maps = sorted({m for k in (0, 1) for m in S.tune_fold(k)["eval"]})
    scopes = {"all_tune_maps": None, "fold_0_1_eval_maps": set(eval_maps)}
    variants = {v: {scope: s0r_metrics(cells, v, ms) for scope, ms in scopes.items()}
                for v in ("full_run", "offset_le_6")}
    return {"schema": "tb_1_19_v11_b2_s0r_v1", "label": TAG, "arm": "S0-R", "arm_type": S0R_ARM_TYPE, "note": S0R_NOTE,
            "split": "tune SearchMaps (all ten, and the fold 0-1 eval subset)",
            "definition": "coupled dp_cut_ribbon (search +/- 8 px, min separation 3 px) over every contiguous run of "
                          "at least 24 eligible rows; full_run keeps every solved row, offset_le_6 keeps a row "
                          "only when its DP offset is within 6 px of the prior",
            "reference_caveat": "the reference is the annotated prior contour, so BF1 and displacement measure "
                                "agreement with the annotation and are bounded by the DP search range",
            "maps": maps, "fold_0_1_eval_maps": eval_maps, "variants": variants,
            "baseline_S0": {scope: s0_baseline(args, eval_maps if ms else maps) for scope, ms in scopes.items()},
            "counts": {"tiles": len(keys), "cells": len(cells), "runs": sum(c["runs"] for c in cells),
                       "runs_failed": sum(c["runs_failed"] for c in cells),
                       "eligible_rows": sum(c["eligible_rows"] for c in cells),
                       "rows_in_runs": sum(c["rows_in_runs"] for c in cells)},
            "max_tiles_per_map": args.max_tiles_per_map, "smoke": args.max_tiles_per_map is not None,
            "gpu_h": 0, "wall_s": round(time.time() - t0, 1)}


# ====================================================================== notes


def fmt(value, digits: int = 3) -> str:
    return "n/a" if value is None or (isinstance(value, float) and not math.isfinite(value)) else (
        f"{value:.{digits}f}" if isinstance(value, float) else str(value))


def b1_note_lines(summary: dict) -> list:
    """The ``train-b1`` part of the notes: roles, receipts, per-fold provenance, official and strict point-wise
    tables of both arms, the per-SearchMap table, both gates and the autonomous morphometry."""
    gate = summary["promotion_gate_5fold"]
    lines = [f"- Training roles: `train_roles_used = \"{summary['train_roles_used']}\"`. The conformal "
             "calibration role is unused once G1a is retired, so its two SearchMaps join the fit SearchMaps. "
             "The `early_stop` SearchMap and the two `eval` SearchMaps of a fold are never trained on.",
             f"- Caveat: {summary['train_roles_caveat']}.",
             f"- Selection: {summary['selection_protocol']}.",
             f"- Grid (frozen before Phase 2): `t_int` {summary['threshold_grid']['t_int']}, `t_bnd` "
             f"{summary['threshold_grid']['t_bnd']} (0.40 is its upper edge), `min_path_score` fixed to `None`.",
             f"- Metric: {summary['metric']}; reference kind `{summary['reference_kind']}`.",
             f"- Strict point-wise metric: {summary['strict_pointwise_metric']}.",
             f"- Receipts: frozen split `{summary.get('split_1_19_v2')}` SHA-256 "
             f"`{summary.get('split_1_19_v2_sha256')}`; cache allowlist manifest SHA-256 "
             f"`{summary.get('allowlist_manifest_sha256')}`.",
             f"- Folds reused without training: {summary['folds_reused'] or 'none'}. Folds trained in this run: "
             f"{summary['folds_retrained'] or 'none'}.", "",
             "## Folds", "",
             "| fold | eval SearchMaps | weights | epoch | early-stop BF1 | t_int | t_bnd | checkpoint SHA-256 |",
             "|---|---|---|---|---|---|---|---|"]
    for f in summary["per_fold"]:
        lines.append(f"| {f['fold']} | {', '.join(f['roles']['eval'])} | "
                     f"{'reused, 0 epochs' if f['reused_checkpoint'] else 'trained'} | {fmt(f.get('best_epoch'))} | "
                     f"{fmt(f.get('best_early_stop_score'))} | {fmt(f['selected']['t_int'], 2)} | "
                     f"{fmt(f['selected']['t_bnd'], 2)} | `{str(f['checkpoint_sha256'])[:16]}` |")
    lines += ["", "## Official scorer (pooled out-of-fold)", "",
              "| arm | BF1@5px | precision@5px | recall@5px | matched-only BF1 | coverage | median disp (px) | "
              "ordering error | border closures | paired BF1 | B-R1 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, arm in summary["arms"].items():
        role = "primary" if name == summary["primary_arm"] else "ablation"
        if "pooled" not in arm:
            lines.append(f"| `{name}` ({role}) | not run: {arm['reason']} | | | | | | | | | not run |")
            continue
        q = arm["pooled"]
        lines.append(f"| `{name}` ({role}) | {fmt(q['BF1_5px'])} | {fmt(q['precision_5px'])} | "
                     f"{fmt(q['recall_5px'])} | {fmt(q['matched_only']['BF1_5px'])} | {fmt(q['coverage'])} | "
                     f"{fmt(q['median_disp_px'], 2)} | {fmt(q['ordering_error'], 4)} | {q['border_closures']} | "
                     f"{fmt(q['paired_bf1_5px'])} | "
                     f"{'pass' if summary['kill_gate_B_R1'][name]['passed'] else 'fail'} |")
    s0 = summary["baseline_S0"]
    if s0.get("strata"):
        q = s0["strata"]["pooled"]
        lines.append(f"| `S0` (annotation-conditioned baseline) | {fmt(q['BF1_5px'])} | {fmt(q['precision_5px'])} "
                     f"| {fmt(q['recall_5px'])} | | {fmt(q['coverage'])} | {fmt(q['median_disp_px'], 2)} | "
                     f"{fmt(q['ordering_error'], 4)} | {q['border_closures']} | | |")
    else:
        lines.append("| `S0` baseline | no pooled value for exactly these SearchMaps (see `baseline_S0.per_map`) "
                     "| | | | | | | | | |")
    lines += ["", "Kill gate B-R1: BF1@5px >= 0.69, precision@5px >= 0.80, zero border closures, ordering "
              "error <= 0.02 (all on the pooled stratum, false positives counted).", "",
              "## Supplementary strict point-wise scorer (pooled out-of-fold, enters no gate)", "",
              "| arm | stratum | strict precision@5px | strict recall@5px | strict BF1@5px | hit_p / n_pred_ver | "
              "hit_r / n_ref | official BF1@5px | official precision@5px |", "|---|---|---|---|---|---|---|---|---|"]
    for name, arm in summary["arms"].items():
        for stratum in ("pooled", "OM", "IM"):
            q = arm.get(stratum)
            if isinstance(q, dict) and "strict_pointwise_bf1_5px" in q:
                lines.append(f"| `{name}` | {stratum} | {fmt(q['strict_pointwise_precision_5px'])} | "
                             f"{fmt(q['strict_pointwise_recall_5px'])} | {fmt(q['strict_pointwise_bf1_5px'])} | "
                             f"{q['strict_hit_p']} / {q['strict_n_pred_ver']} | {q['strict_hit_r']} / "
                             f"{q['strict_n_ref']} | {fmt(q['BF1_5px'])} | {fmt(q['precision_5px'])} |")
    lines += ["", "## Per SearchMap and per medium", "",
              "| arm | SearchMap or medium | official BF1@5px | coverage | strict precision@5px | strict BF1@5px |",
              "|---|---|---|---|---|---|"]
    for name, arm in summary["arms"].items():
        for group in ("per_map", "by_media"):
            for key, q in (arm.get(group) or {}).items():
                lines.append(f"| `{name}` | {key} | {fmt(q.get('BF1_5px'))} | {fmt(q.get('coverage'))} | "
                             f"{fmt(q.get('strict_pointwise_precision_5px'))} | "
                             f"{fmt(q.get('strict_pointwise_bf1_5px'))} |")
    lines += ["", f"## 5-fold promotion gate (`{gate['primary_arm']}`, official scorer)", "",
              f"- Status: `{gate['status']}`; passed: {gate['passed']}; complete 5-fold design: "
              f"{gate['complete_5fold']}.", ""]
    if gate.get("checks"):
        values = gate["values"]
        shown = {"official_bf1_5px>=0.75": values["BF1_5px"], "coverage>=0.70": values["coverage"],
                 "median_disp_px<=5.0": values["median_disp_px"], "ordering_error<=0.02": values["ordering_error"],
                 "border_closures==0": values["border_closures"],
                 "bf1_minus_matched_S0>=0.03": values["bf1_minus_matched_S0"],
                 "min_per_map_bf1_5px>=0.60": values["min_per_map_BF1_5px"]}
        other = (gate["ablation"].get(summary["ablation_arm"]) or {}).get("checks") or {}
        lines += [f"| check | value | `{gate['primary_arm']}` | `{summary['ablation_arm']}` (ablation) |",
                  "|---|---|---|---|"]
        lines += [f"| `{key}` | {fmt(shown[key], 4)} | {'met' if met else 'not met'} | "
                  f"{'met' if other.get(key) else 'not met'} |" for key, met in gate["checks"].items()]
        lines += ["", f"Matched `S0` BF1@5px: {fmt(values['matched_S0_BF1_5px'])} "
                  f"({values['matched_S0_source'] or 'no pooled S0 value for exactly these SearchMaps'}). "
                  "On fewer than five folds the checks are provisional and nothing is promoted."]
    morph, files = summary["autonomous_morphometry"], summary["autonomous_contours"]
    lines += ["", "## Per-tile contours and autonomous morphometry", "",
              f"- `{files['file']}`: written {files['written']}, {fmt(files['bytes'])} bytes (limit "
              f"{files['limit_bytes']}), {files['n_tiles']} tiles, coordinates rounded to "
              f"{fmt(files['coordinate_quantum_px'])} px; index `{files['index']}`.",
              f"- `{morph['file']}`: status `{morph['status']}`. The measurement reads the native tile and the "
              "Stage-2 contours only (frozen `M23` fringe-centre method); no annotation enters it."]
    pooled = morph.get("pooled")
    if pooled:
        den = pooled["denominators"]
        lines += [f"- Denominators: {den['n_tiles']} tiles, {den['n_runs']} Stage-2 runs "
                  f"({den['n_runs_measured']} measured), {den['n_valid_rows']} valid of {den['n_rows']} rows, "
                  f"{den['n_segments_valid']} valid of {den['n_segments_possible']} segments. Abstention: tiles "
                  f"{fmt(den['tile_abstention_rate'])}, runs {fmt(den['run_abstention_rate'])}, rows "
                  f"{fmt(den['row_abstention_rate'])}, segments {fmt(den['segment_abstention_rate'])}.", "",
                  "| quantity (per 96-row segment) | median | IQR | P10 | P90 | segments | SearchMaps |",
                  "|---|---|---|---|---|---|---|"]
        for key, d in pooled["segments"].items():
            digits = 2 if key.startswith("d_peri") else 3 if key == "H_d" else 5
            lines.append(f"| `{key}` | {fmt(d['median'], digits)} | {fmt(d['IQR'], digits)} | "
                         f"{fmt(d['P10'], digits)} | {fmt(d['P90'], digits)} | {d['n_segments']} | {d['n_maps']} |")
        rows = (morph.get("comparison_S0_M23") or {}).get("rows")
        if rows:
            lines += ["", "| quantity (median over runs / cells) | autonomous | `S0` `M23` | difference |",
                      "|---|---|---|---|"]
            lines += [f"| `{key}` | {fmt(r['autonomous'], 5)} | {fmt(r['S0_M23'], 5)} | {fmt(r['difference'], 5)} |"
                      for key, r in rows.items()]
            lines += ["", f"{morph['comparison_S0_M23']['note']}."]
    lines.append("")
    return lines


def render_notes(step: str, summary: dict, record: dict) -> str:
    lines = [f"# 1.19 v1.1.0 geometry: `{step}`", "",
             f"- Label: `{TAG}`. Split: {summary.get('split', 'tune SearchMaps')}.",
             f"- Command: `{record['command']}`",
             f"- Smoke run: {summary.get('smoke')}. Wall time: {fmt(summary.get('wall_s'), 1)} s.", ""]
    if step == "train-b1":
        lines += b1_note_lines(summary)
    elif step == "b0-decomp":
        d = summary["decomposition"]
        lines += ["| quantity | value |", "|---|---|"] + [f"| `{k}` | {fmt(v)} |" for k, v in d.items()]
        lines += ["", "| tracer | BF1@5px | precision@5px | recall@5px | false-positive points | polylines |",
                  "|---|---|---|---|---|---|"]
        lines += [f"| `{n}` | {fmt(v['BF1_5px'])} | {fmt(v['precision_5px'])} | {fmt(v['recall_5px'])} | "
                  f"{v['n_false_positive_points']} | {v['n_polylines']} |"
                  for n, v in summary["tracer_comparison"].items()]
        lines += ["", f"- {summary['note']}.",
                  f"- Decomposition status: `{summary['decomposition_status']}`. {summary['decomposition_disclaimer']}",
                  ""]
    elif step == "b2-s0r":
        lines += [f"- Arm type: `{summary['arm_type']}`. {summary['note']}", f"- {summary['reference_caveat']}.", "",
                  "| variant | scope | BF1@5px | coverage | median disp (px) | ordering error |", "|---|---|---|---|---|---|"]
        for v, scopes in summary["variants"].items():
            for scope, strata in scopes.items():
                p = strata["pooled"]
                lines.append(f"| `{v}` | {scope} | {fmt(p['BF1_5px'])} | {fmt(p['coverage'])} | "
                             f"{fmt(p['median_disp_px'], 2)} | {fmt(p['ordering_error'], 4)} |")
        for scope, s0 in summary["baseline_S0"].items():
            p = (s0.get("strata") or {}).get("pooled")
            lines.append(f"| `S0` (baseline, packed blocks) | {scope} | {fmt(p['BF1_5px'])} | {fmt(p['coverage'])} | "
                         f"{fmt(p['median_disp_px'], 2)} | {fmt(p['ordering_error'], 4)} |" if p else
                         f"| `S0` (baseline) | {scope} | not available | | | |")
        lines += ["", "The `S0` rows are read from the stored summary of the full ten-map run; a smoke run of this "
                  "step covers fewer tiles, so compare only full runs.", ""]
    lines += ["## Limits", "",
              "- Tune SearchMaps only; no locked or sealed SearchMap is read. Values are selection-biased.",
              "- The reference is the annotated prior contour on eligible rows, so the scores measure agreement with "
              "the annotation.", ""]
    return "\n".join(lines)


# ====================================================================== CLI


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--step", choices=STEPS, required=True)
    ap.add_argument("--data-root", default="data/challenges_2026/1.19")
    ap.add_argument("--cache-dir", default="/tmp/tb_1_19_v11_cache",
                    help="holds cache_4x_v11/, tiles_1x_local/ and the packed archive")
    ap.add_argument("--out", help="a new (or empty) results folder (every step except build-cache)")
    ap.add_argument("--workers", type=int, help="CPU worker processes (default 8, at most 24)")
    ap.add_argument("--seed", type=int, default=119)
    ap.add_argument("--folds", help="comma-separated folds (default 0,1)")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--samples-per-epoch", type=int, help="crop draws per epoch (default 6 per training tile)")
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--eval-from", type=int, default=15)
    ap.add_argument("--tta", type=int, choices=(1, 4, 8), default=4)
    ap.add_argument("--time-budget-min", type=float, help="soft wall-time budget of train-b1")
    ap.add_argument("--max-tiles-per-map", type=int, help="smoke runs: first N annotated tiles of each SearchMap")
    ap.add_argument("--allow-cpu", action="store_true", help="smoke runs without CUDA")
    ap.add_argument("--checkpoint-dir", default="runs/1_19_v11/checkpoints",
                    help="train-b1 writes b1_fold_<k>.pt here (kept out of the results folder); an existing "
                         "checkpoint is never overwritten")
    ap.add_argument("--reuse-checkpoints", default=None, metavar="DIR",
                    help="train-b1: the folds of --reuse-folds are not trained; b1_fold_<k>.pt of each must exist "
                         "in DIR (else the run is refused), is verified against its fold roles, loaded read-only "
                         "and re-evaluated with zero training epochs; DIR is never written")
    ap.add_argument("--reuse-folds", default=None, metavar="FOLDS",
                    help="train-b1 with --reuse-checkpoints: comma-separated folds that must be reused (default: "
                         "folds 0 and 1 where requested); every other fold is trained")
    ap.add_argument("--s11-ckpt-dir", default=os.environ.get("MIC_S11_CKPT_DIR", "runs/1_19_rd/checkpoints/S11"))
    ap.add_argument("--s0-summary", default="bench/results/2026-12-16-1-19-rd-m3-morph-v2/m3_morph_summary.json")
    args = ap.parse_args(argv)
    args.workers = 8 if args.workers is None else args.workers
    if not 1 <= args.workers <= TS.MAX_WORKERS:
        print(f"REFUSED: --workers must be within 1..{TS.MAX_WORKERS} (CPU cap)", file=sys.stderr)
        return 2
    building = args.step == "build-cache"
    root = TS.repo_path(args.cache_dir)
    target = root if building else TS.repo_path(args.out or "")
    reason = "--out is required" if not (building or args.out) else base.out_dir_refusal(target)
    if reason is None and min(args.epochs, args.batch_size, args.max_tiles_per_map or 1, args.eval_every) < 1:
        reason = "--epochs, --batch-size, --eval-every and --max-tiles-per-map must be positive"
    if reason:
        print(f"REFUSED: {target} cannot be used, {reason}; pass a new folder", file=sys.stderr)
        return 2
    t0 = time.time()
    data_root = TS.repo_path(args.data_root).resolve()
    selftest = base.firewall_selftest(data_root)
    if not selftest["all_denied"]:
        print(f"REFUSED: firewall self-test failed: {selftest['probes']}", file=sys.stderr)
        return 2
    argv_used = public_argv(list(sys.argv[1:] if argv is None else argv))
    record = {"argv": argv_used, "command": "python scripts/tb_1_19_v11_geometry.py " + " ".join(argv_used),
              "git_head": base.git("rev-parse", "HEAD"), "seed": args.seed, "workers": args.workers,
              "threads_per_worker": 1, "firewall_selftest": selftest, "stage": f"v11_geometry:{args.step}",
              "label": TAG, "code_sha256": {n: base.sha256_file(REPO / n) for n in PROVENANCE_FILES}}
    try:
        if building:
            manifest = build_cache(args, root, data_root, record)
            head = {k: manifest[k] for k in ("eligible_rows_total", "tiles_annotated_total",
                                             "tiles_with_incomplete_cell", "forbidden_maps")}
            head["tar"] = {k: manifest["tar"][k] for k in ("bytes", "under_limit", "members",
                                                          "members_outside_allowlist", "native_tiles_in_tar")}
            print(json.dumps(base.clean(head)))
            tar = manifest["tar"]
            bad = (manifest["forbidden_maps"] or tar["members_outside_allowlist"] or tar["native_tiles_in_tar"]
                   or not tar["under_limit"] or not tar["members_match_manifest"])
            return 1 if bad else 0
        device, status = (None, "CPU_ONLY_STEP") if args.step == "b2-s0r" else TS.resolve_device(args.allow_cpu)
        if device is None and args.step != "b2-s0r":
            raise TS.Refusal(f"STATUS: {status}")
        if args.step != "b2-s0r":
            early = load_manifest(root / CACHE_SUBDIR, verify_hashes=False)     # cheap early refusal
            record.update(cache_receipts(root / CACHE_SUBDIR, early["maps"]))
        if args.step == "train-b1":
            wanted, ckpt_dir = parse_folds(args.folds, (0, 1)), TS.repo_path(args.checkpoint_dir)
            plan = reuse_plan(TS.repo_path(args.reuse_checkpoints) if args.reuse_checkpoints else None, ckpt_dir,
                              wanted, args.reuse_folds)
            reason = checkpoint_refusal(ckpt_dir, [k for k in wanted if k not in plan])
            if reason:
                raise TS.Refusal(reason)
        elif args.step == "b2-s0r" and not data_root.is_dir():
            raise TS.Refusal("--data-root is not a folder")
        target.mkdir(parents=True, exist_ok=True)
        if args.step == "train-b1":
            summary, name = train_b1(args, root, target, device), "b1_summary.json"
            head = {"kill_gate_B_R1": {k: v["passed"] for k, v in summary["kill_gate_B_R1"].items()},
                    "arms": {k: ({x: v["pooled"][x] for x in ("BF1_5px", "precision_5px", "recall_5px",
                                                             "ordering_error", "border_closures")}
                                 if "pooled" in v else v["status"]) for k, v in summary["arms"].items()},
                    "train_roles_used": summary["train_roles_used"], "smoke": summary["smoke"],
                    "strict_pointwise": {k: ({x: v["pooled"].get(x) for x in (
                        "strict_pointwise_precision_5px", "strict_pointwise_recall_5px", "strict_pointwise_bf1_5px")}
                        if "pooled" in v else v["status"]) for k, v in summary["arms"].items()},
                    "promotion_gate_5fold": {k: summary["promotion_gate_5fold"][k]
                                             for k in ("status", "passed", "complete_5fold")},
                    "folds_reused": summary["folds_reused"], "folds_retrained": summary["folds_retrained"],
                    "autonomous_contours_under_limit": summary["autonomous_contours"]["under_limit"]}
            record.update({k: summary[k] for k in RECEIPT_KEYS if k in summary})
            record["checkpoints_sha256"] = {f"fold_{f['fold']}": {
                "sha256": f["checkpoint_sha256"], "path": f["checkpoint"], "reused_checkpoint": f["reused_checkpoint"]}
                for f in summary["per_fold"]}
        elif args.step == "b0-decomp":
            summary, name = b0_decomp(args, root, device), "b0_decomp_summary.json"
            head = {"decomposition": summary["decomposition"], "tracer_comparison": summary["tracer_comparison"]}
        else:
            summary, name = b2_s0r(args, data_root), "b2_s0r_summary.json"
            head = {"arm_type": summary["arm_type"], "bf1_5px": {
                v: {scope: strata["pooled"]["BF1_5px"] for scope, strata in scopes.items()}
                for v, scopes in summary["variants"].items()}}
    except TS.Refusal as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    on_gpu = device == "cuda"
    summary["gpu_h"] = (time.time() - t0) / 3600.0 if on_gpu else 0
    summary["device"] = device or "cpu"
    base.write_json(target / name, summary)
    record.update(device=device or "cpu", device_status=status, wall_s=round(time.time() - t0, 1),
                  gpu_h=summary["gpu_h"], gpu_ledger="not written by this script; book gpu_h separately",
                  code_git_status=(base.git("status", "--porcelain", "--", *PROVENANCE_FILES) or "").splitlines())
    (target / "NOTES.md").write_text(render_notes(args.step, base.clean(summary), record), encoding="utf-8")
    produced = sorted(p for p in target.rglob("*") if p.is_file())
    text_files = [p for p in produced if p.suffix in (".json", ".md")]
    record["banned_term_hits"] = base.banned_hits(text_files)
    record["outputs_sha256"] = {str(p.relative_to(target)): base.sha256_file(p) for p in produced}
    base.write_json(target / "run_record.json", record)
    record["internal_token_hits"] = internal_token_hits(text_files + [target / "run_record.json"])
    base.write_json(target / "run_record.json", record)
    print(json.dumps(base.clean(dict(head, banned_term_hits=record["banned_term_hits"],
                                     internal_token_hits=record["internal_token_hits"]))))
    failed = record["banned_term_hits"] or record["internal_token_hits"]
    if failed:
        print("FAILED: banned wording or internal identifiers in the outputs", file=sys.stderr)
    oversize = args.step == "train-b1" and not summary["autonomous_contours"]["under_limit"]
    if oversize:
        print("FAILED: autonomous_contours.npz does not fit under 10 MiB and was not kept", file=sys.stderr)
    return 1 if failed or oversize else 0


if __name__ == "__main__":
    sys.exit(main())
