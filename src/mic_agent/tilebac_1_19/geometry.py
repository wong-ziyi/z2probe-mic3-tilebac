# Copyright (c) 2026 Okayama University
# SPDX-License-Identifier: MIT
"""RD19-M1 geometry: tune-only index, native MRC reader, cell contours, LWO ribbons and the cut DP snapper.

Coordinates. A native tile is ``image[y, x]`` with ``x`` the column (fast MRC axis) and ``y`` the row, origin at the
top-left pixel centre, exactly as stored in the MRC file (no flip). Annotation vertices ``(x, y)`` use the same frame.
A contour is a list of ``(x, y)`` points at unit arc-length spacing (``s`` = row index of a ribbon). The transverse
coordinate ``u`` runs along the outward normal of the outer-membrane (OM) prior: ``u > 0`` points away from the cell.
The inner membrane (IM) prior of a cell is sampled along the same normals at ``u = im_offset(s) < 0``.

Partition lock. ``TuneIndex`` parses the shared index files (which also hold rows of locked SearchMaps) and retains a
row only if its SearchMap is in ``TUNE_IDS`` and its ``dev_fold`` (where present) is 0 or 1; every container is
asserted free of locked and sealed IDs after loading. The MRC reader refuses any path that the installed firewall mode
denies, and behaves as ``TUNE_ONLY`` when no firewall is installed (fail closed).

Leave-window-out (LWO). For a test window ``W`` of rows and the margin ``b = 24``, ``H = W (+) b``.
``dp_cut_ribbon`` never reads a pixel of ``H``: the path is solved on the rows outside ``H`` only and joined by a
straight line across ``H``, so a change of any pixel in ``W`` leaves the path, and every row of the rectified ribbon
outside ``H``, bit-identical.
"""

from __future__ import annotations

import csv
import json
import math
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.ndimage import correlate1d, distance_transform_edt, gaussian_filter, gaussian_filter1d, map_coordinates
from scipy.spatial import cKDTree

from . import isolation
from .schema import (BLOCK_PX, FLANK_V2, LOCKED_IDS, MARGIN_B_V2, MF02_MAX_NAN, MF02_TOL, PIXEL_NM, QUAD_PX,
                     SEALED_IDS, TILE_PX, TUNE_IDS)

TUNE_DEV_FOLDS = frozenset({0, 1})
INDEX_FILES = {
    "split": "index/split_audit.json",
    "metadata": "index/mrc_metadata_dev.csv",
    "overlaps": "index/tile_overlaps_dev.csv",
    "seams": "aligned/seam_geometry_dev.json",
    "annotations": "annotations/dev_native_annotations.jsonl",
}
MIN_VALID_FRACTION = 1.0 - MF02_TOL        # 0.85: least fraction of fully finite rows in a usable ribbon
MS0_EDGE_PX = FLANK_V2                     # <= 32 px from the outer tile edge (inclusive)
MS2_SEAM_PX = 64                           # <= 64 px from a montage seam midline (inclusive)
MS3_NEIGHBOUR_PX = 20.0                    # <= 20 px from another cell's contour (inclusive)
MS4_MAX_DP_OFFSET_PX = 6                   # a DP path further than this from the prior is geometry-invalid
MIN_CELL_ROWS = 96
IM_SEARCH_OFFSETS = np.arange(-24.0, -2.5, 0.5)
RIDGE_POLARITY = -1                        # membranes are darker than their surroundings in the raw counts


# ====================================================================== tune-only index


def _forbidden_ids() -> frozenset:
    return LOCKED_IDS | SEALED_IDS


@dataclass(frozen=True)
class TileMeta:
    searchmap: str
    tile: str
    acq_order: int
    mrc_rel: str
    nx: int
    ny: int
    mode: int
    nsymbt: int
    pixel_nm: float
    dmin: float
    dmax: float
    dmean: float
    defocus_um: float
    applied_defocus_um: float
    dose_e_per_A2: float
    media: str


class TuneIndex:
    """Tune-only view of the four shared index files and the split audit (no MRC tile is opened here)."""

    def __init__(self, data_root, maps=TUNE_IDS):
        isolation.assert_not_sealed(data_root)
        self.root = Path(data_root)
        self.maps = sorted(maps)
        allowed = frozenset(self.maps)
        if not allowed <= TUNE_IDS or allowed & _forbidden_ids():
            raise PermissionError("TuneIndex loads tune SearchMaps only")
        self.allowed_maps = allowed
        self._load_split()
        self._load_metadata()
        self._load_overlaps()
        self._load_seams()
        self._load_annotations()
        self.assert_tune_only()

    # -------------------------------------------------------------- row filter

    def _keep(self, row) -> bool:
        """True only for a tune row. A tune SearchMap row with a locked ``dev_fold`` is refused outright."""
        if row.get("searchmap_id") not in self.allowed_maps:
            return False
        if "dev_fold" in row and int(row["dev_fold"]) not in TUNE_DEV_FOLDS:
            raise PermissionError("a tune SearchMap row carries a locked dev_fold")
        return True

    def _open(self, key):
        path = self.root / INDEX_FILES[key]
        isolation.assert_not_sealed(path)
        return open(path, "r", encoding="utf-8", newline="")

    # -------------------------------------------------------------- loaders (filter on load)

    def _load_split(self):
        with self._open("split") as handle:
            dev = json.load(handle)["dev_searchmaps"]
        dev = {m: dev[m] for m in self.maps}                    # nothing else is retained
        self.media = {m: str(v["media"]) for m, v in dev.items()}
        self.fold = {m: int(v["dev_fold"]) for m, v in dev.items()}
        if any(f not in TUNE_DEV_FOLDS for f in self.fold.values()):
            raise PermissionError("split audit puts an allowed SearchMap outside dev_fold 0-1")

    def _load_metadata(self):
        self.tiles, self.order, self.defocus_um, self.applied_defocus_um = {}, {}, {}, {}
        with self._open("metadata") as handle:
            for row in csv.DictReader(handle):
                if not self._keep(row):
                    continue
                m = row["searchmap_id"]
                if row["kind"] == "tile":
                    key = (m, row["tile_stem"])
                    self.order[key] = int(row["acq_order_idx"])
                    self.tiles[key] = TileMeta(
                        searchmap=m, tile=row["tile_stem"], acq_order=int(row["acq_order_idx"]),
                        mrc_rel=row["mrc_rel"], nx=int(row["nx"]), ny=int(row["ny"]), mode=int(row["mode"]),
                        nsymbt=int(row["nsymbt"]), pixel_nm=float(row["mrc_pixel_size_nm_x"]),
                        dmin=float(row["dmin"]), dmax=float(row["dmax"]), dmean=float(row["dmean"]),
                        defocus_um=float(row["defocus_um"]), applied_defocus_um=float(row["applied_defocus_um"]),
                        dose_e_per_A2=float(row["dose_e_per_A2"]), media=row["media"])
                elif row["kind"] == "stitched_montage":
                    self.defocus_um[m] = float(row["defocus_um"])
                    self.applied_defocus_um[m] = float(row["applied_defocus_um"])

    def _load_overlaps(self):
        with self._open("overlaps") as handle:
            self.overlap_rows = [row for row in csv.DictReader(handle) if self._keep(row)]

    def _load_seams(self):
        with self._open("seams") as handle:
            seams = json.load(handle)
        self.seams = {m: seams[m]["tiles"] for m in sorted(seams) if m in self.allowed_maps}
        del seams

    def _load_annotations(self):
        self.annotations, self.quads = {}, {}
        with self._open("annotations") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                if not self._keep(row):
                    continue
                key = (row["searchmap_id"], row["tile_stem"])
                quad = tuple(row["quad_rc"])
                if quad in self.quads.setdefault(key, {}):
                    continue
                self.quads[key][quad] = row["source_patch"]
                for item in row["instances"]:
                    self.annotations.setdefault(key, []).append({
                        "ann_id": int(item["ann_id"]), "boundary": item["boundary"], "quad": quad,
                        "xy": np.asarray(item["segmentation_native_xy"][0], dtype=float)})

    # -------------------------------------------------------------- partition assertions

    def loaded_searchmaps(self) -> dict:
        """SearchMap IDs present in each loaded container."""
        blob = json.dumps(self.seams, sort_keys=True) + repr(sorted(map(repr, self.quads.values())))
        return {
            "media": set(self.media), "fold": set(self.fold),
            "tiles": {m for m, _ in self.tiles}, "order": {m for m, _ in self.order},
            "tile_meta": {t.searchmap for t in self.tiles.values()},
            "defocus_um": set(self.defocus_um), "applied_defocus_um": set(self.applied_defocus_um),
            "overlap_rows": {r["searchmap_id"] for r in self.overlap_rows},
            "seams": set(self.seams),
            "annotations": {m for m, _ in self.annotations}, "quads": {m for m, _ in self.quads},
            "ids_named_in_paths_or_seams": (
                {i for i in _forbidden_ids() if i in blob}
                | {i for i in _forbidden_ids() for t in self.tiles.values() if i in t.mrc_rel}),
        }

    def assert_tune_only(self) -> None:
        for name, ids in self.loaded_searchmaps().items():
            if ids & _forbidden_ids() or not ids <= self.allowed_maps:
                raise PermissionError(f"container {name!r} holds a non-tune SearchMap")
        if any(int(r["dev_fold"]) not in TUNE_DEV_FOLDS for r in self.overlap_rows):
            raise PermissionError("an overlap row carries a locked dev_fold")

    # -------------------------------------------------------------- accessors

    def defocus_stratum(self, searchmap) -> str:
        return "-10um" if self.defocus_um[searchmap] <= -7.5 else "-5um"

    def mrc_path(self, searchmap, tile) -> Path:
        """Path of one tune tile. Raises for a SearchMap or tile outside the loaded tune index."""
        if searchmap not in self.allowed_maps or (searchmap, tile) not in self.tiles:
            raise PermissionError("not a tune tile of this index")
        path = self.root / self.tiles[(searchmap, tile)].mrc_rel
        isolation.assert_allowed_path(path, "TUNE_ONLY")
        return path

    def load_tile(self, searchmap, tile, check: bool = True):
        """``(header, image[y, x])`` of one tune tile (memory-mapped, read-only), checked against the index row."""
        meta = self.tiles[(searchmap, tile)] if (searchmap, tile) in self.tiles else None
        path = self.mrc_path(searchmap, tile)
        header, image = read_mrc_plane(path, expect_shape=(meta.ny, meta.nx) if check else None,
                                       expect_pixel_nm=meta.pixel_nm if check else None)
        if check and (header.mode != meta.mode or header.nsymbt != meta.nsymbt):
            raise ValueError("MRC header disagrees with the index row (mode or extended header size)")
        return header, image


# ====================================================================== MRC2014 reader (struct + memmap)

MRC_DTYPES = {0: "i1", 1: "i2", 2: "f4", 6: "u2", 12: "f2"}
MRC_HEADER_BYTES = 1024
_FEI_FIELDS = {"ht_v": 84, "dose_e_per_m2": 92, "alpha_tilt_deg": 100, "x_stage_m": 116, "y_stage_m": 124,
               "z_stage_m": 132, "pixel_size_x_m": 156, "pixel_size_y_m": 164, "defocus_m": 220,
               "applied_defocus_m": 236, "magnification": 289}


@dataclass(frozen=True)
class MrcHeader:
    nx: int
    ny: int
    nz: int
    mode: int
    mx: int
    my: int
    mz: int
    cella: tuple
    map_crs: tuple
    dmin: float
    dmax: float
    dmean: float
    ispg: int
    nsymbt: int
    exttyp: str
    nversion: int
    origin: tuple
    byteorder: str
    data_offset: int
    file_size: int

    @property
    def dtype(self) -> np.dtype:
        return np.dtype(self.byteorder + MRC_DTYPES[self.mode])

    @property
    def pixel_nm(self) -> tuple:
        """``(x, y)`` pixel size in nm from the cell edge lengths (stored in angstrom)."""
        px = self.cella[0] / self.mx / 10.0 if self.mx > 0 else math.nan
        py = self.cella[1] / self.my / 10.0 if self.my > 0 else math.nan
        return (px, py)


def _firewall(path) -> None:
    """Refuse ``path`` under the installed firewall mode; without an installed firewall act as ``TUNE_ONLY``."""
    isolation.assert_allowed_path(path, isolation.current_mode() or "TUNE_ONLY")


def _parse_mrc_header(raw: bytes, file_size: int) -> MrcHeader:
    if len(raw) < MRC_HEADER_BYTES:
        raise ValueError("file is shorter than an MRC header")
    stamp = raw[212]
    order = "<" if stamp == 0x44 else ">" if stamp == 0x11 else None
    if order is None:                                        # unknown stamp: pick the order with a sane header
        order = next((o for o in "<>" if all(0 < v < 1 << 20 for v in struct.unpack(o + "3i", raw[:12]))
                      and struct.unpack(o + "i", raw[12:16])[0] in MRC_DTYPES), None)
        if order is None:
            raise ValueError("not an MRC file (unreadable byte order and dimensions)")
    nx, ny, nz, mode = struct.unpack(order + "4i", raw[0:16])
    mx, my, mz = struct.unpack(order + "3i", raw[28:40])
    cella = struct.unpack(order + "3f", raw[40:52])
    map_crs = struct.unpack(order + "3i", raw[64:76])
    dmin, dmax, dmean = struct.unpack(order + "3f", raw[76:88])
    ispg, nsymbt = struct.unpack(order + "2i", raw[88:96])
    exttyp = raw[104:108].decode("ascii", "replace").strip("\x00 ")
    nversion = struct.unpack(order + "i", raw[108:112])[0]
    origin = struct.unpack(order + "3f", raw[196:208])
    if mode not in MRC_DTYPES:
        raise ValueError(f"unsupported MRC mode {mode}")
    if min(nx, ny, nz) <= 0 or nsymbt < 0:
        raise ValueError("invalid MRC dimensions or extended header size")
    if map_crs != (1, 2, 3):
        raise ValueError(f"unsupported MRC axis order {map_crs}; only columns=x, rows=y, sections=z")
    offset = MRC_HEADER_BYTES + nsymbt
    need = offset + nx * ny * nz * np.dtype(MRC_DTYPES[mode]).itemsize
    if file_size < need:
        raise ValueError("MRC file is truncated")
    return MrcHeader(nx, ny, nz, mode, mx, my, mz, tuple(float(v) for v in cella), tuple(map_crs), float(dmin),
                     float(dmax), float(dmean), ispg, nsymbt, exttyp, nversion, tuple(float(v) for v in origin),
                     order, offset, int(file_size))


def read_mrc_header(path) -> MrcHeader:
    _firewall(path)
    with open(path, "rb") as handle:
        raw = handle.read(MRC_HEADER_BYTES)
        handle.seek(0, 2)
        size = handle.tell()
    return _parse_mrc_header(raw, size)


def read_fei_extended(path, header: MrcHeader = None) -> dict:
    """The few FEI1 / FEI2 extended-header fields used downstream (first image record), or ``{}`` if absent.

    Returned in convenient units: ``ht_kv``, ``dose_e_per_A2``, ``pixel_nm``, ``defocus_um``,
    ``applied_defocus_um``, ``magnification`` plus the stage position in metres.
    """
    header = header or read_mrc_header(path)
    if header.exttyp not in ("FEI1", "FEI2") or header.nsymbt < 297:
        return {}
    _firewall(path)
    with open(path, "rb") as handle:
        handle.seek(MRC_HEADER_BYTES)
        ext = handle.read(297)
    raw = {name: struct.unpack("<d", ext[off:off + 8])[0] for name, off in _FEI_FIELDS.items()}
    if not all(math.isfinite(v) for v in raw.values()):
        return {}
    return {"ht_kv": raw["ht_v"] / 1e3, "dose_e_per_A2": raw["dose_e_per_m2"] / 1e20,
            "pixel_nm": raw["pixel_size_x_m"] * 1e9, "defocus_um": raw["defocus_m"] * 1e6,
            "applied_defocus_um": raw["applied_defocus_m"] * 1e6, "magnification": raw["magnification"],
            "alpha_tilt_deg": raw["alpha_tilt_deg"], "x_stage_m": raw["x_stage_m"], "y_stage_m": raw["y_stage_m"],
            "z_stage_m": raw["z_stage_m"]}


def open_mrc(path):
    """``(header, data)`` with ``data`` a read-only memory map of shape ``(nz, ny, nx)`` in the file's own dtype."""
    header = read_mrc_header(path)
    data = np.memmap(path, dtype=header.dtype, mode="r", offset=header.data_offset,
                     shape=(header.nz, header.ny, header.nx))
    return header, data


def read_mrc_plane(path, z: int = 0, expect_shape=None, expect_pixel_nm=None, pixel_tol: float = 1e-3):
    """``(header, image[y, x])`` of one section, memory-mapped. Optional checks of ``(ny, nx)`` and pixel size."""
    header, data = open_mrc(path)
    if not 0 <= z < header.nz:
        raise IndexError("section index out of range")
    if expect_shape is not None and (header.ny, header.nx) != tuple(expect_shape):
        raise ValueError(f"MRC shape {(header.ny, header.nx)} differs from the expected {tuple(expect_shape)}")
    if expect_pixel_nm is not None:
        px, py = header.pixel_nm
        if not (abs(px - expect_pixel_nm) <= pixel_tol and abs(py - expect_pixel_nm) <= pixel_tol):
            raise ValueError(f"MRC pixel size {(px, py)} nm differs from the expected {expect_pixel_nm} nm")
    return header, data[z]


def read_mrc_crop(path, x0: int, y0: int, x1: int, y1: int, z: int = 0) -> np.ndarray:
    """Float64 copy of ``image[y0:y1, x0:x1]`` (bounds clipped to the tile)."""
    header, image = read_mrc_plane(path, z)
    x0, y0 = max(0, int(x0)), max(0, int(y0))
    x1, y1 = min(header.nx, int(x1)), min(header.ny, int(y1))
    return np.array(image[y0:y1, x0:x1], dtype=np.float64)


# ====================================================================== contour construction (M0-compatible)


def signed_area(xy) -> float:
    x, y = np.asarray(xy, float).T
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _arc_length(points):
    return np.r_[0.0, np.cumsum(np.hypot(*np.diff(points, axis=0).T))]


def resample_closed(xy) -> np.ndarray:
    """Closed ring at unit spacing, positively oriented (first point not repeated)."""
    xy = np.asarray(xy, float)
    if signed_area(xy) < 0:
        xy = xy[::-1]
    ring = np.vstack((xy, xy[0]))
    ring = ring[np.r_[True, np.hypot(*np.diff(ring, axis=0).T) > 1e-9]]
    s = _arc_length(ring)
    n = max(8, int(round(s[-1])))
    at = np.linspace(0, s[-1], n, endpoint=False)
    return np.column_stack([np.interp(at, s, ring[:, k]) for k in range(2)])


def resample_open(xy) -> np.ndarray:
    """Open chain at unit spacing from its first point."""
    xy = np.asarray(xy, float)
    step = np.hypot(*np.diff(xy, axis=0).T)
    s = np.r_[0.0, np.cumsum(step)]
    keep = np.r_[True, step > 1e-9]
    at = np.arange(int(s[-1]) + 1, dtype=float)
    return np.column_stack([np.interp(at, s[keep], xy[keep, k]) for k in range(2)])


def border_flags(xy, quad, margin: float = 4.0):
    """``(outer, inner)`` point flags: within ``margin`` of the tile edge / of an un-stitched quadrant cut."""
    r, c = quad
    x, y = np.asarray(xy, float).T
    near = {"left": x <= c * QUAD_PX + margin, "right": x >= (c + 1) * QUAD_PX - 1 - margin,
            "top": y <= r * QUAD_PX + margin, "bottom": y >= (r + 1) * QUAD_PX - 1 - margin}
    at_tile_edge = {"left": c == 0, "right": c == 1, "top": r == 0, "bottom": r == 1}
    outer, inner = np.zeros(len(x), bool), np.zeros(len(x), bool)
    for side, mask in near.items():
        if at_tile_edge[side]:
            outer |= mask
        else:
            inner |= mask
    return outer, inner


def split_at_cuts(ring, cut):
    """Open chains left after removing the ``cut`` points of a closed ring; ``(chains, still_closed)``."""
    if not cut.any():
        return [ring], True
    start = int(np.flatnonzero(cut)[0])
    ring, cut = np.roll(ring, -start, axis=0), np.roll(cut, -start)
    edges = np.flatnonzero(np.diff(np.r_[False, ~cut, False]))
    return [ring[a:b] for a, b in zip(edges[::2], edges[1::2])], False


def _end_tangent(chain, at_end: bool):
    part = chain[-12:] if at_end else chain[:12]
    d = part[-1] - part[0]
    return d / max(float(np.hypot(*d)), 1e-9)


def _link_distance(a, b, gap, cos_min):
    """Gap from the end of ``a`` to the start of ``b`` if they continue each other, else ``None``."""
    dist = float(np.hypot(*(b[0] - a[-1])))
    if dist > gap or _end_tangent(a, True) @ _end_tangent(b, False) < cos_min:
        return None
    return dist


def join_chains(chains, gap: float = 16.0, angle_deg: float = 35.0):
    """Greedy end-to-start joining of continuous chains; ``([(chain, closed)], number_of_joins)``."""
    chains = [np.asarray(c, float) for c in chains if len(c) >= 12]
    cos_min = math.cos(math.radians(angle_deg))
    joins = 0
    while True:
        best = None
        for i, a in enumerate(chains):
            for j, b in enumerate(chains):
                if i == j:
                    continue
                d = _link_distance(a, b, gap, cos_min)
                if d is not None and (best is None or d < best[0]):
                    best = (d, i, j)
        if best is None:
            break
        _, i, j = best
        merged = np.vstack((chains[i], chains[j]))
        chains = [c for k, c in enumerate(chains) if k not in (i, j)] + [merged]
        joins += 1
    out = []
    for c in chains:
        closed = len(c) > 60 and _link_distance(c, c, gap, cos_min) is not None
        joins += int(closed)
        out.append((c, closed))
    return out, joins


def smooth_curve(xy, closed: bool, sigma: float = 8.0) -> np.ndarray:
    if closed:
        return gaussian_filter1d(xy, sigma, axis=0, mode="wrap")
    trend = np.linspace(0, 1, len(xy))[:, None] * (xy[-1] - xy[0]) + xy[0]
    res = xy - trend
    pad = min(len(xy) - 1, int(4 * sigma))
    ext = np.vstack((-res[pad:0:-1], res, -res[-2:-pad - 2:-1]))        # odd reflection keeps the end points
    return gaussian_filter1d(ext, sigma, axis=0)[pad:pad + len(xy)] + trend


def outward_normals(xy, closed: bool) -> np.ndarray:
    """Unit normals pointing out of a positively oriented contour."""
    tangent = (np.roll(xy, -1, axis=0) - np.roll(xy, 1, axis=0)) if closed else np.gradient(xy, axis=0)
    tangent = tangent / np.maximum(np.hypot(*tangent.T), 1e-9)[:, None]
    return np.column_stack((tangent[:, 1], -tangent[:, 0]))


@dataclass
class Cell:
    """One paired envelope: OM prior ``xy[s]``, outward ``normal[s]`` and the IM prior at ``u = im_offset[s]``."""
    cell_id: str
    searchmap: str
    tile: str
    closed: bool
    xy: np.ndarray
    normal: np.ndarray
    im_offset: np.ndarray
    ann_ids: tuple
    raw_xy: np.ndarray = field(default=None, repr=False)     # joined OM chain before smoothing (unit spacing)

    def __len__(self) -> int:
        return len(self.xy)

    @property
    def im_xy(self) -> np.ndarray:
        return self.xy + self.im_offset[:, None] * self.normal

    def prior_xy(self, membrane: str) -> np.ndarray:
        if membrane not in ("IM", "OM"):
            raise ValueError("membrane must be 'IM' or 'OM'")
        return self.xy if membrane == "OM" else self.im_xy


def build_cells(index: TuneIndex, searchmap, tile, stats=None) -> list:
    """Paired IM / OM cells of one tile: border cutting, 2048-quadrant joining, smoothing and IM pairing."""
    stats = stats if stats is not None else {}

    def count(key, n=1):
        stats[key] = stats.get(key, 0) + int(n)

    whole = {"IM": [], "OM": []}           # (chain, closed, ann_ids)
    pieces = {"IM": [], "OM": []}          # (open chain, ann_id) of polygons cut at a border
    for item in index.annotations.get((searchmap, tile), []):
        ring = resample_closed(item["xy"])
        outer, inner = border_flags(ring, item["quad"])
        cut = outer | inner
        count("polygons")
        count(f"polygons_{item['boundary']}")
        count("outer_border_polygons", outer.any())
        count("inner_border_polygons", inner.any() and not outer.any())
        count("interior_polygons", not cut.any())
        if not cut.any():
            whole[item["boundary"]].append((ring, True, (item["ann_id"],)))
        else:
            pieces[item["boundary"]] += [(c, item["ann_id"]) for c in split_at_cuts(ring, cut)[0]]
    for boundary in ("IM", "OM"):
        merged, joins = join_chains([c for c, _ in pieces[boundary]])
        count("repaired_joins", joins)
        for chain, closed in merged:
            tree = cKDTree(chain)
            ids = tuple(sorted({a for c, a in pieces[boundary]
                                if len(c) >= 12 and tree.query(c[len(c) // 2])[0] < 0.5}))
            count("repaired_polygons", len(ids) if len(ids) > 1 else 0)
            count(f"joined_partner_polygons_{boundary}", len(ids) if len(ids) > 1 else 0)
            whole[boundary].append((chain, closed, ids))
    im_points = [c if closed else resample_open(c) for c, closed, _ in whole["IM"]]
    im_tree = cKDTree(np.vstack(im_points)) if im_points else None
    cells = []
    for number, (chain, closed, ids) in enumerate(sorted(whole["OM"], key=lambda t: t[2])):
        raw = resample_closed(chain) if closed else resample_open(chain)
        if len(raw) < MIN_CELL_ROWS:
            count("chains_dropped_short")
            continue
        xy = smooth_curve(raw, closed)
        xy = resample_closed(xy) if closed else resample_open(xy)
        normal = outward_normals(xy, closed)
        offset = np.full(len(xy), np.nan)
        nearest = np.full(len(xy), 1.5)
        if im_tree is not None:
            for r in IM_SEARCH_OFFSETS:
                d, _ = im_tree.query(xy + r * normal, distance_upper_bound=1.5)
                hit = d < nearest
                offset[hit], nearest[hit] = r, d[hit]
        good = np.isfinite(offset)
        if good.mean() < 0.5:
            count("chains_without_im")
            continue
        s = np.arange(len(xy))
        offset = gaussian_filter1d(np.interp(s, s[good], offset[good]), 8.0, mode="wrap" if closed else "nearest")
        cells.append(Cell(cell_id=f"{tile}_c{'-'.join(map(str, ids))}_{number}", searchmap=searchmap, tile=tile,
                          closed=bool(closed), xy=xy, normal=normal, im_offset=offset, ann_ids=ids, raw_xy=raw))
    return cells


# ====================================================================== measurability partition MS0..MS3


def annotated_points(index: TuneIndex, searchmap, tile):
    """Every annotated ring point away from the borders (every second point) with its annotation id."""
    points, owner = [], []
    for item in index.annotations.get((searchmap, tile), []):
        ring = resample_closed(item["xy"])
        outer, inner = border_flags(ring, item["quad"])
        points.append(ring[~(outer | inner)][::2])
        owner.append(np.full(len(points[-1]), item["ann_id"]))
    if not points:
        return np.zeros((0, 2)), np.zeros(0, int)
    return np.vstack(points), np.concatenate(owner)


def montage_shift(seams, a, b):
    """Translation that maps tile ``b`` coordinates into tile ``a`` from the montage geometry, or ``None``."""
    ab = next((n for n in seams.get(a, []) if n["neighbor_tile"] == b), None)
    ba = next((n for n in seams.get(b, []) if n["neighbor_tile"] == a), None)
    if ab is None or ba is None:
        return None
    return np.array([ab["overlap_x0_native"] - ba["overlap_x0_native"],
                     ab["overlap_y0_native"] - ba["overlap_y0_native"]], float)


def in_overlap(xy, seam) -> np.ndarray:
    xy = np.asarray(xy, float)
    return ((xy[:, 0] > seam["overlap_x0_native"]) & (xy[:, 0] < seam["overlap_x1_native"])
            & (xy[:, 1] > seam["overlap_y0_native"]) & (xy[:, 1] < seam["overlap_y1_native"]))


def seam_distance(xy, seam) -> np.ndarray:
    xy = np.asarray(xy, float)
    vertical = (seam["overlap_x1_native"] - seam["overlap_x0_native"]
                < seam["overlap_y1_native"] - seam["overlap_y0_native"])
    return np.abs(xy[:, 0] - seam["seam_mid_x_native"]) if vertical else np.abs(xy[:, 1] - seam["seam_mid_y_native"])


def runs(mask, minimum: int = 1) -> list:
    """``(start, stop)`` of every contiguous True run of at least ``minimum`` rows."""
    edge = np.flatnonzero(np.diff(np.r_[False, np.asarray(mask, bool), False]))
    return [(int(a), int(b)) for a, b in zip(edge[::2], edge[1::2]) if b - a >= minimum]


def circular_runs(mask) -> list:
    """``(start, length)`` of every True run of a closed ring (a run may wrap past the last row)."""
    mask = np.asarray(mask, bool)
    n = len(mask)
    if mask.all():
        return [(0, n)]
    if not mask.any():
        return []
    first_false = int(np.flatnonzero(~mask)[0])
    return [((a + first_false) % n, b - a) for a, b in runs(np.roll(mask, -first_false))]


def blocks_in_run(length: int, block: int = BLOCK_PX, flank: int = FLANK_V2) -> tuple:
    """(packed, strict) count of non-overlapping blocks in one run: packed shares one flank at each run end,
    ``(n - 2F) // 192``; strict gives every block both of its own flanks, ``n // (192 + 2F)``."""
    return int(max(0, (length - 2 * flank) // block)), int(length // (block + 2 * flank))


def ms0_edge_mask(xy, edge_px: float = MS0_EDGE_PX) -> np.ndarray:
    x, y = np.asarray(xy, float).T
    hi = TILE_PX - 1 - edge_px
    return (x <= edge_px) | (y <= edge_px) | (x >= hi) | (y >= hi)


def seam_band_mask(xy, seam, band_px: float = MS2_SEAM_PX) -> np.ndarray:
    xy = np.asarray(xy, float)
    x, y = xy.T
    band = seam_distance(xy, seam) <= band_px
    return (band & (x >= seam["overlap_x0_native"] - band_px) & (x <= seam["overlap_x1_native"] + band_px)
            & (y >= seam["overlap_y0_native"] - band_px) & (y <= seam["overlap_y1_native"] + band_px))


def within_distance(tree, query_xy, distance: float) -> np.ndarray:
    """Rows of ``query_xy`` with a tree point at distance ``<= distance`` (inclusive; ``cKDTree`` is strict)."""
    bound = float(np.nextafter(float(distance), np.inf))
    return np.isfinite(tree.query(query_xy, distance_upper_bound=bound)[0])


def neighbour_rows(points, owner, cell: Cell, distance: float = MS3_NEIGHBOUR_PX) -> np.ndarray:
    """Rows whose OM or IM prior lies within ``distance`` of a contour that belongs to another cell."""
    n = len(cell)
    if not len(points):
        return np.zeros(n, bool)
    own = set(cell.ann_ids)
    for curve in (cell.xy, cell.im_xy):
        tree = cKDTree(curve)
        for ann in np.unique(owner):
            d, _ = tree.query(points[owner == ann], distance_upper_bound=4.0)
            if np.isfinite(d).mean() > 0.3 and np.isfinite(d).sum() > 30:
                own.add(int(ann))
    others = points[~np.isin(owner, list(own))]
    if not len(others):
        return np.zeros(n, bool)
    tree = cKDTree(others)
    return within_distance(tree, cell.xy, distance) | within_distance(tree, cell.im_xy, distance)


def duplicate_rows(index: TuneIndex, cell: Cell) -> np.ndarray:
    """Rows that an earlier exposure also carries with its own annotation (the earlier exposure keeps the arc)."""
    m, tile = cell.searchmap, cell.tile
    dup = np.zeros(len(cell), bool)
    for seam in index.seams.get(m, {}).get(tile, []):
        other = seam["neighbor_tile"]
        if (m, other) not in index.annotations or index.order[(m, other)] >= index.order[(m, tile)]:
            continue
        shift = montage_shift(index.seams[m], other, tile)
        inside = in_overlap(cell.xy, seam)
        if shift is None or not inside.any():
            continue
        points, _ = annotated_points(index, m, other)
        near = np.isfinite(cKDTree(points).query(cell.xy + shift, distance_upper_bound=110)[0])
        if near[inside].mean() > 0.5:
            dup |= inside
    return dup


def row_partition(index: TuneIndex, cell: Cell, points=None, owner=None) -> dict:
    """Annotation-level first-match masks of the cell rows: ``MS0``, ``MS1``, ``MS2``, ``MS3`` and ``REST``."""
    if points is None or owner is None:
        points, owner = annotated_points(index, cell.searchmap, cell.tile)
    xy, n = cell.xy, len(cell)
    ms0 = ms0_edge_mask(xy)
    ms1 = np.zeros(n, bool)
    if not cell.closed:
        for end, rows in ((xy[0], slice(0, FLANK_V2)), (xy[-1], slice(max(n - FLANK_V2, 0), n))):
            near_outer = min(end[0], end[1], TILE_PX - 1 - end[0], TILE_PX - 1 - end[1]) <= FLANK_V2 + 4
            (ms0 if near_outer else ms1)[rows] = True
    ms1 &= ~ms0
    ms2 = np.zeros(n, bool)
    for seam in index.seams.get(cell.searchmap, {}).get(cell.tile, []):
        ms2 |= seam_band_mask(xy, seam)
    ms2 &= ~(ms0 | ms1)
    ms3 = neighbour_rows(points, owner, cell) & ~(ms0 | ms1 | ms2)
    return {"MS0": ms0, "MS1": ms1, "MS2": ms2, "MS3": ms3, "REST": ~(ms0 | ms1 | ms2 | ms3)}


@dataclass(frozen=True)
class Block:
    """One 192-row block and its 32-row flanks inside a contiguous eligible run of a cell."""
    start: int                 # first block row (index into the cell rows; may exceed n on a closed ring)
    length: int
    run_start: int
    run_length: int
    n_rows: int                # rows of the cell
    closed: bool

    def rows(self, flank: int = 0) -> np.ndarray:
        """Row indices of the block widened by ``flank`` rows on each side (modulo ``n_rows`` on a closed ring)."""
        idx = np.arange(self.start - flank, self.start + self.length + flank)
        return idx % self.n_rows if self.closed else idx

    def run_rows(self) -> np.ndarray:
        idx = np.arange(self.run_start, self.run_start + self.run_length)
        return idx % self.n_rows if self.closed else idx


def block_layout(mask, closed: bool, block: int = BLOCK_PX, flank: int = FLANK_V2) -> list:
    """Packed non-overlapping blocks of an eligibility mask: in each run, ``(n - 2F) // 192`` blocks laid end to
    end after one leading flank. The count per run equals ``blocks_in_run(n)[0]``."""
    mask = np.asarray(mask, bool)
    n = len(mask)
    spans = circular_runs(mask) if closed else [(a, b - a) for a, b in runs(mask)]
    out = []
    for start, length in spans:
        for i in range(blocks_in_run(length, block, flank)[0]):
            out.append(Block(start + flank + i * block, block, start, length, n, bool(closed)))
    return out


def eligible_mask(index: TuneIndex, cell: Cell, points=None, owner=None, keep_seam_band: bool = False) -> np.ndarray:
    """Rows outside MS0..MS3 (``keep_seam_band`` keeps MS2) that no earlier exposure duplicates."""
    part = row_partition(index, cell, points, owner)
    bad = part["MS0"] | part["MS1"] | part["MS3"]
    if not keep_seam_band:
        bad |= part["MS2"]
    return ~bad & ~duplicate_rows(index, cell)


# ====================================================================== curve <-> image coordinates


def ribbon_to_image(xy, normal, rows, u, center_offset=None) -> np.ndarray:
    """Image points ``(x, y)`` of ribbon coordinates: integer ``rows`` and transverse offsets ``u`` (broadcast)."""
    rows = np.asarray(rows, int)
    u = np.asarray(u, float)
    if center_offset is not None:
        u = u + np.asarray(center_offset, float)[rows]
    return np.asarray(xy, float)[rows] + u[..., None] * np.asarray(normal, float)[rows]


INVERSE_NEIGHBOURS = 16                    # nearest contour rows tried by the local ray projection
INVERSE_REACH_PX = 64.0                    # >= every ribbon |u| built here (24 IM search + 8 DP + 24 half-width = 56)
INVERSE_EXACT_PX = 1.0e-9                  # a row whose normal passes this close to the point reproduces it exactly


def _ray_projection(xy, normal, points, rows):
    """``u`` and the inverse projection error of ``points`` ``[M, 2]`` on the normal rays of ``rows`` ``[M, K]``:
    ``u = (p - xy[r]) . normal[r]`` and ``|xy[r] + u * normal[r] - p|``."""
    delta = points[:, None, :] - xy[rows]
    n = normal[rows]
    u = np.einsum("mkj,mkj->mk", delta, n)
    miss = delta - u[..., None] * n
    return u, np.hypot(miss[..., 0], miss[..., 1])


def image_to_ribbon(xy, normal, points, *, neighbours: int = INVERSE_NEIGHBOURS, reach: float = INVERSE_REACH_PX):
    """``(row, u)`` of image points: the contour row whose normal ray reproduces the point best, and the signed
    distance along that normal (``ribbon_to_image(xy, normal, row, u)`` is the point again, up to the returned
    row's inverse projection error).

    Two steps, both deterministic. (1) Local ray projection: for each of the ``min(neighbours, N)`` nearest rows
    ``r`` the offset ``u_r = (p - xy[r]) . normal[r]`` and the inverse projection error
    ``|xy[r] + u_r normal[r] - p|`` are formed; the row of least error wins and ties (within ``INVERSE_EXACT_PX``)
    go to the smallest ``|u|``. The Euclidean nearest row alone is not the answer away from the contour: at a
    turn of radius ``R`` a point at offset ``u`` is nearest to a row other than its own, which leaves an error of
    up to half a row spacing times ``|1 - u / R|``. (2) Exact sheet: where a contour doubles back, a point at
    offset ``u`` of its own row can have more than ``neighbours`` other rows nearer to it, so step 1 never sees
    the row it came from. Every row within ``reach`` px whose ray passes the point within ``INVERSE_EXACT_PX`` is
    therefore an exact inverse, and the one of smallest ``|u|`` is returned in place of the step-1 row. A point
    that no ray meets exactly (a generic image point) keeps its step-1 row.
    """
    xy, normal = np.asarray(xy, float), np.asarray(normal, float)
    points = np.atleast_2d(np.asarray(points, float))
    n = len(xy)
    k = max(1, min(int(neighbours), n))
    _, near = cKDTree(xy).query(points, k=k)
    near = np.asarray(near).reshape(len(points), k)
    u, err = _ray_projection(xy, normal, points, near)
    tied = err <= err.min(axis=1, keepdims=True) + INVERSE_EXACT_PX
    pick = np.argmin(np.where(tied, np.abs(u), np.inf), axis=1)
    take = np.arange(len(points))
    row, off, best = near[take, pick], u[take, pick], err[take, pick]
    todo = np.flatnonzero(best > INVERSE_EXACT_PX)            # not yet exact: look for the point's own sheet
    every = np.arange(n)[None, :]
    for lo in range(0, len(todo), 256):
        ids = todo[lo:lo + 256]
        u_all, err_all = _ray_projection(xy, normal, points[ids], np.broadcast_to(every, (len(ids), n)))
        exact = (err_all <= INVERSE_EXACT_PX) & (np.abs(u_all) <= float(reach))
        found = exact.any(axis=1)
        j = np.argmin(np.where(exact, np.abs(u_all), np.inf), axis=1)
        row[ids[found]], off[ids[found]] = j[found], u_all[found, j[found]]
    return row, off


# ====================================================================== LWO ribbon extraction


def sample_ribbon(image, xy, normal, half_width: int, center_offset=None, order: int = 1):
    """``(ribbon, valid)`` of shape ``[N, 2 * half_width + 1]``: ``image`` sampled at
    ``xy[s] + (center_offset[s] + u) * normal[s]`` for ``u = -half_width .. half_width``.

    Samples whose position lies outside the image, or that touch a non-finite pixel, are ``NaN`` and flagged
    ``valid = False``. ``order`` is 1 (bilinear) or 3 (cubic spline).
    """
    if order not in (1, 3):
        raise ValueError("order must be 1 (bilinear) or 3 (cubic)")
    xy, normal = np.asarray(xy, float), np.asarray(normal, float)
    u = np.arange(-int(half_width), int(half_width) + 1, dtype=float)
    centre = np.zeros(len(xy)) if center_offset is None else np.asarray(center_offset, float)
    pos = xy[:, None, :] + (centre[:, None] + u[None, :])[..., None] * normal[:, None, :]
    px, py = pos[..., 0], pos[..., 1]
    ny, nx = image.shape
    inside = (px >= 0) & (px <= nx - 1) & (py >= 0) & (py <= ny - 1)
    out = np.full(px.shape, np.nan)
    if not inside.any():
        return out, np.zeros(px.shape, bool)
    pad = 2 + order
    x0, x1 = max(0, int(math.floor(px[inside].min())) - pad), min(nx, int(math.ceil(px[inside].max())) + pad + 1)
    y0, y1 = max(0, int(math.floor(py[inside].min())) - pad), min(ny, int(math.ceil(py[inside].max())) + pad + 1)
    crop = np.array(image[y0:y1, x0:x1], dtype=np.float64)
    finite = np.isfinite(crop)
    coords = np.vstack((py[inside] - y0, px[inside] - x0))
    values = map_coordinates(np.where(finite, crop, 0.0), coords, order=order, mode="nearest")
    if not finite.all():
        touched = map_coordinates((~finite).astype(np.float64), coords, order=1, mode="nearest") > 1e-9
        values = np.where(touched, np.nan, values)
    out[inside] = values
    return out, np.isfinite(out)


def ribbon_quality(ribbon, rows=None, max_nan: float = MF02_MAX_NAN, min_valid: float = MIN_VALID_FRACTION) -> dict:
    """NaN bookkeeping of a ribbon (or of its ``rows``): ``nan_fraction`` is the share of non-finite samples,
    ``valid_fraction`` the share of rows that are finite across the whole width. ``usable`` needs
    ``nan_fraction <= max_nan`` and ``valid_fraction >= min_valid``; an empty selection is not usable."""
    block = np.asarray(ribbon, float)
    if rows is not None:
        block = block[rows]
    if block.size == 0:
        return {"n_rows": 0, "nan_fraction": 1.0, "valid_fraction": 0.0, "nan_ok": False, "valid_ok": False,
                "usable": False}
    finite = np.isfinite(block)
    nan_fraction = float(1.0 - finite.mean())
    valid_fraction = float(finite.all(axis=1).mean())
    nan_ok, valid_ok = nan_fraction <= max_nan, valid_fraction >= min_valid
    return {"n_rows": int(block.shape[0]), "nan_fraction": nan_fraction, "valid_fraction": valid_fraction,
            "nan_ok": bool(nan_ok), "valid_ok": bool(valid_ok), "usable": bool(nan_ok and valid_ok)}


@dataclass
class RibbonStack:
    """OM and IM prior ribbons of one cell on a shared row axis, each ``[N, 2 * (half_width + extra) + 1]``."""
    om: np.ndarray
    im: np.ndarray
    om_valid: np.ndarray
    im_valid: np.ndarray
    u: np.ndarray
    half_width: int
    extra_margin: int
    quality: dict

    def core(self, membrane: str) -> np.ndarray:
        """The central ``2 * half_width + 1`` columns (49 for ``b = 24``) of one membrane's ribbon."""
        full = self.om if membrane == "OM" else self.im
        e = self.extra_margin
        return full[:, e:full.shape[1] - e] if e else full


def lwo_crop_stack(image, xy, normal, im_offset, half_width: int = MARGIN_B_V2, extra_margin: int = 0,
                   order: int = 1) -> RibbonStack:
    """Local ribbons around the OM prior (``u = 0``) and the IM prior (``u = im_offset``) along the OM normals.

    The core width is ``2 * half_width + 1`` (49 for ``b = 24``); ``extra_margin`` widens both sides so that a DP path
    up to ``extra_margin`` px from the prior can still be re-centred onto a full core. ``quality`` holds the NaN and
    valid-row fractions of each core (``MF-02`` floor: NaN ``<= 10%``; rows finite ``>= 85%``).
    """
    total = int(half_width) + int(extra_margin)
    om, om_valid = sample_ribbon(image, xy, normal, total, None, order)
    im, im_valid = sample_ribbon(image, xy, normal, total, im_offset, order)
    stack = RibbonStack(om=om, im=im, om_valid=om_valid, im_valid=im_valid,
                        u=np.arange(-total, total + 1), half_width=int(half_width), extra_margin=int(extra_margin),
                        quality={})
    stack.quality = {m: ribbon_quality(stack.core(m)) for m in ("OM", "IM")}
    return stack


# ====================================================================== masked flat field


def membrane_band_mask(shape, curves, half_width: float = MARGIN_B_V2) -> np.ndarray:
    """Pixels within ``half_width`` of any contour point of ``curves`` (a list of ``(x, y)`` arrays)."""
    seed = np.ones(shape, bool)
    for curve in curves:
        pts = np.rint(np.asarray(curve, float)).astype(int)
        ok = (pts[:, 0] >= 0) & (pts[:, 0] < shape[1]) & (pts[:, 1] >= 0) & (pts[:, 1] < shape[0])
        seed[pts[ok, 1], pts[ok, 0]] = False
    if seed.all():
        return np.zeros(shape, bool)
    return distance_transform_edt(seed) <= half_width


def masked_flat_field(image, mask, sigma: float = 60.0):
    """``(flat, background)``: the image divided by a Gaussian background that ignores masked pixels.

    ``background = G(image * w) / G(w)`` with ``w = 0`` on ``mask`` (the membrane band) and on non-finite pixels, so
    no masked pixel value enters the normalisation. Where the weight vanishes the background is ``NaN``.
    """
    image = np.asarray(image, dtype=np.float64)
    weight = (~np.asarray(mask, bool) & np.isfinite(image)).astype(np.float64)
    num = gaussian_filter(np.where(weight > 0, image, 0.0), sigma, mode="nearest")
    den = gaussian_filter(weight, sigma, mode="nearest")
    background = np.where(den > 1e-6, num / np.maximum(den, 1e-6), np.nan)
    return image / background, background


# ====================================================================== cut dynamic-programming snapper


def _ridge_kernel(sigma_u: float) -> np.ndarray:
    radius = int(math.ceil(4 * sigma_u))
    t = np.arange(-radius, radius + 1, dtype=float)
    k = (1.0 - (t / sigma_u) ** 2) * np.exp(-0.5 * (t / sigma_u) ** 2)
    return k - k.mean()


def ridge_response(ribbon, polarity: int = RIDGE_POLARITY, sigma_u: float = 1.5, sigma_s: float = 2.0,
                   wrap: bool = False) -> np.ndarray:
    """Ridge score ``[N, W]`` in noise units: a zero-mean ridge filter across ``u``, a Gaussian (``sigma_s`` rows,
    truncated at ``4 sigma_s``) along ``s``. Non-finite samples are replaced by their row median and scored at the
    row minimum, so a path never prefers them. The scale is a row-difference noise estimate of the same rows."""
    x = np.asarray(ribbon, dtype=np.float64)
    finite = np.isfinite(x)
    filled = x
    if not finite.all():
        some = finite.any(axis=1)
        row_median = np.zeros(len(x))
        row_median[some] = np.nanmedian(np.where(finite[some], x[some], np.nan), axis=1)
        filled = np.where(finite, x, row_median[:, None])
    kernel = _ridge_kernel(sigma_u)
    resp = float(polarity) * correlate1d(filled, kernel, axis=1, mode="nearest")
    resp = gaussian_filter1d(resp, sigma_s, axis=0, mode="wrap" if wrap else "nearest", truncate=4.0)
    if len(x) >= 2:
        diff = np.abs(np.diff(filled, axis=0))
        sigma = 1.4826 * float(np.median(diff)) / math.sqrt(2.0)
    else:
        sigma = 0.0
    gain = float(np.linalg.norm(kernel)) / math.sqrt(2.0 * math.sqrt(math.pi) * max(sigma_s, 1e-6))
    scale = sigma * gain
    resp = resp / scale if scale > 0 else resp
    if not finite.all():
        bad = correlate1d((~finite).astype(np.float64), np.ones(len(kernel)), axis=1, mode="constant") > 0
        resp = np.where(bad, np.min(resp, axis=1, keepdims=True), resp)
    return resp


_STEP_ORDER_CACHE = {}


def _step_order(max_step: int) -> list:
    if max_step not in _STEP_ORDER_CACHE:
        order = [0]
        for k in range(1, max_step + 1):
            order += [-k, k]
        _STEP_ORDER_CACHE[max_step] = order
    return _STEP_ORDER_CACHE[max_step]


def _viterbi(score, max_step: int, step_penalty: float) -> np.ndarray:
    """Best column path through ``score [n, W]`` with ``|step| <= max_step`` and a linear step penalty."""
    n, w = score.shape
    back = np.zeros((n, w), np.int8)
    total = score[0].copy()
    for r in range(1, n):
        best = total.copy()
        arg = np.zeros(w, np.int8)
        for d in _step_order(max_step)[1:]:
            cand = np.full(w, -np.inf)
            if d > 0:
                cand[d:] = total[:-d]
            else:
                cand[:d] = total[-d:]
            cand -= step_penalty * abs(d)
            better = cand > best
            best[better], arg[better] = cand[better], d
        back[r] = arg
        total = best + score[r]
    path = np.empty(n, int)
    path[-1] = int(np.argmax(total))
    for r in range(n - 1, 0, -1):
        path[r - 1] = path[r] - back[r, path[r]]
    return path


def _viterbi_pair(score_a, score_b, pair_cost, max_step: int, step_penalty: float):
    """Joint best paths ``(a, b)`` through two score maps with a per-row pair cost ``pair_cost(r) -> [W, W]``."""
    n, w = score_a.shape
    steps = [(da, db) for da in _step_order(max_step) for db in _step_order(max_step)]
    back = np.zeros((n, w, w), np.int8)
    total = score_a[0][:, None] + score_b[0][None, :] - pair_cost(0)
    pad = max_step
    for r in range(1, n):
        ext = np.full((w + 2 * pad, w + 2 * pad), -np.inf)
        ext[pad:pad + w, pad:pad + w] = total
        best = total.copy()
        arg = np.zeros((w, w), np.int8)
        for code, (da, db) in enumerate(steps[1:], start=1):
            cand = ext[pad - da:pad - da + w, pad - db:pad - db + w] - step_penalty * (abs(da) + abs(db))
            better = cand > best
            best[better], arg[better] = cand[better], code
        back[r] = arg
        total = best + score_a[r][:, None] + score_b[r][None, :] - pair_cost(r)
    a, b = np.empty(n, int), np.empty(n, int)
    a[-1], b[-1] = np.unravel_index(int(np.argmax(total)), total.shape)
    for r in range(n - 1, 0, -1):
        da, db = steps[back[r, a[r], b[r]]]
        a[r - 1], b[r - 1] = a[r] - da, b[r] - db
    return a, b


def _recentre(ribbon, offset, out_half: int):
    """Integer gather of ``ribbon`` rows around ``centre + offset``; out-of-range samples are ``NaN``."""
    n, w = ribbon.shape
    centre = (w - 1) // 2
    cols = centre + np.asarray(offset, int)[:, None] + np.arange(-out_half, out_half + 1)[None, :]
    ok = (cols >= 0) & (cols < w)
    out = np.where(ok, np.take_along_axis(np.asarray(ribbon, np.float64), np.clip(cols, 0, w - 1), axis=1), np.nan)
    return out, np.isfinite(out)


@dataclass
class DpCut:
    """Result of ``dp_cut_ribbon``. ``offset[s]`` is the integer snapped offset ``u*(s)`` from the prior centre."""
    offset: np.ndarray
    ribbon: np.ndarray
    valid: np.ndarray
    in_hold: np.ndarray
    window: tuple
    hold: tuple
    quality: dict
    partner_offset: np.ndarray = None
    partner_ribbon: np.ndarray = None
    partner_valid: np.ndarray = None


def hold_rows(n: int, window, margin: int = MARGIN_B_V2, closed: bool = False) -> np.ndarray:
    """Boolean mask of ``H = W (+) margin`` for ``window = (w0, w1)`` (half-open; ``w1`` may exceed ``n`` on a
    closed ring, where the rows wrap). ``None`` gives an empty hold."""
    hold = np.zeros(n, bool)
    if window is None:
        return hold
    w0, w1 = int(window[0]), int(window[1])
    if w1 <= w0:
        raise ValueError("window must be (start, stop) with stop > start")
    idx = np.arange(w0 - margin, w1 + margin)
    if closed:
        hold[idx % n] = True
    else:
        hold[idx[(idx >= 0) & (idx < n)]] = True
    return hold


def _outside_segments(hold, closed: bool) -> list:
    """Row-index arrays of the contiguous segments outside the hold, in path order."""
    n = len(hold)
    if not hold.any():
        return [np.arange(n)]
    if closed:
        return [(start + np.arange(length)) % n for start, length in circular_runs(~hold)]
    return [np.arange(a, b) for a, b in runs(~hold)]


def _fill_hold(offset, hold, closed: bool) -> np.ndarray:
    """Straight line across the hold between the solved rows on either side, rounded to integer offsets."""
    n = len(offset)
    solved = np.flatnonzero(~hold)
    if not hold.any():
        return offset
    if not len(solved):
        return np.zeros(n, int)
    rows = np.arange(n)
    if closed:
        xp = np.r_[solved[-1] - n, solved, solved[0] + n]
        fp = np.r_[offset[solved[-1]], offset[solved], offset[solved[0]]]
    else:
        xp, fp = solved, offset[solved]
    line = np.interp(rows, xp, fp.astype(float))
    return np.where(hold, np.rint(line).astype(int), offset)


def dp_cut_ribbon(ribbon, window=None, *, margin: int = MARGIN_B_V2, search_half: int = None,
                  out_half: int = MARGIN_B_V2, polarity: int = RIDGE_POLARITY, max_step: int = 1,
                  step_penalty: float = 1.0, closed: bool = False, sigma_u: float = 1.5, sigma_s: float = 2.0,
                  partner=None, separation=None, min_separation: float = 3.0, soft_separation: float = 6.0,
                  repulsion: float = 0.5, coupling: float = 0.0) -> DpCut:
    """Smooth ridge path through a prior-centred ribbon, cut across ``H = window (+) margin``.

    ``ribbon`` is ``[N, W]`` (odd ``W``) centred on the prior. The path is an integer column offset per row within
    ``+/- search_half`` (default ``min(24, (W - 1) / 2)``), with ``|step| <= max_step`` per row and a cost of
    ``step_penalty`` (in noise units of the ridge score) per pixel of step. With a ``window`` the rows of ``H`` are
    never read: each contiguous segment outside ``H`` is solved on its own (ridge filter, noise scale and path), and
    the path crosses ``H`` on a straight line between the neighbouring solved rows. On a ``closed`` ring the rows
    outside ``H`` form one segment; without a window a closed ring is solved with wrap-around padding.

    Coupled mode: with ``partner`` (the second membrane's ribbon, same shape) and ``separation[s]`` (prior distance
    between the two centres along the normal, ``> 0``), both paths are solved jointly. The distance
    ``separation + offset - partner_offset`` may not fall below ``min_separation``; below ``soft_separation`` it costs
    ``repulsion`` per pixel, and ``coupling`` charges ``|offset - partner_offset|`` (common-mode preference).

    Returns the offsets, the re-centred rectified ribbon ``[N, 2 * out_half + 1]`` (integer gather, so the noise
    statistics are untouched), its valid mask and quality diagnostics.
    """
    x = np.asarray(ribbon, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] % 2 == 0:
        raise ValueError("ribbon must be [N, W] with odd W")
    n, w = x.shape
    centre = (w - 1) // 2
    search = min(MARGIN_B_V2, centre) if search_half is None else int(search_half)
    if not 0 <= search <= centre:
        raise ValueError("search_half must lie within the ribbon half-width")
    coupled = partner is not None
    if coupled:
        y = np.asarray(partner, dtype=np.float64)
        if y.shape != x.shape or separation is None:
            raise ValueError("coupled mode needs a partner ribbon of the same shape and a separation per row")
        sep = np.broadcast_to(np.asarray(separation, float), (n,))
    hold = hold_rows(n, window, margin, closed)
    lo, hi = centre - search, centre + search + 1
    states = np.arange(-search, search + 1)
    offset = np.zeros(n, int)
    partner_offset = np.zeros(n, int) if coupled else None
    path_score, n_solved = 0.0, 0
    wrap_pad = min(n, 64) if (closed and window is None) else 0
    for rows in _outside_segments(hold, closed):
        if wrap_pad:
            rows = np.r_[rows[-wrap_pad:], rows, rows[:wrap_pad]]
        score = ridge_response(x[rows], polarity, sigma_u, sigma_s)[:, lo:hi]
        if coupled:
            score_b = ridge_response(y[rows], polarity, sigma_u, sigma_s)[:, lo:hi]
            diff = states[:, None] - states[None, :]

            def pair_cost(r, _rows=rows, _diff=diff):
                dist = sep[_rows[r]] + _diff
                cost = repulsion * np.clip(soft_separation - dist, 0.0, None) + coupling * np.abs(_diff)
                return np.where(dist < min_separation, np.inf, cost)

            pa, pb = _viterbi_pair(score, score_b, pair_cost, max_step, step_penalty)
        else:
            pa = _viterbi(score, max_step, step_penalty)
        core = slice(wrap_pad, len(rows) - wrap_pad) if wrap_pad else slice(None)
        offset[rows[core]] = states[pa[core]]
        path_score += float(score[np.arange(len(rows)), pa][core].sum())
        n_solved += len(rows[core])
        if coupled:
            partner_offset[rows[core]] = states[pb[core]]
    offset = _fill_hold(offset, hold, closed)
    out, valid = _recentre(x, offset, out_half)
    result = DpCut(offset=offset, ribbon=out, valid=valid, in_hold=hold,
                   window=None if window is None else (int(window[0]), int(window[1])),
                   hold=None if window is None else (int(window[0]) - margin, int(window[1]) + margin), quality={})
    if coupled:
        partner_offset = _fill_hold(partner_offset, hold, closed)
        # The two straight lines across H are drawn independently, so where the prior separation narrows inside H
        # they could come closer than ``min_separation`` (or cross). Restore the constraint on the hold rows from
        # the priors alone (no pixel of H is read): move the partner away first, then the primary path, each within
        # the search range. Rows outside H already satisfy the constraint and are left untouched.
        lack = np.where(hold, np.ceil(min_separation - (sep + offset - partner_offset)), 0.0)
        lack = np.clip(lack, 0, None).astype(int)
        if lack.any():
            moved = np.maximum(partner_offset - lack, -search)
            lack -= partner_offset - moved
            partner_offset = moved
            offset = np.minimum(offset + lack, search)
            out, valid = _recentre(x, offset, out_half)
            result.offset, result.ribbon, result.valid = offset, out, valid
        result.partner_offset = partner_offset
        result.partner_ribbon, result.partner_valid = _recentre(y, partner_offset, out_half)
    step = np.abs(np.diff(offset)) if n > 1 else np.zeros(0)
    quality = ribbon_quality(out)
    quality.update({
        "n_solved_rows": int(n_solved), "n_hold_rows": int(hold.sum()),
        "max_abs_offset": int(np.abs(offset).max()) if n else 0,
        "fraction_beyond_ms4": float((np.abs(offset) > MS4_MAX_DP_OFFSET_PX).mean()) if n else 0.0,
        "edge_hit_fraction": float((np.abs(offset) >= search).mean()) if (n and search > 0) else 0.0,
        "mean_abs_step": float(step.mean()) if len(step) else 0.0,
        "path_score_per_row": path_score / n_solved if n_solved else math.nan,
        "dp_failed": bool(n_solved == 0),
    })
    if coupled:
        dist = sep + offset - partner_offset
        quality["min_separation_px"] = float(dist.min()) if n else math.nan
        quality["partner_fraction_beyond_ms4"] = float((np.abs(partner_offset) > MS4_MAX_DP_OFFSET_PX).mean())
    result.quality = quality
    return result
