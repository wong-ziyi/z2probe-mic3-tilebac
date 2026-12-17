# Copyright (c) 2026 Okayama University
# SPDX-License-Identifier: MIT
"""Isolation layer of the single locked-dev read (M4): locked-dev index, overlap table and frozen-code check.

``LockedDevIndex`` is the locked-dev counterpart of ``geometry.TuneIndex``. It is a separate class on purpose: the
tune index stays tune-only and a locked index is never an instance of it. The class parses the same shared index
files with the same schemas, keeps a row only if its SearchMap is one of the six locked-dev SearchMaps and its
``dev_fold`` (where present) is 2 or 3, and refuses to exist unless the process firewall is installed in mode
``LOCKED_DEV_ONCE``. Tune and sealed SearchMaps can neither be requested nor survive the load.

``load_locked_overlaps`` is the locked-dev counterpart of ``registration.load_tune_overlaps``.

``verify_frozen_code_hashes`` recomputes the SHA-256 of every file pinned by ``code_hashes`` of a frozen bundle.
A path that leaves the repository root, or that passes through a symbolic link, is never hashed. Given
``expected_paths`` it also requires the pinned inventory to be exactly that set of paths.

``assert_no_symlink_path`` refuses a path that is, or lies below, a symbolic link.
``preflight_gate_state_readonly`` validates the gate state without creating its lock file, and
``consume_g4_locked_read_atomic`` revalidates and records the single-use key inside one locked transaction.
"""

from __future__ import annotations

import csv
import json
import os
import re
import stat
from collections.abc import Mapping
from pathlib import Path, PurePosixPath

import numpy as np

from . import geometry, isolation, ledger, registration, schema
from .schema import LOCKED_IDS, SEALED_IDS, TUNE_IDS

LOCKED_MODE = "LOCKED_DEV_ONCE"
LOCKED_DEV_FOLDS = frozenset({2, 3})
G4_GATE = "G4_LOCKED_READ"
_DIGEST = re.compile(r"^[0-9a-f]{64}$")

# The exact inventory of files pinned by ``code_hashes`` of the frozen bundle (sorted POSIX paths).
FROZEN_M3_PATHS = (
    "scripts/tb_1_19_audit.py",
    "scripts/tb_1_19_explore.py",
    "scripts/tb_1_19_freeze.py",
    "scripts/tb_1_19_m3_diagnostics.py",
    "scripts/tb_1_19_morphometry.py",
    "scripts/tb_1_19_track_s.py",
    "src/mic_agent/tilebac_1_19/__init__.py",
    "src/mic_agent/tilebac_1_19/acquisition.py",
    "src/mic_agent/tilebac_1_19/denoising.py",
    "src/mic_agent/tilebac_1_19/falsifiers.py",
    "src/mic_agent/tilebac_1_19/freeze.py",
    "src/mic_agent/tilebac_1_19/geometry.py",
    "src/mic_agent/tilebac_1_19/glrt.py",
    "src/mic_agent/tilebac_1_19/isolation.py",
    "src/mic_agent/tilebac_1_19/ledger.py",
    "src/mic_agent/tilebac_1_19/losses.py",
    "src/mic_agent/tilebac_1_19/morphometry.py",
    "src/mic_agent/tilebac_1_19/pilot_adapters.py",
    "src/mic_agent/tilebac_1_19/registration.py",
    "src/mic_agent/tilebac_1_19/scheduler.py",
    "src/mic_agent/tilebac_1_19/schema.py",
    "src/mic_agent/tilebac_1_19/taxonomy.py",
    "src/mic_agent/tilebac_1_19/unet.py",
)
assert len(FROZEN_M3_PATHS) == 23 and list(FROZEN_M3_PATHS) == sorted(set(FROZEN_M3_PATHS))


def _forbidden_ids() -> frozenset:
    return TUNE_IDS | SEALED_IDS


def _require_locked_mode(what: str) -> None:
    if isolation.current_mode() != LOCKED_MODE:
        raise PermissionError(f"{what} requires isolation mode 'LOCKED_DEV_ONCE'")


def _allowed_maps(maps) -> frozenset:
    allowed = frozenset([maps] if isinstance(maps, str) else maps)
    if not allowed or not allowed <= LOCKED_IDS or allowed & _forbidden_ids():
        raise PermissionError("only locked-dev SearchMaps can be loaded here (no tune map, no sealed map)")
    return allowed


# ====================================================================== symbolic-link and path safety


def assert_no_symlink_path(path: Path, *, must_exist: bool = True, expect_dir: bool | None = None,
                           what: str = "path") -> Path:
    """Return ``path`` unless it, or any folder above it, is a symbolic link.

    With ``must_exist`` the path itself is examined with ``lstat``: an absent path raises ``FileNotFoundError``
    and a kind other than the one ``expect_dir`` asks for raises ``NotADirectoryError`` (a folder was expected)
    or ``ValueError`` (a regular file was expected). Without ``must_exist`` the path may be absent, but every
    existing folder above it must be a real directory, so that the path can still be created."""
    path = Path(path)
    for p in [path, *path.parents]:
        if os.path.islink(p):
            raise PermissionError(f"{what} traverses a symbolic link: {p}")
    if must_exist:
        st = os.lstat(path)
        if stat.S_ISLNK(st.st_mode):
            raise PermissionError(f"{what} traverses a symbolic link: {path}")
    else:
        for ancestor in path.parents:
            try:
                above = os.lstat(ancestor)
            except FileNotFoundError:
                continue
            if stat.S_ISLNK(above.st_mode):
                raise ValueError(f"{what} lies below a symbolic link: {ancestor}")
            if not stat.S_ISDIR(above.st_mode):
                raise NotADirectoryError(f"{what} lies below a path that is not a directory: {ancestor}")
        try:
            st = os.lstat(path)
        except FileNotFoundError:
            return path
    if expect_dir is True and not stat.S_ISDIR(st.st_mode):
        raise NotADirectoryError(f"{what} is not a directory: {path}")
    if expect_dir is False and not stat.S_ISREG(st.st_mode):
        raise ValueError(f"{what} is not a regular file: {path}")
    return path


def _names_forbidden_id(text) -> bool:
    return any(i in str(text) for i in _forbidden_ids())


def _safe_tile_rel(root: Path, rel: str, searchmap: str) -> Path:
    """``root / rel`` for the tile path ``rel`` of ``searchmap``, or ``PermissionError``.

    ``rel`` must be a canonical relative POSIX path below ``raw/`` that names its own SearchMap and no tune or
    sealed SearchMap. No component below ``root`` may be a symbolic link, and the resolved path must stay inside
    ``root`` and name no tune or sealed SearchMap either."""
    def refuse(reason):
        return PermissionError(f"locked-dev tile path refused ({reason})")

    if not isinstance(rel, str) or not rel or "\\" in rel or "\x00" in rel:
        raise refuse("not a plain path string")
    pure = PurePosixPath(rel)
    if rel != pure.as_posix() or pure.is_absolute() or any(p in ("", ".", "..") for p in pure.parts):
        raise refuse("not a canonical relative path")
    if not rel.startswith("raw/"):
        raise refuse("outside the raw tile folder")
    if not isinstance(searchmap, str) or not searchmap or searchmap not in rel:
        raise refuse("does not name its own SearchMap")
    if _names_forbidden_id(rel):
        raise refuse("names a tune or sealed SearchMap")
    root = Path(root)
    path = root
    for part in pure.parts:
        path = path / part
        if os.path.islink(path):
            raise refuse("passes through a symbolic link")
    resolved, base = path.resolve(), root.resolve()
    if base not in resolved.parents:
        raise refuse("leaves the data root")
    if _names_forbidden_id(resolved.relative_to(base).as_posix()):
        raise refuse("resolves to a tune or sealed SearchMap")
    return path


# ====================================================================== locked-dev index


class LockedDevIndex:
    """Locked-dev view of the shared index files and the split audit (no MRC tile is opened here)."""

    def __init__(self, data_root, maps=LOCKED_IDS):
        if isolation.current_mode() != LOCKED_MODE:
            raise PermissionError("LockedDevIndex requires isolation mode 'LOCKED_DEV_ONCE'")
        isolation.assert_not_sealed(data_root)
        isolation.assert_allowed_path(Path(data_root) / "index" / "split_audit.json", LOCKED_MODE)
        allowed = _allowed_maps(maps)
        assert_no_symlink_path(Path(data_root), must_exist=True, expect_dir=True, what="data_root")
        self.root = Path(data_root)
        self.maps = sorted(allowed)
        self.allowed_maps = allowed
        self._load_split()
        self._load_metadata()
        self._load_overlaps()
        self._load_seams()
        self._load_annotations()
        self.assert_locked_dev_only()

    # -------------------------------------------------------------- row filter

    def _keep(self, row) -> bool:
        """True only for a locked-dev row. A locked SearchMap row with a ``dev_fold`` outside 2-3 is refused."""
        if row.get("searchmap_id") not in self.allowed_maps:
            return False
        if "dev_fold" in row and int(row["dev_fold"]) not in LOCKED_DEV_FOLDS:
            raise PermissionError("a locked-dev SearchMap row carries a dev_fold outside 2-3")
        return True

    def _open(self, key):
        path = self.root
        for part in PurePosixPath(geometry.INDEX_FILES[key]).parts:      # no symbolic link below the data root
            path = path / part
            if os.path.islink(path):
                raise PermissionError(f"index file {key!r} is reached through a symbolic link")
        isolation.assert_not_sealed(path)
        isolation.assert_allowed_path(path, LOCKED_MODE)
        return open(path, "r", encoding="utf-8", newline="")

    # -------------------------------------------------------------- loaders (filter on load)

    def _load_split(self):
        with self._open("split") as handle:
            dev = json.load(handle)["dev_searchmaps"]
        if any(m not in dev for m in self.maps):
            raise PermissionError("split audit lacks an entry of a requested locked-dev SearchMap")
        dev = {m: dev[m] for m in self.maps}                    # nothing else is retained
        self.media = {m: str(v["media"]) for m, v in dev.items()}
        self.fold = {m: int(v["dev_fold"]) for m, v in dev.items()}
        if any(f not in LOCKED_DEV_FOLDS for f in self.fold.values()):
            raise PermissionError("split audit puts an allowed SearchMap outside dev_fold 2-3")

    def _load_metadata(self):
        self.tiles, self.order, self.defocus_um, self.applied_defocus_um = {}, {}, {}, {}
        with self._open("metadata") as handle:
            for row in csv.DictReader(handle):
                if not self._keep(row):
                    continue
                m = row["searchmap_id"]
                if row["kind"] == "tile":
                    _safe_tile_rel(self.root, row["mrc_rel"], m)
                    key = (m, row["tile_stem"])
                    self.order[key] = int(row["acq_order_idx"])
                    self.tiles[key] = geometry.TileMeta(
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

    def assert_locked_dev_only(self) -> None:
        if isolation.current_mode() != LOCKED_MODE:
            raise PermissionError("LockedDevIndex requires isolation mode 'LOCKED_DEV_ONCE'")
        for name, ids in self.loaded_searchmaps().items():
            if ids & _forbidden_ids() or not ids <= self.allowed_maps or not ids <= LOCKED_IDS:
                raise PermissionError(f"container {name!r} holds a SearchMap outside the locked-dev partition")
        if any(f not in LOCKED_DEV_FOLDS for f in self.fold.values()):
            raise PermissionError("a loaded SearchMap lies outside dev_fold 2-3")
        if any(int(r["dev_fold"]) not in LOCKED_DEV_FOLDS for r in self.overlap_rows):
            raise PermissionError("an overlap row carries a dev_fold outside 2-3")
        # Completeness: every requested SearchMap must be present in every container (no silent denominator loss).
        present = {"tiles": {m for m, _ in self.tiles}, "defocus_um": set(self.defocus_um),
                   "seams": set(self.seams), "annotations": {m for m, _ in self.annotations}}
        for name, ids in present.items():
            if ids != self.allowed_maps:
                raise PermissionError(f"container {name!r} does not cover every requested locked-dev SearchMap "
                                      f"({len(self.allowed_maps - ids)} missing)")
        for row in self.overlap_rows:
            m = row["searchmap_id"]
            if row["tile_a"] == row["tile_b"]:
                raise PermissionError("an overlap row pairs a tile with itself")
            if any((m, row[k]) not in self.tiles for k in ("tile_a", "tile_b", "earlier_tile", "later_tile")):
                raise PermissionError("an overlap row names a tile that is not in the locked-dev index")

    # -------------------------------------------------------------- accessors

    def defocus_stratum(self, searchmap) -> str:
        return "-10um" if self.defocus_um[searchmap] <= -7.5 else "-5um"

    def mrc_path(self, searchmap, tile) -> Path:
        """Path of one locked-dev tile. Raises for a SearchMap or tile outside the loaded index."""
        if searchmap not in self.allowed_maps or (searchmap, tile) not in self.tiles:
            raise PermissionError("not a locked-dev tile of this index")
        _require_locked_mode("a locked-dev tile")
        path = _safe_tile_rel(self.root, self.tiles[(searchmap, tile)].mrc_rel, searchmap)
        isolation.assert_allowed_path(path, LOCKED_MODE)
        try:
            st = os.lstat(path)
        except FileNotFoundError:
            return path
        if not stat.S_ISREG(st.st_mode):
            raise PermissionError("a locked-dev tile is not a regular file (symbolic links are refused)")
        return path

    def verify_tile_files(self) -> None:
        """Raise unless every tile of the index exists as a regular file reached through no symbolic link.
        Only ``lstat`` is used: no tile is opened."""
        _require_locked_mode("verify_tile_files")
        for m, t in sorted(self.tiles):
            path = _safe_tile_rel(self.root, self.tiles[(m, t)].mrc_rel, m)
            isolation.assert_allowed_path(path, LOCKED_MODE)
            try:
                st = os.lstat(path)
            except FileNotFoundError:
                raise PermissionError(f"locked-dev tile file is absent: {m}/{t}") from None
            if not stat.S_ISREG(st.st_mode):
                raise PermissionError(f"locked-dev tile is not a regular file: {m}/{t}")

    def load_tile(self, searchmap, tile, check: bool = True):
        """``(header, image[y, x])`` of one locked-dev tile (memory-mapped, read-only), checked against its row."""
        meta = self.tiles[(searchmap, tile)] if (searchmap, tile) in self.tiles else None
        path = self.mrc_path(searchmap, tile)
        header, image = geometry.read_mrc_plane(path, expect_shape=(meta.ny, meta.nx) if check else None,
                                                expect_pixel_nm=meta.pixel_nm if check else None)
        if check and (header.mode != meta.mode or header.nsymbt != meta.nsymbt):
            raise ValueError("MRC header disagrees with the index row (mode or extended header size)")
        return header, image


# ====================================================================== locked-dev overlap table


def assert_locked_pairs(pairs, maps=LOCKED_IDS) -> None:
    """Raise unless every pair belongs to an allowed locked-dev SearchMap in ``dev_fold`` 2-3 (zero tune, zero
    sealed)."""
    ids = {p.searchmap for p in pairs}
    if ids & _forbidden_ids() or not ids <= frozenset(maps) or not ids <= LOCKED_IDS:
        raise PermissionError("overlap pairs hold a SearchMap outside the locked-dev partition")
    if any(p.dev_fold not in LOCKED_DEV_FOLDS for p in pairs):
        raise PermissionError("an overlap pair carries a dev_fold outside 2-3")


def _parse_locked_rows(rows, maps) -> list:
    allowed = _allowed_maps(maps)
    out = []
    for row in rows:
        if row.get("searchmap_id") not in allowed:
            continue                                            # rows of other SearchMaps are not parsed further
        fold = int(row["dev_fold"])
        if fold not in LOCKED_DEV_FOLDS:
            raise PermissionError("a locked-dev SearchMap overlap row carries a dev_fold outside 2-3")
        if {row["earlier_tile"], row["later_tile"]} != {row["tile_a"], row["tile_b"]}:
            raise ValueError("earlier / later tiles of an overlap row are not its two tiles")
        out.append(registration.OverlapPair(
            searchmap=row["searchmap_id"], media=row.get("media", ""), dev_fold=fold, tile_a=row["tile_a"],
            tile_b=row["tile_b"], earlier_tile=row["earlier_tile"], later_tile=row["later_tile"],
            overlap_w_px=int(float(row["overlap_w_native_px"])), overlap_h_px=int(float(row["overlap_h_native_px"])),
            shift_b_to_a_dx=float(row["shift_b_to_a_dx_native_px"]),
            shift_b_to_a_dy=float(row["shift_b_to_a_dy_native_px"]),
            ncc_montage_init=registration._number(row.get("ncc_montage_init")),
            ncc_refined=registration._number(row.get("ncc_refined"))))
    assert_locked_pairs(out, allowed)
    return out


def load_locked_overlaps(source, maps=LOCKED_IDS) -> list:
    """Locked-dev overlap pairs from a ``LockedDevIndex`` (rows already filtered), a data root
    (``index/tile_overlaps_dev.csv`` below it) or a CSV path. Needs firewall mode ``LOCKED_DEV_ONCE``; a
    ``geometry.TuneIndex`` is refused. Rows of other SearchMaps are dropped on load and never returned."""
    _require_locked_mode("load_locked_overlaps")
    if isinstance(source, geometry.TuneIndex):
        raise PermissionError("load_locked_overlaps does not read a tune index")
    allowed = _allowed_maps(maps)
    if isinstance(source, LockedDevIndex):
        both = allowed & source.allowed_maps
        pairs = _parse_locked_rows(source.overlap_rows, both) if both else []
        for p in pairs:
            if p.tile_a == p.tile_b or any((p.searchmap, t) not in source.tiles
                                           for t in (p.tile_a, p.tile_b, p.earlier_tile, p.later_tile)):
                raise PermissionError("an overlap pair names a tile that is not in the locked-dev index")
        return pairs
    isolation.assert_not_sealed(source)
    if _names_forbidden_id(os.fspath(source)):
        raise PermissionError("overlap source names a tune or sealed SearchMap")
    path = Path(source)
    assert_no_symlink_path(path, must_exist=True, what="overlap source")
    if path.is_dir():
        path = path / registration.OVERLAP_FILE
    assert_no_symlink_path(path, must_exist=True, expect_dir=False, what="overlap table")
    isolation.assert_not_sealed(path)
    isolation.assert_allowed_path(path, LOCKED_MODE)
    with open(path, "r", encoding="utf-8", newline="") as handle:
        return _parse_locked_rows(csv.DictReader(handle), allowed)


# ====================================================================== frozen code hashes


def _safe_repo_file(root: Path, rel):
    """``root / rel`` if ``rel`` is a plain relative path to a regular file below ``root`` that passes through no
    symbolic link; otherwise ``None`` (nothing outside ``root`` is ever opened)."""
    if not isinstance(rel, str) or not rel or "\\" in rel or "\x00" in rel:
        return None
    if rel != PurePosixPath(rel).as_posix():                    # exact canonical spelling only
        return None
    parts = PurePosixPath(rel).parts
    if not parts or PurePosixPath(rel).is_absolute() or any(p in ("", ".", "..") for p in parts):
        return None
    path = root
    for part in parts:
        path = path / part
        if os.path.islink(path):
            return None
    if not path.is_file():
        return None
    resolved, base = path.resolve(), root.resolve()
    if base != resolved and base not in resolved.parents:
        return None
    return path


def verify_frozen_code_hashes(bundle: Mapping, repo_root: Path, expected_paths=None) -> dict:
    """Recompute every ``code_hashes`` entry of a frozen bundle against the files below ``repo_root``.

    ``code_hashes`` must be a non-empty mapping of repository-relative POSIX paths to lower-case SHA-256 digests.
    A file that is absent, not regular, reached through a symbolic link or outside ``repo_root`` is ``missing``
    (and is not read); a malformed or different digest is a ``mismatch``. ``ok`` is true only if every entry was
    hashed and equal.

    With ``expected_paths`` the pinned inventory must be exactly that set of paths: a path that is expected but
    not pinned (``missing_from_bundle``) or pinned but not expected (``extra_in_bundle``) makes ``ok`` false, and
    ``n_expected`` is the size of the expected inventory."""
    want = None if expected_paths is None else set(expected_paths)
    hashes = bundle.get("code_hashes") if isinstance(bundle, Mapping) else None
    if not isinstance(hashes, Mapping) or not hashes:
        out = {"ok": False, "n_expected": 0 if want is None else len(want), "n_checked": 0, "mismatches": [],
               "missing": []}
        if want is not None:
            out.update(missing_from_bundle=sorted(want), extra_in_bundle=[])
        return out
    root = Path(repo_root)
    mismatches, missing, n_checked = [], [], 0
    for rel in sorted(hashes, key=str):
        digest = hashes[rel]
        path = _safe_repo_file(root, rel)
        if path is None:
            missing.append(str(rel))
            continue
        n_checked += 1
        if not isinstance(digest, str) or not _DIGEST.match(digest) or schema.sha256_file(path) != digest:
            mismatches.append(str(rel))
    ok = bool(not mismatches and not missing and n_checked == len(hashes))
    if want is None:
        return {"ok": ok, "n_expected": len(hashes), "n_checked": n_checked, "mismatches": mismatches,
                "missing": missing}
    got = {str(k) for k in hashes}
    missing_from_bundle, extra_in_bundle = sorted(want - got), sorted(got - want)
    ok = bool(ok and not missing_from_bundle and not extra_in_bundle and len(hashes) == len(want))
    return {"ok": ok, "n_expected": len(want), "n_checked": n_checked, "mismatches": mismatches,
            "missing": missing, "missing_from_bundle": missing_from_bundle, "extra_in_bundle": extra_in_bundle}


# ====================================================================== single-use gate (G4_LOCKED_READ)


def _assert_gate_paths(gate_path: Path) -> None:
    assert_no_symlink_path(gate_path, must_exist=True, expect_dir=False, what="--gate-state")
    lock = gate_path.with_name(gate_path.name + ".lock")
    if os.path.islink(lock):
        raise PermissionError(f"--gate-state lock file is a symbolic link: {lock}")
    if os.path.lexists(lock) and not stat.S_ISREG(os.lstat(lock).st_mode):
        raise PermissionError(f"--gate-state lock file is not a regular file: {lock}")


def _validated_gate_state(gate_path: Path, bundle_sha: str, ledger_sha: str) -> dict:
    """Read the gate state (no lock is taken here) and apply every check the locked read depends on."""
    try:
        state = json.loads(Path(gate_path).read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ledger.GateViolationError("gate state file is not readable JSON") from exc
    if not isinstance(state, dict) or set(state) - set(ledger.GATES):
        raise ledger.GateViolationError("unknown gate in gate state file")
    frozen = state.get("G3_FROZEN")
    if "G3_FROZEN" not in state or not isinstance(frozen, dict):
        raise ledger.GateViolationError("G4_LOCKED_READ needs G3_FROZEN first")
    if not isinstance(bundle_sha, str) or not _DIGEST.match(bundle_sha) \
            or frozen.get("frozen_bundle_sha256") != bundle_sha:
        raise ledger.GateViolationError("bundle does not match the frozen G3 bundle")
    if not isinstance(ledger_sha, str) or not _DIGEST.match(ledger_sha) \
            or frozen.get("final_ledger_sha256") != ledger_sha:
        raise ledger.GateViolationError("ledger sha256 differs from G3_FROZEN final_ledger_sha256")
    if G4_GATE in state:
        raise ledger.GateViolationError("G4_LOCKED_READ is already recorded and cannot be reopened or rerun")
    return state


def preflight_gate_state_readonly(gate_path: Path, *, bundle_sha: str, ledger_sha: str) -> dict:
    """Validate the gate state for the locked read without writing anything (no lock file is created).

    The gate file must be a regular file reached through no symbolic link, hold only known gates, pin this bundle
    and this ledger under ``G3_FROZEN`` and not hold ``G4_LOCKED_READ`` yet. Returns the state."""
    gate_path = Path(gate_path)
    _assert_gate_paths(gate_path)
    return _validated_gate_state(gate_path, bundle_sha, ledger_sha)


def consume_g4_locked_read_atomic(gate_path: Path, *, bundle_sha: str, ledger_sha: str, payload: Mapping) -> dict:
    """Record ``G4_LOCKED_READ`` once. Every check of ``preflight_gate_state_readonly`` is repeated inside the same
    exclusive lock that performs the write, so the checks and the record form one transaction."""
    gate_path = Path(gate_path)
    record = dict(payload)
    schema.canonical_json_bytes(record)                         # refuse an unserialisable payload before locking
    _assert_gate_paths(gate_path)
    with ledger._file_lock(gate_path):
        _assert_gate_paths(gate_path)
        state = _validated_gate_state(gate_path, bundle_sha, ledger_sha)
        state[G4_GATE] = record
        ledger._atomic_write(gate_path, schema.canonical_json_bytes(state))
        return state[G4_GATE]
