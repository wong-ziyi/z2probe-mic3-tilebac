# Copyright (c) 2026 Okayama University
# SPDX-License-Identifier: MIT
"""Frozen-pilot integrity check, the five-fold tune split and the M0 tune-only cell census.

Nothing here imports the frozen v1 pilot package. Its files are pinned by SHA-256 against the exact commit that
last changed each of them (``FROZEN_ANCHOR_COMMIT``), so the pin is not circular: the digest is checked against the
working tree *and* against the committed blob at the anchor. The v1 contour logic (border cutting, quadrant joining,
IM pairing) is re-implemented below from the same index files.

What the census reads: the split audit and four shared index files (``mrc_metadata_dev.csv``,
``tile_overlaps_dev.csv``, ``seam_geometry_dev.json``, ``dev_native_annotations.jsonl``). These shared files also hold
locked-map rows, and each is read and parsed in full; on load every row is filtered so that only rows of ``TUNE_IDS``
(``dev_fold`` 0 or 1 where present) are retained. Zero locked or sealed rows are retained in memory (asserted after
loading), and no MRC tile of any partition is opened: no pixel is read.

This module is a development-time audit tool. It is deliberately **not** listed in the release manifest's
``extra_copied`` runtime files: a public clone has neither the frozen pilot nor the git history it checks.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from .isolation import assert_not_sealed
from .schema import (BLOCK_PX, CONFORMAL_MIN_NC, FLANK_V2, LOCKED_IDS, PIXEL_NM, QUAD_PX, SEALED_IDS, TILE_PX,
                     TUNE_GROUPS, TUNE_IDS, sha256_file, tune_fold)

FROZEN_PILOT_SHA256 = {
    "src/mic_agent/pilot_1_19/__init__.py": "4db8ba73303ce931ee3a996db6088f5ceab0c3f8ba8dbeadcce5cacc67eed837",
    "src/mic_agent/pilot_1_19/baselines.py": "052cd873ef710139100bf0048b7ecc44d06d1cbba2b08102c85ee74fed828e7a",
    "src/mic_agent/pilot_1_19/blind_packet.py": "b53b8e56a8eb25d27bedbc149972fd085e84d05496247fdfebb617748bed9d31",
    "src/mic_agent/pilot_1_19/dp_snapper.py": "a61061fbe9556746dfa295f6bb222152385357e0f9d9b8b93dac67ab608dac9d",
    "src/mic_agent/pilot_1_19/io_mrc.py": "9b779a32ad01efc8e5a67cf214b73e7694b46bad828816a604842c51f58c7d86",
    "src/mic_agent/pilot_1_19/overlap_reg.py": "92bdf1a5685129bdb1eaa737ebd0c31396d17b91f2772ad2f54eae49c237dc16",
    "src/mic_agent/pilot_1_19/pipeline.py": "de70ed7206d89c7ad973a8fd78d256564e437f1a4b3abaa5e1c09aa5c8b7bfd6",
    "src/mic_agent/pilot_1_19/q9_diagnostics.py": "9666d7164d5a7d63d9bd3c02a07b17b8d1e2e8521e8c392be8b2bb81bb1dfd47",
    "src/mic_agent/pilot_1_19/records.py": "acb38e053eb43b3baf5af1e64718b557b9a06536e996266a95d68f3d80f0767a",
    "src/mic_agent/pilot_1_19/splices_lmin.py": "2f2822c5fdfb94d6ed0d54051659d170b02955b69b3a099334cca57209d4b4b6",
    "src/mic_agent/pilot_1_19/strip_unet.py": "a3847aa702e17f0cece6b8501516f9b787d4e94e0c4d0cbb60f67b711f98979a",
    "scripts/pilot_1_19_cli.py": "f2b98e5de553f63c8e4c2c6559534140c19a96b69d6929833f893107cacbefab",
    "scripts/mic_1_19_eval.py": "09c47fcf11985067dc815af05a52fce6c1d5adc248985b297074f09006f21167",
    "scripts/mic_bio_loss_registry.py": "a57009d95ace2657913e72e0362bcc12ef3eb122dd24961173d4b807e2ddd3db",
    "bench/results/2026-12-15-pilot-1-19-dev/NOTES.md":
        "db7841522c2004afd8ac9927a0d2734234b2fa9c15e2405f2fd3f0f879e02372",
    "bench/results/2026-12-15-pilot-1-19-dev/blind_seal.json":
        "996e07fe48f8cdfda954acaa3e135765e4742ba05f33ddaede07be746a084910",
    "bench/results/2026-12-15-pilot-1-19-dev/scoring_manifest.json":
        "bb02888bcd510c08938acc80e7fcef6a728500ff3e10bfe3ae6280c0491d0958",
    "bench/results/2026-12-15-pilot-1-19-dev/summary.json":
        "b77ce1cd9cbf541ed29504a5fa8a65324c62691a94e95ba5b1d4bc9be4f00788",
    "knowledge/selection/pilot_protocol_1_19_1_11_v1.md":
        "75117f61184dff7c94ae4f0056601712b8de1fc00ace0b856fc94f716450656f",
}
assert len(FROZEN_PILOT_SHA256) == 19

# The commit whose blob each pinned digest was taken from (the last commit that changed the file).
FROZEN_ANCHOR_COMMIT = {rel: "64e1978" for rel in FROZEN_PILOT_SHA256}
FROZEN_ANCHOR_COMMIT["bench/results/2026-12-15-pilot-1-19-dev/NOTES.md"] = "181f98f"
FROZEN_ANCHOR_COMMIT["scripts/mic_bio_loss_registry.py"] = "18a2551"
assert set(FROZEN_ANCHOR_COMMIT) == set(FROZEN_PILOT_SHA256)
assert sum(v == "64e1978" for v in FROZEN_ANCHOR_COMMIT.values()) == 17


# ------------------------------------------------------------------ frozen pilot integrity


def _git(root, *args, input_bytes=None, timeout=120):
    return subprocess.run(["git", "-C", str(root), *args], input=input_bytes, capture_output=True, timeout=timeout)


def _anchor_blob_digests(root, pairs) -> dict:
    """SHA-256 of ``<anchor>:<path>`` for each pair (same bytes as ``git show``), via one ``cat-file --batch``."""
    request = b"".join(f"{a}:{p}\n".encode() for a, p in pairs)
    out = _git(root, "cat-file", "--batch", input_bytes=request)
    if out.returncode != 0:
        raise RuntimeError(f"git cat-file exit {out.returncode}")
    data, pos, result = out.stdout, 0, {}
    for pair in pairs:
        end = data.index(b"\n", pos)
        header = data[pos:end].split()
        pos = end + 1
        if len(header) == 2 and header[1] == b"missing":
            result[pair] = None
            continue
        size = int(header[2])
        result[pair] = hashlib.sha256(data[pos:pos + size]).hexdigest()
        pos += size + 1
    return result


def verify_frozen_pilot_integrity(repo_root, digests=None, check_git: bool = True, anchors=None) -> dict:
    """Pinned digests against the working tree and, with ``check_git``, against the committed anchor blobs.

    Per file: ``working_tree_match`` (file SHA-256 equals the pin); with ``check_git`` also ``anchor_blob_match``
    (SHA-256 of ``<anchor>:<path>`` equals the pin), ``git_diff_clean`` (``git diff <anchor> -- <path>`` empty: no
    change since the anchor, staged or not) and ``git_status_clean`` (no ``git status --porcelain`` line). Fails
    closed: a missing file, a missing anchor, a git error or any mismatch gives ``ok: false``.
    """
    root = Path(repo_root)
    digests = dict(FROZEN_PILOT_SHA256 if digests is None else digests)
    anchors = dict(FROZEN_ANCHOR_COMMIT if anchors is None else anchors)
    files = {}
    for rel, want in sorted(digests.items()):
        try:
            got = sha256_file(root / rel)
        except OSError:
            got = None
        files[rel] = {"expected": want, "actual": got, "working_tree_match": got == want,
                      "anchor_commit": anchors.get(rel)}
    all_match = all(f["working_tree_match"] for f in files.values()) and len(files) > 0
    git = {"checked": bool(check_git), "clean": False, "porcelain": None, "error": None,
           "anchors_are_ancestors_of_head": None}
    git_ok = not check_git
    if check_git:
        try:
            if any(files[rel]["anchor_commit"] is None for rel in files):
                raise RuntimeError("a pinned file has no anchor commit")
            blobs = _anchor_blob_digests(root, [(files[rel]["anchor_commit"], rel) for rel in sorted(files)])
            changed = {}
            for anchor in sorted({f["anchor_commit"] for f in files.values()}):
                paths = sorted(r for r, f in files.items() if f["anchor_commit"] == anchor)
                out = _git(root, "diff", "--name-only", "--no-renames", anchor, "--", *paths)
                if out.returncode != 0:
                    raise RuntimeError(f"git diff exit {out.returncode}")
                changed[anchor] = set(out.stdout.decode().splitlines())
            ancestry = {}
            for anchor in sorted(changed):
                ancestry[anchor] = _git(root, "merge-base", "--is-ancestor", anchor, "HEAD").returncode == 0
            status = _git(root, "status", "--porcelain", "--", *sorted(files))
            if status.returncode != 0:
                raise RuntimeError(f"git status exit {status.returncode}")
            porcelain = status.stdout.decode().splitlines()
            for rel, f in files.items():
                f["anchor_blob_sha256"] = blobs[(f["anchor_commit"], rel)]
                f["anchor_blob_match"] = f["anchor_blob_sha256"] == f["expected"]
                f["git_diff_clean"] = rel not in changed[f["anchor_commit"]]
                f["git_status_clean"] = not any(line[3:] == rel for line in porcelain)
            git["porcelain"] = porcelain
            git["clean"] = not porcelain
            git["anchors_are_ancestors_of_head"] = ancestry
            git_ok = (git["clean"] and all(ancestry.values())
                      and all(f["anchor_blob_match"] and f["git_diff_clean"] and f["git_status_clean"]
                              for f in files.values()))
        except (OSError, subprocess.SubprocessError, RuntimeError, ValueError, KeyError) as exc:
            git["error"] = f"{type(exc).__name__}: {exc}"
            git_ok = False
    for f in files.values():
        f["match"] = f["working_tree_match"] and (not check_git or (
            f.get("anchor_blob_match") is True and f.get("git_diff_clean") is True
            and f.get("git_status_clean") is True))
    ok = all_match and git_ok
    return {"n_files": len(files), "all_match": all_match, "git": git, "ok": ok, "files": files}


# ------------------------------------------------------------------ split


def build_tune_folds(split_audit_path) -> dict:
    """The exact five-fold SearchMap split, checked against the split audit, with every invariant asserted."""
    audit = json.loads(Path(split_audit_path).read_text(encoding="utf-8"))
    dev = audit["dev_searchmaps"]
    tune = {m for m, v in dev.items() if int(v["dev_fold"]) in (0, 1)}
    locked = {m for m, v in dev.items() if int(v["dev_fold"]) in (2, 3)}
    sealed = set(audit["reserved_test_searchmaps"])
    assert tune == set(TUNE_IDS), "tune maps differ from the frozen groups"
    assert locked == set(LOCKED_IDS), "locked maps differ from the frozen list"
    assert sealed == set(SEALED_IDS), "sealed maps differ from the frozen list"
    assert len(tune) + len(locked) + len(sealed) == 19 and not (tune & locked or tune & sealed or locked & sealed)
    mops = [i for i, g in enumerate(TUNE_GROUPS) for m in g if dev[m]["media"] == "MOPSglu"]
    assert len(mops) == 2 and len(set(mops)) == 2, "MOPSglu maps must sit in distinct groups"
    folds = []
    for k in range(5):
        f = tune_fold(k)
        roles = [set(f[r]) for r in ("fit", "early_stop", "calibration", "eval")] + [locked, sealed]
        for i in range(len(roles)):
            for j in range(i + 1, len(roles)):
                assert not roles[i] & roles[j], f"fold {k}: roles {i} and {j} share a SearchMap"
        assert set(f["denoiser_train"]) <= set(f["fit"])
        assert set().union(*roles[:4]) == tune
        assert (len(f["fit"]), len(f["early_stop"]), len(f["calibration"]), len(f["eval"])) == (5, 1, 2, 2)
        folds.append(f)
    assert sorted(m for f in folds for m in f["eval"]) == sorted(tune)
    return {
        "schema": "split_1_19_v2",
        "groups": [list(g) for g in TUNE_GROUPS],
        "media": {m: dev[m]["media"] for m in sorted(tune | locked)},
        "folds": folds,
        "locked_dev": sorted(locked),
        "sealed_test": sorted(sealed),
        "counts": {"tune": len(tune), "locked_dev": len(locked), "sealed_test": len(sealed),
                   "total": len(tune) + len(locked) + len(sealed)},
        "labels": {"tune_summary": "selection_biased_tune_oof", "locked_dev": "dev_review_v2_prior_exposed"},
    }


# ------------------------------------------------------------------ v1 contour logic, re-implemented


def _signed_area(xy):
    x, y = np.asarray(xy, float).T
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def resample_closed(xy):
    xy = np.asarray(xy, float)
    if _signed_area(xy) < 0:
        xy = xy[::-1]
    closed = np.vstack((xy, xy[0]))
    step = np.hypot(*np.diff(closed, axis=0).T)
    closed = closed[np.r_[True, step > 1e-9]]
    s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(closed, axis=0).T))]
    n = max(8, int(round(s[-1])))
    at = np.linspace(0, s[-1], n, endpoint=False)
    return np.column_stack([np.interp(at, s, closed[:, k]) for k in range(2)])


def resample_open(xy):
    step = np.hypot(*np.diff(xy, axis=0).T)
    s = np.r_[0.0, np.cumsum(step)]
    keep = np.r_[True, step > 1e-9]
    at = np.arange(int(s[-1]) + 1, dtype=float)
    return np.column_stack([np.interp(at, s[keep], xy[keep, k]) for k in range(2)])


def on_border(xy, quad, margin=4.0):
    r, c = quad
    x, y = xy.T
    lo_x, hi_x, lo_y, hi_y = c * QUAD_PX, (c + 1) * QUAD_PX - 1, r * QUAD_PX, (r + 1) * QUAD_PX - 1
    sides = {"left": x <= lo_x + margin, "right": x >= hi_x - margin,
             "top": y <= lo_y + margin, "bottom": y >= hi_y - margin}
    outer, inner = np.zeros(len(xy), bool), np.zeros(len(xy), bool)
    for name, mask in sides.items():
        is_outer = (name == "left" and c == 0) or (name == "right" and c == 1) or \
                   (name == "top" and r == 0) or (name == "bottom" and r == 1)
        if is_outer:
            outer |= mask
        else:
            inner |= mask
    return outer, inner


def open_chains(xy, cut):
    if not cut.any():
        return [xy], True
    start = int(np.flatnonzero(cut)[0])
    xy, cut = np.roll(xy, -start, axis=0), np.roll(cut, -start)
    chains, current = [], []
    for point, bad in zip(xy, cut):
        if bad:
            if current:
                chains.append(np.array(current))
            current = []
        else:
            current.append(point)
    if current:
        chains.append(np.array(current))
    return chains, False


def join_chains(chains, gap=16.0, angle_deg=35.0):
    chains = [np.asarray(c, float) for c in chains if len(c) >= 12]
    joins = 0

    def tangent(chain, at_end):
        part = chain[-12:] if at_end else chain[:12]
        d = part[-1] - part[0]
        return d / max(np.hypot(*d), 1e-9)

    def link(a, b):
        d = b[0] - a[-1]
        dist = float(np.hypot(*d))
        if dist > gap or tangent(a, True) @ tangent(b, False) < np.cos(np.deg2rad(angle_deg)):
            return None
        return dist

    while True:
        best = None
        for i, a in enumerate(chains):
            for j, b in enumerate(chains):
                if i != j and (d := link(a, b)) is not None and (best is None or d < best[0]):
                    best = (d, i, j)
        if best is None:
            break
        _, i, j = best
        merged = np.vstack((chains[i], chains[j]))
        chains = [c for k, c in enumerate(chains) if k not in (i, j)] + [merged]
        joins += 1
    out = []
    for c in chains:
        closed = len(c) > 60 and link(c, c) is not None
        joins += int(closed)
        out.append((c, closed))
    return out, joins


def smooth_curve(xy, closed, sigma=8.0):
    if closed:
        return gaussian_filter1d(xy, sigma, axis=0, mode="wrap")
    trend = np.linspace(0, 1, len(xy))[:, None] * (xy[-1] - xy[0]) + xy[0]
    res = xy - trend
    pad = min(len(xy) - 1, int(4 * sigma))
    ext = np.vstack((-res[pad:0:-1], res, -res[-2:-pad - 2:-1]))
    return gaussian_filter1d(ext, sigma, axis=0)[pad:pad + len(xy)] + trend


def outward_normals(xy, closed):
    tangent = (np.roll(xy, -1, axis=0) - np.roll(xy, 1, axis=0)) if closed else np.gradient(xy, axis=0)
    tangent = tangent / np.maximum(np.hypot(*tangent.T), 1e-9)[:, None]
    return np.column_stack((tangent[:, 1], -tangent[:, 0]))


class IndexData:
    """Tune-only view of the index files.

    ``mrc_metadata_dev.csv``, ``tile_overlaps_dev.csv``, ``seam_geometry_dev.json`` and
    ``dev_native_annotations.jsonl`` also hold rows of the locked SearchMaps. Each file is read and parsed in full,
    and on load a row is retained only if its ``searchmap_id`` is in ``allowed_maps`` (a subset of ``TUNE_IDS``)
    and, where the file has a ``dev_fold`` field, ``dev_fold`` is 0 or 1. After loading, every container is
    asserted free of locked and sealed IDs before any census count is computed. No MRC tile is opened.
    """

    def __init__(self, data_root, maps=TUNE_IDS):
        assert_not_sealed(data_root)
        self.root = Path(data_root)
        self.maps = sorted(maps)
        allowed_maps = frozenset(self.maps)
        if not allowed_maps <= TUNE_IDS or allowed_maps & (LOCKED_IDS | SEALED_IDS):
            raise PermissionError("the census reads tune SearchMaps only")
        self.allowed_maps = allowed_maps

        def keep(row) -> bool:
            if row.get("searchmap_id") not in allowed_maps:
                return False
            if "dev_fold" in row and int(row["dev_fold"]) not in (0, 1):
                raise PermissionError("a tune SearchMap row carries a locked dev_fold")
            return True

        audit = json.loads(self._text("index/split_audit.json"))
        self.media = {m: audit["dev_searchmaps"][m]["media"] for m in self.maps}
        self.fold = {m: int(audit["dev_searchmaps"][m]["dev_fold"]) for m in self.maps}
        if any(f not in (0, 1) for f in self.fold.values()):
            raise PermissionError("split audit puts an allowed SearchMap outside dev_fold 0-1")
        self.order, self.defocus_um, self.applied_defocus_um = {}, {}, {}
        for row in csv.DictReader(self._text("index/mrc_metadata_dev.csv").splitlines()):
            if not keep(row):
                continue
            if row["kind"] == "tile":
                self.order[(row["searchmap_id"], row["tile_stem"])] = int(row["acq_order_idx"])
            elif row["kind"] == "stitched_montage":
                self.defocus_um[row["searchmap_id"]] = float(row["defocus_um"])
                self.applied_defocus_um[row["searchmap_id"]] = float(row["applied_defocus_um"])
        self.overlap_rows = [r for r in csv.DictReader(self._text("index/tile_overlaps_dev.csv").splitlines())
                             if keep(r)]
        seams = json.loads(self._text("aligned/seam_geometry_dev.json"))
        self.seams = {m: seams[m]["tiles"] for m in sorted(seams) if m in allowed_maps}
        self.annotations, self.quads = {}, {}
        for line in self._text("annotations/dev_native_annotations.jsonl").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if not keep(row):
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
        self.assert_tune_only()

    def loaded_searchmaps(self) -> dict:
        """SearchMap IDs present in each loaded container."""
        return {
            "media": set(self.media), "fold": set(self.fold),
            "order": {m for m, _ in self.order}, "defocus_um": set(self.defocus_um),
            "applied_defocus_um": set(self.applied_defocus_um),
            "overlap_rows": {r["searchmap_id"] for r in self.overlap_rows},
            "seams": set(self.seams),
            "ids_named_inside_seams": {i for i in LOCKED_IDS | SEALED_IDS if i in str(self.seams)},
            "annotations": {m for m, _ in self.annotations}, "quads": {m for m, _ in self.quads},
        }

    def assert_tune_only(self) -> None:
        forbidden = LOCKED_IDS | SEALED_IDS
        for name, ids in self.loaded_searchmaps().items():
            if ids & forbidden or not ids <= self.allowed_maps:
                raise PermissionError(f"container {name!r} holds a non-tune SearchMap")

    def _text(self, rel):
        path = self.root / rel
        assert_not_sealed(path)
        return path.read_text(encoding="utf-8")

    def defocus_stratum(self, m):
        return "-10um" if self.defocus_um[m] <= -7.5 else "-5um"


def build_cells(data: IndexData, searchmap, tile, stats=None):
    """IM/OM pairing with border cutting and continuous quadrant joining (v1 rule, re-implemented)."""
    stats = stats if stats is not None else Counter()
    items = data.annotations.get((searchmap, tile), [])
    all_chains = {"IM": [], "OM": []}
    owner = {"IM": [], "OM": []}
    for item in items:
        ring = resample_closed(item["xy"])
        outer, inner = on_border(ring, item["quad"])
        stats["polygons"] += 1
        stats[f"polygons_{item['boundary']}"] += 1
        stats["outer_border_polygons"] += int(outer.any())
        stats["inner_border_polygons"] += int(inner.any() and not outer.any())
        stats["interior_polygons"] += int(not (outer | inner).any())
        chains, _ = open_chains(ring, outer | inner)
        if not (outer | inner).any():
            all_chains[item["boundary"]].append((ring, True, 0, (item["ann_id"],)))
        else:
            owner[item["boundary"]] += [(c, item["ann_id"]) for c in chains]
    for boundary in ("IM", "OM"):
        merged, joins = join_chains([c for c, _ in owner[boundary]])
        stats["repaired_joins"] += joins
        for chain, closed in merged:
            tree = cKDTree(chain)
            ids = tuple(sorted({a for c, a in owner[boundary]
                                if len(c) >= 12 and tree.query(c[len(c) // 2])[0] < 0.5}))
            stats["repaired_polygons"] += len(ids) if len(ids) > 1 else 0
            stats[f"joined_partner_polygons_{boundary}"] += len(ids) if len(ids) > 1 else 0
            all_chains[boundary].append((chain, closed, joins, ids))
    cells = []
    im_points = [(resample_open(c) if not closed else c) for c, closed, _, _ in all_chains["IM"]]
    for index, (chain, closed, _, ids) in enumerate(sorted(all_chains["OM"], key=lambda t: t[3])):
        xy = resample_closed(chain) if closed else resample_open(chain)
        if len(xy) < 96:
            stats["chains_dropped_short"] += 1
            continue
        xy = smooth_curve(xy, closed)
        xy = resample_closed(xy) if closed else resample_open(xy)
        normal = outward_normals(xy, closed)
        offset = np.full(len(xy), np.nan)
        nearest = np.full(len(xy), 1.5)
        if im_points:
            tree = cKDTree(np.vstack(im_points))
            for r in np.arange(-24, -2.5, 0.5):
                d, _ = tree.query(xy + r * normal, distance_upper_bound=1.5)
                hit = d < nearest
                offset[hit], nearest[hit] = r, d[hit]
        good = np.isfinite(offset)
        if good.mean() < 0.5:
            stats["chains_without_im"] += 1
            continue
        s = np.arange(len(xy))
        offset = gaussian_filter1d(np.interp(s, s[good], offset[good]), 8.0, mode="wrap" if closed else "nearest")
        cells.append({"cell_id": f"{tile}_c{'-'.join(map(str, ids))}_{index}", "searchmap": searchmap,
                      "tile": tile, "closed": bool(closed), "xy": xy, "normal": normal, "im_offset": offset,
                      "ann_ids": ids})
    return cells


# ------------------------------------------------------------------ M0 census measures


def annotated_points(data, searchmap, tile):
    points, owner = [], []
    for item in data.annotations.get((searchmap, tile), []):
        ring = resample_closed(item["xy"])
        outer, inner = on_border(ring, item["quad"])
        keep = ~(outer | inner)
        points.append(ring[keep][::2])
        owner.append(np.full(len(points[-1]), item["ann_id"]))
    if not points:
        return np.zeros((0, 2)), np.zeros(0, int)
    return np.vstack(points), np.concatenate(owner)


def initial_shift(seams, a, b):
    """Translation mapping tile ``b`` coordinates into tile ``a`` from the montage geometry."""
    ab = next((n for n in seams.get(a, []) if n["neighbor_tile"] == b), None)
    ba = next((n for n in seams.get(b, []) if n["neighbor_tile"] == a), None)
    if ab is None or ba is None:
        return None
    return np.array([ab["overlap_x0_native"] - ba["overlap_x0_native"],
                     ab["overlap_y0_native"] - ba["overlap_y0_native"]], float)


def in_overlap(xy, seam):
    return ((xy[:, 0] > seam["overlap_x0_native"]) & (xy[:, 0] < seam["overlap_x1_native"])
            & (xy[:, 1] > seam["overlap_y0_native"]) & (xy[:, 1] < seam["overlap_y1_native"]))


def seam_distance(xy, seam):
    vertical = (seam["overlap_x1_native"] - seam["overlap_x0_native"]
                < seam["overlap_y1_native"] - seam["overlap_y0_native"])
    return np.abs(xy[:, 0] - seam["seam_mid_x_native"]) if vertical else np.abs(xy[:, 1] - seam["seam_mid_y_native"])


def runs(mask, minimum=1):
    edge = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return [(int(a), int(b)) for a, b in zip(edge[::2], edge[1::2]) if b - a >= minimum]


def circular_runs(mask):
    """Contiguous True runs of a closed ring (a run may wrap). A fully True ring is one run of its length."""
    n = len(mask)
    if mask.all():
        return [n]
    if not mask.any():
        return []
    start = int(np.flatnonzero(~mask)[0])
    return [b - a for a, b in runs(np.roll(mask, -start))]


def blocks_in_run(length, block=BLOCK_PX, flank=FLANK_V2):
    """(packed, strict) non-overlapping 192-row blocks with 32-px flanks inside one contiguous run.

    packed: blocks laid end to end with one flank at each end of the run, floor((n - 2F) / 192).
    strict: every block carries both of its own flanks, floor(n / (192 + 2F)).
    """
    packed = max(0, (length - 2 * flank) // block)
    strict = length // (block + 2 * flank)
    return int(packed), int(strict)


def duplicate_rows(data, cell):
    """Rows an earlier exposure also carries with its own annotation (the earlier exposure supplies the arc)."""
    m, tile = cell["searchmap"], cell["tile"]
    dup = np.zeros(len(cell["xy"]), bool)
    for seam in data.seams.get(m, {}).get(tile, []):
        other = seam["neighbor_tile"]
        if (m, other) not in data.annotations or data.order[(m, other)] >= data.order[(m, tile)]:
            continue
        shift = initial_shift(data.seams[m], other, tile)
        inside = in_overlap(cell["xy"], seam)
        if shift is None or not inside.any():
            continue
        points, _ = annotated_points(data, m, other)
        near = np.isfinite(cKDTree(points).query(cell["xy"] + shift, distance_upper_bound=110)[0])
        if near[inside].mean() > 0.5:
            dup |= inside
    return dup


MS0_EDGE_PX = FLANK_V2                # MS0: <= 32 px from the outer tile edge (inclusive)
MS2_SEAM_PX = 64                      # MS2: <= 64 px from a montage seam midline (inclusive)
MS3_NEIGHBOUR_PX = 20.0               # MS3: <= 20 px from another cell's contour (inclusive)


def inclusive_bound(distance: float) -> float:
    """``cKDTree.query(distance_upper_bound=d)`` keeps only neighbours with ``dist < d`` (strict; verified on scipy
    1.18). The next float above ``d`` makes the test ``dist <= d``."""
    return float(np.nextafter(float(distance), np.inf))


def ms0_edge_mask(xy, edge_px=MS0_EDGE_PX):
    """Rows within ``edge_px`` (inclusive) of the outer tile edge (pixel 0 or ``TILE_PX - 1``)."""
    x, y = np.asarray(xy, float).T
    hi = TILE_PX - 1 - edge_px
    return (x <= edge_px) | (y <= edge_px) | (x >= hi) | (y >= hi)


def seam_band_mask(xy, seam, band_px=MS2_SEAM_PX):
    """Rows within ``band_px`` (inclusive) of the seam midline and inside the overlap strip +/- ``band_px``."""
    xy = np.asarray(xy, float)
    x, y = xy.T
    band = seam_distance(xy, seam) <= band_px
    lo_x, hi_x = seam["overlap_x0_native"] - band_px, seam["overlap_x1_native"] + band_px
    lo_y, hi_y = seam["overlap_y0_native"] - band_px, seam["overlap_y1_native"] + band_px
    return band & (x >= lo_x) & (x <= hi_x) & (y >= lo_y) & (y <= hi_y)


def within_distance(tree, query_xy, distance):
    """Rows of ``query_xy`` with a ``tree`` point at distance ``<= distance`` (inclusive)."""
    return np.isfinite(tree.query(query_xy, distance_upper_bound=inclusive_bound(distance))[0])


def neighbour_rows(points, owner, cell, distance=MS3_NEIGHBOUR_PX):
    """MS3 (annotation part only): rows whose OM or IM prior lies within 20 px (inclusive) of another cell's
    contour."""
    if not len(points):
        return np.zeros(len(cell["xy"]), bool)
    own = set(cell["ann_ids"])
    im_curve = cell["xy"] + cell["im_offset"][:, None] * cell["normal"]
    for curve in (cell["xy"], im_curve):
        tree = cKDTree(curve)
        for ann in np.unique(owner):
            d, _ = tree.query(points[owner == ann], distance_upper_bound=4.0)
            if np.isfinite(d).mean() > 0.3 and np.isfinite(d).sum() > 30:
                own.add(int(ann))
    others = points[~np.isin(owner, list(own))]
    if not len(others):
        return np.zeros(len(cell["xy"]), bool)
    tree = cKDTree(others)
    return within_distance(tree, cell["xy"], distance) | within_distance(tree, im_curve, distance)


def row_partition(data, cell, points, owner):
    """Annotation-only measurability masks of the OM rows (first match wins): MS0, MS1, MS2, MS3 and the rest."""
    xy = cell["xy"]
    n = len(xy)
    ms0 = ms0_edge_mask(xy)
    ms1 = np.zeros(n, bool)
    if not cell["closed"]:
        for end, rows in ((xy[0], slice(0, FLANK_V2)), (xy[-1], slice(max(n - FLANK_V2, 0), n))):
            near_outer = min(end[0], end[1], TILE_PX - 1 - end[0], TILE_PX - 1 - end[1]) <= FLANK_V2 + 4
            (ms0 if near_outer else ms1)[rows] = True
    ms1 &= ~ms0
    ms2 = np.zeros(n, bool)
    for seam in data.seams.get(cell["searchmap"], {}).get(cell["tile"], []):
        ms2 |= seam_band_mask(xy, seam)
    ms2 &= ~(ms0 | ms1)
    ms3 = neighbour_rows(points, owner, cell) & ~(ms0 | ms1 | ms2)
    rest = ~(ms0 | ms1 | ms2 | ms3)
    return {"MS0": ms0, "MS1": ms1, "MS2": ms2, "MS3": ms3, "REST": rest}


def _block_count(mask, closed):
    lengths = circular_runs(mask) if closed else [b - a for a, b in runs(mask)]
    packed = sum(blocks_in_run(L)[0] for L in lengths)
    strict = sum(blocks_in_run(L)[1] for L in lengths)
    return packed, strict


def cell_census(data, cell, points, owner):
    part = row_partition(data, cell, points, owner)
    dup = duplicate_rows(data, cell)
    n = len(cell["xy"])
    single = ~(part["MS0"] | part["MS1"] | part["MS3"]) & ~dup          # MS2 kept: seam band reported apart
    strict_mask = part["REST"] & ~dup                                     # MS0..MS3 and duplicates removed
    packed_a, strict_a = _block_count(single, cell["closed"])
    packed_b, strict_b = _block_count(strict_mask, cell["closed"])
    complete = bool(cell["closed"] and not (part["MS0"] | part["MS1"] | part["MS2"]).any())
    return {
        "cell_id": cell["cell_id"], "searchmap": cell["searchmap"], "tile": cell["tile"],
        "closed": bool(cell["closed"]), "complete": complete, "rows": int(n),
        "duplicate_rows": int(dup.sum()),
        "ms_rows": {k: int(v.sum()) for k, v in part.items()},
        "eligible_rows_excl_ms013": int(single.sum()),
        "eligible_rows_excl_ms0123": int(strict_mask.sum()),
        "blocks_packed_excl_ms013": packed_a, "blocks_strict_excl_ms013": strict_a,
        "blocks_packed_excl_ms0123": packed_b, "blocks_strict_excl_ms0123": strict_b,
    }


def overlap_arcs(data, cells_by_tile):
    """Candidate physical overlap arcs (>= 96 rows), deduplicated across the two exposures of a tile pair."""
    raw = []
    for (m, tile), cells in sorted(cells_by_tile.items()):
        for cell in cells:
            for seam in data.seams.get(m, {}).get(tile, []):
                for a, b in runs(in_overlap(cell["xy"], seam), 96):
                    raw.append({"map": m, "tile_a": tile, "tile_b": seam["neighbor_tile"], "cell": cell["cell_id"],
                                "row0": a, "n_rows": b - a, "xy": cell["xy"][a:b],
                                "partner_annotated": (m, seam["neighbor_tile"]) in data.annotations})
    raw.sort(key=lambda r: (r["map"], data.order[(r["map"], r["tile_a"])], r["cell"], r["row0"]))
    kept = []
    for arc in raw:
        arc["duplicate_of"] = None
        for other in kept:
            if other["map"] != arc["map"] or (other["tile_a"], other["tile_b"]) != (arc["tile_b"], arc["tile_a"]):
                continue
            shift = initial_shift(data.seams[arc["map"]], other["tile_a"], arc["tile_a"])
            if shift is None:
                continue
            d = cKDTree(other["xy"]).query(arc["xy"] + shift)[0]
            if np.median(d) < 110:
                arc["duplicate_of"] = other["cell"]
                break
        if arc["duplicate_of"] is None:
            kept.append(arc)
    return raw, kept


def _sum(rows, key):
    return int(sum(r[key] for r in rows))


def _summary(cells, arcs):
    return {
        "cells": len(cells),
        "cells_closed": sum(c["closed"] for c in cells),
        "cells_open": sum(not c["closed"] for c in cells),
        "cells_complete": sum(c["complete"] for c in cells),
        "cells_incomplete": sum(not c["complete"] for c in cells),
        "rows_total": _sum(cells, "rows"),
        "eligible_rows_excl_ms013": _sum(cells, "eligible_rows_excl_ms013"),
        "eligible_nm_excl_ms013": round(_sum(cells, "eligible_rows_excl_ms013") * PIXEL_NM, 1),
        "eligible_rows_excl_ms0123": _sum(cells, "eligible_rows_excl_ms0123"),
        "eligible_nm_excl_ms0123": round(_sum(cells, "eligible_rows_excl_ms0123") * PIXEL_NM, 1),
        "blocks_packed_excl_ms013": _sum(cells, "blocks_packed_excl_ms013"),
        "blocks_strict_excl_ms013": _sum(cells, "blocks_strict_excl_ms013"),
        "blocks_packed_excl_ms0123": _sum(cells, "blocks_packed_excl_ms0123"),
        "blocks_strict_excl_ms0123": _sum(cells, "blocks_strict_excl_ms0123"),
        "n_c_cells_with_block_excl_ms013": sum(c["blocks_packed_excl_ms013"] > 0 for c in cells),
        "n_c_cells_with_block_excl_ms0123": sum(c["blocks_packed_excl_ms0123"] > 0 for c in cells),
        "overlap_arcs_ge96": len(arcs),
        "overlap_arcs_ge256": sum(a["n_rows"] >= BLOCK_PX + 2 * FLANK_V2 for a in arcs),
        "overlap_arcs_partner_annotated_ge96": sum(a["partner_annotated"] for a in arcs),
        "overlap_replicated_blocks_packed": int(sum(blocks_in_run(a["n_rows"])[0] for a in arcs)),
    }


DETECTION_MODES = ("single_view", "fused_T_F", "IUT")
REPLICATED_MODES = ("fused_T_F", "IUT")
REPLICATED_MIN_ROWS = BLOCK_PX + 2 * FLANK_V2          # 256 rows: one 192-row block with both 32-px flanks
INTACT_FLOOR, SHAM_FLOOR = 100, 50
MEMBRANE_NOTE = ("IM and OM counts are identical at M0 by construction: the IM prior of a cell is sampled along the "
                 "OM normals of the same paired cell, so both membranes share one row coordinate, one MS0-MS3 "
                 "annotation partition and one duplicate mask. They diverge only at M1/M2, when per-membrane MS4 "
                 "(geometry), MS5 (readability / SNR) and clutter exclusions are measured on real MRC pixels.")
REPLICATED_NOTE = ("fused_T_F and IUT need both exposures of one physical arc, so their counts come only from the "
                   "deduplicated physical overlap arcs (earlier exposure kept) with >= 256 rows (192 + 2 x 32), one "
                   "packed / strict 192-row block per qualifying run; n_c counts distinct (SearchMap, cell) pairs "
                   "contributing >= 1 such block. Overlap arcs are counted before MS0/MS1/MS3 exclusion, so these are "
                   "upper bounds. Replicated conformal status is UNRESOLVED unless n_c >= 99, blocks >= 100 intact and "
                   "blocks >= 50 sham.")


def _availability(n_c: int, cells: int, packed: int, strict: int, replicated: bool, arcs=None) -> dict:
    """One census leaf: calibration-cell availability, block counts, conformal status and control floors."""
    floors_ok = packed >= INTACT_FLOOR and packed >= SHAM_FLOOR
    resolvable = n_c >= CONFORMAL_MIN_NC and (floors_ok or not replicated)
    leaf = {"status": "M0_ANNOTATION_UPPER_BOUND_ESTIMATE", "n_c": int(n_c), "cells": int(cells),
            "blocks_packed": int(packed), "blocks_strict": int(strict),
            "conformal_status": "CONFORMAL_1PCT_RESOLVABLE" if resolvable else "UNRESOLVED",
            "alpha_min": round(1.0 / (n_c + 1), 6),
            "intact_floor_100_met": bool(packed >= INTACT_FLOOR), "sham_floor_50_met": bool(packed >= SHAM_FLOOR)}
    if arcs is not None:
        leaf["overlap_arcs_ge256"] = int(arcs)
    return leaf


def mode_availability(records, arcs, maps) -> dict:
    """``{mode: {membrane: leaf}}`` for the SearchMaps ``maps`` (see ``MEMBRANE_NOTE`` and ``REPLICATED_NOTE``)."""
    maps = set(maps)
    cells = [r for r in records if r["searchmap"] in maps]
    single = _availability(sum(r["blocks_packed_excl_ms0123"] > 0 for r in cells), len(cells),
                           _sum(cells, "blocks_packed_excl_ms0123"), _sum(cells, "blocks_strict_excl_ms0123"),
                           replicated=False)
    qualifying = [a for a in arcs if a["map"] in maps and a["n_rows"] >= REPLICATED_MIN_ROWS]
    blocks = [blocks_in_run(a["n_rows"]) for a in qualifying]
    contributing = {(a["map"], a["cell"]) for a, (p, _) in zip(qualifying, blocks) if p >= 1}
    replicated = _availability(len(contributing), len(contributing), sum(p for p, _ in blocks),
                               sum(s for _, s in blocks), replicated=True, arcs=len(qualifying))
    out = {"single_view": {mem: dict(single) for mem in ("IM", "OM")}}
    for mode in REPLICATED_MODES:
        out[mode] = {mem: dict(replicated) for mem in ("IM", "OM")}
    return out


M0_ESTIMATE_STATUS = "M0_ANNOTATION_UPPER_BOUND_ESTIMATE"
M0_ESTIMATE_NOTE = ("NOT final pruning denominators. Annotation-level upper bounds counted before any MRC pixel is "
                    "read. Exact per-membrane, per-mode N_final trial denominators are frozen at M1/M2 after real MRC "
                    "readability, clutter and LWO DP evaluation, and only then is exact futility pruning enabled.")


def run_tune_cell_census(data_root, split_spec) -> dict:
    """Exact annotation-level census over the 10 tune SearchMaps (no pixel read, no locked or sealed path)."""
    data = IndexData(data_root, TUNE_IDS)
    data.assert_tune_only()
    stats_by_map = defaultdict(Counter)
    cells_by_tile, records = {}, []
    for (m, tile) in sorted(data.annotations):
        stats = stats_by_map[m]
        stats["tiles_annotated"] += 1
        cells = build_cells(data, m, tile, stats)
        cells_by_tile[(m, tile)] = cells
        points, owner = annotated_points(data, m, tile)
        records += [cell_census(data, c, points, owner) for c in cells]
    raw_arcs, arcs = overlap_arcs(data, cells_by_tile)

    def subset(maps):
        maps = set(maps)
        return _summary([r for r in records if r["searchmap"] in maps], [a for a in arcs if a["map"] in maps])

    per_map = {}
    for m in data.maps:
        s = subset([m])
        s.update({"media": data.media[m], "dev_fold": data.fold[m], "defocus_um": data.defocus_um[m],
                  "applied_defocus_um": data.applied_defocus_um[m], "defocus_stratum": data.defocus_stratum(m),
                  "polygon_stats": dict(sorted(stats_by_map[m].items()))})
        per_map[m] = s
    folds = []
    for f in split_spec["folds"]:
        cal = subset(f["calibration"])
        n_c = cal["n_c_cells_with_block_excl_ms0123"]
        folds.append({"fold": f["fold"], "calibration": f["calibration"], "eval": f["eval"],
                      "calibration_summary": cal, "eval_summary": subset(f["eval"]),
                      "fit_plus_early_stop_summary": subset(f["fit"] + f["early_stop"]),
                      "n_c_calibration": n_c, "alpha_min": round(1.0 / (n_c + 1), 6),
                      "in_fold_threshold_label": "observed_screen_only" if n_c < CONFORMAL_MIN_NC
                      else "conformal_1pct_resolvable"})
    pooled = subset(data.maps)
    n_c_pooled = pooled["n_c_cells_with_block_excl_ms0123"]
    n_c_pooled_loose = pooled["n_c_cells_with_block_excl_ms013"]
    totals = Counter()
    for m in data.maps:
        totals.update(stats_by_map[m])
    by_medium = {k: subset([m for m in data.maps if data.media[m] == k]) for k in sorted(set(data.media.values()))}
    by_defocus = {k: subset([m for m in data.maps if data.defocus_stratum(m) == k])
                  for k in sorted({data.defocus_stratum(m) for m in data.maps})}
    by_dev_fold = {str(k): subset([m for m in data.maps if data.fold[m] == k]) for k in (0, 1)}
    denominators = {
        "status": M0_ESTIMATE_STATUS,
        "final_denominators_frozen": False,
        "futility_pruning_enabled": False,
        "note": M0_ESTIMATE_NOTE,
        "unit":"one 192-row (408 nm) block with 32-px flanks; annotation-level upper bound before clutter, "
                "readability, snapping or MS4/MS5 exclusions (no pixel read at M0)",
        "per_membrane_note": "IM rows are defined along the OM normals of the same paired cell, so the IM and OM "
                             "block denominators are identical at M0",
        "single_view": {mem: {"N_intact_final": pooled["blocks_packed_excl_ms0123"],
                              "N_sham_final": pooled["blocks_packed_excl_ms0123"],
                              "N_408_final": pooled["blocks_packed_excl_ms0123"]} for mem in ("IM", "OM")},
        "single_view_strict_flanks": {mem: {"N_intact_final": pooled["blocks_strict_excl_ms0123"],
                                            "N_sham_final": pooled["blocks_strict_excl_ms0123"],
                                            "N_408_final": pooled["blocks_strict_excl_ms0123"]}
                                      for mem in ("IM", "OM")},
        "replicated_overlap": {mem: {"N_intact_final": pooled["overlap_replicated_blocks_packed"],
                                     "N_sham_final": pooled["overlap_replicated_blocks_packed"],
                                     "N_408_final": pooled["overlap_replicated_blocks_packed"]}
                               for mem in ("IM", "OM")},
        "floors_64e1978": {"shams": 50, "intact": 100, "injections_per_length": 30, "maps": 3},
        "by_mode_reference": "by_membrane_by_mode (single_view, fused_T_F, IUT per fold and pooled)",
    }
    by_membrane_by_mode = {
        "status": M0_ESTIMATE_STATUS,
        "note": M0_ESTIMATE_NOTE,
        "modes": list(DETECTION_MODES),
        "membranes": ["IM", "OM"],
        "membrane_note": MEMBRANE_NOTE,
        "replicated_note": REPLICATED_NOTE,
        "single_view_source": "per-cell 192-row blocks after MS0-MS3 and duplicate exclusion (packed / strict "
                              "flanks); n_c = cells with >= 1 packed block",
        "floors": {"n_c_min": CONFORMAL_MIN_NC, "intact": INTACT_FLOOR, "sham": SHAM_FLOOR},
        "pooled_10_maps": {"status": M0_ESTIMATE_STATUS, "maps": list(data.maps),
                           "by_mode": mode_availability(records, arcs, data.maps)},
        "folds": [{"status": M0_ESTIMATE_STATUS, "fold": f["fold"], "calibration": list(f["calibration"]),
                   "by_mode": mode_availability(records, arcs, f["calibration"])} for f in split_spec["folds"]],
    }
    return {
        "schema": "tune_cell_census_v1",
        "status": M0_ESTIMATE_STATUS,
        "scope": "tune dev_fold 0-1 only (10 SearchMaps). The split audit and the four shared index files are read "
                 "and parsed in full, and on load only TUNE_IDS rows are retained: zero locked_dev or sealed_test "
                 "rows are retained in memory, no MRC tile is opened and zero pixels are read",
        "maps": data.maps,
        "flank_px": FLANK_V2, "block_px": BLOCK_PX, "pixel_nm": PIXEL_NM,
        "definitions": {
            "cell": "OM chain >= 96 rows after v1 border cutting and continuous quadrant joining, paired with an IM "
                    "prior on >= 50% of rows",
            "complete": "closed contour with zero MS0-MS2 rows",
            "MS0": "<= 32 px from the outer tile edge (inclusive), or within 32 rows of a contour end at the outer "
                   "edge",
            "MS1": "within 32 rows of a contour end cut at an un-stitched quadrant line",
            "MS2": "<= 64 px from a montage seam midline (inclusive; inside the overlap strip +/- 64 px)",
            "MS3": "annotation part only: OM or IM prior <= 20 px (inclusive) from another cell's contour",
            "duplicate": "rows an earlier exposure supplies (earlier acquisition keeps the arc)",
            "n_c": "cells with >= 1 packed 192-row block after MS0-MS3 and duplicate exclusion (1 block per cell)",
            "overlap_arc": "run of >= 96 cell rows inside a seam overlap strip; the two exposures of one physical "
                           "arc are merged (median distance < 110 px after the montage shift; earlier exposure kept)",
        },
        "polygon_totals": dict(sorted(totals.items())),
        "pooled_10_maps": pooled,
        "by_medium": by_medium,
        "by_defocus_stratum": by_defocus,
        "by_dev_fold": by_dev_fold,
        "per_map": per_map,
        "folds": folds,
        "conformal_audit": {
            "status": M0_ESTIMATE_STATUS,
            "note": M0_ESTIMATE_NOTE,
            "n_c_pooled_10_maps": n_c_pooled,
            "n_c_pooled_10_maps_excl_ms013_only": n_c_pooled_loose,
            "n_c_min_required": CONFORMAL_MIN_NC,
            "pooled_status": "CONFORMAL_1PCT_RESOLVABLE" if n_c_pooled >= CONFORMAL_MIN_NC else "UNRESOLVED",
            "pooled_alpha_min": round(1.0 / (n_c_pooled + 1), 6),
            "per_fold_n_c_calibration": [f["n_c_calibration"] for f in folds],
            "per_fold_label": "observed_screen_only" if all(f["n_c_calibration"] < CONFORMAL_MIN_NC for f in folds)
            else "mixed",
            "caveat": "annotation-level upper bound: clutter, readability and geometry exclusions at M1 can only "
                      "lower n_c",
        },
        "overlap_arcs": {"raw_candidates_ge96": len(raw_arcs), "physical_ge96": len(arcs),
                         "physical_ge256": sum(a["n_rows"] >= BLOCK_PX + 2 * FLANK_V2 for a in arcs),
                         "maps_with_physical_arcs": len({a["map"] for a in arcs}),
                         "partner_annotated_ge96": sum(a["partner_annotated"] for a in arcs)},
        "e1_futility_denominators": denominators,
        "by_membrane_by_mode": by_membrane_by_mode,
        "cells": records,
    }


def finite_or_none(x):
    return x if isinstance(x, (int, float)) and math.isfinite(x) else None
