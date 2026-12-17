# Copyright (c) 2026 Okayama University
# SPDX-License-Identifier: MIT
"""Blind ``Q_eval`` packet of the single locked read (M4). Standard library only.

``build_q_eval_packet`` turns the locked-dev candidate arcs into the frozen human-review packet: 24 distinct
physical arcs in the strata ``{paired_loss: 6, cross_view_disagreement: 4, geometry_anomaly: 4, seam_edge: 4,
intact: 6}``, at most one arc per cell and five per SearchMap, six hidden repeats and a separate strip of four
synthetic calibration items of at least 306 nm. Arcs are never reused: several exposures or views of one
``physical_arc_id`` count as one arc. The packet is disjoint from ``Q_acquire`` in SearchMap, cell and arc.

A packet that cannot be filled is not redrawn and not relaxed: the result is ``INSUFFICIENT_PACKET``, which blocks
every detection claim level. Feasibility is decided exactly (a maximum flow over stratum, arc, cell and SearchMap
capacities), so the answer never depends on the order of the input or on the seed.

``commit_q_eval_packet`` binds the packet and the predictions with a salted SHA-256 before any human rating
exists. ``evaluate_q_eval_submission`` is the fail-closed join of a submitted review with ``schema.eval_g4``.
The public ``blind_items`` carry no stratum, no model output and no repeat flag; the mapping back to arcs lives in
``blind_key`` only and must be kept from the reviewer until the ratings are locked.
"""

from __future__ import annotations

import hashlib
import math
import re
import secrets
from collections.abc import Mapping

from .schema import LOCKED_IDS, PIXEL_NM, SEALED_IDS, TUNE_IDS, eval_g4, sha256_json

PACKET_SCHEMA = "tb_1_19_q_eval_blind_manifest_v1"
PREDICTIONS_SCHEMA = "tb_1_19_predictions_sha256_v1"
COMMIT_SCHEMA = "tb_1_19_q_eval_commit_v1"
COMMIT_SCHEME = "salted_sha256"

Q_EVAL_N_ARCS = 24
Q_EVAL_MAX_PER_CELL = 1
Q_EVAL_MAX_PER_MAP = 5
Q_EVAL_N_HIDDEN_REPEATS = 6
Q_EVAL_N_CALIBRATION_ITEMS = 4
Q_EVAL_CALIB_MIN_LENGTH_NM = 306
Q_EVAL_QUOTAS = {"paired_loss": 6, "cross_view_disagreement": 4, "geometry_anomaly": 4, "seam_edge": 4, "intact": 6}
STRATUM_ORDER = ("paired_loss", "cross_view_disagreement", "geometry_anomaly", "seam_edge", "intact")
INELIGIBLE = "ineligible"
assert sum(Q_EVAL_QUOTAS.values()) == Q_EVAL_N_ARCS and tuple(Q_EVAL_QUOTAS) == STRATUM_ORDER

# Confirmation floors of the human review (protocol section 7).
MIN_READABLE = 16                    # of the 24 arcs
MIN_REPEAT_AGREE = 5                 # of the 6 hidden repeats
MIN_CONCORDANT_A4 = 4

STATUS_VALID = "VALID"
STATUS_INSUFFICIENT = "INSUFFICIENT_PACKET"
STATUS_UNSUBMITTED = "UNSUBMITTED"
STATUS_UNRELIABLE = "HUMAN_REFERENCE_UNRELIABLE"
DETECTION_LEVELS = ("L3_VALID_NULL_PE4", "L3_NO_SUPERIORITY_CLAIM", "L4", "L5_PROVISIONAL_DEV")
C4_LEVELS = ("L3_NO_SUPERIORITY_CLAIM", "L4", "L5_PROVISIONAL_DEV")
_HEX = re.compile(r"^[0-9a-fA-F]{16,}$")
_DIGEST = re.compile(r"^[0-9a-f]{64}$")
_ID_KEYS = ("id", "block_id", "candidate_id", "unit_id")
_ARC_KEYS = ("physical_arc_id", "arc", "arc_id")


# ====================================================================== identifiers


def _text(value):
    return value.strip() if isinstance(value, str) and value.strip() else None


def cell_key(searchmap, cell) -> str:
    """Canonical cell identity ``"<map>:<cell>"`` (a cell id that is already map-qualified is kept)."""
    searchmap, cell = str(searchmap), str(cell)
    return cell if cell.startswith(searchmap + ":") else f"{searchmap}:{cell}"


def _order_key(seed, label: str, name: str) -> str:
    """Seeded total order of names: the SHA-256 of ``seed | label | name`` (independent of the input order)."""
    return hashlib.sha256(f"{int(seed)}|{label}|{name}".encode()).hexdigest()


def _q_acquire_Forbidden_ids(q_acquire_summary) -> dict:
    """SearchMap, cell, arc and candidate identifiers named by a ``Q_acquire`` summary (``selected_ids`` and
    ``queue``). ``Q_eval`` must share none of them. Returns sets under ``maps``, ``cells`` (canonical
    ``cell_key``), ``arcs`` and ``ids``."""
    if not isinstance(q_acquire_summary, Mapping):
        raise ValueError("q_acquire_summary must be a mapping (the frozen Q_acquire summary)")
    out = {"maps": set(), "cells": set(), "arcs": set(), "ids": set()}
    selected = q_acquire_summary.get("selected_ids") or []
    queue = q_acquire_summary.get("queue") or []
    if not isinstance(selected, (list, tuple)) or not isinstance(queue, (list, tuple)):
        raise ValueError("q_acquire_summary 'selected_ids' and 'queue' must be lists")
    out["ids"].update(str(v) for v in selected if v not in (None, ""))
    for item in queue:
        if not isinstance(item, Mapping):
            raise ValueError("every Q_acquire queue entry must be a mapping")
        searchmap, cell = _text(item.get("map")), _text(item.get("cell"))
        if searchmap:
            out["maps"].add(searchmap)
        if searchmap and cell:
            out["cells"].add(cell_key(searchmap, cell))
        out["ids"].update(str(item[k]) for k in _ID_KEYS if item.get(k) not in (None, ""))
        out["arcs"].update(str(item[k]) for k in _ARC_KEYS if item.get(k) not in (None, ""))
    return out


q_acquire_forbidden_ids = _q_acquire_Forbidden_ids


# ====================================================================== candidate validation


def _strata(value) -> tuple:
    """Stratum tags of one candidate in ``STRATUM_ORDER``; ``()`` for ``"ineligible"`` or an empty tag list."""
    tags = [value] if isinstance(value, str) else list(value) if isinstance(value, (list, tuple, set, frozenset)) \
        else None
    if tags is None or not all(isinstance(t, str) for t in tags):
        raise ValueError("candidate 'stratum' must be a stratum name, 'ineligible' or a list of stratum names")
    unknown = sorted(set(tags) - set(STRATUM_ORDER) - {INELIGIBLE})
    if unknown:
        raise ValueError(f"unknown Q_eval stratum {unknown[0]!r}; expected one of {STRATUM_ORDER} or 'ineligible'")
    if INELIGIBLE in tags:
        return ()
    return tuple(s for s in STRATUM_ORDER if s in tags)


def _validate(candidates, forbidden: Mapping) -> list:
    """Validated copies of the candidates. ``PermissionError`` for a SearchMap outside the locked-dev partition
    (sealed and tune maps first); ``ValueError`` for a malformed record or any overlap with ``Q_acquire``."""
    if not isinstance(candidates, (list, tuple)):
        raise ValueError("Q_eval candidates must be a list of mappings")
    out, seen = [], set()
    for c in candidates:
        if not isinstance(c, Mapping):
            raise ValueError("every Q_eval candidate must be a mapping")
        ident, searchmap, cell, arc = (_text(c.get(k)) for k in ("id", "map", "cell", "physical_arc_id"))
        if searchmap in SEALED_IDS:
            raise PermissionError("a Q_eval candidate names a sealed SearchMap")
        if searchmap in TUNE_IDS:
            raise PermissionError("a Q_eval candidate names a tune SearchMap; Q_eval is locked-dev only")
        if None in (ident, searchmap, cell, arc):
            raise ValueError("every Q_eval candidate needs 'id', 'map', 'cell' and 'physical_arc_id'")
        if searchmap not in LOCKED_IDS:
            raise PermissionError("a Q_eval candidate names a SearchMap outside the locked-dev partition")
        if any(s in text for s in SEALED_IDS for text in (ident, cell, arc)):
            raise PermissionError("a Q_eval candidate identifier names a sealed SearchMap")
        if ident in seen:
            raise ValueError("Q_eval candidate ids must be unique")
        seen.add(ident)
        if not isinstance(c.get("readable"), bool):
            raise ValueError("candidate 'readable' must be a bool")
        length = c.get("length_nm")
        if isinstance(length, bool) or not isinstance(length, (int, float)) or not math.isfinite(length) \
                or length <= 0:
            raise ValueError("candidate 'length_nm' must be a positive finite number")
        key = cell_key(searchmap, cell)
        if arc in forbidden["arcs"] or arc in forbidden["ids"] or ident in forbidden["ids"] \
                or ident in forbidden["arcs"]:
            raise ValueError("a Q_eval candidate reuses a physical arc or block id of Q_acquire")
        if key in forbidden["cells"]:
            raise ValueError("a Q_eval candidate lies in a cell of Q_acquire")
        if searchmap in forbidden["maps"]:
            raise ValueError("a Q_eval candidate lies in a SearchMap of Q_acquire")
        out.append({"id": ident, "map": searchmap, "cell": cell, "cell_key": key, "physical_arc_id": arc,
                    "strata": _strata(c.get("stratum")), "readable": c["readable"], "length_nm": float(length),
                    "display": dict(c["display"]) if isinstance(c.get("display"), Mapping) else {}})
    return out


def _distinct_arcs(records) -> list:
    """One record per ``physical_arc_id`` (several exposures or views of one arc are one arc), sorted by arc id.
    The representative is the readable view with the smallest id; the strata are the union over readable views."""
    groups = {}
    for r in sorted(records, key=lambda r: (r["physical_arc_id"], r["id"])):
        groups.setdefault(r["physical_arc_id"], []).append(r)
    out = []
    for arc, views in sorted(groups.items()):
        if len({(v["map"], v["cell_key"]) for v in views}) != 1:
            raise ValueError("one physical_arc_id is given for two different cells or SearchMaps")
        readable = [v for v in views if v["readable"]]
        head = (readable or views)[0]
        strata = tuple(s for s in STRATUM_ORDER if any(s in v["strata"] for v in readable))
        out.append({**head, "strata": strata, "readable": bool(readable), "view_ids": [v["id"] for v in views],
                    "n_views": len(views)})
    return out


# ====================================================================== exact feasibility (maximum flow)


def _max_flow(arcs, quotas: Mapping, seed) -> dict:
    """Largest set of arcs that respects the stratum quotas, one arc per cell and ``Q_EVAL_MAX_PER_MAP`` per
    SearchMap: ``{arc_id: stratum}``. Unit-capacity augmenting paths on source -> stratum -> arc -> cell ->
    SearchMap -> sink; the seeded order of the arcs fixes which of several maximum sets is returned."""
    arcs = sorted(arcs, key=lambda a: _order_key(seed, "draw", a["physical_arc_id"]))
    graph = {}

    def edge(u, v, capacity):                                   # capacities are set, never accumulated
        graph.setdefault(u, {})[v] = int(capacity)
        graph.setdefault(v, {}).setdefault(u, 0)

    for s in STRATUM_ORDER:
        if quotas.get(s, 0) > 0:
            edge("source", ("s", s), quotas[s])
    for a in arcs:
        name = a["physical_arc_id"]
        for s in a["strata"]:
            if quotas.get(s, 0) > 0:
                edge(("s", s), ("a", name), 1)
        edge(("a", name), ("c", a["cell_key"]), 1)
        edge(("c", a["cell_key"]), ("m", a["map"]), Q_EVAL_MAX_PER_CELL)
        edge(("m", a["map"]), "sink", Q_EVAL_MAX_PER_MAP)
    if "source" not in graph or "sink" not in graph:
        return {}

    def augment() -> bool:
        parent, stack = {"source": None}, ["source"]
        while stack:
            u = stack.pop()
            if u == "sink":
                break
            for v, capacity in reversed(list(graph[u].items())):
                if capacity > 0 and v not in parent:
                    parent[v] = u
                    stack.append(v)
        if "sink" not in parent:
            return False
        v = "sink"
        while parent[v] is not None:
            u = parent[v]
            graph[u][v] -= 1
            graph[v][u] += 1
            v = u
        return True

    while augment():
        pass
    chosen = {}
    for a in arcs:
        node = ("a", a["physical_arc_id"])
        for s in a["strata"]:
            if graph.get(node, {}).get(("s", s), 0) > 0:          # reverse capacity = flow from the stratum
                chosen[a["physical_arc_id"]] = s
    return chosen


def _calibration_strip(calibration_items, seed, used_names: set) -> list:
    """The separate strip of four synthetic calibration items (each ``>= 306 nm``), disjoint from the packet."""
    if calibration_items is None:
        lengths = (306, 408, 306, 408)
        return [{"calibration_id": f"CAL-{i + 1:02d}", "kind": "synthetic_splice_descriptor", "synthetic": True,
                 "length_nm": lengths[i], "length_rows": int(round(lengths[i] / PIXEL_NM)),
                 "seed": [int(seed), 306, i], "source": "generated by the reviewer tool from this descriptor; no "
                 "locked-dev pixel of a packet arc is used"} for i in range(Q_EVAL_N_CALIBRATION_ITEMS)]
    if not isinstance(calibration_items, (list, tuple)) or len(calibration_items) != Q_EVAL_N_CALIBRATION_ITEMS:
        raise ValueError(f"the calibration strip needs exactly {Q_EVAL_N_CALIBRATION_ITEMS} items")
    out, seen = [], set()
    for i, item in enumerate(calibration_items):
        if not isinstance(item, Mapping):
            raise ValueError("every calibration item must be a mapping")
        length = item.get("length_nm")
        if isinstance(length, bool) or not isinstance(length, (int, float)) or not math.isfinite(length) \
                or length < Q_EVAL_CALIB_MIN_LENGTH_NM:
            raise ValueError(f"every calibration item needs length_nm >= {Q_EVAL_CALIB_MIN_LENGTH_NM}")
        names = {str(item[k]) for k in _ID_KEYS + _ARC_KEYS + ("calibration_id",) if item.get(k) not in (None, "")}
        if names & used_names or names & seen:
            raise ValueError("calibration items must be distinct and disjoint from the packet arcs")
        if any(s in name for s in SEALED_IDS for name in names) or item.get("map") in SEALED_IDS:
            raise PermissionError("a calibration item names a sealed SearchMap")
        seen |= names
        out.append({**{str(k): v for k, v in item.items()}, "calibration_id": str(item.get("calibration_id")
                                                                                 or f"CAL-{i + 1:02d}"),
                    "synthetic": True, "length_nm": float(length)})
    return out


# ====================================================================== the packet


def build_q_eval_packet(candidates, *, q_acquire_summary, seed: int = 119, calibration_items=None) -> dict:
    """The blind ``Q_eval`` packet, or ``INSUFFICIENT_PACKET`` (never a redraw, never a relaxed constraint).

    ``candidates`` are mappings with ``id``, ``map``, ``cell``, ``physical_arc_id``, ``stratum`` (one of
    ``STRATUM_ORDER``, ``"ineligible"``, or a list of stratum names), ``readable`` (bool) and ``length_nm``; an
    optional ``display`` mapping is copied to the private key only. Sealed and tune SearchMaps raise
    ``PermissionError``; any SearchMap, cell or arc shared with ``q_acquire_summary`` raises ``ValueError``.

    Only readable arcs with a stratum are eligible, and exposures that share a ``physical_arc_id`` are one arc.
    The packet exists only if all five quotas can be met at once with one arc per cell and at most five per
    SearchMap. The draw is a function of ``seed`` and of the set of candidates, not of their order.
    """
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an int")
    forbidden = _q_acquire_Forbidden_ids(q_acquire_summary)
    arcs = _distinct_arcs(_validate(candidates, forbidden))
    eligible = [a for a in arcs if a["readable"] and a["strata"]]
    used_names = {a["physical_arc_id"] for a in arcs} | {i for a in arcs for i in a["view_ids"]}
    strip = _calibration_strip(calibration_items, seed, used_names)
    available = {s: sum(s in a["strata"] for a in eligible) for s in STRATUM_ORDER}
    alone = {s: len(_max_flow(eligible, {s: Q_EVAL_QUOTAS[s]}, seed)) for s in STRATUM_ORDER}
    chosen = _max_flow(eligible, Q_EVAL_QUOTAS, seed)
    shortfalls = {s: Q_EVAL_QUOTAS[s] - alone[s] for s in STRATUM_ORDER if alone[s] < Q_EVAL_QUOTAS[s]}
    base = {
        "schema": PACKET_SCHEMA, "seed": seed, "quotas": dict(Q_EVAL_QUOTAS), "n_arcs": Q_EVAL_N_ARCS,
        "allow_arc_reuse": False, "max_per_cell": Q_EVAL_MAX_PER_CELL, "max_per_map": Q_EVAL_MAX_PER_MAP,
        "disjoint_from_q_acquire": True, "n_candidates": len(candidates), "n_distinct_arcs": len(arcs),
        "n_eligible_distinct_arcs": len(eligible),
        "available_distinct_arcs": dict(available, total=len(eligible)),
        "selectable_per_stratum_alone": alone, "joint_max_selectable": len(chosen),
        "calibration_strip": strip, "n_calibration_items": len(strip),
        "calibration_min_length_nm": Q_EVAL_CALIB_MIN_LENGTH_NM,
        "candidates_sha256": sha256_json(sorted(
            ({k: v for k, v in a.items() if k != "display"} for a in arcs), key=lambda a: a["physical_arc_id"])),
    }
    if len(chosen) < Q_EVAL_N_ARCS:
        reasons = [f"stratum {s!r}: {alone[s]} of {Q_EVAL_QUOTAS[s]} distinct readable arcs can be drawn "
                   f"({available[s]} available) with one arc per cell and at most {Q_EVAL_MAX_PER_MAP} per SearchMap"
                   for s in shortfalls]
        if not shortfalls:
            reasons.append(f"the five quotas cannot be met together: at most {len(chosen)} of {Q_EVAL_N_ARCS} "
                           "distinct arcs without arc reuse, a second arc in a cell or a sixth arc in a SearchMap")
        return {**base, "status": STATUS_INSUFFICIENT, "q_eval_schema_status": STATUS_INSUFFICIENT,
                "q_eval_eval_status": STATUS_INSUFFICIENT, "c4_l4_l5_blocked": True, "redraw_prohibited": True,
                "n_selected": 0, "selected_items": [], "hidden_repeats": [], "n_hidden_repeats": 0,
                "blind_items": [], "blind_key": {"items": {}, "hidden_repeat_blind_ids": []},
                "shortfalls": shortfalls, "reasons": reasons}

    by_arc = {a["physical_arc_id"]: a for a in eligible}
    picked = sorted(chosen, key=lambda name: (STRATUM_ORDER.index(chosen[name]), name))
    selected = [{"physical_arc_id": name, "id": by_arc[name]["id"], "map": by_arc[name]["map"],
                 "cell": by_arc[name]["cell"], "stratum": chosen[name], "length_nm": by_arc[name]["length_nm"],
                 "n_views": by_arc[name]["n_views"]} for name in picked]
    counts = {s: sum(i["stratum"] == s for i in selected) for s in STRATUM_ORDER}
    per_map = {}
    for i in selected:
        per_map[i["map"]] = per_map.get(i["map"], 0) + 1
    cells = [cell_key(i["map"], i["cell"]) for i in selected]
    if counts != Q_EVAL_QUOTAS or len(set(picked)) != Q_EVAL_N_ARCS or len(set(cells)) != Q_EVAL_N_ARCS \
            or max(per_map.values()) > Q_EVAL_MAX_PER_MAP:
        raise RuntimeError("Q_eval draw broke a frozen constraint")           # unreachable: the flow enforces them
    repeats = sorted(sorted(picked, key=lambda name: _order_key(seed, "repeat", name))[:Q_EVAL_N_HIDDEN_REPEATS])
    presentations = [(name, 0) for name in picked] + [(name, 1) for name in repeats]
    presentations.sort(key=lambda p: _order_key(seed, "present", f"{p[0]}|{p[1]}"))
    tokens = {m: "SM-" + _order_key(seed, "map", m)[:8] for m in per_map}
    blind_items, key_items, repeat_ids = [], {}, []
    for n, (name, is_repeat) in enumerate(presentations):
        blind_id = f"QE-{n + 1:03d}"
        arc = by_arc[name]
        blind_items.append({"blind_id": blind_id, "presentation": n + 1,
                            "searchmap_blind_token": tokens[arc["map"]], "length_nm": arc["length_nm"]})
        key_items[blind_id] = {"physical_arc_id": name, "id": arc["id"], "map": arc["map"], "cell": arc["cell"],
                               "stratum": chosen[name], "hidden_repeat": bool(is_repeat), "display": arc["display"]}
        if is_repeat:
            repeat_ids.append(blind_id)
    return {**base, "status": STATUS_VALID, "q_eval_schema_status": STATUS_VALID,
            "q_eval_eval_status": STATUS_UNSUBMITTED, "c4_l4_l5_blocked": False, "redraw_prohibited": True,
            "allow_repeat_distinct_from_24": True, "n_selected": len(selected), "selected_items": selected,
            "selected_per_stratum": counts, "selected_per_map": dict(sorted(per_map.items())),
            "hidden_repeats": repeats, "n_hidden_repeats": len(repeats), "hidden_repeat_count": len(repeats),
            "n_presentations": len(blind_items), "blind_items": blind_items,
            "blind_key": {"items": key_items, "hidden_repeat_blind_ids": repeat_ids,
                          "searchmap_tokens": {v: k for k, v in sorted(tokens.items())}},
            "shortfalls": {}, "reasons": []}


PRIVATE_KEYS = ("blind_key", "selected_items", "hidden_repeats", "selected_per_stratum", "selected_per_map",
                "candidates_sha256")


def public_manifest(manifest: Mapping) -> dict:
    """The reviewer-facing part of a packet: everything except the private key, the selected arcs, their strata
    and the identity of the hidden repeats. ``manifest_sha256`` pins the full packet it was cut from."""
    out = {k: v for k, v in manifest.items() if k not in PRIVATE_KEYS}
    out["manifest_sha256"] = sha256_json(dict(manifest))
    out["private_fields_withheld"] = [k for k in PRIVATE_KEYS if k in manifest]
    return out


# ====================================================================== commitment


def build_predictions_sha256(predictions_payload) -> dict:
    """Digest record of the frozen predictions: the SHA-256 of their canonical JSON plus the SearchMap and unit
    counts (``units`` of a mapping payload, or the payload itself when it is a list)."""
    units = predictions_payload.get("units") if isinstance(predictions_payload, Mapping) else predictions_payload
    units = units if isinstance(units, (list, tuple)) else []
    maps = {u.get("map") for u in units if isinstance(u, Mapping) and u.get("map") is not None}
    if isinstance(predictions_payload, Mapping) and isinstance(predictions_payload.get("maps"), (list, tuple)):
        maps |= set(predictions_payload["maps"])
    return {"schema": PREDICTIONS_SCHEMA, "predictions_sha256": sha256_json(predictions_payload),
            "n_maps": len(maps), "n_units": len(units)}


def commit_q_eval_packet(manifest, predictions_sha256, *, salt_hex=None) -> dict:
    """Salted SHA-256 commitment of the packet and the predictions (``commit_scheme = "salted_sha256"``).

    ``salt_hex`` must be at least 16 hexadecimal characters; without one a random 128-bit salt is drawn. The
    commitment is the SHA-256 of the canonical JSON of ``{salt_hex, manifest_sha256, predictions_sha256,
    packet_status}``."""
    if not isinstance(manifest, Mapping) or manifest.get("status") not in (STATUS_VALID, STATUS_INSUFFICIENT):
        raise ValueError("manifest must be a Q_eval packet (status VALID or INSUFFICIENT_PACKET)")
    if not isinstance(predictions_sha256, str) or not _DIGEST.match(predictions_sha256):
        raise ValueError("predictions_sha256 must be a lower-case SHA-256 hex digest")
    if salt_hex is None:
        salt = secrets.token_hex(16)
    elif isinstance(salt_hex, str) and _HEX.match(salt_hex):
        salt = salt_hex.lower()
    else:
        raise ValueError("salt_hex must be at least 16 hexadecimal characters")
    body = {"salt_hex": salt, "manifest_sha256": sha256_json(dict(manifest)),
            "predictions_sha256": predictions_sha256, "packet_status": manifest["status"]}
    return {"schema": COMMIT_SCHEMA, "commit_scheme": COMMIT_SCHEME, **body, "commit_sha256": sha256_json(body)}


def verify_q_eval_commit(commit, manifest=None, predictions_sha256=None) -> bool:
    """True when ``commit`` is self-consistent and (if given) matches ``manifest`` and ``predictions_sha256``."""
    if not isinstance(commit, Mapping) or commit.get("commit_scheme") != COMMIT_SCHEME:
        return False
    body = {k: commit.get(k) for k in ("salt_hex", "manifest_sha256", "predictions_sha256", "packet_status")}
    try:
        ok = commit.get("commit_sha256") == sha256_json(body)
        if manifest is not None:
            ok = ok and body["manifest_sha256"] == sha256_json(dict(manifest)) \
                and body["packet_status"] == manifest.get("status")
    except (TypeError, ValueError):
        return False
    if predictions_sha256 is not None:
        ok = ok and body["predictions_sha256"] == predictions_sha256
    return bool(ok)


# ====================================================================== fail-closed join with G4


def _count(value, upper: int):
    return value if isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= upper else None


def evaluate_q_eval_submission(manifest, submission=None, *, geometry_pass, morphometry_pass, detector_unqualified,
                               calib_reg_pass, baseline_win, mf04_unresolved, n_membranes_passing) -> dict:
    """``schema.eval_g4`` on a packet and (optionally) the submitted human review. Fail closed throughout.

    * ``INSUFFICIENT_PACKET``: ``q_eval_status = "INSUFFICIENT_PACKET"`` with zero concordant arcs, whatever is
      submitted; the level is ``L0``, ``L1`` or ``L2`` and never a detection level.
    * No submission: ``UNSUBMITTED`` (``AWAITING_HUMAN_LOCK``).
    * A submission (``n_readable``, ``repeat_agreed``, ``calibration_passed``, ``n_concordant_a4``): fewer than 16
      readable arcs, fewer than 5 of 6 agreeing hidden repeats, a failed calibration strip or a malformed record
      give ``HUMAN_REFERENCE_UNRELIABLE``; otherwise ``VALID`` with the submitted concordance count.
    """
    if not isinstance(manifest, Mapping) or manifest.get("status") not in (STATUS_VALID, STATUS_INSUFFICIENT):
        raise ValueError("manifest must be a Q_eval packet (status VALID or INSUFFICIENT_PACKET)")
    problems, concordant, review = [], None, None
    if manifest["status"] == STATUS_INSUFFICIENT:
        status, concordant = STATUS_INSUFFICIENT, 0
    elif submission is None:
        status = STATUS_UNSUBMITTED
    else:
        sub = submission if isinstance(submission, Mapping) else {}
        readable = _count(sub.get("n_readable"), Q_EVAL_N_ARCS)
        agreed = _count(sub.get("repeat_agreed"), Q_EVAL_N_HIDDEN_REPEATS)
        concordant = _count(sub.get("n_concordant_a4"), Q_EVAL_N_ARCS)
        calibrated = sub.get("calibration_passed") is True
        if readable is None or agreed is None or concordant is None or not isinstance(submission, Mapping):
            problems.append("malformed_submission")
        else:
            if readable < MIN_READABLE:
                problems.append(f"n_readable<{MIN_READABLE}")
            if agreed < MIN_REPEAT_AGREE:
                problems.append(f"repeat_agreed<{MIN_REPEAT_AGREE}")
            if concordant > readable:
                problems.append("n_concordant_a4>n_readable")
        if not calibrated:
            problems.append("calibration_strip_not_passed")
        status = STATUS_UNRELIABLE if problems else STATUS_VALID
        review = {"n_readable": readable, "repeat_agreed": agreed, "calibration_passed": calibrated,
                  "n_concordant_a4": concordant}
        if problems:
            concordant = None
    level = eval_g4(status, geometry_pass, morphometry_pass, detector_unqualified, calib_reg_pass, concordant,
                    baseline_win, mf04_unresolved, n_membranes_passing)
    if status != STATUS_VALID and level in DETECTION_LEVELS:
        raise RuntimeError("a non-valid Q_eval status reached a detection level")     # unreachable in eval_g4
    return {"q_eval_status": status, "g4_level": level, "packet_status": manifest["status"],
            "awaiting_human_lock": level == "AWAITING_HUMAN_LOCK", "problems": problems, "review": review,
            "n_concordant_a4": concordant,
            "c4_qualified": bool(status == STATUS_VALID and concordant is not None
                                 and concordant >= MIN_CONCORDANT_A4 and level in C4_LEVELS),
            "c4_l4_l5_blocked": bool(status != STATUS_VALID),
            "floors": {"min_readable": MIN_READABLE, "min_repeat_agree": MIN_REPEAT_AGREE,
                       "min_concordant_a4": MIN_CONCORDANT_A4},
            "inputs": {"geometry_pass": geometry_pass, "morphometry_pass": morphometry_pass,
                       "detector_unqualified": detector_unqualified, "calib_reg_pass": calib_reg_pass,
                       "baseline_win": baseline_win, "mf04_unresolved": mf04_unresolved,
                       "n_membranes_passing": n_membranes_passing}}
