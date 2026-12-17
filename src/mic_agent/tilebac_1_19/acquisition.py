# Copyright (c) 2026 Okayama University
# SPDX-License-Identifier: MIT
"""Track A ``Q_acquire``: a tune-only, structure-aware annotation queue over 192-row blocks (M3).

Every candidate must lie on a tune SearchMap (``dev_fold 0-1``); locked and sealed maps are refused before any
score is computed, so the queue is map-disjoint from the locked ``Q_eval`` packet by construction. Each signal is
rank-normalized over the candidate blocks and combined with the frozen weights:

* ``classical_zero_gpu`` (0 GPU-h): ``0.40 JitterInstability + 0.35 MorphOrOverlapDisagreement + 0.25 Div``;
* ``dual_head`` (only when a learned geometry exists): ``0.30 D_topo + 0.30 D_phys + 0.20 (1 - Conc) + 0.20 Div``,
  where ``D_topo`` is the disagreement of the contours over the probability thresholds ``{0.3, 0.5, 0.7}``.

``Div`` is the nearest-neighbour distance of a block in z-scored feature space. The queue is deterministic: quota
strata first, then descending score. Prefixes ``K in {8, 16, 24}`` are compared with uniform, uncertainty-only and
diversity-only queues on proxy stratum coverage and non-redundancy only; learning gain is not measured (that
needs prospective labels). Candidate record: ``id``, ``map``, ``cell`` (required); strata from ``medium``,
``stratum``, ``region`` and ``seam`` / ``d_seam_px``; signals ``jitter_instability``, ``morph_disagreement`` /
``overlap_disagreement``, ``D_topo`` (or ``topo_by_threshold``), ``D_phys``, ``Conc``; features ``FEATURE_KEYS``
or one ``feature_vec``.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Mapping

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import rankdata

from .falsifiers import check_tune_scope

SCHEMA = "tb_1_19_q_acquire_v1"
SCOPE = "TUNE_ONLY"
LABEL = "selection_biased_tune_oof"
DEFAULT_QUOTAS = {"MOPSglu": 3, "defocus_m10um": 2, "polar": 6, "seam": 3}
DEFAULT_K = 24
BENCHMARK_KS = (8, 16, 24)
WEIGHTS_FULL = {"D_topo": 0.30, "D_phys": 0.30, "one_minus_conc": 0.20, "Div": 0.20}
WEIGHTS_CLASSICAL = {"jitter_instability": 0.40, "morph_overlap_disagreement": 0.35, "Div": 0.25}
S1_THRESHOLDS = (0.3, 0.5, 0.7)
FEATURE_KEYS = ("d_peri_nm", "H_d", "kappa_102", "d_seam_px", "t")
SEAM_BAND_PX = 64.0                                  # seam stratum: within the +/- 64 px seam band
MODES = ("classical_zero_gpu", "dual_head")
BASELINES = ("uniform", "uncertainty_only", "diversity_only")
SEED = 119                                           # exploration_space.yaml constants.seed
CLAIM_LIMIT = "proxy stratum-coverage and non-redundancy only; zero verified learning gain without prospective labels"


def _num(value) -> float:
    ok = isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool)
    return float(value) if ok and np.isfinite(value) else float("nan")


def check_tune_candidates(candidates) -> list:
    """Validate the blocks: ``id`` / ``map`` / ``cell`` present, unique ids (else ``ValueError``), tune maps only
    (``PermissionError`` for any locked, sealed or unknown SearchMap)."""
    if not isinstance(candidates, (list, tuple)) or not candidates:
        raise ValueError("Q_acquire needs a non-empty list of candidate blocks")
    for c in candidates:
        if not isinstance(c, Mapping) or any(c.get(key) in (None, "") for key in ("id", "map", "cell")):
            raise ValueError("every Q_acquire candidate needs 'id', 'map' and 'cell'")
    check_tune_scope([c["map"] for c in candidates], require_tune=True)
    ids = [str(c["id"]) for c in candidates]
    if len(set(ids)) != len(ids):
        raise ValueError("Q_acquire candidate block ids must be unique")
    return list(candidates)


def strata_of(candidate: Mapping) -> frozenset:
    """Quota strata of one block (a block can count towards several quotas)."""
    c = candidate
    tests = {"MOPSglu": c.get("medium") == "MOPSglu", "defocus_m10um": c.get("stratum") in ("-10um", "defocus_m10um"),
             "polar": c.get("region") == "polar",
             "seam": c.get("seam") is True or _num(c.get("d_seam_px")) <= SEAM_BAND_PX}
    return frozenset(name for name, hit in tests.items() if hit)


def rank_normalize(values) -> tuple:
    """(``rankdata(v, "average") / N`` over the finite values, number missing); a missing value ranks ``0.5``."""
    v = np.array([_num(x) for x in values], float)
    ok = np.isfinite(v)
    out = np.full(len(v), 0.5)
    if ok.any():
        out[ok] = rankdata(v[ok], method="average") / int(ok.sum())
    return out, int((~ok).sum())


def feature_matrix(candidates) -> np.ndarray:
    """Z-scored feature rows: ``feature_vec`` if every block supplies one, else ``FEATURE_KEYS``. A missing value
    sits at the column mean (z = 0), and a constant column contributes nothing."""
    supplied = [c.get("feature_vec") is not None for c in candidates]
    if any(supplied) and not all(supplied):
        raise ValueError("'feature_vec' must be supplied for every candidate or for none")
    rows = [[_num(v) for v in c["feature_vec"]] if supplied[0] else [_num(c.get(k)) for k in FEATURE_KEYS]
            for c in candidates]
    if len({len(r) for r in rows}) != 1 or not rows[0]:
        raise ValueError("'feature_vec' must have one common, non-zero length")
    x = np.array(rows, float)
    ok = np.isfinite(x)
    n = np.maximum(ok.sum(axis=0), 1)
    mu = np.where(ok, x, 0.0).sum(axis=0) / n
    sd = np.sqrt(np.where(ok, (x - mu) ** 2, 0.0).sum(axis=0) / n)
    return np.round(np.where(ok & (sd > 0), (x - mu) / np.where(sd > 0, sd, 1.0), 0.0), 12)


def diversity(z: np.ndarray) -> np.ndarray:
    """``Div``: distance of each block to its nearest other block in z-scored feature space."""
    return cKDTree(z).query(z, k=2)[0][:, 1] if len(z) > 1 else np.zeros(len(z))


def _d_topo(c: Mapping) -> float:
    direct, by_thr = _num(c.get("D_topo")), c.get("topo_by_threshold")
    if np.isfinite(direct) or not isinstance(by_thr, Mapping):
        return direct
    vals = [_num(by_thr.get(t, by_thr.get(str(t)))) for t in S1_THRESHOLDS]
    return max(vals) - min(vals) if all(np.isfinite(vals)) else float("nan")       # range over the 3 thresholds


def _morph_or_overlap(c: Mapping) -> float:
    vals = [_num(c.get(k)) for k in ("morph_overlap_disagreement", "morph_disagreement", "overlap_disagreement")]
    return max([v for v in vals if np.isfinite(v)], default=float("nan"))


def _score(candidates, mode: str, with_div: bool = True) -> tuple:
    """(score per block rounded to 12 decimals, missing-value count per signal)."""
    if mode == "classical_zero_gpu":
        weights = WEIGHTS_CLASSICAL
        raw = {"jitter_instability": [c.get("jitter_instability") for c in candidates],
               "morph_overlap_disagreement": [_morph_or_overlap(c) for c in candidates]}
    elif mode == "dual_head":
        weights = WEIGHTS_FULL
        raw = {"D_topo": [_d_topo(c) for c in candidates], "D_phys": [c.get("D_phys") for c in candidates],
               "one_minus_conc": [1.0 - _num(c.get("Conc", c.get("conc"))) for c in candidates]}
        if not np.isfinite(raw["D_topo"]).any():
            raise ValueError("dual_head scoring needs D_topo from a learned geometry; use classical_zero_gpu")
    else:
        raise ValueError(f"unknown Q_acquire mode {mode!r}; expected one of {MODES}")
    raw["Div"] = diversity(feature_matrix(candidates))
    score, missing = np.zeros(len(candidates)), {}
    for name, weight in weights.items():
        if name == "Div" and not with_div:
            continue
        ranks, missing[name] = rank_normalize(raw[name])
        score += weight * ranks
    if not with_div:
        score /= 1.0 - weights["Div"]
    return np.round(score, 12), missing


def score_classical(candidates) -> np.ndarray:
    """0-GPU ``A_classic = 0.40 r(JitterInstability) + 0.35 r(MorphOrOverlapDisagreement) + 0.25 r(Div)``."""
    return _score(check_tune_candidates(candidates), "classical_zero_gpu")[0]


def score_dual_head(candidates) -> np.ndarray:
    """Full ``A = 0.30 r(D_topo) + 0.30 r(D_phys) + 0.20 r(1 - Conc) + 0.20 r(Div)`` (needs a learned geometry)."""
    return _score(check_tune_candidates(candidates), "dual_head")[0]


def _farthest_point_order(z: np.ndarray, ids: list, k: int) -> list:
    div = diversity(z)
    order = [min(range(len(ids)), key=lambda i: (-div[i], ids[i]))]
    mind = np.linalg.norm(z - z[order[0]], axis=1)
    while len(order) < min(k, len(ids)):
        order.append(min((i for i in range(len(ids)) if i not in order), key=lambda i: (-mind[i], ids[i])))
        mind = np.minimum(mind, np.linalg.norm(z - z[order[-1]], axis=1))
    return order


def baseline_order(candidates, name: str, *, mode: str = "classical_zero_gpu", k: int = DEFAULT_K) -> list:
    """Indices of a deterministic baseline queue (no quotas, no cell cap): ``uniform`` (order of a seeded
    SHA-256 of the id), ``uncertainty_only`` (the score without ``Div``) or ``diversity_only`` (farthest point)."""
    ids = [str(c["id"]) for c in candidates]
    if name == "uniform":
        order = sorted(range(len(ids)), key=lambda i: hashlib.sha256(f"{SEED}|{ids[i]}".encode()).hexdigest())
    elif name == "uncertainty_only":
        score = _score(candidates, mode, with_div=False)[0]
        order = sorted(range(len(ids)), key=lambda i: (-score[i], ids[i]))
    elif name == "diversity_only":
        order = _farthest_point_order(feature_matrix(candidates), ids, k)
    else:
        raise ValueError(f"unknown baseline {name!r}; expected one of {BASELINES}")
    return order[:k]


def prefix_metrics(order, k: int, candidates, z: np.ndarray, quotas: Mapping) -> dict:
    """Proxy metrics of the first ``k`` blocks of a queue: stratum coverage and non-redundancy, nothing else. The
    feature distance is the mean pairwise z-scored Euclidean distance divided by ``sqrt(2 * n_features)``
    (about 1 for blocks spread like the whole candidate pool, 0 for duplicates)."""
    sel = list(order[:k])
    counts = {q: sum(q in strata_of(candidates[i]) for i in sel) for q in quotas}
    zs = z[sel]
    pair = np.linalg.norm(zs[:, None] - zs[None], axis=2)[np.triu_indices(len(sel), 1)]
    n_feat = max(1, int((z.std(axis=0) > 0).sum()))
    return {"k": int(k), "n": len(sel), "stratum_counts": counts,
            "strata_covered_fraction": sum(v > 0 for v in counts.values()) / max(1, len(quotas)),
            "quotas_met_fraction": sum(counts[q] >= quotas[q] for q in quotas) / max(1, len(quotas)),
            "mean_pairwise_feature_distance": round(float(pair.mean() / np.sqrt(2 * n_feat)), 12) if len(pair) else None,
            "unique_cells_per_k": len({f"{candidates[i]['map']}|{candidates[i]['cell']}" for i in sel}) / k,
            "unique_maps_per_k": len({str(candidates[i]["map"]) for i in sel}) / k}


MORPH_OVERLAP_NOTE = ("overlap-only by construction (defined only on blocks belonging to overlap arcs passing "
                      "both-view QC; non-overlap blocks receive rank-neutral 0.5 imputation)")


def _mc_summary(values) -> dict | None:
    """Mean, SD and the 2.5th / 97.5th percentiles of one metric over the Monte-Carlo draws (finite floats)."""
    arr = np.asarray(values, float)
    arr = arr[np.isfinite(arr)]
    if not arr.size:
        return None
    low, high = np.percentile(arr, [2.5, 97.5])
    return {"mean": round(float(arr.mean()), 12), "std": round(float(arr.std()), 12),
            "ci95_low": round(float(low), 12), "ci95_high": round(float(high), 12)}


def uniform_baseline_mc(candidates, k_list=BENCHMARK_KS, quotas=None, *, n_seeds: int = 1000, seed: int = SEED,
                        z: np.ndarray | None = None) -> dict:
    """Monte-Carlo uniform baseline: ``n_seeds`` uniform draws without replacement (no quotas, no cell cap), and
    for each prefix ``K`` the mean, SD and 95% percentile interval of the proxy metrics of ``prefix_metrics``.
    One generator seeded with ``seed`` gives all draws, so the result is deterministic. Proxy coverage and
    non-redundancy only."""
    if not (isinstance(n_seeds, int) and not isinstance(n_seeds, bool) and n_seeds >= 1):
        raise ValueError("n_seeds must be a positive integer")
    quotas = dict(DEFAULT_QUOTAS if quotas is None else quotas)
    ks = [int(x) for x in k_list if int(x) >= 1]
    n = len(candidates)
    out = {"n_seeds": int(n_seeds), "seed": int(seed), "by_k": {}}
    if not ks:
        return out
    if n < 1:
        raise ValueError("uniform_baseline_mc needs at least one candidate")
    # Draws index candidates by position, so fix a canonical (id-sorted) order: the result ignores input order.
    order = sorted(range(n), key=lambda i: (str(candidates[i].get("id", "")), i))
    ordered = [candidates[i] for i in order]
    z_arr = feature_matrix(ordered) if z is None else np.asarray(z, float)[order]
    dist_mat = np.linalg.norm(z_arr[:, None] - z_arr[None], axis=2)
    n_feat = max(1, int((z_arr.std(axis=0) > 0).sum()))
    scale = np.sqrt(2.0 * n_feat)
    strata = [strata_of(c) for c in ordered]
    q_hits = {q: np.array([q in s for s in strata], dtype=bool) for q in quotas}
    cell_id = np.unique([f"{c['map']}|{c['cell']}" for c in ordered], return_inverse=True)[1].reshape(-1)
    map_id = np.unique([str(c["map"]) for c in ordered], return_inverse=True)[1].reshape(-1)
    max_k = min(max(ks), n)
    rng = np.random.default_rng(seed)
    draws = np.stack([rng.choice(n, size=max_k, replace=False) for _ in range(n_seeds)])
    n_q = max(1, len(quotas))
    for kk in ks:
        sel = draws[:, :min(kk, n)]
        m = sel.shape[1]
        counts = {q: q_hits[q][sel].sum(axis=1) for q in quotas}
        covered = sum((counts[q] > 0).astype(float) for q in quotas) / n_q if quotas else np.zeros(n_seeds)
        met = sum((counts[q] >= quotas[q]).astype(float) for q in quotas) / n_q if quotas else np.zeros(n_seeds)
        if m > 1:
            iu = np.triu_indices(m, 1)
            pair = [float(dist_mat[np.ix_(row, row)][iu].mean() / scale) for row in sel]
        else:
            pair = []
        out["by_k"][str(kk)] = {
            "k": int(kk), "n": int(m),
            "strata_covered_fraction": _mc_summary(covered),
            "quotas_met_fraction": _mc_summary(met),
            "mean_pairwise_feature_distance": _mc_summary(pair),
            "unique_cells_per_k": _mc_summary([len(set(cell_id[row].tolist())) / kk for row in sel]),
            "unique_maps_per_k": _mc_summary([len(set(map_id[row].tolist())) / kk for row in sel]),
            "stratum_counts": {q: _mc_summary(counts[q]) for q in quotas}}
    return out


def select_q_acquire(candidates, *, mode: str = "classical_zero_gpu", k: int = DEFAULT_K, quotas=None,
                     max_per_cell: int = 1, uniform_mc_seeds: int = 1000) -> dict:
    """Deterministic ``Q_acquire`` queue of up to ``k`` tune blocks.

    Quota phase (in the order of ``quotas``): while a stratum is short, take its best-scoring open block. Fill
    phase: best-scoring open blocks. "Best" is the highest score, ties to the larger distance to the blocks
    already chosen, then the lower id. At most ``max_per_cell`` blocks per cell while that is feasible; when only
    capped blocks remain the cap is relaxed and ``relaxed_cell_cap`` is set. A stratum with too few blocks is
    reported in ``shortfalls``, never padded.
    """
    cands = check_tune_candidates(candidates)
    quotas = dict(DEFAULT_QUOTAS if quotas is None else quotas)
    if not all(isinstance(v, int) and not isinstance(v, bool) and v >= 1 for v in (k, max_per_cell)):
        raise ValueError("k and max_per_cell must be positive integers")
    if not set(quotas) <= set(DEFAULT_QUOTAS):
        raise ValueError(f"unknown quota strata {sorted(set(quotas) - set(DEFAULT_QUOTAS))}")
    (score, missing), z, ids = _score(cands, mode), feature_matrix(cands), [str(c["id"]) for c in cands]
    cells, strata = [f"{c['map']}|{c['cell']}" for c in cands], [strata_of(c) for c in cands]
    chosen, phases, per_cell, relaxed = [], [], Counter(), False
    mind = np.full(len(cands), np.inf)

    def pick(pool, phase: str) -> bool:
        nonlocal relaxed, mind
        open_ = [i for i in pool if i not in chosen]
        if not open_:
            return False
        capped = [i for i in open_ if per_cell[cells[i]] < max_per_cell]
        relaxed |= not capped
        best = min(capped or open_, key=lambda i: (-score[i], -mind[i], ids[i]))
        chosen.append(best), phases.append(phase), per_cell.update([cells[best]])
        mind = np.minimum(mind, np.linalg.norm(z - z[best], axis=1))
        return True

    for name, need in quotas.items():
        pool = [i for i in range(len(cands)) if name in strata[i]]
        while len(chosen) < k and sum(name in strata[i] for i in chosen) < need and pick(pool, f"quota:{name}"):
            pass
    while len(chosen) < k and pick(range(len(cands)), "fill"):
        pass
    counts = {q: sum(q in strata[i] for i in chosen) for q in quotas}
    orders = {"q_acquire": chosen, **{b: baseline_order(cands, b, mode=mode, k=k) for b in BASELINES}}
    weights = dict(WEIGHTS_CLASSICAL if mode == "classical_zero_gpu" else WEIGHTS_FULL)
    provenance = {}
    for name, weight in weights.items():
        n_missing = int(missing.get(name, 0))
        provenance[name] = {"missing_count": n_missing, "missing_fraction": round(n_missing / len(cands), 12),
                            "weight": weight, "imputation": "rank-neutral 0.5 where the signal is missing"}
    if "morph_overlap_disagreement" in provenance:
        provenance["morph_overlap_disagreement"]["note"] = MORPH_OVERLAP_NOTE
    return {
        "schema": SCHEMA, "scope": SCOPE, "label": LABEL, "mode": mode, "k": k, "k_filled": len(chosen),
        "gpu_h_scoring": 0.0 if mode == "classical_zero_gpu" else None, "n_candidates": len(cands),
        "weights": dict(WEIGHTS_CLASSICAL if mode == "classical_zero_gpu" else WEIGHTS_FULL),
        "missing_signal_counts": missing, "quotas": quotas, "quota_counts": counts, "max_per_cell": max_per_cell,
        "quotas_met": {q: counts[q] >= quotas[q] for q in quotas},
        "shortfalls": {q: quotas[q] - counts[q] for q in quotas if counts[q] < quotas[q]},
        "relaxed_cell_cap": bool(relaxed), "selected_ids": [ids[i] for i in chosen],
        "queue": [{"rank": r + 1, "id": ids[i], "map": str(cands[i]["map"]), "cell": str(cands[i]["cell"]),
                   "score": float(score[i]), "strata": sorted(strata[i]), "phase": phases[r]}
                  for r, i in enumerate(chosen)],
        "prefix_benchmarks": {str(kk): {name: prefix_metrics(order, kk, cands, z, quotas)
                                        for name, order in orders.items()} for kk in BENCHMARK_KS if kk <= k},
        "uniform_baseline_mc": uniform_baseline_mc(cands, k_list=[kk for kk in BENCHMARK_KS if kk <= k],
                                                   quotas=quotas, n_seeds=uniform_mc_seeds, seed=SEED, z=z),
        "signal_provenance": provenance,
        "claim_limit": CLAIM_LIMIT,
    }
