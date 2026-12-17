# Copyright (c) 2026 Okayama University
# SPDX-License-Identifier: MIT
"""Frozen constants, the five-fold tune split and the total gate transition tables G0..G5.

Every ``eval_*`` function is total: each input tuple reaches exactly one return value through one ordered
``if / elif / else`` chain, and a missing or non-finite number counts as "not met" (fail closed). Comparisons are
written as ``not (x >= threshold)`` so that NaN never passes a gate by accident. Measurements outside their physical
domain (a rate or fraction outside ``[0, 1]``, a negative distance, a negative ratio) count as unavailable evidence
and resolve to ``UNRESOLVED`` (or refuse the action), never to a pass. Flags that clear a negative condition must be
literal ``bool`` values; counts must be ``int`` (not ``bool``).

Downstream metric-assembly responsibilities (these functions only judge numbers handed to them):

* ``eval_g1`` takes the Rule 1-3 outcomes as precomputed booleans and the ``d'`` scores at 96 and 192 rows. The
  integrity checks (coordinate round trip, leak counts, border chords, LWO invariance), the geometry-support fraction,
  the withheld-landmark registration statistics and the full ``G1a`` diagnostic table at 96 / 144 / 192 rows
  (``G1A_ROWS``; the 144-row column is reported as a diagnostic) are computed by the M1 ``G1a`` diagnostics code, which
  must hand over ``rule*_ok is True`` only when every frozen sub-criterion was met.
* ``eval_g2_membrane`` expects pooled 5-fold tune OOF metrics for one membrane and one detection mode, including the
  per-population counts and per-population SearchMap support assembled by the M2 evaluator.
* ``eval_g3_track_s_trigger`` / ``eval_g3_admission`` implement Track S only. The denoising guards ``G-DN1..G-DN5``
  and the per-biomarker morphometry gates are evaluated by their M3 modules and enter ``eval_g4`` as the
  ``geometry_pass`` / ``morphometry_pass`` booleans.
"""

from __future__ import annotations

import hashlib
import json
import math
import numbers
from typing import Mapping

# ------------------------------------------------------------------ geometry and scales (native tile pixels)

PIXEL_NM = 2.12815
TILE_PX = 4096
QUAD_PX = 2048

REACH_REGISTRY = {
    "clutter_rolling_half": 4,      # rolling mean half-width of the clutter row filter
    "clutter_dilation": 4,          # binary dilation of the clutter rows
    "ridge_gaussian_4sigma": 8,     # 4 sigma of the tangential ridge Gaussian (sigma_s = 2)
    "ar1_whitening_lag": 1,         # Prais-Winsten AR(1) lag along s
}
REACH_TOTAL_PX = sum(REACH_REGISTRY.values())
MARGIN_B_V2 = 24                    # b: leave-window-out margin around a test window W
FLANK_V2 = 32                       # b + 8: flank length on each side of a block
assert REACH_TOTAL_PX == 17
assert MARGIN_B_V2 >= REACH_TOTAL_PX
assert FLANK_V2 == MARGIN_B_V2 + 8

BLOCK_PX = 192                      # one 408 nm block
# Detector search scales (rows along the contour): 24/48/96/192 px = 51/102/204/408 nm. The 306 nm gate length
# (144 rows) has no separate search scale (v1 protocol section 10.4.1); it is scored only as a splice length and a
# G1a row count, see SPLICE_ROWS and G1A_ROWS.
SCALES_PX = (24, 48, 96, 192)
STRIDE_PX = {24: 12, 48: 24, 96: 24, 192: 192}
LENGTHS_NM = {51: 24, 102: 48, 204: 96, 306: 144, 408: 192}   # gate length (nm) -> rows
ROWS_TO_NM = {rows: nm for nm, rows in LENGTHS_NM.items()}     # nominal labels (192 rows x 2.128 nm = 408.6 nm)
SPLICE_ROWS = (96, 144, 192)        # gap-splice lengths 204/306/408 nm for S(L)
G1A_ROWS = (96, 144, 192)           # analytic d' rows 204/306/408 nm
assert set(SPLICE_ROWS) == set(G1A_ROWS) == {LENGTHS_NM[L] for L in (204, 306, 408)}
assert 144 not in SCALES_PX

# ------------------------------------------------------------------ statistical constants

D_PRIME_SINGLE = 2.58               # z_0.99 + z_0.60
D_PRIME_SCAN = 3.28                 # z_(1 - 0.01/8) + z_0.60
ETA_ABSTAIN = 0.25
ETA_WARN = 0.50
CONFORMAL_MIN_NC = 99               # alpha_min = 1 / (n_c + 1) <= 0.01
CP_MIN_INDEPENDENT_N = 299          # 0/299 gives a one-sided 95% Clopper-Pearson bound of 0.997%
MF02_TOL = 0.15
MF02_MAX_NAN = 0.10
AUC_MIN = {"OM": 0.86, "IM": 0.80}
INTACT_MAX = 0.01
SHAM_MAX = 0.02
PAIRED_AGREEMENT_MIN = 0.40
STRATUM_DELTA_S408_MAX_PP = 15.0
S_MIN = 0.60
FLOORS = {"env_windows": 100, "null_windows": 100, "paired": 100, "injections_per_length": 30, "maps": 3,
          "shams": 50, "intact": 100}

# ------------------------------------------------------------------ SearchMap partition

SEALED_IDS = frozenset({"20250628_230339", "20250629_122158", "20250630_164602"})
LOCKED_IDS = frozenset({"20250629_232628", "20250630_013149", "20250630_022609",
                        "20250630_024108", "20250630_033356", "20250630_035030"})
TUNE_GROUPS = (
    ("20250630_200447", "20250629_005322"),     # MOPSglu -4.90 um + r2a -5.00 um
    ("20250630_202817", "20250630_043322"),     # MOPSglu -4.93 um + r2a -4.72 um
    ("20250630_025955", "20250630_020821"),     # r2a -10.00 um + r2a -5.02 um
    ("20250630_031607", "20250630_014853"),     # r2a -5.00 um + r2a -5.00 um
    ("20250629_135741", "20250630_040556"),     # r2a -5.00 um + r2a -5.00 um
)
TUNE_IDS = frozenset(m for g in TUNE_GROUPS for m in g)
assert len(TUNE_IDS) == 10 and not (TUNE_IDS & LOCKED_IDS) and not (TUNE_IDS & SEALED_IDS)
assert not (LOCKED_IDS & SEALED_IDS)


def tune_fold(k: int) -> dict:
    """Roles of fold ``k``: 2 eval, 2 calibration-only, 1 early-stop and 5 fit maps (all disjoint)."""
    if k not in range(5):
        raise ValueError("fold index must be 0..4")
    g = TUNE_GROUPS
    fit = [g[(k + 2) % 5][0], *g[(k + 3) % 5], *g[(k + 4) % 5]]
    return {
        "fold": k,
        "eval": list(g[k]),
        "calibration": list(g[(k + 1) % 5]),
        "early_stop": [g[(k + 2) % 5][1]],
        "fit": fit,
        "denoiser_train": list(fit),
    }


# ------------------------------------------------------------------ canonical JSON and digests


def canonical_json_bytes(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=False).encode()


def sha256_json(value) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------ helpers


def _num(x) -> float:
    """A finite float, or NaN for anything missing, boolean, non-finite or not a real number (strings such as
    ``"0.5"`` are not numbers here), so every gate fails closed."""
    if isinstance(x, bool) or not isinstance(x, numbers.Real):
        return math.nan
    try:
        v = float(x)
    except (TypeError, ValueError, OverflowError):
        return math.nan
    return v if math.isfinite(v) else math.nan


def _ge(x, threshold) -> bool:
    return _num(x) >= threshold


def _le(x, threshold) -> bool:
    return _num(x) <= threshold


def _within(x, center: float, tol: float) -> bool:
    """``|x - center| <= tol`` with the difference rounded to 12 decimals, so a value exactly on the boundary
    (for example ``v = 0.85`` against ``0.15``) is not rejected by binary rounding. NaN fails."""
    return round(abs(_num(x) - center), 12) <= tol


def _int_ge(x, floor) -> bool:
    if isinstance(x, bool) or not isinstance(x, int):
        return False
    return x >= floor


def _true(x) -> bool:
    return x is True


def _is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _r12(x: float) -> float:
    """Round to 12 decimals so a value exactly on a frozen boundary is not rejected by binary rounding (NaN stays NaN)."""
    return round(x, 12) if math.isfinite(x) else math.nan


def _fraction(x) -> float:
    """A finite value in ``[0, 1]``, else NaN."""
    v = _num(x)
    return v if 0.0 <= v <= 1.0 else math.nan


def _nonneg(x) -> float:
    """A finite value ``>= 0``, else NaN."""
    v = _num(x)
    return v if v >= 0.0 else math.nan


# ------------------------------------------------------------------ G0

G0_CORE_CONDITIONS = ("authorization_signed", "disjoint_paths", "frozen_pilot_unchanged", "sealed_hook_denied",
                      "tune_census_generated")
G0_COMMIT_CONDITIONS = ("protocol_committed", "exploration_space_committed", "tune_census_committed")
G0_CONDITIONS = G0_CORE_CONDITIONS + G0_COMMIT_CONDITIONS


def g0_failures(conditions: Mapping[str, bool]) -> list:
    """Names of the G0 conditions that are not literally ``True`` (missing keys count as failed)."""
    return [name for name in G0_CONDITIONS if not _true(conditions.get(name))]


def eval_g0(conditions: Mapping[str, bool]) -> str:
    """Core pre-commit failure -> ``BLOCKED_G0``; only commit conditions open -> ``G0_PENDING_COMMIT``."""
    conditions = conditions or {}
    if any(not _true(conditions.get(name)) for name in G0_CORE_CONDITIONS):
        return "BLOCKED_G0"
    elif any(not _true(conditions.get(name)) for name in G0_COMMIT_CONDITIONS):
        return "G0_PENDING_COMMIT"
    else:
        return "G0_PASS"


# ------------------------------------------------------------------ G1 / G1a


def eval_g1a_membrane(d_prime_96, d_prime_192) -> str:
    """Strictly ordered per-membrane triage on D_m(L) (already the max of single-view and fused scores)."""
    if not _ge(d_prime_192, D_PRIME_SINGLE):
        return "RETIRED_G1A"
    elif not _ge(d_prime_96, D_PRIME_SINGLE):
        return "M2_COARSE"
    elif not _ge(d_prime_192, D_PRIME_SCAN):
        return "M2_MARGINAL"
    else:
        return "M2_FULL"


def _d_m(metrics: Mapping, rows: int, single_view_only: bool) -> float:
    single = _num(metrics.get(f"d_single_{rows}"))
    if single_view_only:
        return single
    fused = _num(metrics.get(f"d_fused_{rows}"))
    finite = [v for v in (single, fused) if not math.isnan(v)]
    return max(finite) if finite else math.nan


def eval_g1a_route(im_status: str, om_status: str) -> str:
    if im_status == "RETIRED_G1A" and om_status == "RETIRED_G1A":
        return "SKIPP"
    else:
        return "M2_PROCEED"


def eval_g1(rule1_ok, rule2_ok, rule3_ok, im_metrics: Mapping, om_metrics: Mapping) -> dict:
    """Ordered G1 precedence. ``*_metrics`` hold ``d_single_96/192`` and ``d_fused_96/192``.

    Rule 1 (integrity) -> ``INVALID_EVALUATOR``; Rule 2 (geometry support) -> ``GREP``; a Rule 3 failure only switches
    to single-view scores; Rule 4 triages each membrane and routes ``SKIPP`` or ``M2_PROCEED``.

    The Rule 1-3 booleans and the 144-row (306 nm) ``G1a`` diagnostic column are produced by the M1 ``G1a``
    diagnostics code (see the module docstring); triage itself uses the 96- and 192-row scores only.
    """
    if not _true(rule1_ok):
        return {"route": "INVALID_EVALUATOR", "single_view_only": None, "membranes": None, "d_m": None}
    elif not _true(rule2_ok):
        return {"route": "GREP", "single_view_only": None, "membranes": None, "d_m": None}
    else:
        single_only = not _true(rule3_ok)
        d_m, status = {}, {}
        for name, metrics in (("IM", im_metrics or {}), ("OM", om_metrics or {})):
            d96, d192 = _d_m(metrics, 96, single_only), _d_m(metrics, 192, single_only)
            d_m[name] = {"96": None if math.isnan(d96) else d96, "192": None if math.isnan(d192) else d192}
            status[name] = eval_g1a_membrane(d96, d192)
        return {"route": eval_g1a_route(status["IM"], status["OM"]), "single_view_only": single_only,
                "membranes": status, "d_m": d_m}


# ------------------------------------------------------------------ G2


DETECTION_MODES = ("single_view", "fused_T_F", "IUT")
REPLICATED_MODES = ("fused_T_F", "IUT")      # need both exposures of one physical arc
S_LENGTHS_NM = (204, 306, 408)
# Populations whose SearchMap support must each reach FLOORS["maps"]; injections are counted per length.
MAP_SUPPORT_POPULATIONS = ("intact", "sham", "env", "null", "paired", "inj_204", "inj_306", "inj_408")


def _check_mode(mode) -> None:
    if mode not in DETECTION_MODES:
        raise ValueError(f"unknown detection mode; expected one of {DETECTION_MODES}")


def _by_length(d, L):
    """``d[L]`` with an int or a string key (JSON round trips turn int keys into strings)."""
    if not isinstance(d, Mapping):
        return None
    return d[L] if L in d else d.get(str(L))


def g2_map_support(m: Mapping) -> dict:
    """Per-population SearchMap counts: ``n_maps_by_pop`` if given, else the explicit ``n_maps_<pop>`` keys
    (``n_maps_inj`` is a per-length mapping). A missing count stays ``None``; there is no scalar ``n_maps``
    fallback."""
    by_pop = m.get("n_maps_by_pop")
    if isinstance(by_pop, Mapping):
        return {p: by_pop.get(p) for p in MAP_SUPPORT_POPULATIONS}
    inj = m.get("n_maps_inj")
    out = {p: m.get(f"n_maps_{p}") for p in ("intact", "sham", "env", "null", "paired")}
    out.update({f"inj_{L}": _by_length(inj, L) for L in S_LENGTHS_NM})
    return out


def g2_floor_failures(m: Mapping, mode: str = "single_view") -> list:
    """Names of the unmet G2 floors (every mode): 50 shams, 100 intact, 100 env / null windows, 100 paired,
    30 injections at each of 204/306/408 nm, >= 3 SearchMaps for every population, and NaN fraction <= 10%.

    Mode awareness: the counts must belong to the mode being judged. For the replicated modes (``fused_T_F``,
    ``IUT``) the metrics must declare ``"mode": <that mode>`` (so pooled single-view counts cannot be passed off as
    replicated-unit counts); for ``single_view`` a declared mode, if present, must be ``single_view``. A mismatch is
    the floor failure ``mode``. The same 50-sham / 100-intact floors then apply to the replicated units."""
    _check_mode(mode)
    m = m or {}
    inj = m.get("injections_per_length") or {}
    out = []
    declared = m.get("mode")
    if (mode in REPLICATED_MODES and declared != mode) or (declared is not None and declared != mode):
        out.append("mode")
    for key, floor in (("n_shams", "shams"), ("n_intact", "intact"), ("n_env_windows", "env_windows"),
                       ("n_null_windows", "null_windows"), ("n_paired", "paired")):
        if not _int_ge(m.get(key), FLOORS[floor]):
            out.append(key)
    for L in S_LENGTHS_NM:
        if not _int_ge(_by_length(inj, L), FLOORS["injections_per_length"]):
            out.append(f"injections_{L}")
    for pop, n in g2_map_support(m).items():
        if not _int_ge(n, FLOORS["maps"]):
            out.append(f"maps_{pop}")
    if not _fraction(m.get("nan_fraction")) <= MF02_MAX_NAN:
        out.append("nan_fraction")
    return out


def g2_floors_met(m: Mapping, mode: str = "single_view") -> bool:
    return not g2_floor_failures(m, mode)


def g2_domain_failures(m: Mapping) -> list:
    """Measurements that are missing, non-finite or outside their domain (-> ``UNRESOLVED``, never a pass)."""
    m = m or {}
    s = m.get("S") or {}
    out = [f"S_{L}" for L in S_LENGTHS_NM if math.isnan(_fraction(_by_length(s, L)))]
    out += [k for k in ("auc_102", "intact_rate", "sham_rate", "paired_agreement", "nan_fraction")
            if math.isnan(_fraction(m.get(k)))]
    out += [k for k in ("stratum_delta_s408_pp", "mf02_v") if math.isnan(_nonneg(m.get(k)))]
    return out


def g2_criteria_failures(membrane: str, m: Mapping) -> list:
    """Frozen criteria (a)-(f) of G2 plus S(408) >= 60%; names of those not met."""
    s = m.get("S") or {}
    s = {L: _by_length(s, L) for L in S_LENGTHS_NM}
    out = []
    if not _ge(m.get("auc_102"), AUC_MIN[membrane]):
        out.append("a_auc_102")
    if not _true(m.get("displaced_null_calibrated")):
        out.append("b_displaced_null")
    if not (_true(m.get("splice_noise_within_15pct")) and _within(m.get("mf02_v"), 1.0, MF02_TOL)):
        out.append("c_splice_noise_or_mf02")
    if not (_le(m.get("intact_rate"), INTACT_MAX) and _le(m.get("sham_rate"), SHAM_MAX)):
        out.append("d_intact_or_sham")
    if not _ge(m.get("paired_agreement"), PAIRED_AGREEMENT_MIN):
        out.append("e_paired_agreement")
    if not _le(m.get("stratum_delta_s408_pp"), STRATUM_DELTA_S408_MAX_PP):
        out.append("f_stratum_loo")
    if not _ge(s.get(408), S_MIN):
        out.append("g_s408")
    return out


def eval_g2_membrane(membrane: str, g1a_status: str, metrics: Mapping, mode: str = "single_view") -> str:
    """G2 status of one membrane in one detection mode. Floors and measurement domains are checked before any
    criterion, so incomplete or invalid evidence is ``UNRESOLVED`` and never a pass."""
    if membrane not in AUC_MIN:
        raise ValueError("membrane must be 'IM' or 'OM'")
    _check_mode(mode)
    m = metrics or {}
    s = m.get("S") or {}
    s = {L: _by_length(s, L) for L in S_LENGTHS_NM}
    if g1a_status == "RETIRED_G1A":
        return "SKIPPED_G1A"
    elif not g2_floors_met(m, mode):
        return "UNRESOLVED"
    elif g2_domain_failures(m):
        return "UNRESOLVED"
    elif g2_criteria_failures(membrane, m):
        return "FAIL"
    elif _ge(s.get(204), S_MIN) and _ge(s.get(306), S_MIN) and _ge(s.get(408), S_MIN):
        return "PASS_FULL"
    elif _ge(s.get(306), S_MIN) and _ge(s.get(408), S_MIN):
        return "PASS_COARSE_306_408"
    else:
        # Reached only with S(408) >= 60% and S(306) < 60% (S(204) either way): never Branch B.
        return "EXPLORATORY_408_ONLY"


def eval_g2_route(im_status: str, om_status: str) -> str:
    full = (im_status == "PASS_FULL", om_status == "PASS_FULL")
    if all(full):
        return "BRANCH_A_DUAL"
    elif full[1]:
        return "BRANCH_A_SINGLE_OM"
    elif full[0]:
        return "BRANCH_A_SINGLE_IM"
    elif "PASS_COARSE_306_408" in (im_status, om_status):
        return "BRANCH_B_COARSE"
    else:
        return "BRANCH_C_D_CLOSED"


# ------------------------------------------------------------------ G3

S0_TRIGGER = {"bf1_5px_min": 0.75, "coverage_min": 0.70, "med_disp_max": 5.0, "ordering_err_max": 0.02}


def s0_metrics_valid(s0_metrics: Mapping) -> bool:
    """All four S0 measurements present, finite and in domain (fractions in [0, 1]; displacement >= 0)."""
    m = s0_metrics if isinstance(s0_metrics, Mapping) else {}
    fractions = [_fraction(m.get(k)) for k in ("bf1_5px", "coverage", "ordering_err")]
    return not any(math.isnan(v) for v in fractions + [_nonneg(m.get("med_disp_px"))])


def eval_g3_track_s_trigger(s0_metrics: Mapping) -> tuple:
    """(launch GPU Track S?, reasons). Launch only if a complete, valid classical S0 measurement fails any
    bottleneck criterion. Missing or invalid S0 evidence never authorises GPU spending."""
    m = s0_metrics if isinstance(s0_metrics, Mapping) else {}
    if not s0_metrics_valid(m):
        return False, ["s0_metrics_incomplete_or_invalid"]
    reasons = []
    if not _ge(m.get("bf1_5px"), S0_TRIGGER["bf1_5px_min"]):
        reasons.append("bf1_5px<0.75")
    if not _ge(m.get("coverage"), S0_TRIGGER["coverage_min"]):
        reasons.append("coverage<0.70")
    if not _le(m.get("med_disp_px"), S0_TRIGGER["med_disp_max"]):
        reasons.append("med_disp>5.0")
    if not _le(m.get("ordering_err"), S0_TRIGGER["ordering_err_max"]):
        reasons.append("ordering_err>0.02")
    return bool(reasons), reasons


def eval_g3_admission(s1: Mapping, s0: Mapping) -> tuple:
    """(admit learned geometry?, reasons for refusal).

    The comparative quantities (coverage loss in pp, BF1 gain, localization-error drop, metric regression and
    repeatability degradation) are rounded to 12 decimals before the frozen comparison, so a value exactly on a
    boundary (for example coverage 0.80 -> 0.75, a 5.0 pp loss) is judged on the boundary. NaN still fails.
    Domain validity is checked on *both* sides before any comparison, and any failure refuses at once:

    * ``s1`` must carry all four S0 measurements in domain (``s1_metrics_incomplete_or_invalid``), and its
      ``repeatability_degradation`` and ``max_metric_regression`` must be finite and ``>= 0`` and its
      ``loc_error_px``, when given, finite and ``>= 0`` (``invalid_s1_metrics``). A negative candidate localization
      error can therefore never manufacture an error drop.
    * ``s0`` must carry a coverage fraction; its ``bf1_5px`` / ``ordering_err`` (fractions in ``[0, 1]``) and
      ``med_disp_px`` / ``loc_error_px`` (finite, ``>= 0``) must be in domain when given
      (``s0_metrics_incomplete_or_invalid``).
    """
    s1 = s1 if isinstance(s1, Mapping) else {}
    s0 = s0 if isinstance(s0, Mapping) else {}
    reasons = []
    # Domain validity first: incomplete or out-of-domain evidence is never admitted.
    if not s0_metrics_valid(s1):
        reasons.append("s1_metrics_incomplete_or_invalid")
    s1_bad = any(math.isnan(_nonneg(s1.get(k))) for k in ("repeatability_degradation", "max_metric_regression"))
    s1_bad |= "loc_error_px" in s1 and math.isnan(_nonneg(s1.get("loc_error_px")))
    if s1_bad:
        reasons.append("invalid_s1_metrics")
    s0_bad = math.isnan(_fraction(s0.get("coverage")))
    for key, check in (("bf1_5px", _fraction), ("ordering_err", _fraction), ("med_disp_px", _nonneg),
                       ("loc_error_px", _nonneg)):
        s0_bad |= key in s0 and math.isnan(check(s0.get(key)))
    if s0_bad:
        reasons.append("s0_metrics_incomplete_or_invalid")
    if reasons:
        return False, reasons
    if not _ge(s1.get("bf1_5px"), 0.75):
        reasons.append("bf1_5px<0.75")
    if not _le(s1.get("med_disp_px"), 5.0):
        reasons.append("med_disp>5")
    if not _ge(s1.get("coverage"), 0.70):
        reasons.append("coverage<0.70")
    if not _le(s1.get("ordering_err"), 0.02):
        reasons.append("ordering_err>0.02")
    if not (isinstance(s1.get("border_closures"), int) and not isinstance(s1.get("border_closures"), bool)
            and s1["border_closures"] == 0):
        reasons.append("border_closures!=0")
    if not _r12(_num(s1.get("repeatability_degradation"))) <= 0.10:
        reasons.append("repeatability_degradation>10%")
    bf1_gain = _r12(_num(s1.get("bf1_5px")) - _num(s0.get("bf1_5px")))
    e0, e1 = _num(s0.get("loc_error_px")), _num(s1.get("loc_error_px"))
    err_drop = _r12((e0 - e1) / e0) if e0 > 0 else math.nan
    if not (bf1_gain >= 0.03 or err_drop >= 0.15):
        reasons.append("no_win_over_s0")
    if not _r12(_num(s1.get("max_metric_regression"))) <= 0.02:
        reasons.append("metric_regression>0.02")
    coverage_loss_pp = _r12(100.0 * (_num(s0.get("coverage")) - _num(s1.get("coverage"))))
    if not coverage_loss_pp <= 5.0:
        reasons.append("coverage_loss>5pp")
    return (not reasons), reasons


# ------------------------------------------------------------------ G4

Q_EVAL_STATES = ("UNSUBMITTED", "VALID", "INSUFFICIENT_PACKET", "HUMAN_REFERENCE_UNRELIABLE")
G4_LEVELS = ("AWAITING_HUMAN_LOCK", "L0", "L1", "L2", "L3_VALID_NULL_PE4", "L3_NO_SUPERIORITY_CLAIM", "L4",
             "L5_PROVISIONAL_DEV")


def detector_not_qualified(g2_closed, skipp, detector_executed, locked_detector_passes) -> bool:
    return (_true(g2_closed) or _true(skipp) or not _true(detector_executed)
            or not _true(locked_detector_passes))


def eval_g4(q_eval_status: str, geometry_pass, morphometry_pass, detector_unqualified, calib_reg_pass,
            n_concordant_a4, baseline_win, mf04_unresolved, n_membranes_passing) -> str:
    """Total ordered precedence 1..7 of the locked review.

    Fail-closed totalisation: a detector whose calibration or registration fails, or with zero passing membranes,
    has failed a frozen G4 quantitative gate and so is ``detector_not_qualified`` by definition (rule 3).

    Evidence must be well formed: ``geometry_pass`` / ``morphometry_pass`` count only if literally ``True``;
    the detector is cleared only if ``detector_unqualified is False`` and ``calib_reg_pass is True``; the
    ``L3`` / ``L4`` / ``L5`` paths further need ``baseline_win`` and ``mf04_unresolved`` as ``bool``,
    ``n_concordant_a4`` as an ``int`` in ``0..24`` and ``n_membranes_passing`` as an ``int`` in ``{1, 2}``. Anything
    else is treated as ``detector_not_qualified`` (``L2`` / ``L1``); a missing concordance count is never read as 0.
    """
    if q_eval_status not in Q_EVAL_STATES:
        raise ValueError(f"unknown Q_eval status; expected one of {Q_EVAL_STATES}")
    n_pass = n_membranes_passing if _is_int(n_membranes_passing) and n_membranes_passing in (0, 1, 2) else None
    concordant = n_concordant_a4 if _is_int(n_concordant_a4) and 0 <= n_concordant_a4 <= 24 else None
    morph = _true(morphometry_pass)
    dnq = (detector_unqualified is not False or calib_reg_pass is not True or n_pass not in (1, 2))
    detection_evidence_ok = (isinstance(baseline_win, bool) and isinstance(mf04_unresolved, bool)
                             and concordant is not None)
    if q_eval_status == "UNSUBMITTED":
        return "AWAITING_HUMAN_LOCK"
    elif not _true(geometry_pass):
        return "L0"
    elif dnq or q_eval_status in ("INSUFFICIENT_PACKET", "HUMAN_REFERENCE_UNRELIABLE"):
        return "L2" if morph else "L1"
    elif not detection_evidence_ok:
        return "L2" if morph else "L1"
    elif concordant < 4:
        return "L3_VALID_NULL_PE4"
    elif baseline_win is not True or mf04_unresolved is not False:
        return "L3_NO_SUPERIORITY_CLAIM"
    elif n_pass == 1:
        return "L4"
    elif n_pass == 2:
        return "L5_PROVISIONAL_DEV"
    else:
        raise ValueError(f"unreachable G4 state: n_pass={n_pass}")


# ------------------------------------------------------------------ G5

DETECTION_SCOPE_LEVELS = frozenset({"L3_VALID_NULL_PE4", "L3_NO_SUPERIORITY_CLAIM", "L4", "L5_PROVISIONAL_DEV"})
MORPHOLOGY_SCOPE_LEVELS = frozenset({"L2"}) | DETECTION_SCOPE_LEVELS


G5_ELIGIBILITY = ("SEALED_DETECTION_ELIGIBLE", "SEALED_MORPHOLOGY_ELIGIBLE", "DEV_ONLY_READY")
G5_OUTCOMES = ("DEV_ONLY_READY", "SEALED_DETECTION_AUTHORIZED_PENDING", "SEALED_DETECTION_PASS",
               "SEALED_DETECTION_FAIL", "SEALED_MORPHOLOGY_AUTHORIZED_PENDING", "SEALED_MORPHOLOGY_PASS",
               "SEALED_MORPHOLOGY_FAIL")


def eval_g5_eligibility(scope, human_signoff, critical_failures, replay_pass, g4_level, q_eval_status,
                        morphology_signoff=False) -> str:
    """Whether the single sealed pass may run, and in which scope. Not eligible -> ``DEV_ONLY_READY``.

    An unknown ``q_eval_status`` or ``g4_level``, or a ``morphology_signoff`` that is not a ``bool``, is malformed
    evidence and gives ``DEV_ONLY_READY``.
    """
    n_critical = critical_failures if _is_int(critical_failures) else None
    if q_eval_status not in Q_EVAL_STATES or g4_level not in G4_LEVELS or not isinstance(morphology_signoff, bool):
        return "DEV_ONLY_READY"
    elif not _true(human_signoff) or scope not in ("detection", "morphology_only"):
        return "DEV_ONLY_READY"
    elif n_critical != 0 or not _true(replay_pass):
        return "DEV_ONLY_READY"
    elif g4_level == "AWAITING_HUMAN_LOCK" or q_eval_status == "UNSUBMITTED":
        return "DEV_ONLY_READY"
    elif scope == "detection" and g4_level in DETECTION_SCOPE_LEVELS and q_eval_status == "VALID":
        return "SEALED_DETECTION_ELIGIBLE"
    elif scope == "morphology_only" and g4_level in MORPHOLOGY_SCOPE_LEVELS and _true(morphology_signoff):
        return "SEALED_MORPHOLOGY_ELIGIBLE"
    else:
        return "DEV_ONLY_READY"


def eval_g5_outcome(eligibility: str, executed: bool = False, criteria_met=None) -> str:
    """Outcome of the sealed pass. Before execution an eligible scope is only ``*_AUTHORIZED_PENDING``.

    ``*_PASS`` needs ``executed is True`` and ``criteria_met is True``; an executed pass with anything else
    (``False`` or ``None``) is ``*_FAIL`` (fail closed).
    """
    if eligibility not in G5_ELIGIBILITY:
        raise ValueError(f"unknown G5 eligibility; expected one of {G5_ELIGIBILITY}")
    if eligibility == "DEV_ONLY_READY":
        if _true(executed):
            raise ValueError("a sealed pass cannot have executed without G5 eligibility")
        return "DEV_ONLY_READY"
    prefix = "SEALED_DETECTION" if eligibility == "SEALED_DETECTION_ELIGIBLE" else "SEALED_MORPHOLOGY"
    if not _true(executed):
        return f"{prefix}_AUTHORIZED_PENDING"
    elif _true(criteria_met):
        return f"{prefix}_PASS"
    else:
        return f"{prefix}_FAIL"


def eval_g5(scope, human_signoff, critical_failures, replay_pass, g4_level, q_eval_status,
            morphology_signoff=False, executed: bool = False, criteria_met=None) -> str:
    """G5 eligibility followed by its outcome; never ``*_PASS`` before the sealed pass has executed."""
    eligibility = eval_g5_eligibility(scope, human_signoff, critical_failures, replay_pass, g4_level,
                                      q_eval_status, morphology_signoff)
    return eval_g5_outcome(eligibility, executed=executed, criteria_met=criteria_met)


# ------------------------------------------------------------------ frozen statistical rules (used from M2 on)


def conformal_status(n_c) -> dict:
    """1% split-conformal threshold is resolvable only with n_c >= 99 calibration units."""
    n = n_c if isinstance(n_c, int) and not isinstance(n_c, bool) and n_c >= 0 else 0
    alpha_min = 1.0 / (n + 1)
    return {"n_c": n, "alpha_min": alpha_min,
            "status": "CONFORMAL_1PCT_RESOLVABLE" if n >= CONFORMAL_MIN_NC else "UNRESOLVED"}


def clopper_pearson_upper(k: int, n: int, confidence: float = 0.95) -> float:
    """Exact one-sided upper bound for a binomial proportion."""
    from scipy.stats import beta

    if n <= 0:
        return 1.0
    if k >= n:
        return 1.0
    return float(beta.ppf(confidence, k + 1, n - k))


def certify_false_call_rate(k, n, independent: bool) -> dict:
    """``certified_1pct`` only for independent integer units with n >= 299 and exact UB <= 1%."""
    valid = all(isinstance(v, int) and not isinstance(v, bool) for v in (k, n)) and 0 <= k <= n
    ub = clopper_pearson_upper(k, n) if valid else 1.0
    if not valid or not _true(independent) or n < CP_MIN_INDEPENDENT_N:
        label = "observed_screen_only"
    elif ub <= 0.01:
        label = "certified_1pct"
    else:
        label = "FAIL_1PCT_BOUND"
    return {"k": k, "n": n, "cp_upper_95": ub, "label": label}


def mf02_status(v, nan_fraction) -> str:
    """Density-step manifest rule: |v - 1| <= 0.15 and <= 10% NaN on L >= 204 nm, else UNRESOLVED.

    A NaN fraction outside ``[0, 1]`` or a negative / non-finite ``v`` is invalid evidence -> UNRESOLVED."""
    frac, ratio = _fraction(nan_fraction), _nonneg(v)
    if math.isnan(frac) or math.isnan(ratio):
        return "UNRESOLVED"
    elif frac <= MF02_MAX_NAN and _within(ratio, 1.0, MF02_TOL):
        return "PASS"
    else:
        return "UNRESOLVED"


def mf04_status(comparator_locked_intact_rate) -> str:
    """Comparator parity: a comparator above 1% observed intact rate leaves superiority UNRESOLVED.

    A rate that is missing, non-finite or outside ``[0, 1]`` is UNRESOLVED, never COMPARABLE."""
    rate = _fraction(comparator_locked_intact_rate)
    if math.isnan(rate):
        return "UNRESOLVED"
    elif rate <= INTACT_MAX:
        return "COMPARABLE"
    else:
        return "UNRESOLVED"


def futility_prune(f_intact, f_sham, h_408, n_408, n_final: Mapping, *, frozen_denominators_verified=None) -> tuple:
    """Exact futility on final pooled denominators only. Never prunes for a 204 nm shortfall alone.

    Refuses (``ValueError``) unless ``frozen_denominators_verified is True``, every count is a non-negative ``int``,
    ``n_final`` intact / sham / inj_408 are positive ``int``, ``0 <= h_408 <= n_408 <= n_final["inj_408"]``,
    ``f_intact <= n_final["intact"]`` and ``f_sham <= n_final["sham"]`` (no more false calls than final trials).
    """
    if frozen_denominators_verified is not True:
        raise ValueError("futility pruning needs frozen_denominators_verified=True (final denominators frozen)")
    if not isinstance(n_final, Mapping) or not all(_is_int(n_final.get(k)) and n_final[k] > 0
                                                   for k in ("intact", "sham", "inj_408")):
        raise ValueError("n_final intact, sham and inj_408 must be positive integers")
    if not all(_is_int(x) and x >= 0 for x in (f_intact, f_sham, h_408, n_408)):
        raise ValueError("futility counts must be non-negative integers")
    if not h_408 <= n_408 <= n_final["inj_408"]:
        raise ValueError("need 0 <= h_408 <= n_408 <= n_final['inj_408']")
    if f_intact > n_final["intact"] or f_sham > n_final["sham"]:
        raise ValueError("need f_intact <= n_final['intact'] and f_sham <= n_final['sham']")
    reasons = []
    if f_intact > INTACT_MAX * n_final["intact"]:
        reasons.append("intact_already_exceeds_1pct_of_final")
    if f_sham > SHAM_MAX * n_final["sham"]:
        reasons.append("sham_already_exceeds_2pct_of_final")
    best_s408 = _r12((h_408 + n_final["inj_408"] - n_408) / n_final["inj_408"])
    if best_s408 < S_MIN:
        reasons.append("best_possible_s408_below_60pct")
    return bool(reasons), reasons
