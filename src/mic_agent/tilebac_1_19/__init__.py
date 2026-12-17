# Copyright (c) 2026 Okayama University
# SPDX-License-Identifier: MIT
"""TileBac (Challenge 1.19) redesigned pipeline: constants, gate tables, isolation firewall and ledger (M0), plus
tune-only geometry, overlap registration and the single-view break statistics (M1), the CPU-only artefact
taxonomy, Track M morphometry and confound falsifiers (M3), and the conditional Track S core: GPU scheduler,
denoising guards, masked losses and the dual-head U-Net, the tune-only ``Q_acquire`` queue and the ``E4`` / ``G3``
bundle freeze (M3).

The package is standalone: it imports only the standard library, numpy and scipy; ``losses`` and ``unet`` import
PyTorch inside the functions that need it, never at module import. Every gate function is a total,
deterministic transition with ordered ``if / elif / else`` precedence; see ``schema``.

Importing the package loads ``schema`` only (standard library). The submodules and the M1 names listed in
``_LAZY_EXPORTS`` are resolved on first access (PEP 562), so a firewall child process that needs ``isolation`` alone
does not import numpy or scipy before the audit hook is installed. ``__all__`` lists every public name.
"""

from _thread import get_ident as _get_ident

from .schema import (  # noqa: F401
    BLOCK_PX,
    CONFORMAL_MIN_NC,
    CP_MIN_INDEPENDENT_N,
    D_PRIME_SCAN,
    D_PRIME_SINGLE,
    ETA_ABSTAIN,
    ETA_WARN,
    FLANK_V2,
    LENGTHS_NM,
    LOCKED_IDS,
    MARGIN_B_V2,
    MF02_MAX_NAN,
    MF02_TOL,
    PIXEL_NM,
    QUAD_PX,
    REACH_REGISTRY,
    REACH_TOTAL_PX,
    SCALES_PX,
    SEALED_IDS,
    STRIDE_PX,
    TILE_PX,
    TUNE_GROUPS,
    TUNE_IDS,
    canonical_json_bytes,
    eval_g0,
    eval_g1,
    eval_g1a_membrane,
    eval_g1a_route,
    eval_g2_membrane,
    eval_g2_route,
    eval_g3_admission,
    eval_g3_track_s_trigger,
    eval_g4,
    eval_g5,
    eval_g5_eligibility,
    eval_g5_outcome,
    G0_COMMIT_CONDITIONS,
    G0_CORE_CONDITIONS,
    G1A_ROWS,
    SPLICE_ROWS,
    sha256_file,
    sha256_json,
    tune_fold,
)

__version__ = "0.1.0"

SUBMODULES = ("schema", "isolation", "ledger", "geometry", "registration", "glrt", "taxonomy", "morphometry",
              "falsifiers", "scheduler", "denoising", "losses", "unet", "acquisition", "freeze")

_M0_EXPORTS = (
    "BLOCK_PX", "CONFORMAL_MIN_NC", "CP_MIN_INDEPENDENT_N", "D_PRIME_SCAN", "D_PRIME_SINGLE", "ETA_ABSTAIN",
    "ETA_WARN", "FLANK_V2", "LENGTHS_NM", "LOCKED_IDS", "MARGIN_B_V2", "MF02_MAX_NAN", "MF02_TOL", "PIXEL_NM",
    "QUAD_PX", "REACH_REGISTRY", "REACH_TOTAL_PX", "SCALES_PX", "SEALED_IDS", "STRIDE_PX", "TILE_PX", "TUNE_GROUPS",
    "TUNE_IDS", "canonical_json_bytes", "eval_g0", "eval_g1", "eval_g1a_membrane", "eval_g1a_route",
    "eval_g2_membrane", "eval_g2_route", "eval_g3_admission", "eval_g3_track_s_trigger", "eval_g4", "eval_g5",
    "eval_g5_eligibility", "eval_g5_outcome", "G0_COMMIT_CONDITIONS", "G0_CORE_CONDITIONS", "G1A_ROWS", "SPLICE_ROWS",
    "sha256_file", "sha256_json", "tune_fold",
)

# M1 public names -> the submodule that defines them (imported on first access).
_LAZY_EXPORTS = {
    # geometry: tune-only index, MRC reader, LWO ribbons and the cut DP snapper
    "TuneIndex": "geometry", "Cell": "geometry", "RibbonStack": "geometry", "DpCut": "geometry",
    "MIN_VALID_FRACTION": "geometry", "RIDGE_POLARITY": "geometry", "read_mrc_header": "geometry",
    "read_mrc_plane": "geometry", "read_mrc_crop": "geometry", "build_cells": "geometry",
    "sample_ribbon": "geometry", "ribbon_quality": "geometry", "lwo_crop_stack": "geometry",
    "ridge_response": "geometry", "hold_rows": "geometry", "dp_cut_ribbon": "geometry",
    # registration: tune-only overlap table and sub-pixel registration of two views
    "OverlapPair": "registration", "PhaseCorrelation": "registration", "RibbonRegistration": "registration",
    "load_tune_overlaps": "registration", "phase_correlate_2d": "registration", "ribbon_ncc": "registration",
    "register_overlap_ribbons": "registration", "register_block_views": "registration",
    # glrt: E0 baselines, whitened GLRT, synthetic breaks, S(L) and the G1 / G1a triage
    "E0_BASELINES": "glrt", "WHITENING_MODES": "glrt", "DEFAULT_LENGTHS": "glrt", "vif_ar1": "glrt",
    "SCAN_LENGTHS_PX": "glrt", "INJECTION_LENGTHS_PX": "glrt", "scan_candidates": "glrt",
    "analytic_d_prime": "glrt", "lwo_clutter_masks": "glrt", "integrity_gate": "glrt",
    "estimate_template_ctf_informed": "glrt", "estimate_template_empirical": "glrt", "estimate_ar1_phi": "glrt",
    "ar1_whiten": "glrt", "estimate_noise_model": "glrt", "glrt_score_segments": "glrt", "glrt_scan_block": "glrt",
    "score_e0_baselines": "glrt", "inject_synthetic_break": "glrt", "compute_d_prime": "glrt",
    "compute_auc": "glrt", "empirical_threshold": "glrt", "compute_detectability_curve": "glrt",
    "evaluate_g1_g1a": "glrt",
    # taxonomy: closed A1..A5 artefact classes (M3)
    "ARTEFACT_CLASSES": "taxonomy", "ARTEFACT_STYLE": "taxonomy", "classify_rows_and_blocks": "taxonomy",
    "extract_atlas_exemplars": "taxonomy",
    # morphometry: Track M E2 methods, paired repeatability, S0 metrics and the G3 trigger (M3)
    "E2_CONFIGS": "morphometry", "CURVATURE_ROWS": "morphometry", "G3_MORPHOMETRY": "morphometry",
    "locate_fringe_centres": "morphometry", "measure_envelope": "morphometry",
    "apparent_fringe_width": "morphometry", "anomaly_segments": "morphometry", "signed_curvature": "morphometry",
    "polar_frame": "morphometry", "im_om_colocalization": "morphometry",
    "support_bounded_continuity": "morphometry", "paired_units": "morphometry",
    "evaluate_paired_morphometry": "morphometry", "jitter_2px_stability": "morphometry",
    "compute_s0_boundary_metrics": "morphometry", "evaluate_s0_trigger": "morphometry",
    "evaluate_s1_admission": "morphometry", "ms4_autopsy": "morphometry",
    # falsifiers: F1..F6 confound checks on tune maps (M3)
    "FALSIFIERS": "falsifiers", "run_falsifiers": "falsifiers",
    # scheduler: Track S GPU budget, wall-time admission and heuristic pruning ledger (M3, standard library)
    "TARGET_GPU_H": "scheduler", "HARD_GPU_H": "scheduler", "REPLAY_RESERVE_GPU_H": "scheduler",
    "CAP_K_S": "scheduler", "MAX_FULL_5FOLD_ARMS": "scheduler", "OOM_BATCH_HALVING_RETRIES": "scheduler",
    "DEFAULT_BACKSTOP_ISO": "scheduler", "available_pre_replay_budget": "scheduler",
    "time_aware_admission": "scheduler", "check_r1_heuristic_prune": "scheduler", "SchedulerLedger": "scheduler",
    # denoising: StructN2V blind-spot mask and the G-DN1..G-DN5 guards (M3, standard library)
    "empirical_acf_mask_offsets": "denoising", "check_denoiser_fold_isolation": "denoising",
    "verify_splice_before_denoise": "denoising", "check_flank_floors": "denoising",
    "evaluate_denoising_guards": "denoising",
    # losses: masked Track S losses (M3; torch is imported inside each function)
    "masked_bce_with_logits": "losses", "masked_soft_dice_loss": "losses", "masked_smooth_l1_loss": "losses",
    "nested_ordering_loss": "losses", "soft_skeletonize": "losses", "skeleton_recall_cldice_loss": "losses",
    "track_s_loss": "losses",
    # unet: open-contour supervision, dual-head U-Net factory, tiled inference and contour tracing (M3)
    "CHANNELS": "unet", "SDF_CLIP_PX": "unet", "BOUNDARY_SIGMA_PX": "unet", "CROP_PX": "unet",
    "CROP_STRIDE_PX": "unet", "ENSEMBLE_THRESHOLDS": "unet", "build_tile_supervision": "unet",
    "build_unet": "unet", "robust_normalize_tile": "unet", "predict_tile_probabilities": "unet",
    "extract_open_contours": "unet",
    # acquisition: tune-only Q_acquire scoring, quota-first queue and proxy prefix benchmarks (M3)
    "DEFAULT_QUOTAS": "acquisition", "DEFAULT_K": "acquisition", "BENCHMARK_KS": "acquisition",
    "WEIGHTS_FULL": "acquisition", "WEIGHTS_CLASSICAL": "acquisition", "check_tune_candidates": "acquisition",
    "score_classical": "acquisition", "score_dual_head": "acquisition", "select_q_acquire": "acquisition",
    # freeze: E4 finalist selection and the G3 frozen bundle (M3, standard library)
    "E4_SELECTION_ORDER": "freeze", "build_e4_candidate": "freeze", "select_e4_winner": "freeze",
    "build_frozen_bundle": "freeze", "verify_frozen_bundle": "freeze",
}

__all__ = sorted(set(SUBMODULES) | set(_M0_EXPORTS) | set(_LAZY_EXPORTS) | {"__version__"})


# (thread, submodule) pairs whose import is in progress. ``from . import x`` first asks the package for ``x``
# (``hasattr``), which re-enters ``__getattr__``; answering ``AttributeError`` there lets the import system load
# the submodule itself. Keyed by thread so that a second thread waits on the import lock as usual.
_IMPORTING = set()


def _import_submodule(name):
    """Import one submodule with a static relative import (one explicit branch per entry of ``SUBMODULES``)."""
    key = (_get_ident(), name)
    if key in _IMPORTING:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    _IMPORTING.add(key)
    try:
        if name == "schema":
            from . import schema as mod
        elif name == "isolation":
            from . import isolation as mod
        elif name == "ledger":
            from . import ledger as mod
        elif name == "geometry":
            from . import geometry as mod
        elif name == "registration":
            from . import registration as mod
        elif name == "glrt":
            from . import glrt as mod
        elif name == "taxonomy":
            from . import taxonomy as mod
        elif name == "morphometry":
            from . import morphometry as mod
        elif name == "falsifiers":
            from . import falsifiers as mod
        elif name == "scheduler":
            from . import scheduler as mod
        elif name == "denoising":
            from . import denoising as mod
        elif name == "losses":
            from . import losses as mod
        elif name == "unet":
            from . import unet as mod
        elif name == "acquisition":
            from . import acquisition as mod
        elif name == "freeze":
            from . import freeze as mod
        else:
            raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    finally:
        _IMPORTING.discard(key)
    return mod


def __getattr__(name):
    if name in SUBMODULES:
        return _import_submodule(name)
    if name in _LAZY_EXPORTS:
        value = getattr(_import_submodule(_LAZY_EXPORTS[name]), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))
