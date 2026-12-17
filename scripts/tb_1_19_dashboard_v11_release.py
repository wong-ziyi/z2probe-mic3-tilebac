# Copyright (c) 2026 Okayama University
# SPDX-License-Identifier: MIT
"""Challenge 1.19 v1.1.0 release build of the interactive offline Cryo-EM Explorer.

    python scripts/tb_1_19_dashboard_v11_release.py
        [--repo-root DIR] [--out FILE] [--v11-dir bench/results]
        [--results-root DIR] [--figures-dir DIR] [--locked-crops-json FILE]
        [--no-pngs] [--title "..."] [--check-page] [--audit-existing FILE] [--dev-optional]

Standard library only. This script leaves the frozen explorer builder (``tb_1_19_dashboard_v11.py``) untouched and
extends it for the release:

* it also ingests ``locked_reread_summary.json`` (the single prior-exposed locked re-read of v1.1.0) and the external
  weights manifest ``weights_manifest_v11.json``; per-tile prediction files are never opened, so the page stays small;
* it adds header badges, KPI cards, an interactive per-SearchMap comparison chart, the falsification tables and the
  autonomous morphometry card (tab 3), and the external-weights provenance card (tab 4).

The output is one self-contained HTML file with no external URL, no CDN and metadata-free PNGs. It is written only
when the static self-audit of the frozen builder and the release disclosure check both pass.

Strict release mode is the default. The results folder (``--v11-dir``, else ``--results-root``, else
``<repo>/bench/results``) must then hold all five release records at their committed paths:

    2026-12-17-1-19-v11-locked-reread/locked_reread_summary.json
    2026-12-17-1-19-v11-b1-1/b1_1_summary.json
    2026-12-17-1-19-v11-reg/a1_registration_summary.json
    2026-12-17-1-19-v11-al/al_summary.json
    2026-12-17-1-19-v11-export-kit/weights_manifest_v11.json

Each one must be a regular file (no symbolic link) below the size limit with the expected schema and identity. The
page is built from exactly these five documents and never from a pattern match, a second file of the same name
elsewhere in the folder that differs from the committed one is refused, and a ``weights_manifest_v11.json`` at the
repository root must be byte-identical to the committed manifest. Any missing or invalid record ends the run with
exit status 1 and no page. ``--audit-existing`` likewise refuses a page that lacks the re-read, weights, geometry,
registration or active-learning record or the release disclosures. ``--dev-optional`` turns strict mode off for
partial or historical folders: records are then optional and found by the shallow scan.
"""
from __future__ import annotations

import argparse
import contextlib
import html
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import tb_1_19_dashboard_v11 as base_dash  # noqa: E402

# ================================================================ constants
LOCKED_REREAD_FILE = 'locked_reread_summary.json'
LOCKED_REREAD_SCHEMA = 'tb_1_19_v11_locked_reread_summary_v1'
WEIGHTS_MANIFEST_FILE = 'weights_manifest_v11.json'
WEIGHTS_MANIFEST_SCHEMA = 'tb_1_19_v11_weights_manifest_v1'
WEIGHTS_MANIFEST_RELPATH = 'bench/results/2026-12-17-1-19-v11-export-kit/' + WEIGHTS_MANIFEST_FILE
FETCH_SCRIPT_RELPATH = 'scripts/fetch_v11_weights.py'

V11_REAL_FILES = tuple(base_dash.V11_REAL_FILES) + (LOCKED_REREAD_FILE,)
V11_MAX_JSON_BYTES = base_dash.V11_MAX_JSON_BYTES

# Strict release mode: the five records, each at one committed path below the results folder.
LOCKED_REREAD_LABEL = 'prior_exposed_reread (falsification comparison vs v0.1.0 4d57361)'
LOCKED_REREAD_PRIMARY_ARM = 'B1.1-C'
LOCKED_REREAD_STATUS = 'FALSIFICATION_BAR_MET'
B1_1_FILE, REG_FILE, AL_FILE = 'b1_1_summary.json', 'a1_registration_summary.json', 'al_summary.json'
B1_1_SCHEMA, AL_SCHEMA = 'tb_1_19_v11_b1_1_summary_v1', 'tb_1_19_v11_al_summary_v1'
CANONICAL_RELPATHS = {
    'locked_reread': '2026-12-17-1-19-v11-locked-reread/' + LOCKED_REREAD_FILE,
    'b1_1': '2026-12-17-1-19-v11-b1-1/' + B1_1_FILE,
    'registration': '2026-12-17-1-19-v11-reg/' + REG_FILE,
    'active_learning': '2026-12-17-1-19-v11-al/' + AL_FILE,
    'weights': '2026-12-17-1-19-v11-export-kit/' + WEIGHTS_MANIFEST_FILE,
}
STRICT_STATE_KEYS = ('locked_reread', 'weights', 'geometry', 'registration', 'active_learning')

BASELINE_METHOD = 'v0.1.0 4d57361 S0'
BASELINE_STRICT_NOTE = 'n/a (oracle/annotation-prior)'
ABLATION_ROLE_NOTE = 'declared ablation row, strictly non-promotable, NOT switched to'
SEALED_BADGE = 'A1 = KILL -> L2 unmet -> sealed_test permanently excluded'
WEIGHTS_BADGE_TAIL = 'fp32 external MIT weights (63.17 MiB outside Git)'
AL_STATUS_ONLY = 'MEASURED_LEARNING_CURVES_ONLY'
A1_KILL_STATUS = 'KILL'
A1_ADAPTED_STATUS = 'FAIL'
A1_ARMS = ('A00', 'A10', 'A11')
CHECK_ORDER = ('delta_pooled_bf1_5px', 'maps_won', 'border_closures', 'ordering_error')

# Verified against the v0.1.0 locked read (morphometry cohort): its unit of sampling is the cell.
V010_MORPH_CONFIG = 'M20'
V010_MORPH_N_CELLS = 79

SERIES_PRIMARY = base_dash.BLUE
SERIES_ABLATION = base_dash.PURPLE

DEFAULT_TITLE = 'Challenge 1.19 v1.1.0 — Offline Cryo-EM Explorer'
DEFAULT_OUT = '/tmp/v11_release_preview.html'

TAB3_ANCHOR = (
    '    <div class="card">\n'
    '      <h3>Cleared Reference Figure — Overlap Registration QC</h3>'
)
TAB4_ANCHOR = (
    '    <div class="card">\n'
    '      <h3>Cleared Reference Figure — Active Learning &amp; Null Controls</h3>'
)
JS_MOUNT_ANCHOR = '  /* ---------------- Initial mount ---------------- */'
JS_THEME_ANCHOR = '    renderV11AlSlot();\n    drawViewport();\n  }\n'

_SHA256_RE = re.compile(r'[0-9a-f]{64}')
_REVIEW_RE = re.compile(r'<script type="application/json" id="review-data">(.*?)</script>', re.S)

_is_num = base_dash._is_num
_num = base_dash._num
_esc = base_dash._esc

# The frozen callables that the release build wraps. They are captured at import time, so a wrapper always reaches
# the original even while ``_base_overrides`` has swapped the module attribute.
_FROZEN = {
    '_load_v11_dir': base_dash._load_v11_dir,
    '_v11_real_badges': base_dash._v11_real_badges,
}


# ================================================================ discovery (shallow, bounded, no symlinks)
def _shallow_json(root: Path, names: tuple) -> dict:
    """Named JSON files directly in ``root`` or in an immediate ``*-v11-*`` child folder; never a deep scan."""
    found: dict = {}
    try:
        candidates = sorted(root.glob('*.json')) + sorted(root.glob('*-v11-*/*.json'))
    except OSError:
        return found
    for p in candidates:
        if p.name not in names or p.name in found:
            continue
        try:
            if p.is_symlink() or p.parent.is_symlink() or not p.is_file():
                continue
            if p.stat().st_size >= V11_MAX_JSON_BYTES:
                continue
            d = base_dash._load_json(p)
        except OSError:
            continue
        if isinstance(d, dict):
            found[p.name] = d
    return found


def _discover_v11_real(root: Path) -> dict:
    """The real v1.1.0 summaries, now including ``locked_reread_summary.json`` (shallow, < 10 MB, non-symlink)."""
    return _shallow_json(root, V11_REAL_FILES)


def _discover_weights_manifest(root: Path):
    return _shallow_json(root, (WEIGHTS_MANIFEST_FILE,)).get(WEIGHTS_MANIFEST_FILE)


# ================================================================ adapters
def _dict(v) -> dict:
    return v if isinstance(v, dict) else {}


def _count(v):
    return int(v) if _is_num(v) and float(v).is_integer() else None


def _stratum_row(method: str, stratum: str, kind: str, role: str, src: dict) -> dict:
    return {
        'method': method,
        'stratum': stratum,
        'kind': kind,
        'role': role,
        'bf1_5px': _num(src.get('BF1_5px')),
        'precision_5px': _num(src.get('precision_5px')),
        'recall_5px': _num(src.get('recall_5px')),
        'coverage': _num(src.get('coverage')),
        'median_disp_px': _num(src.get('median_disp_px')),
        'ordering_error': _num(src.get('ordering_error')),
        'border_closures': _count(src.get('border_closures')),
        'strict_pointwise_bf1_5px': _num(src.get('strict_pointwise_bf1_5px')),
        'strict_pointwise_precision_5px': _num(src.get('strict_pointwise_precision_5px')),
        'paired_bf1_5px': _num(src.get('paired_bf1_5px')),
        'delta_vs_v010': None,
        'maps_won': None,
    }


def _morph_stat(src, n_key: str) -> dict:
    src = _dict(src)
    return {
        'median': _num(src.get('median')),
        'iqr': _num(src.get('IQR')),
        'p25': _num(src.get('P25')),
        'p75': _num(src.get('P75')),
        'n': _count(src.get(n_key)),
    }


def _adapt_morphometry(d: dict):
    """Pooled autonomous morphometry of the primary arm: denominators plus per-segment and per-run medians."""
    pooled = _dict(d.get('pooled'))
    den = _dict(pooled.get('denominators'))
    seg = _dict(pooled.get('segments'))
    runs = _dict(pooled.get('runs'))
    if not den or not seg or not runs:
        return None
    config = str(d.get('config') or '')
    n_maps = _count(den.get('n_maps'))
    return {
        'config': config,
        'arm': str(d.get('arm') or ''),
        'support': str(d.get('support') or ''),
        'n_maps': n_maps,
        'n_tiles': _count(den.get('n_tiles')),
        'n_tiles_with_stage2_run': _count(den.get('n_tiles_with_stage2_run')),
        'n_tiles_with_valid_segment': _count(den.get('n_tiles_with_valid_segment')),
        'tile_abstention_rate': _num(den.get('tile_abstention_rate')),
        'n_runs': _count(den.get('n_runs')),
        'n_runs_measured': _count(den.get('n_runs_measured')),
        'run_abstention_rate': _num(den.get('run_abstention_rate')),
        'n_segments_valid': _count(den.get('n_segments_valid')),
        'n_segments_possible': _count(den.get('n_segments_possible')),
        'n_valid_rows': _count(den.get('n_valid_rows')),
        'n_rows': _count(den.get('n_rows')),
        'row_abstention_rate': _num(den.get('row_abstention_rate')),
        'segments': {
            'd_peri_nm': _morph_stat(seg.get('d_peri_nm'), 'n_segments'),
            'd_peri_dp_nm': _morph_stat(seg.get('d_peri_dp_nm'), 'n_segments'),
            'h_d': _morph_stat(seg.get('H_d'), 'n_segments'),
            'kappa_abs_102': _morph_stat(seg.get('kappa_abs_102'), 'n_segments'),
            'kappa_abs_204': _morph_stat(seg.get('kappa_abs_204'), 'n_segments'),
            'kappa_abs_408': _morph_stat(seg.get('kappa_abs_408'), 'n_segments'),
        },
        'runs': {
            'd_peri_nm': _morph_stat(runs.get('d_peri_median_nm'), 'n_runs'),
            'd_peri_dp_nm': _morph_stat(runs.get('d_peri_dp_median_nm'), 'n_runs'),
            'h_d': _morph_stat(runs.get('H_d'), 'n_runs'),
            'kappa_abs_102': _morph_stat(runs.get('kappa_abs_102'), 'n_runs'),
            'kappa_abs_204': _morph_stat(runs.get('kappa_abs_204'), 'n_runs'),
            'kappa_abs_408': _morph_stat(runs.get('kappa_abs_408'), 'n_runs'),
        },
        'sampling_disclosure': (
            f'v0.1.0 {V010_MORPH_CONFIG} morphometry is cell-level (n={V010_MORPH_N_CELLS} annotated cells), while '
            f'v1.1.0 {config} is run/segment-level sampling (n={n_maps} maps) of annotation-free traces. The '
            'sampling units differ, so the two sets of medians are not a like-for-like comparison.'
        ),
        'calibration_disclosure': (
            'Uncalibrated single-view descriptive readouts: no cross-view repeatability supports them, because the '
            'registration gate A1 ended in KILL and level L2 stays unmet.'
        ),
    }


def _check_value(key: str, values: dict) -> str:
    v = values.get(key)
    if key == 'delta_pooled_bf1_5px' and _is_num(v):
        return f'{v:+.4f}'
    if key == 'maps_won' and _is_num(v):
        return f"{int(v)}/{_count(values.get('n_maps'))}"
    if _is_num(v):
        return str(v)
    return 'n/a'


def _adapt_locked_reread_summary(d: dict):
    """Compact view of the single locked re-read: falsification verdict, pooled / OM / IM rows, six map rows and
    the pooled morphometry. Values are copied unchanged from the summary; no per-tile array is read or embedded."""
    if not isinstance(d, dict) or d.get('schema') != LOCKED_REREAD_SCHEMA:
        return None
    primary = str(d.get('primary_arm') or '')
    arms = _dict(d.get('arms'))
    prim = _dict(arms.get(primary))
    fals = _dict(d.get('falsification'))
    v0 = _dict(d.get('v0_1_0_4d57361'))
    v0_pooled = _dict(v0.get('pooled'))
    if not primary or not _dict(prim.get('pooled')) or not fals or not v0_pooled:
        return None
    values = _dict(fals.get('values'))
    check_flags = _dict(fals.get('checks'))
    fals_maps = _dict(fals.get('per_map'))
    v0_maps = _dict(v0.get('per_map'))
    ref_counts = _dict(d.get('reference_counts'))
    ablation = next((str(a) for a in (d.get('arms_run') or []) if str(a) != primary and str(a) in arms), '')
    abl = _dict(arms.get(ablation))
    side = {str(r.get('method')): r for r in (d.get('side_by_side') or []) if isinstance(r, dict)}
    map_ids = [str(m) for m in (prim.get('maps') or sorted(_dict(prim.get('per_map'))))]

    def won_count(arm: dict):
        wins = 0
        for m in map_ids:
            a = _num(_dict(_dict(arm.get('per_map')).get(m)).get('BF1_5px'))
            b = _num(_dict(v0_maps.get(m)).get('BF1_5px'))
            if a is None or b is None:
                return None
            wins += int(a > b)
        return wins

    v0_bf1 = _num(v0_pooled.get('BF1_5px'))
    rows = [_stratum_row(BASELINE_METHOD, 'pooled', str(_dict(side.get(BASELINE_METHOD)).get('kind') or
                                                        'annotation-conditioned classical baseline'),
                         'baseline', v0_pooled)]
    for name, arm, role in ((primary, prim, 'primary'), (ablation, abl, 'ablation')):
        if not _dict(arm.get('pooled')):
            continue
        kind = str(_dict(side.get(name)).get('kind') or role)
        if role == 'ablation':
            kind = ABLATION_ROLE_NOTE
        for stratum in ('pooled', 'OM', 'IM'):
            src = _dict(arm.get(stratum))
            if not src:
                continue
            row = _stratum_row(name, stratum, kind, role, src)
            if stratum == 'pooled':
                if role == 'primary' and _is_num(values.get('delta_pooled_bf1_5px')):
                    row['delta_vs_v010'] = float(values['delta_pooled_bf1_5px'])
                elif row['bf1_5px'] is not None and v0_bf1 is not None:
                    row['delta_vs_v010'] = row['bf1_5px'] - v0_bf1
                wins = _count(values.get('maps_won')) if role == 'primary' else won_count(arm)
                row['maps_won'] = f'{wins}/{len(map_ids)}' if wins is not None else None
            rows.append(row)

    maps = []
    for m in map_ids:
        c = _dict(_dict(prim.get('per_map')).get(m))
        b = _dict(_dict(abl.get('per_map')).get(m))
        v = _dict(v0_maps.get(m))
        f = _dict(fals_maps.get(m))
        rc = _dict(ref_counts.get(m))
        b_bf1, v_bf1 = _num(b.get('BF1_5px')), _num(v.get('BF1_5px'))
        maps.append({
            'map': m,
            'eligible_rows': _count(c.get('n_eligible_rows')),
            'scored_tiles': _count(rc.get('scored_tiles')),
            'paired_arcs': _count(rc.get('paired_arcs')),
            'v010_bf1_5px': v_bf1,
            'v010_coverage': _num(v.get('coverage')),
            'bf1_5px': _num(c.get('BF1_5px')),
            'delta': _num(f.get('delta')),
            'won': f.get('won') is True,
            'precision_5px': _num(c.get('precision_5px')),
            'recall_5px': _num(c.get('recall_5px')),
            'coverage': _num(c.get('coverage')),
            'median_disp_px': _num(c.get('median_disp_px')),
            'ordering_error': _num(c.get('ordering_error')),
            'border_closures': _count(c.get('border_closures')),
            'strict_pointwise_bf1_5px': _num(c.get('strict_pointwise_bf1_5px')),
            'strict_pointwise_precision_5px': _num(c.get('strict_pointwise_precision_5px')),
            'paired_bf1_5px': _num(c.get('paired_bf1_5px')),
            'ablation_bf1_5px': b_bf1,
            'ablation_coverage': _num(b.get('coverage')),
            'ablation_strict_pointwise_bf1_5px': _num(b.get('strict_pointwise_bf1_5px')),
            'ablation_won': (b_bf1 > v_bf1) if (b_bf1 is not None and v_bf1 is not None) else None,
        })

    def check_key(name) -> str:
        return re.split(r'[<>=]', str(name), maxsplit=1)[0]

    def check_rank(name) -> int:
        return CHECK_ORDER.index(check_key(name)) if check_key(name) in CHECK_ORDER else len(CHECK_ORDER)

    checks = [{
        'check': str(name),
        'met': check_flags[name] is True,
        'value': _check_value(check_key(name), values),
    } for name in sorted(check_flags, key=lambda n: (check_rank(n), str(n)))]
    status = str(fals.get('status') or '')
    thresholds = _dict(d.get('thresholds'))
    morph = _adapt_morphometry(_dict(d.get('autonomous_morphometry')))
    wall = _dict(d.get('wall_s'))
    return {
        'label': str(d.get('label') or ''),
        'status': status,
        'passed': bool(fals.get('passed') is True and checks and all(c['met'] for c in checks)),
        'consequence': str(fals.get('consequence') or ''),
        'checks': checks,
        'split': str(d.get('split') or ''),
        'primary_arm': primary,
        'ablation_arm': ablation,
        'ablation_note': str(d.get('ablation_note') or ''),
        'baseline_method': BASELINE_METHOD,
        'baseline_note': str(v0.get('note') or ''),
        'metric': str(d.get('metric') or ''),
        'training_epochs': _count(d.get('training_epochs')),
        'tta': _count(d.get('tta')),
        'thresholds': {'t_int': _num(thresholds.get('t_int')), 't_bnd': _num(thresholds.get('t_bnd'))},
        'ensemble_rule': str(d.get('ensemble_rule') or ''),
        'ensemble_disclosure': str(d.get('ensemble_disclosure') or ''),
        'comparison_caveat': str(d.get('comparison_caveat') or ''),
        'frozen_bundle_sha256': str(d.get('frozen_bundle_sha256') or ''),
        'predictions_persisted_before_reference_open': d.get('predictions_persisted_before_reference_open') is True,
        'sealed_test_touched': d.get('sealed_test_touched') is not False,
        'tune_touched': d.get('tune_touched') is not False,
        'device': str(d.get('device') or ''),
        'wall_s': {'phase1': _num(wall.get('phase1')), 'phase2': _num(wall.get('phase2'))},
        'n_maps': len(map_ids),
        'n_arcs': _count(prim.get('n_arcs')),
        'n_tiles_scored': _count(prim.get('n_tiles')),
        'n_tiles_predicted': _count(d.get('n_tiles_predicted')),
        'n_eligible_rows': _count(_dict(prim.get('pooled')).get('n_eligible_rows')),
        'checkpoint_sha256': {str(k): str(v) for k, v in sorted(_dict(d.get('checkpoint_sha256')).items())},
        'rows': rows,
        'maps': maps,
        'morphometry': morph,
        'real_artifact': True,
    }


def _adapt_weights_manifest(d):
    """Checked subset of the external weights manifest; the release address itself is never embedded."""
    if not isinstance(d, dict) or d.get('schema') != WEIGHTS_MANIFEST_SCHEMA:
        return None
    raw = d.get('checkpoints')
    entries = list(raw.values()) if isinstance(raw, dict) else (raw if isinstance(raw, list) else [])
    checkpoints = []
    for e in entries:
        if not isinstance(e, dict):
            return None
        name, size, digest = e.get('filename'), e.get('bytes'), e.get('sha256')
        if not (isinstance(name, str) and re.fullmatch(r'[A-Za-z0-9_.-]+\.pt', name) and '..' not in name):
            return None
        if _count(size) is None or size <= 0 or not (isinstance(digest, str) and _SHA256_RE.fullmatch(digest)):
            return None
        checkpoints.append({'filename': name, 'fold': _count(e.get('fold')), 'bytes': int(size), 'sha256': digest})
    if not checkpoints:
        return None
    prov = _dict(d.get('data_and_training_provenance'))
    return {
        'manifest_ingested': True,
        'manifest_relpath': WEIGHTS_MANIFEST_RELPATH,
        'fetch_script': FETCH_SCRIPT_RELPATH,
        'version': str(d.get('version') or ''),
        'license': str(d.get('license') or ''),
        'copyright': str(d.get('copyright') or ''),
        'dtype': str(d.get('dtype') or ''),
        'in_git': d.get('in_git') is not False,
        'total_bytes': sum(c['bytes'] for c in checkpoints),
        'total_mib': round(sum(c['bytes'] for c in checkpoints) / (1024 * 1024), 2),
        'release_published': bool(d.get('release_url_base')),
        'frozen_bundle_sha256': str(d.get('frozen_bundle_sha256') or ''),
        'checkpoints': checkpoints,
        'provenance': {
            'dataset_doi': str(prov.get('dataset_doi') or ''),
            'tiles_repo': str(prov.get('tiles_repo') or ''),
            'tiles_commit': str(prov.get('tiles_commit') or ''),
            'training_scheme': str(prov.get('training_scheme') or ''),
            'locked_dev_maps_used_in_training': _count(prov.get('locked_dev_maps_used_in_training')),
            'sealed_test_maps_used_in_training': _count(prov.get('sealed_test_maps_used_in_training')),
        },
    }


def _weights_from_reread(lr: dict) -> dict:
    """Fallback when the manifest is not ingested: the digests recorded by the re-read itself (no byte counts)."""
    return {
        'manifest_ingested': False,
        'manifest_relpath': WEIGHTS_MANIFEST_RELPATH,
        'fetch_script': FETCH_SCRIPT_RELPATH,
        'frozen_bundle_sha256': lr.get('frozen_bundle_sha256', ''),
        'checkpoints': [
            {'filename': f'b1_fold_{fold}.pt', 'fold': int(fold) if fold.isdigit() else None,
             'bytes': None, 'sha256': digest}
            for fold, digest in sorted(_dict(lr.get('checkpoint_sha256')).items())
        ],
    }


def _load_v11_dir(v11_dir, specimens: list, images_list: list) -> dict:
    """``--dev-optional`` ingestion: the frozen one plus ``locked_reread`` and ``weights`` (both optional, both from
    the shallow scan). A strict release build uses ``load_release_records`` instead."""
    state = _FROZEN['_load_v11_dir'](v11_dir, specimens, images_list)
    if not v11_dir:
        return state
    root = Path(v11_dir)
    if not root.is_dir():
        return state
    lr = _adapt_locked_reread_summary(_discover_v11_real(root).get(LOCKED_REREAD_FILE) or {})
    if not lr:
        return state
    weights = _link_weights(_adapt_weights_manifest(_discover_weights_manifest(root)) or _weights_from_reread(lr),
                            lr)
    state['locked_reread'] = base_dash._clean_tree(lr)
    state['weights'] = base_dash._clean_tree(weights)
    state['available'] = True
    state['real_artifacts'] = True
    state['version'] = 'v1.1.0'
    return state


# ================================================================ strict release mode
def _read_release_record(root: Path, key: str) -> tuple:
    """(bytes, document) of one release record at its committed path; ``ValueError`` when it is absent, reached
    through a symbolic link, too large or not one JSON object."""
    rel = CANONICAL_RELPATHS[key]
    path = root / rel
    for part in (path, path.parent, root):
        if part.is_symlink():
            raise ValueError(f'strict release: {rel} is reached through a symbolic link ({part.name})')
    if not path.is_file():
        raise ValueError(f'strict release: the required record {rel} is missing below {root}')
    if path.stat().st_size >= V11_MAX_JSON_BYTES:
        raise ValueError(f'strict release: {rel} has {path.stat().st_size} bytes (limit {V11_MAX_JSON_BYTES})')
    raw = path.read_bytes()
    if len(raw) >= V11_MAX_JSON_BYTES:
        raise ValueError(f'strict release: {rel} has {len(raw)} bytes (limit {V11_MAX_JSON_BYTES})')
    try:
        doc = json.loads(raw.decode('utf-8'))
    except ValueError as exc:
        raise ValueError(f'strict release: {rel} is not valid JSON ({exc})') from None
    if not isinstance(doc, dict):
        raise ValueError(f'strict release: {rel} is not a JSON object')
    return raw, doc


def _refuse_decoys(root: Path, raw: dict) -> None:
    """No other file with the name of a release record may sit where a shallow scan would find it (directly in the
    results folder or in an immediate ``*-v11-*`` child) unless it holds the bytes of the committed record."""
    by_name = {Path(rel).name: (key, rel) for key, rel in CANONICAL_RELPATHS.items()}
    try:
        candidates = sorted(root.glob('*.json')) + sorted(root.glob('*-v11-*/*.json'))
    except OSError as exc:
        raise ValueError(f'strict release: the results folder cannot be listed ({type(exc).__name__})') from None
    for path in candidates:
        if path.name not in by_name:
            continue
        key, rel = by_name[path.name]
        shown = path.relative_to(root).as_posix()
        if shown == rel:
            continue
        if path.is_symlink() or path.parent.is_symlink() or not path.is_file():
            raise ValueError(f'strict release: {shown} is a second {path.name} that is not a regular file')
        if path.stat().st_size != len(raw[key]) or path.read_bytes() != raw[key]:
            raise ValueError(f'strict release: {shown} is a second {path.name} that differs from the committed '
                             f'{rel}; remove it or pass --dev-optional')


def _check_root_weights_copy(repo_root: Path, manifest_raw: bytes) -> None:
    copy = repo_root / WEIGHTS_MANIFEST_FILE
    if not (copy.exists() or copy.is_symlink()):
        return
    if copy.is_symlink() or not copy.is_file():
        raise ValueError(f'strict release: {WEIGHTS_MANIFEST_FILE} at the repository root is not a regular file')
    if copy.stat().st_size != len(manifest_raw) or copy.read_bytes() != manifest_raw:
        raise ValueError(f'strict release: {WEIGHTS_MANIFEST_FILE} at the repository root is not byte-identical to '
                         f'{WEIGHTS_MANIFEST_RELPATH}')


def _expect(doc: dict, rel: str, **fields) -> None:
    for name, value in fields.items():
        if doc.get(name) != value:
            raise ValueError(f'strict release: {rel}: {name} is {doc.get(name)!r}, expected {value!r}')


def _expect_frozen(doc: dict, where: str, **fields) -> None:
    """Like ``_expect`` but type-exact, so ``0`` never stands in for ``False`` nor ``1`` for ``True``."""
    for name, value in fields.items():
        got = doc.get(name)
        if type(got) is not type(value) or got != value:
            raise ValueError(f'strict release: {where}: {name} is {got!r}, expected {value!r} (frozen outcome)')


def _expect_frozen_raw_outcomes(docs: dict) -> None:
    """The frozen v1.1.0 outcomes on the committed documents themselves: A1 is a KILL for the gate and for every arm,
    and the locked re-read touched neither the sealed test split nor the tune split."""
    rel = CANONICAL_RELPATHS
    where = rel['registration'] + ' kill_gate_a1'
    gate = docs['registration'].get('kill_gate_a1')
    if not isinstance(gate, dict) or not gate:
        raise ValueError(f'strict release: {where} is missing or not a non-empty object (frozen outcome)')
    _expect_frozen(gate, where, status=A1_KILL_STATUS, passed=False)
    arms = _dict(gate.get('arms'))
    missing = [arm for arm in A1_ARMS if arm not in arms]
    if missing:
        raise ValueError(f'strict release: {where} arms lacks {", ".join(missing)} (frozen outcome)')
    for arm in sorted(arms):
        if not isinstance(arms[arm], dict):
            raise ValueError(f'strict release: {where} arms {arm} is not an object (frozen outcome)')
        _expect_frozen(arms[arm], f'{where} arms {arm}', passed=False)
    _expect_frozen(docs['locked_reread'], rel['locked_reread'], sealed_test_touched=False, tune_touched=False)


def _expect_frozen_adapted_outcomes(adapted: dict) -> None:
    """The same frozen outcomes on the adapted records that the page embeds."""
    rel = CANONICAL_RELPATHS
    _expect_frozen(adapted['registration'], rel['registration'] + ' (adapted)', kill_gate_passed=False,
                   status=A1_ADAPTED_STATUS)
    _expect_frozen(adapted['locked_reread'], rel['locked_reread'] + ' (adapted)', sealed_test_touched=False)
    _expect_frozen(adapted['geometry'], rel['b1_1'] + ' (adapted)', primary_arm=LOCKED_REREAD_PRIMARY_ARM,
                   promotion_gate_passed=True)
    _expect_frozen(adapted['active_learning'], rel['active_learning'] + ' (adapted)', status=AL_STATUS_ONLY,
                   win_criterion_met=False)


def _link_weights(weights: dict, lr: dict) -> dict:
    """Record how the ingested manifest agrees with the checkpoints and the frozen bundle of the re-read."""
    used = lr.get('checkpoint_sha256') or {}
    if weights.get('manifest_ingested') and used:
        same = sum(1 for c in weights['checkpoints'] if used.get(str(c.get('fold'))) == c['sha256'])
        weights['matches_reread_checkpoints'] = f"{same}/{len(used)}"
        weights['matches_reread'] = same == len(used) == len(weights['checkpoints'])
        weights['matches_frozen_bundle'] = weights.get('frozen_bundle_sha256') == lr.get('frozen_bundle_sha256')
    return weights


def load_release_records(v11_dir, repo_root) -> dict:
    """The five release records from their committed paths, validated and adapted. Raises ``ValueError`` on anything
    that is missing or unexpected, so a strict build fails closed before a page exists."""
    root = Path(v11_dir)
    if not root.is_dir():
        raise ValueError(f'strict release: the results folder {v11_dir} does not exist')
    raw, docs = {}, {}
    for key in CANONICAL_RELPATHS:
        raw[key], docs[key] = _read_release_record(root, key)
    _refuse_decoys(root, raw)
    _check_root_weights_copy(Path(repo_root), raw['weights'])

    rel = CANONICAL_RELPATHS
    _expect(docs['locked_reread'], rel['locked_reread'], schema=LOCKED_REREAD_SCHEMA, label=LOCKED_REREAD_LABEL,
            primary_arm=LOCKED_REREAD_PRIMARY_ARM)
    _expect(_dict(docs['locked_reread'].get('falsification')), rel['locked_reread'] + ' falsification',
            status=LOCKED_REREAD_STATUS, passed=True)
    _expect(docs['weights'], rel['weights'], schema=WEIGHTS_MANIFEST_SCHEMA)
    _expect(docs['b1_1'], rel['b1_1'], schema=B1_1_SCHEMA, primary_arm=LOCKED_REREAD_PRIMARY_ARM)
    _expect(docs['active_learning'], rel['active_learning'], schema=AL_SCHEMA)
    _expect_frozen_raw_outcomes(docs)
    adapted = {
        'locked_reread': _adapt_locked_reread_summary(docs['locked_reread']),
        'weights': _adapt_weights_manifest(docs['weights']),
        'geometry': base_dash._adapt_b1_1_summary(docs['b1_1']),
        'registration': base_dash._adapt_a1_registration_summary(docs['registration']),
        'active_learning': base_dash._adapt_al_summary(docs['active_learning']),
    }
    source = {'geometry': 'b1_1'}
    for key, value in adapted.items():
        if not value:
            raise ValueError(f'strict release: {rel[source.get(key, key)]} does not hold the expected record')
    _expect_frozen_adapted_outcomes(adapted)
    lr = adapted['locked_reread']
    if lr.get('status') != LOCKED_REREAD_STATUS or lr.get('label') != LOCKED_REREAD_LABEL:
        raise ValueError(f'strict release: {rel["locked_reread"]} is not the {LOCKED_REREAD_STATUS} re-read')
    weights = _link_weights(adapted['weights'], lr)
    if weights.get('matches_reread') is not True:
        raise ValueError(f'strict release: {rel["weights"]} does not list the checkpoint digests of the re-read '
                         f'({weights.get("matches_reread_checkpoints", "0/0")})')
    if weights.get('matches_frozen_bundle') is not True or not weights.get('frozen_bundle_sha256'):
        raise ValueError(f'strict release: {rel["weights"]} names another frozen bundle than the re-read')
    return {key: base_dash._clean_tree(adapted[key]) for key in STRICT_STATE_KEYS}


def _strict_v11_state(records: dict, v11_dir, specimens: list, images_list: list) -> dict:
    """The page state of a strict build. It starts from the empty state of the frozen builder and takes every record
    from ``records`` (the committed paths), so no other file in the folder can stand in for one. The shallow scan of
    the frozen builder must agree with it; a difference means that something shadows a committed record."""
    state = _FROZEN['_load_v11_dir'](None, specimens, images_list)
    scanned = _FROZEN['_load_v11_dir'](v11_dir, [], [])
    for key in ('geometry', 'registration', 'active_learning'):
        if scanned.get(key) != records[key]:
            raise ValueError(f'strict release: the folder scan finds another {key} record than the committed '
                             f'{CANONICAL_RELPATHS["b1_1" if key == "geometry" else key]}')
    for key in STRICT_STATE_KEYS:
        state[key] = records[key]
    state['available'] = True
    state['real_artifacts'] = True
    state['version'] = 'v1.1.0'
    return state


def resolve_release_dir(args) -> tuple:
    """(results folder, repository root) of a strict build: ``--v11-dir``, else ``--results-root``, else
    ``<repo>/bench/results``. A relative ``--v11-dir`` that does not exist is looked up below the repository."""
    repo_root = base_dash._detect_repo_root(args.repo_root)
    chosen = args.v11_dir or getattr(args, 'results_root', None)
    if not chosen:
        return repo_root / 'bench' / 'results', repo_root
    path = Path(chosen)
    if not path.is_dir() and not path.is_absolute() and (repo_root / path).is_dir():
        path = repo_root / path
    return path, repo_root


# ================================================================ formatting helpers
def _f(v, digits: int = 4) -> str:
    return f'{v:.{digits}f}' if _is_num(v) else 'n/a'


def _signed(v, digits: int = 4) -> str:
    return f'{v:+.{digits}f}' if _is_num(v) else 'n/a'


def _pct(v, digits: int = 2) -> str:
    return f'{100.0 * v:.{digits}f}%' if _is_num(v) else 'n/a'


def _n(v) -> str:
    return f'{int(v):,}' if _is_num(v) else 'n/a'


def _row(rows, role: str, stratum: str = 'pooled') -> dict:
    return next((r for r in rows if r.get('role') == role and r.get('stratum') == stratum), {})


def _kpi(cls: str, label: str, value: str, note: str) -> str:
    return (f'<div class="kpi {cls}"><div class="kl">{_esc(label)}</div><div class="kv">{_esc(value)}</div>'
            f'<div class="kn">{_esc(note)}</div></div>')


def _td(text, cls: str = 'num') -> str:
    return f'<td class="{cls}">{_esc(text)}</td>'


def _al_strict_text(al: dict) -> str:
    return (
        f"Workstream D AL strictly {al.get('status')} ({al.get('paired_wins', 'n/a')} positive BF1, mean delta "
        f"{_signed(al.get('mean_delta_bf1'))}, exploratory d_peri {_signed(al.get('exploratory_d_peri_delta_nm'), 3)}"
        f" nm {al.get('exploratory_d_peri_units', 'n/a')}, retrospective tune pool)"
    )


# ================================================================ header badges and KPI cards
def _v11_real_badges(v11_state: dict):
    """The frozen split-separated badges, followed by the locked re-read, sealed-split and AL release badges."""
    badges, kpis = _FROZEN['_v11_real_badges'](v11_state)
    lr = v11_state.get('locked_reread') or {}
    reg = v11_state.get('registration') or {}
    al = v11_state.get('active_learning') or {}
    weights = v11_state.get('weights') or {}
    if lr:
        c, s = _row(lr['rows'], 'primary'), _row(lr['rows'], 'baseline')
        cls = 'ok' if lr.get('passed') else 'warn'
        n_w = len(weights.get('checkpoints') or []) or base_dash.V11_WEIGHTS_COUNT
        badges.append(('accent', lr['label']))
        badges.append((cls, (
            f"v1.1.0 {lr['primary_arm']} {lr['status']} ({_f(c.get('bf1_5px'))} vs {_f(s.get('bf1_5px'))}, "
            f"{c.get('maps_won') or 'n/a'}) · {n_w} {WEIGHTS_BADGE_TAIL}"
        )))
        kpis.append((cls, 'v1.1.0 locked re-read (prior-exposed)',
                     f"{_f(c.get('bf1_5px'))} vs {_f(s.get('bf1_5px'))}",
                     f"{lr['primary_arm']} vs v0.1.0 S0 · {c.get('maps_won') or 'n/a'} maps · {lr['status']} · "
                     'not a held-out estimate'))
    if lr and reg and reg.get('kill_gate_passed') is False and lr.get('sealed_test_touched') is False:
        badges.append(('warn', SEALED_BADGE))
    if lr and al and al.get('status') == AL_STATUS_ONLY:
        badges.append(('warn', _al_strict_text(al)))
    return badges, kpis


# ================================================================ tab 3: locked re-read and morphometry cards
def _legend_button(key: str, pressed: bool, glyph: str, label: str) -> str:
    return (
        f'<button type="button" class="btn sm series-btn" data-reread-series="{key}" '
        f'aria-pressed="{str(bool(pressed)).lower()}">'
        f'<svg class="glyph" width="14" height="14" viewBox="0 0 14 14" aria-hidden="true">{glyph}</svg>'
        f'{_esc(label)}</button>'
    )


def _reread_card(lr: dict) -> str:
    rows, maps = lr['rows'], lr['maps']
    c, s, b = _row(rows, 'primary'), _row(rows, 'baseline'), _row(rows, 'ablation')
    prim, abl = lr['primary_arm'], lr.get('ablation_arm') or ''
    ok = bool(lr.get('passed'))
    n_met = sum(1 for k in lr['checks'] if k['met'])
    cov_pp = (100.0 * (c['coverage'] - s['coverage'])) if (_is_num(c.get('coverage')) and
                                                             _is_num(s.get('coverage'))) else None
    maps_bar = next((k['check'] for k in lr['checks'] if k['check'].startswith('maps_won')), 'n/a')
    checks = ''
    for k in lr['checks']:
        cls, word = ('good', 'met') if k['met'] else ('bad', 'NOT met')
        checks += (f'<li><code>{_esc(k["check"])}</code>: <strong class="{cls}">{word}</strong> '
                   f'(measured {_esc(k["value"])})</li>')
    kpis = ''.join((
        _kpi('ok' if ok else 'warn', 'Falsification bar', f"{n_met}/{len(lr['checks'])} checks met", lr['status']),
        _kpi('', 'Pooled BF1@5px (official)', f"{_f(c.get('bf1_5px'))} vs {_f(s.get('bf1_5px'))}",
             f"{prim} vs {BASELINE_METHOD} · {_signed(c.get('delta_vs_v010'))}"),
        _kpi('', 'SearchMaps higher', str(c.get('maps_won') or 'n/a'), 'bar: ' + maps_bar),
        _kpi('', 'Coverage', f"{_pct(c.get('coverage'))} vs {_pct(s.get('coverage'))}",
             f"{_signed(cov_pp, 1)} pp · recall {_f(c.get('recall_5px'))} vs {_f(s.get('recall_5px'))}"),
        _kpi('warn', 'Strict point-wise BF1@5px', _f(c.get('strict_pointwise_bf1_5px')),
             f"strict precision {_f(c.get('strict_pointwise_precision_5px'))} · supplementary, enters no check"),
        _kpi('', 'Median displacement', f"{_f(c.get('median_disp_px'), 2)} px",
             f"v0.1.0 S0 {_f(s.get('median_disp_px'), 2)} px · ordering error {_f(c.get('ordering_error'), 1)} · "
             f"{_n(c.get('border_closures'))} border closures"),
    ))

    strata_rows = ''
    for r in rows:
        is_base, is_abl = r['role'] == 'baseline', r['role'] == 'ablation'
        name = _esc(r['method'])
        if r['role'] == 'primary':
            name = f'<strong>{name}</strong>'
        show_delta = r['stratum'] == 'pooled' and not is_base
        cells = (
            _td(r['stratum'], 'mono'), _td(_f(r['bf1_5px'])),
            _td(_signed(r['delta_vs_v010']) if show_delta else '—'), _td(r['maps_won'] or '—'),
            _td(_f(r['precision_5px'])), _td(_f(r['recall_5px'])), _td(_pct(r['coverage'])),
            _td(_f(r['median_disp_px'], 2) + ' px'), _td(_f(r['ordering_error'], 1)),
            _td(_n(r['border_closures'])),
            _td('n/a' if is_base else _f(r['strict_pointwise_bf1_5px'])),
            _td('n/a' if is_base else _f(r['strict_pointwise_precision_5px'])),
            _td('n/a' if is_base else _f(r['paired_bf1_5px'])),
        )
        row_cls = ' class="ablation-row"' if is_abl else ''
        strata_rows += (f'<tr{row_cls}><td><span class="mono">{name}</span><div class="sub">{_esc(r["kind"])}</div>'
                        '</td>' + ''.join(cells) + '</tr>')

    def bold(text: str) -> str:
        return f'<td class="num"><strong>{_esc(text)}</strong></td>'

    map_rows, detail_rows = '', ''
    for m in maps:
        cells = (
            _td(m['map'], 'mono'), _td(_f(m['v010_bf1_5px'])), bold(_f(m['bf1_5px'])), _td(_signed(m['delta'])),
            _td('yes' if m['won'] else 'no', 'good' if m['won'] else 'bad'),
            _td(_f(m['strict_pointwise_bf1_5px'])), _td(_pct(m['coverage'])), _td(_f(m['ablation_bf1_5px'])),
        )
        map_rows += f'<tr class="clickable" data-map="{_esc(m["map"])}">' + ''.join(cells) + '</tr>'
        detail = (
            _td(m['map'], 'mono'), _td(_n(m['scored_tiles']) + ' / ' + _n(m['paired_arcs'])),
            _td(_n(m['eligible_rows'])), _td(_f(m['v010_bf1_5px']) + ' / ' + _pct(m['v010_coverage'])),
            _td(_f(m['precision_5px']) + ' / ' + _f(m['recall_5px'])),
            _td(_pct(m['coverage']) + ' / ' + _f(m['median_disp_px'], 2) + ' px'),
            _td(_f(m['ordering_error'], 1) + ' / ' + _n(m['border_closures'])),
            _td(_f(m['strict_pointwise_bf1_5px']) + ' / ' + _f(m['strict_pointwise_precision_5px'])),
            _td(_f(m['paired_bf1_5px'])),
            _td(_f(m['ablation_bf1_5px']) + ' / ' + _pct(m['ablation_coverage']) + ' / ' +
                _f(m['ablation_strict_pointwise_bf1_5px'])),
        )
        detail_rows += '<tr>' + ''.join(detail) + '</tr>'
    pooled_cells = (
        f'<td class="mono"><strong>Pooled ({lr["n_maps"]} maps)</strong></td>',
        _td(_f(s.get('bf1_5px'))), bold(_f(c.get('bf1_5px'))), _td(_signed(c.get('delta_vs_v010'))),
        _td(c.get('maps_won') or 'n/a', 'mono'), _td(_f(c.get('strict_pointwise_bf1_5px'))),
        _td(_pct(c.get('coverage'))), _td(_f(b.get('bf1_5px'))),
    )
    map_rows += '<tr class="pooled-row" data-map="pooled">' + ''.join(pooled_cells) + '</tr>'

    abl_sentence = ''
    if b:
        abl_sentence = (
            f'<div class="banner warn"><strong>{_esc(abl)} is a declared ablation row: strictly non-promotable '
            f'and NOT switched to.</strong> It scores {_esc(_f(b.get("bf1_5px")))} pooled BF1@5px '
            f'({_esc(b.get("maps_won") or "n/a")} maps higher than v0.1.0, precision '
            f'{_esc(_f(b.get("precision_5px")))}, recall {_esc(_f(b.get("recall_5px")))}, coverage '
            f'{_esc(_pct(b.get("coverage")))}, median displacement {_esc(_f(b.get("median_disp_px"), 2))} px, strict '
            f'BF1@5px {_esc(_f(b.get("strict_pointwise_bf1_5px")))}, strict precision '
            f'{_esc(_f(b.get("strict_pointwise_precision_5px")))}, paired BF1@5px '
            f'{_esc(_f(b.get("paired_bf1_5px")))}), which is higher than the primary arm. The primary arm '
            f'{_esc(prim)} was declared before the read and stays the reported result; choosing the ablation after '
            f'seeing this split would be selection on a prior-exposed split. {_esc(lr.get("ablation_note"))}.</div>'
        )

    hollow = 'fill:var(--surface);stroke-width:2;stroke:'
    legend = ''.join((
        _legend_button('s0', True, '<circle cx="7" cy="7" r="4.5" style="fill:var(--muted)"></circle>',
                       BASELINE_METHOD + ' (annotation-conditioned)'),
        _legend_button('official', True, f'<circle cx="7" cy="7" r="5" style="fill:{SERIES_PRIMARY}"></circle>',
                       prim + ' official'),
        _legend_button('strict', True,
                       f'<path d="M7 1.5 L12.5 7 L7 12.5 L1.5 7 Z" style="{hollow}{SERIES_PRIMARY}"></path>',
                       prim + ' strict (supplementary)'),
        _legend_button('ablation', False,
                       f'<path d="M7 2 L12.5 12 L1.5 12 Z" style="{hollow}{SERIES_ABLATION}"></path>',
                       abl + ' official (non-promotable ablation)') if b else '',
    ))
    banner_cls = 'ok' if ok else 'warn'
    t_int, t_bnd = lr['thresholds'].get('t_int'), lr['thresholds'].get('t_bnd')

    return f'''    <div class="card" id="v11-locked-reread-card">
      <h2>v1.1.0 Locked Re-Read — Falsification Comparison vs v0.1.0 (prior-exposed)</h2>
      <div class="badges">
        <span class="badge accent">{_esc(lr["label"])}</span>
        <span class="badge {banner_cls}">{_esc(lr["status"])}</span>
        <span class="badge muted">{_esc(lr["split"])}</span>
      </div>
      <div class="banner {banner_cls}">
        <strong>{_esc(prim)} {_esc(lr["status"])}: pooled official BF1@5px {_esc(_f(c.get("bf1_5px")))} vs
        {_esc(_f(s.get("bf1_5px")))} ({_esc(_signed(c.get("delta_vs_v010")))}), {_esc(c.get("maps_won") or "n/a")}
        SearchMaps higher.</strong>
        The bar was fixed before the read; {_esc(lr.get("consequence"))}.
        <ul class="checks">{checks}</ul>
      </div>
      <div class="banner warn">
        <strong>How to read this (prior-exposed, not held-out).</strong>
        These {lr["n_maps"]} SearchMaps were read once before by v0.1.0, so this single pass can falsify the tuning
        result; it is not an estimate on unseen data. Comparison caveat: {_esc(lr.get("comparison_caveat"))}.
        Ensemble disclosure: {_esc(lr.get("ensemble_disclosure"))}. The read used
        {_esc(_n(lr.get("training_epochs")))} training epochs, TTA {_esc(_n(lr.get("tta")))}, thresholds
        t_int = {_esc(t_int)} / t_bnd = {_esc(t_bnd)}, and the
        predictions were written and hashed before the reference contours were opened.
      </div>
      <div class="kpis">{kpis}</div>

      <div class="grid2">
        <div>
          <h3>Per-SearchMap BF1@5px (interactive)</h3>
          <div class="filters" id="reread-controls">
            {legend}
            <span class="ctl-gap"></span>
            <span>Order:</span>
            <button type="button" class="btn sm active" data-reread-sort="map">SearchMap</button>
            <button type="button" class="btn sm" data-reread-sort="delta">Largest difference first</button>
          </div>
          <div id="chart-reread-maps" class="chart-box"></div>
          <p class="note">Each row joins the v0.1.0 S0 value to the {_esc(prim)} official value of the same
          SearchMap; the open diamond is the supplementary strict point-wise reading of {_esc(prim)}. The axis does
          not start at zero. Hover, focus or select a row for exact values; every value is also in the table.</p>
        </div>
        <div>
          <h3>Six-Map Falsification Table ({_esc(prim)} vs {_esc(BASELINE_METHOD)})</h3>
          <div class="table-scroll">
            <table id="reread-map-table" class="compact">
              <thead><tr>
                <th>SearchMap</th><th class="num">v0.1.0<br>S0</th><th class="num">{_esc(prim)}<br>official</th>
                <th class="num">Diff.</th><th>Higher</th><th class="num">{_esc(prim)}<br>strict</th>
                <th class="num">{_esc(prim)}<br>coverage</th><th class="num">{_esc(abl or "ablation")}<br>ablation</th>
              </tr></thead>
              <tbody>{map_rows}</tbody>
            </table>
          </div>
          <p class="note">All score columns are BF1@5px. A SearchMap counts as higher when its official BF1@5px
          exceeds the v0.1.0 value; the bar also asks for a pooled difference of at least 0.03.
          {_esc(abl or "The ablation")} is a non-promotable ablation, shown for transparency only. Select a row to
          highlight it in the chart.</p>
        </div>
      </div>

      <details class="more">
        <summary>Full per-SearchMap breakdown ({lr["n_maps"]} maps, {_esc(_n(lr.get("n_eligible_rows")))} eligible
        rows, {_esc(_n(lr.get("n_arcs")))} arcs)</summary>
        <div class="table-scroll">
          <table id="reread-detail-table" class="compact">
            <thead><tr>
              <th>SearchMap</th><th class="num">Tiles / arcs</th><th class="num">Eligible rows</th>
              <th class="num">v0.1.0 BF1 / coverage</th><th class="num">{_esc(prim)} precision / recall</th>
              <th class="num">{_esc(prim)} coverage / disp</th><th class="num">Ordering err / closures</th>
              <th class="num">{_esc(prim)} strict BF1 / precision</th><th class="num">Paired BF1</th>
              <th class="num">{_esc(abl or "ablation")} BF1 / coverage / strict BF1</th>
            </tr></thead>
            <tbody>{detail_rows}</tbody>
          </table>
        </div>
      </details>

      <h3>Pooled, OM and IM Side By Side</h3>
      <div class="table-scroll">
        <table id="reread-strata-table" class="compact">
          <thead><tr>
            <th>Method</th><th>Stratum</th><th class="num">BF1@5px</th>
            <th class="num">Diff. vs S0</th><th class="num">Maps<br>higher</th><th class="num">Precision</th>
            <th class="num">Recall</th><th class="num">Coverage</th><th class="num">Median<br>disp</th>
            <th class="num">Ordering<br>err</th><th class="num">Closures</th><th class="num">Strict<br>BF1@5px</th>
            <th class="num">Strict<br>precision</th><th class="num">Paired<br>BF1@5px</th>
          </tr></thead>
          <tbody>{strata_rows}</tbody>
        </table>
      </div>
      <p class="note">Official metric: {_esc(lr.get("metric"))}. Paired BF1@5px compares the two traces of the same
      arc seen in overlapping tiles. {_esc(BASELINE_METHOD)}: {_esc(lr.get("baseline_note"))}; so for this
      row strict = {_esc(BASELINE_STRICT_NOTE)}.</p>
      {abl_sentence}
    </div>
'''


def _morph_cell(stat: dict, digits: int, unit: str = '') -> str:
    if not _is_num(stat.get('median')):
        return 'n/a'
    iqr = f", IQR {_f(stat.get('iqr'), digits)}" if _is_num(stat.get('iqr')) else ''
    return f"{_f(stat['median'], digits)}{unit}{iqr} (n={_n(stat.get('n'))})"


def _morph_card(lr: dict) -> str:
    mo = lr.get('morphometry')
    if not mo:
        return ''
    seg, runs = mo['segments'], mo['runs']
    spec = (
        ('d_peri (nm)', 'd_peri_nm', 2, ' nm'),
        ('d_peri_dp (nm)', 'd_peri_dp_nm', 2, ' nm'),
        ('H_d', 'h_d', 3, ''),
        ('|kappa| @ 102 nm (1/nm)', 'kappa_abs_102', 6, ''),
        ('|kappa| @ 204 nm (1/nm)', 'kappa_abs_204', 6, ''),
        ('|kappa| @ 408 nm (1/nm)', 'kappa_abs_408', 6, ''),
    )
    body = ''.join(
        f'<tr><td>{_esc(label)}</td>{_td(_morph_cell(seg[key], digits, unit))}'
        f'{_td(_morph_cell(runs[key], digits, unit))}</tr>'
        for label, key, digits, unit in spec
    )
    kpis = ''.join((
        _kpi('', 'Tiles traced', _n(mo['n_tiles']),
             f"{_n(mo['n_tiles_with_stage2_run'])} with Stage-2 run · {_n(mo['n_tiles_with_valid_segment'])} with "
             f"valid segment · n={_n(mo['n_maps'])} maps"),
        _kpi('warn', 'Tile abstention', _pct(mo['tile_abstention_rate']), 'tiles without a valid segment'),
        _kpi('', 'Runs measured', f"{_n(mo['n_runs_measured'])}/{_n(mo['n_runs'])}",
             f"{_pct(mo['run_abstention_rate'])} run abstention (short runs)"),
        _kpi('', 'Valid segments', _n(mo['n_segments_valid']), f"of {_n(mo['n_segments_possible'])} possible"),
        _kpi('', 'Valid rows', f"{_n(mo['n_valid_rows'])}/{_n(mo['n_rows'])}",
             f"{_pct(mo['row_abstention_rate'])} row abstention"),
    ))
    return f'''    <div class="card" id="v11-morph-card">
      <h2>Autonomous {_esc(mo["config"])} Morphometry — {_esc(mo["arm"])}, Annotation-Free (locked re-read)</h2>
      <div class="badges">
        <span class="badge accent">{_esc(lr["label"])}</span>
        <span class="badge warn">descriptive · uncalibrated single view</span>
      </div>
      <div class="kpis">{kpis}</div>
      <div class="table-scroll">
        <table id="reread-morph-table">
          <thead><tr><th>Quantity (median)</th><th class="num">Per segment</th><th class="num">Per run</th></tr>
          </thead>
          <tbody>{body}</tbody>
        </table>
      </div>
      <div class="banner warn">
        <strong>{_esc(V010_MORPH_CONFIG)} vs {_esc(mo["config"])} sampling.</strong>
        {_esc(mo["sampling_disclosure"])}
        <strong>Status.</strong> {_esc(mo["calibration_disclosure"])}
      </div>
      <p class="note">Support: {_esc(mo["support"])}. Abstentions are reported as measured and are not imputed.</p>
    </div>
'''


def _tab3_html(v11: dict) -> str:
    lr = v11.get('locked_reread')
    if not lr:
        return '''    <div class="card" id="v11-locked-reread-card">
      <h2>v1.1.0 Locked Re-Read — Falsification Comparison vs v0.1.0</h2>
      <div class="pending-box"><span class="badge muted">Not ingested</span>
      No locked re-read summary was found. Build with <code>--v11-dir bench/results</code> to show it.</div>
    </div>
'''
    return _reread_card(lr) + _morph_card(lr)


# ================================================================ tab 4: external weights provenance card
def _tab4_html(v11: dict) -> str:
    lr = v11.get('locked_reread')
    if not lr:
        return ''
    w = v11.get('weights') or {}
    al = v11.get('active_learning') or {}
    reg = v11.get('registration') or {}
    prov = w.get('provenance') or {}
    ckpts = w.get('checkpoints') or []
    rows = ''.join(
        f'<tr>{_td(k.get("filename"), "mono")}{_td(_n(k.get("fold")))}{_td(_n(k.get("bytes")))}'
        f'<td class="mono sha">{_esc(k.get("sha256"))}</td></tr>'
        for k in ckpts
    )
    if w.get('manifest_ingested'):
        match = w.get('matches_reread_checkpoints')
        total = (
            f'{_n(w.get("total_bytes"))} B = {_f(w.get("total_mib"), 2)} MiB in {len(ckpts)} '
            f'{_esc(w.get("dtype"))} files, outside Git (in_git = {str(bool(w.get("in_git"))).lower()})'
        )
        verdict_ok = w.get('matches_reread') is True and w.get('matches_frozen_bundle') is True
        verdict = (
            f'<div class="banner {"ok" if verdict_ok else "warn"}"><strong>Manifest cross-check: '
            f'{_esc(match or "n/a")} digests equal the checkpoints used by the locked re-read; frozen bundle '
            f'digest {"matches" if w.get("matches_frozen_bundle") else "DOES NOT match"}.</strong> '
            f'Licence {_esc(w.get("license"))} — {_esc(w.get("copyright"))}. Release assets are '
            f'{"published" if w.get("release_published") else "not published yet; publishing is a human act"}.</div>'
        )
        training = (
            f'<tr><td>Image data</td><td>ORNL, DOI <code>{_esc(prov.get("dataset_doi"))}</code></td></tr>'
            f'<tr><td>Tiles</td><td><code>{_esc(prov.get("tiles_repo"))}</code> at commit '
            f'<code>{_esc(prov.get("tiles_commit"))}</code></td></tr>'
            f'<tr><td>Training scheme</td><td>{_esc(prov.get("training_scheme"))}</td></tr>'
            f'<tr><td>Locked or sealed maps used in training</td><td class="good">'
            f'{_esc(_n(prov.get("locked_dev_maps_used_in_training")))} locked · '
            f'{_esc(_n(prov.get("sealed_test_maps_used_in_training")))} sealed</td></tr>'
        )
    else:
        total = f'{len(ckpts)} checkpoint digests recorded by the re-read (manifest not ingested; no byte counts)'
        verdict = ('<div class="banner warn"><strong>Weights manifest not ingested.</strong> The digests below are '
                   'the ones recorded by the locked re-read itself.</div>')
        training = ''
    sealed = ''
    if reg.get('kill_gate_passed') is False and lr.get('sealed_test_touched') is False:
        sealed = f'<tr><td>Sealed split</td><td class="bad">{_esc(SEALED_BADGE)}</td></tr>'
    al_banner = ''
    if al.get('status') == AL_STATUS_ONLY:
        al_banner = (
            f'<div class="banner warn"><strong>{_esc(_al_strict_text(al))}.</strong> The learning curves are '
            'reported as measured; the pre-declared win criterion was not met and no acquisition gain is claimed.'
            '</div>'
        )
    wall = lr.get('wall_s') or {}
    return f'''    <div class="card" id="v11-weights-card">
      <h2>v1.1.0 External Weights Provenance (MIT, outside Git)</h2>
      <div class="badges">
        <span class="badge accent">{_esc(lr["label"])}</span>
        <span class="badge {"ok" if lr.get("passed") else "warn"}">{_esc(lr["primary_arm"])} {_esc(lr["status"])}
        </span>
      </div>
      {verdict}
      <div class="grid2">
        <div>
          <h3>Checkpoints</h3>
          <p><strong>frozen_bundle_sha256:</strong> <code class="sha">{_esc(w.get("frozen_bundle_sha256"))}</code></p>
          <p><strong>Manifest:</strong> <code>{_esc(w.get("manifest_relpath"))}</code><br>
          <strong>Fetch and verify:</strong> <code>{_esc(w.get("fetch_script"))}</code><br>
          <strong>Total:</strong> {total}</p>
          <div class="table-scroll">
            <table id="weights-table">
              <thead><tr><th>File</th><th class="num">Fold</th><th class="num">Bytes</th><th>SHA-256</th></tr>
              </thead>
              <tbody>{rows}</tbody>
            </table>
          </div>
          <p class="note">Get the files with
          <code>python {_esc(w.get("fetch_script"))} --from-dir DIR --out weights_v11</code> and check them with
          <code>python {_esc(w.get("fetch_script"))} --out weights_v11 --verify-only</code>. Byte length and
          SHA-256 are verified before a file is accepted; a mismatch is refused.</p>
        </div>
        <div>
          <h3>Data, Training and Re-Read Protocol</h3>
          <table id="weights-protocol-table">
            <thead><tr><th>Item</th><th>Recorded value</th></tr></thead>
            <tbody>
              {training}
              <tr><td>Ensemble rule</td><td class="mono">{_esc(lr.get("ensemble_rule"))}</td></tr>
              <tr><td>Thresholds / TTA</td><td class="mono">t_int = {_esc(lr["thresholds"].get("t_int"))},
              t_bnd = {_esc(lr["thresholds"].get("t_bnd"))}, TTA {_esc(_n(lr.get("tta")))}</td></tr>
              <tr><td>Training epochs in the re-read</td><td class="mono">{_esc(_n(lr.get("training_epochs")))}</td>
              </tr>
              <tr><td>Predictions hashed before references opened</td>
              <td class="mono">{str(lr.get("predictions_persisted_before_reference_open")).lower()}</td></tr>
              <tr><td>sealed_test touched / tune touched</td>
              <td class="mono">{str(lr.get("sealed_test_touched")).lower()} /
              {str(lr.get("tune_touched")).lower()}</td></tr>
              {sealed}
              <tr><td>Re-read run</td><td>{_esc(_n(lr.get("n_tiles_predicted")))} tiles predicted on
              {_esc(lr.get("device"))}; {_esc(_f(wall.get("phase1"), 1))} s prediction +
              {_esc(_f(wall.get("phase2"), 1))} s scoring</td></tr>
            </tbody>
          </table>
        </div>
      </div>
      {al_banner}
    </div>
'''


# ================================================================ CSS and JS extensions
CSS_RELEASE = '''
.table-scroll { overflow-x: auto; }
th.num, td.num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
td.num { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 12.5px; }
.sha { word-break: break-all; }
ul.checks { margin: 6px 0 0; padding-left: 20px; }
tr.pooled-row td { border-top: 2px solid var(--border); }
table.compact th, table.compact td { padding: 5px 6px; }
table.compact th { font-size: 12px; vertical-align: bottom; }
.sub { font-size: 11.5px; color: var(--muted); max-width: 300px; }
details.more { margin: 4px 0 12px; }
details.more summary { cursor: pointer; font-weight: 600; font-size: 12.5px; color: var(--muted); padding: 4px 0; }
tr.ablation-row td { color: var(--muted); }
.series-btn { display: inline-flex; align-items: center; gap: 6px; }
.series-btn[aria-pressed="false"] { opacity: 0.55; text-decoration: line-through; }
.glyph { flex-shrink: 0; }
.ctl-gap { flex-basis: 100%; height: 0; }
.reread-hit { cursor: pointer; outline: none; }
.reread-hit:hover, .reread-hit:focus { fill: var(--accent); fill-opacity: 0.08; }
'''

JS_RELEASE = r'''
  /* ================================================================ RELEASE: v1.1.0 locked re-read chart */
  var rereadView = { s0: true, official: true, strict: true, ablation: false, sort: "map", selected: null };
  var REREAD_BLUE = "#0072B2", REREAD_PURPLE = "#CC79A7";

  function rereadData() { return (DATA.v11 && DATA.v11.locked_reread) || null; }

  function rereadPick(lr, role) {
    var rows = Array.isArray(lr.rows) ? lr.rows : [];
    for (var i = 0; i < rows.length; i++) {
      if (rows[i].role === role && rows[i].stratum === "pooled") { return rows[i]; }
    }
    return null;
  }

  function rereadRows(lr) {
    var rows = (Array.isArray(lr.maps) ? lr.maps : []).slice();
    if (rereadView.sort === "delta") {
      rows.sort(function (a, b) { return (b.delta || 0) - (a.delta || 0); });
    }
    var c = rereadPick(lr, "primary"), s = rereadPick(lr, "baseline"), b = rereadPick(lr, "ablation");
    if (c && s) {
      rows.push({
        map: "pooled", label: "Pooled (" + lr.n_maps + " maps)", pooled: true,
        v010_bf1_5px: s.bf1_5px, bf1_5px: c.bf1_5px, delta: c.delta_vs_v010,
        strict_pointwise_bf1_5px: c.strict_pointwise_bf1_5px, ablation_bf1_5px: b ? b.bf1_5px : null
      });
    }
    return rows;
  }

  function signed(v, d) {
    if (typeof v !== "number" || !isFinite(v)) { return "n/a"; }
    return (v >= 0 ? "+" : "") + v.toFixed(d === undefined ? 4 : d);
  }

  function rereadTipText(lr, r) {
    var parts = [
      (r.label || r.map) + ": " + lr.primary_arm + " official BF1@5px " + fmt(r.bf1_5px, 4),
      lr.baseline_method + " " + fmt(r.v010_bf1_5px, 4),
      "difference " + signed(r.delta, 4),
      lr.primary_arm + " strict " + fmt(r.strict_pointwise_bf1_5px, 4) + " (supplementary)"
    ];
    if (lr.ablation_arm && typeof r.ablation_bf1_5px === "number") {
      parts.push(lr.ablation_arm + " " + fmt(r.ablation_bf1_5px, 4) + " (non-promotable ablation)");
    }
    return parts.join(" · ");
  }

  function syncRereadTable() {
    var trs = document.querySelectorAll("#reread-map-table tbody tr[data-map]");
    Array.prototype.forEach.call(trs, function (tr) {
      tr.classList.toggle("selected-row", tr.getAttribute("data-map") === rereadView.selected);
    });
  }

  function selectRereadMap(mapId) {
    rereadView.selected = rereadView.selected === mapId ? null : mapId;
    renderRereadChart();
    syncRereadTable();
  }

  function renderRereadChart() {
    var box = document.getElementById("chart-reread-maps");
    var lr = rereadData();
    if (!box || !lr) { return; }
    clearNode(box);
    var rows = rereadRows(lr);
    if (!rows.length) { return; }
    var tc = themeColors();
    var vals = [];
    rows.forEach(function (r) {
      [r.v010_bf1_5px, r.bf1_5px, r.strict_pointwise_bf1_5px, r.ablation_bf1_5px].forEach(function (v) {
        if (typeof v === "number" && isFinite(v)) { vals.push(v); }
      });
    });
    var lo = Math.max(0, Math.floor((Math.min.apply(null, vals) - 0.02) * 10) / 10);
    var hi = Math.min(1, Math.ceil((Math.max.apply(null, vals) + 0.02) * 10) / 10);
    if (hi - lo < 0.1) { hi = Math.min(1, lo + 0.1); }
    var W = 640, L = 138, R = 78, T = 30, rowH = 34;
    var H = T + rows.length * rowH + 44;
    var pw = W - L - R;
    function xPos(v) { return L + pw * (Math.max(lo, Math.min(hi, v)) - lo) / (hi - lo); }
    function has(v) { return typeof v === "number" && isFinite(v); }

    var svg = svgEl("svg", {
      viewBox: "0 0 " + W + " " + H, "class": "chart", role: "img",
      "aria-label": "Per-SearchMap BF1@5px of the locked re-read: " + lr.baseline_method + " versus " +
        lr.primary_arm + " official and strict readings"
    });
    var nTicks = Math.round((hi - lo) * 10);
    for (var t = 0; t <= nTicks; t++) {
      var tv = lo + t / 10, tx = xPos(tv);
      svg.appendChild(svgEl("line", { x1: tx, y1: T - 4, x2: tx, y2: H - 40, stroke: tc.grid, "stroke-width": 1 }));
      svg.appendChild(svgEl("text", { x: tx, y: H - 26, "text-anchor": "middle", fill: tc.muted, "font-size": 10.5,
        text: tv.toFixed(2) }));
    }
    svg.appendChild(svgEl("text", { x: L + pw / 2, y: H - 8, "text-anchor": "middle", fill: tc.muted,
      "font-size": 11, text: "BF1@5px (axis starts at " + lo.toFixed(2) + "; higher is better)" }));
    svg.appendChild(svgEl("text", { x: W - R + 10, y: T - 10, fill: tc.muted, "font-size": 10.5,
      text: "difference" }));

    rows.forEach(function (r, idx) {
      var y = T + idx * rowH, mid = y + rowH / 2;
      var showAbl = rereadView.ablation && has(r.ablation_bf1_5px);
      var cy = showAbl ? mid - 5 : mid, ay = mid + 8;
      var selected = rereadView.selected === r.map;
      if (r.pooled) {
        svg.appendChild(svgEl("line", { x1: 6, y1: y, x2: W - 6, y2: y, stroke: tc.muted, "stroke-width": 1 }));
      }
      if (selected) {
        svg.appendChild(svgEl("rect", { x: 2, y: y + 2, width: W - 4, height: rowH - 4, rx: 4, fill: tc.grid,
          "class": "reread-selected" }));
      }
      svg.appendChild(svgEl("text", { x: L - 12, y: mid + 4, "text-anchor": "end", fill: tc.ink, "font-size": 11.5,
        "font-weight": (r.pooled || selected) ? 700 : 500, text: r.label || r.map }));
      if (rereadView.s0 && rereadView.official && has(r.v010_bf1_5px) && has(r.bf1_5px)) {
        svg.appendChild(svgEl("line", { x1: xPos(r.v010_bf1_5px), y1: cy, x2: xPos(r.bf1_5px), y2: cy,
          stroke: tc.muted, "stroke-width": 2, "class": "reread-link" }));
      }
      if (rereadView.strict && has(r.strict_pointwise_bf1_5px)) {
        var sx = xPos(r.strict_pointwise_bf1_5px);
        svg.appendChild(svgEl("path", {
          d: "M" + sx + " " + (cy - 6) + " L" + (sx + 6) + " " + cy + " L" + sx + " " + (cy + 6) + " L" + (sx - 6) +
            " " + cy + " Z",
          fill: tc.bg, stroke: REREAD_BLUE, "stroke-width": 2, "class": "reread-strict"
        }));
      }
      if (showAbl) {
        var ax = xPos(r.ablation_bf1_5px);
        svg.appendChild(svgEl("path", {
          d: "M" + ax + " " + (ay - 5.5) + " L" + (ax + 5.5) + " " + (ay + 4.5) + " L" + (ax - 5.5) + " " +
            (ay + 4.5) + " Z",
          fill: tc.bg, stroke: REREAD_PURPLE, "stroke-width": 2, "class": "reread-ablation"
        }));
      }
      if (rereadView.s0 && has(r.v010_bf1_5px)) {
        svg.appendChild(svgEl("circle", { cx: xPos(r.v010_bf1_5px), cy: cy, r: 5, fill: tc.muted, stroke: tc.bg,
          "stroke-width": 2, "class": "reread-s0" }));
      }
      if (rereadView.official && has(r.bf1_5px)) {
        svg.appendChild(svgEl("circle", { cx: xPos(r.bf1_5px), cy: cy, r: 6, fill: REREAD_BLUE, stroke: tc.bg,
          "stroke-width": 2, "class": "reread-official" }));
      }
      if (has(r.delta)) {
        svg.appendChild(svgEl("text", { x: W - R + 10, y: mid + 4, fill: tc.ink, "font-size": 11.5,
          "font-weight": r.pooled ? 700 : 500, "class": "reread-delta", text: signed(r.delta, 4) }));
      }
      var tipText = rereadTipText(lr, r);
      var hit = svgEl("rect", { x: 0, y: y, width: W, height: rowH, fill: "transparent", "class": "reread-hit",
        tabindex: 0, role: "button", "aria-label": tipText, "data-map": r.map });
      bindTip(hit, tipText);
      hit.addEventListener("focus", function () {
        var bb = hit.getBoundingClientRect();
        showTip({ clientX: bb.left + bb.width / 2, clientY: bb.top + 8 }, tipText);
      });
      hit.addEventListener("blur", hideTip);
      hit.addEventListener("click", function () { selectRereadMap(r.map); });
      hit.addEventListener("keydown", function (e) {
        if (e.key === "Enter" || e.key === " ") { e.preventDefault(); selectRereadMap(r.map); }
      });
      svg.appendChild(hit);
    });
    svg.appendChild(svgEl("text", { x: L, y: 14, fill: tc.ink, "font-size": 12.5, "font-weight": 700,
      text: "BF1@5px per SearchMap, locked re-read (n = " + lr.n_maps + " maps)" }));
    box.appendChild(svg);
  }

  function bindRereadControls() {
    var seriesBtns = Array.prototype.slice.call(document.querySelectorAll("[data-reread-series]"));
    seriesBtns.forEach(function (btn) {
      btn.addEventListener("click", function () {
        var key = btn.getAttribute("data-reread-series");
        rereadView[key] = !rereadView[key];
        btn.setAttribute("aria-pressed", rereadView[key] ? "true" : "false");
        renderRereadChart();
      });
    });
    var sortBtns = Array.prototype.slice.call(document.querySelectorAll("[data-reread-sort]"));
    sortBtns.forEach(function (btn) {
      btn.addEventListener("click", function () {
        rereadView.sort = btn.getAttribute("data-reread-sort");
        sortBtns.forEach(function (b) { b.classList.toggle("active", b === btn); });
        renderRereadChart();
      });
    });
    var trs = document.querySelectorAll("#reread-map-table tbody tr[data-map]");
    Array.prototype.forEach.call(trs, function (tr) {
      tr.addEventListener("click", function () { selectRereadMap(tr.getAttribute("data-map")); });
    });
  }

  bindRereadControls();
  renderRereadChart();

'''


def _replace_once(text: str, old: str, new: str, what: str) -> str:
    if text.count(old) != 1:
        raise ValueError(f'release build: expected exactly one {what}, found {text.count(old)}')
    return text.replace(old, new)


JS_APP = _replace_once(
    _replace_once(base_dash.JS_APP, JS_MOUNT_ANCHOR, JS_RELEASE + JS_MOUNT_ANCHOR, 'JS mount anchor'),
    JS_THEME_ANCHOR, '    renderV11AlSlot();\n    renderRereadChart();\n    drawViewport();\n  }\n', 'JS theme anchor',
)
CSS = base_dash.CSS + CSS_RELEASE


@contextlib.contextmanager
def _base_overrides(**overrides):
    """Swap module attributes of the frozen builder for one build and always restore them."""
    saved = {name: getattr(base_dash, name) for name in overrides}
    try:
        for name, value in overrides.items():
            setattr(base_dash, name, value)
        yield
    finally:
        for name, value in saved.items():
            setattr(base_dash, name, value)


# ================================================================ page assembly and checks
def build_page(args, strict_release=None) -> str:
    """The release page. Strict release mode (the default; ``args.strict_release`` or the argument) reads the five
    records from their committed paths and raises ``ValueError`` when one is missing or invalid."""
    strict = getattr(args, 'strict_release', True) if strict_release is None else strict_release
    captured: dict = {}
    records = None
    if strict:
        release_dir, repo_root = resolve_release_dir(args)
        records = load_release_records(release_dir, repo_root)
        args.v11_dir = str(release_dir)

    def load(v11_dir, specimens, images_list):
        if strict:
            captured['v11'] = _strict_v11_state(records, v11_dir, specimens, images_list)
        else:
            captured['v11'] = _load_v11_dir(v11_dir, specimens, images_list)
        return captured['v11']

    with _base_overrides(_load_v11_dir=load, _v11_real_badges=_v11_real_badges, JS_APP=JS_APP, CSS=CSS):
        page = base_dash.build_page(args)
    v11 = captured.get('v11') or {}
    page = _replace_once(page, TAB3_ANCHOR, _tab3_html(v11) + TAB3_ANCHOR, 'tab 3 anchor')
    page = _replace_once(page, TAB4_ANCHOR, _tab4_html(v11) + TAB4_ANCHOR, 'tab 4 anchor')
    return page


def _review_v11(page: str) -> dict:
    m = _REVIEW_RE.search(page)
    if not m:
        return {}
    try:
        review = json.loads(m.group(1))
    except ValueError:
        return {}
    return _dict(_dict(review).get('v11'))


def required_disclosures(v11: dict, strict_release: bool = False) -> list:
    """Statements that must be readable in the page whenever the locked re-read is shown. In strict release mode the
    sealed-split statement and the active-learning status are required whatever the embedded data says, so altered
    data cannot switch them off."""
    lr = _dict(v11.get('locked_reread'))
    if not lr:
        return [SEALED_BADGE, AL_STATUS_ONLY] if strict_release else []
    needles = [lr.get('label') or 'prior_exposed_reread', lr.get('status') or 'status', 'prior-exposed',
               'not held-out', 'strictly non-promotable', BASELINE_STRICT_NOTE, lr.get('comparison_caveat') or '',
               lr.get('ensemble_disclosure') or '', FETCH_SCRIPT_RELPATH, WEIGHTS_MANIFEST_RELPATH,
               lr.get('frozen_bundle_sha256') or 'frozen_bundle_sha256', 'INSUFFICIENT_PACKET']
    if _dict(lr.get('morphometry')):
        needles += [V010_MORPH_CONFIG, lr['morphometry'].get('config') or '', 'Uncalibrated single-view']
    if strict_release or (_dict(v11.get('registration')).get('kill_gate_passed') is False
                          and lr.get('sealed_test_touched') is False):
        needles.append(SEALED_BADGE)
    if strict_release or _dict(v11.get('active_learning')).get('status') == AL_STATUS_ONLY:
        needles.append(AL_STATUS_ONLY)
    return [n for n in needles if n]


def strict_page_problems(v11: dict) -> list:
    """What a strict release page must carry in its embedded data: all five records and the release disclosures."""
    problems = [f'strict release: the page holds no {key} record' for key in STRICT_STATE_KEYS
                if not _dict(v11.get(key))]
    if not required_disclosures(v11):
        problems.append('strict release: the page carries no release disclosure')
    weights, lr = _dict(v11.get('weights')), _dict(v11.get('locked_reread'))
    if weights:
        for flag in ('manifest_ingested', 'matches_reread', 'matches_frozen_bundle'):
            if weights.get(flag) is not True:
                problems.append(f'strict release: weights.{flag} is not true')
    if lr and (lr.get('status') != LOCKED_REREAD_STATUS or lr.get('label') != LOCKED_REREAD_LABEL):
        problems.append(f'strict release: the locked re-read is not the {LOCKED_REREAD_STATUS} prior-exposed re-read')
    # Frozen outcomes of the release (type-exact: a flag must be the JSON boolean, not 0 or 1).
    frozen = (
        ('locked_reread', lr, (('sealed_test_touched', False), ('tune_touched', False))),
        ('registration', _dict(v11.get('registration')), (('kill_gate_passed', False), ('status', A1_ADAPTED_STATUS))),
        ('geometry', _dict(v11.get('geometry')),
         (('primary_arm', LOCKED_REREAD_PRIMARY_ARM), ('promotion_gate_passed', True))),
        ('active_learning', _dict(v11.get('active_learning')),
         (('status', AL_STATUS_ONLY), ('win_criterion_met', False))),
    )
    for key, record, fields in frozen:
        if not record:
            continue
        for name, value in fields:
            got = record.get(name)
            if type(got) is not type(value) or got != value:
                problems.append(f'strict release: {key}.{name} is {got!r}, expected {value!r} (frozen outcome)')
    return problems


def release_check(page: str, strict_release: bool = True) -> list:
    """The frozen static self-audit plus the release disclosure check; an empty list means PASS. In strict release
    mode (the default) a page without the five release records or without the disclosures is refused as well, so a
    partial or stripped page cannot pass."""
    problems = list(base_dash.self_check(page))
    v11 = _review_v11(page)
    visible = html.unescape(_REVIEW_RE.sub('', page))
    for needle in required_disclosures(v11, strict_release=strict_release):
        if needle not in visible:
            problems.append(f'release disclosure missing: {needle!r}')
    if strict_release:
        problems += strict_page_problems(v11)
    return sorted(set(problems))


# ================================================================ CLI
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description='Build the Challenge 1.19 v1.1.0 release offline Cryo-EM Explorer HTML.')
    ap.add_argument('--repo-root', default=None, help='Repository root containing bench/results and figures.')
    ap.add_argument('--out', default=DEFAULT_OUT, help='Output single-file HTML path.')
    ap.add_argument('--v11-dir', default=None,
                    help='v1.1.0 results directory (for example bench/results) with the committed summaries. In '
                         'strict release mode it defaults to --results-root, else <repo>/bench/results.')
    ap.add_argument('--results-root', default=None, help='Optional override for bench/results directory.')
    ap.add_argument('--figures-dir', default=None, help='Optional override for cleared paper figures directory.')
    ap.add_argument('--locked-crops-json', default=None, help='Optional override for locked_display_crops.json.')
    ap.add_argument('--no-pngs', action='store_true', help='Skip embedding paper figure PNGs.')
    ap.add_argument('--title', default=DEFAULT_TITLE, help='HTML document title.')
    ap.add_argument('--check-page', action='store_true',
                    help='Run the strict static self-audit and release checks; fail non-zero on any finding.')
    ap.add_argument('--audit-existing', default=None,
                    help='Audit an existing HTML file with the --check-page rules without rebuilding.')
    ap.add_argument('--dev-optional', action='store_true',
                    help='Turn strict release mode off: the five release records become optional and are found by '
                         'the shallow scan (for partial or historical folders; not for a release).')
    args = ap.parse_args(argv)
    args.strict_release = not args.dev_optional

    if args.audit_existing:
        html_text = Path(args.audit_existing).read_text(encoding='utf-8')
        problems = release_check(html_text, strict_release=args.strict_release)
        size_b = len(html_text.encode('utf-8'))
        if problems:
            print(f'CHECK_PAGE FAIL ({size_b} bytes):\n  ' + '\n  '.join(problems))
            return 1
        print(f'CHECK_PAGE PASS ({size_b} bytes, 0 findings)')
        return 0

    if args.v11_dir and not Path(args.v11_dir).is_dir():
        rooted = base_dash._detect_repo_root(args.repo_root) / args.v11_dir
        if rooted.is_dir():
            args.v11_dir = str(rooted)

    try:
        page = build_page(args)
    except ValueError as exc:
        print(f'RELEASE FAIL — refused to write: {exc}')
        return 1
    problems = release_check(page, strict_release=args.strict_release)
    size_b = len(page.encode('utf-8'))
    if problems:
        print(f'CHECK_PAGE FAIL — refused to write ({size_b} bytes):\n  ' + '\n  '.join(problems))
        return 1

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(page.encode('utf-8'))
    verdict = 'CHECK_PAGE PASS' if args.check_page else 'OK'
    print(f'{verdict}: wrote {out} ({size_b:,} bytes / {size_b / (1024 * 1024):.2f} MiB)')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
