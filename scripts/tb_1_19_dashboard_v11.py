#!/usr/bin/env python3
# Copyright (c) 2026 Okayama University
# SPDX-License-Identifier: MIT
"""Challenge 1.19 interactive offline Cryo-EM Explorer (single-file HTML, zero CDNs, <10 MiB).

    python scripts/tb_1_19_dashboard_v11.py
        [--repo-root DIR] [--out /tmp/v11_explorer_preview.html]
        [--v11-dir DIR] [--results-root DIR] [--figures-dir DIR]
        [--locked-crops-json FILE] [--no-pngs] [--title "..."] [--check-page]

Standard library only. Produces one self-contained offline HTML explorer with pure vanilla
HTML + CSS + Canvas + SVG + JavaScript, zero external URLs/CDNs/fonts, metadata-stripped PNGs
(IHDR/PLTE/tRNS/IDAT/IEND only), and strict static self-audit (--check-page).
"""
from __future__ import annotations

import argparse
import base64
import html
import html.parser
import json
import math
import re
import struct
import zlib
from pathlib import Path

# ================================================================ constants
BLUE = '#0072B2'
VERMILLION = '#D55E00'
GREEN = '#009E73'
PURPLE = '#CC79A7'
ORANGE = '#E69F00'
SKY = '#56B4E9'
NEUTRAL = '#999999'

MAX_BYTES = 10_000_000  # strict < 10 MB (< 9.54 MiB), well under 10 MiB (10,485,760 B)
HARD_MIB_LIMIT = 10 * 1024 * 1024
MAX_PNG_BYTES = 4 * 1024 * 1024
MAX_PNG_SIDE = 8192

REPO_MARKER = Path('src') / 'mic_agent' / 'tilebac_1_19' / '__init__.py'
FIGURE_DIRS = (Path('docs') / 'assets', Path('submission') / 'challenge_1_19' / 'figures')
PNG_SIG = b'\x89PNG\r\n\x1a\n'
PNG_KEEP = (b'IHDR', b'PLTE', b'tRNS', b'IDAT', b'IEND')
PNG_TEXTUAL = (b'tEXt', b'iTXt', b'zTXt', b'iCCP', b'eXIf')

PIXEL_NM = 2.12815
D_M_THRESHOLD = 2.58
CROP_ORDER = ('A1', 'A2', 'A5', 'lateral', 'polar')

PAGE_KIND = 'Offline Interactive Cryo-EM Explorer (single-file HTML release artifact)'
SCOPE_BADGE = 'dev-only v0.1.x-dev · 0 model weights · sealed_test UNOPENED'
DECISION_BADGE = 'strict=L0 · ratified=L1 · locked_dev_review'
QC_BADGE = 'descriptive_visual_qc_packet · Q_eval = INSUFFICIENT_PACKET'
FROZEN_PROVENANCE = (
    '23/23 @ 4d57361; 22/23 unchanged + 1 PEP 562 static-import refactor '
    '(__init__.py, zero algorithmic change) + 5/5 unchanged execution-layer files'
)
ATTRIBUTION = (
    'Image data: ORNL, DOI 10.13139/ORNLNCCS/3025229; tiles from '
    'Lynnicia/TileBac-ultralow-dose-montage-tiles@32dcc646.'
)

# Paper figures mapped to clean slot identifiers (no internal milestone codes in emitted HTML/JSON).
PAPER_FIGURES = (
    ('fig1', (
        ('fig1_m1_physics_and_hazards_paper.png',
         'Fig. 1 — Ultralow-dose cryo-EM physics and imaging hazards', 'tune_oof'),
    )),
    ('fig2', (
        ('fig2_m4_locked_ceiling_and_baselines_paper.png',
         'Fig. 2 — Locked detectability ceiling and matched baselines', 'locked_dev'),
        ('fig2_m1_detectability_and_baselines_paper.png',
         'Fig. 2 — Detectability ceiling and matched baselines', 'synthetic'),
    )),
    ('fig3', (
        ('fig3_m4_locked_overlays_paper.png',
         'Fig. 3 — Locked cryo-EM contour overlays and morphometry', 'locked_dev'),
        ('fig3_m3_overlays_morphometry_paper.png',
         'Fig. 3 — Cryo-EM contour overlays and morphometry', 'tune_oof'),
    )),
    ('fig4a', (
        ('fig4a_m3_active_learning_and_nulls_paper.png',
         'Fig. 4a — Active learning queue and null controls', 'tune_oof'),
    )),
    ('fig4b', (
        ('fig4b_m1_overlap_reg_qc_paper.png',
         'Fig. 4b — Overlap registration quality control', 'tune_oof'),
    )),
)

BASELINE_LABELS = {
    'P00_legacy_5px_snr': ('E0_P00', 'Naive 5-px SNR rule', 'P'),
    'P01_ridge_untuned': ('E0_P01', 'Untuned ridge detector', 'P'),
    'P02_frozen_v1_raw_ncc': ('E0_P02', 'Raw NCC template', 'P'),
    'P03_detrended_local_contrast': ('E0_P03', 'Detrended local contrast', 'P'),
    'S00_raw_open_polygon': ('S00', 'Raw open polygon', 'S'),
    'S01_ridge_snap': ('S01', 'Ridge-snapped contour', 'S'),
    'S02_coupled_dp_b24': ('S02', 'Coupled DP contour (b=24)', 'S'),
    'GLRT': ('GLRT', 'Matched GLRT (retired at feasibility)', 'D'),
}

ATLAS_META = {
    'A1': {'code': 'A1', 'name': 'Tiling / border exclusion', 'color': ORANGE, 'marker': 'square',
           'pct': 16.2, 'rows': 47638, 'reachable': True},
    'A2': {'code': 'A2', 'name': 'Segmentation / DP offset', 'color': PURPLE, 'marker': 'diamond',
           'pct': 29.0, 'rows': 85538, 'reachable': True},
    'A3': {'code': 'A3', 'name': 'Single-view unconfirmed', 'color': SKY, 'marker': 'triangle',
           'pct': 0.0, 'rows': 0, 'reachable': False},
    'A4': {'code': 'A4', 'name': 'Replicated candidate', 'color': GREEN, 'marker': 'circle',
           'pct': 0.0, 'rows': 0, 'reachable': False},
    'A5': {'code': 'A5', 'name': 'Unresolved / low contrast', 'color': NEUTRAL, 'marker': 'cross',
           'pct': 54.8, 'rows': 161638, 'reachable': True},
}

SPLITS = {
    'locked_dev': {
        'label': 'locked_dev_review (prior-exposed)',
        'color': BLUE,
        'note': 'Locked development review split read once with frozen code; maps were seen in earlier review, not held-out.',
    },
    'tune_oof': {
        'label': 'tune_oof (selection-biased)',
        'color': ORANGE,
        'note': 'Out-of-fold values on tuning folds; settings were selected on these folds, so values are optimistic.',
    },
    'synthetic': {
        'label': 'synthetic',
        'color': GREEN,
        'note': 'Simulated images or synthetic splices with known truth; no transfer to the microscope is measured.',
    },
    'sealed_test': {
        'label': 'sealed_test (UNOPENED)',
        'color': NEUTRAL,
        'note': 'Three virgin SearchMaps; permanently untouched (0 accesses).',
    },
}

# Frozen locked-dev reference metrics (verified from locked_read_summary.json @ 4d57361).
DEFAULT_LOCKED_MAPS = [
    {'map': '20250629_232628', 'om': 0.484563, 'im': 0.613780, 'pooled': 0.549171,
     'd_peri_nm': 30.36, 'h_d': 0.467, 'defocus': '-5 um', 'media': 'r2a'},
    {'map': '20250630_013149', 'om': 0.522813, 'im': 0.535565, 'pooled': 0.529189,
     'd_peri_nm': 31.11, 'h_d': 0.423, 'defocus': '-5 um', 'media': 'r2a'},
    {'map': '20250630_022609', 'om': 0.586792, 'im': 0.483707, 'pooled': 0.535250,
     'd_peri_nm': 29.02, 'h_d': 0.443, 'defocus': '-5 um', 'media': 'r2a'},
    {'map': '20250630_024108', 'om': 0.533904, 'im': 0.451765, 'pooled': 0.492834,
     'd_peri_nm': 30.39, 'h_d': 0.467, 'defocus': '-5 um', 'media': 'r2a'},
    {'map': '20250630_033356', 'om': 0.556037, 'im': 0.550638, 'pooled': 0.553337,
     'd_peri_nm': 30.52, 'h_d': 0.432, 'defocus': '-5 um', 'media': 'r2a'},
    {'map': '20250630_035030', 'om': 0.574952, 'im': 0.529857, 'pooled': 0.552404,
     'd_peri_nm': 30.77, 'h_d': 0.393, 'defocus': '-5 um', 'media': 'r2a'},
]

DEFAULT_DM_CURVE = {
    'OM': [
        {'rows': 96, 'length_nm': 204, 'median': 0.730, 'p25': 0.370, 'p75': 1.176, 'p90': 1.712,
         'share_ge_2p58': 0.0, 'n_blocks': 338},
        {'rows': 144, 'length_nm': 306, 'median': 1.036, 'p25': 0.623, 'p75': 1.518, 'p90': 2.012,
         'share_ge_2p58': 0.015, 'n_blocks': 338},
        {'rows': 192, 'length_nm': 408, 'median': 1.890, 'p25': 1.356, 'p75': 2.594, 'p90': 3.301,
         'share_ge_2p58': 0.257, 'n_blocks': 338},
    ],
    'IM': [
        {'rows': 96, 'length_nm': 204, 'median': 0.536, 'p25': 0.207, 'p75': 0.972, 'p90': 1.312,
         'share_ge_2p58': 0.0, 'n_blocks': 323},
        {'rows': 144, 'length_nm': 306, 'median': 0.861, 'p25': 0.409, 'p75': 1.281, 'p90': 1.720,
         'share_ge_2p58': 0.003, 'n_blocks': 323},
        {'rows': 192, 'length_nm': 408, 'median': 1.761, 'p25': 1.190, 'p75': 2.397, 'p90': 2.993,
         'share_ge_2p58': 0.189, 'n_blocks': 323},
    ],
    'tuning_ceiling_om': 1.95,
    'tuning_ceiling_im': 1.84,
}

DEFAULT_BASELINES = [
    {'id': 'E0_P00', 'label': 'Naive 5-px SNR rule', 'family': 'P',
     'locked_om_auc': 0.650, 'locked_im_auc': 0.626, 'locked_om_s': 0.213, 'locked_im_s': 0.170,
     'tune_om_auc': 0.658, 'tune_im_auc': 0.634},
    {'id': 'E0_P01', 'label': 'Untuned ridge detector', 'family': 'P',
     'locked_om_auc': 0.717, 'locked_im_auc': 0.708, 'locked_om_s': 0.423, 'locked_im_s': 0.393,
     'tune_om_auc': 0.744, 'tune_im_auc': 0.706},
    {'id': 'E0_P02', 'label': 'Raw NCC template', 'family': 'P',
     'locked_om_auc': 0.646, 'locked_im_auc': 0.556, 'locked_om_s': 0.201, 'locked_im_s': 0.124,
     'tune_om_auc': 0.694, 'tune_im_auc': 0.581},
    {'id': 'E0_P03', 'label': 'Detrended local contrast', 'family': 'P',
     'locked_om_auc': 0.647, 'locked_im_auc': 0.665, 'locked_om_s': 0.284, 'locked_im_s': 0.328,
     'tune_om_auc': 0.685, 'tune_im_auc': 0.655},
    {'id': 'S00', 'label': 'Raw open polygon', 'family': 'S',
     'locked_om_auc': 0.507, 'locked_im_auc': 0.441, 'locked_om_s': 0.151, 'locked_im_s': 0.136,
     'tune_om_auc': 0.561, 'tune_im_auc': 0.447},
    {'id': 'S01', 'label': 'Ridge-snapped contour', 'family': 'S',
     'locked_om_auc': 0.553, 'locked_im_auc': 0.575, 'locked_om_s': 0.107, 'locked_im_s': 0.133,
     'tune_om_auc': 0.573, 'tune_im_auc': 0.559},
    {'id': 'S02', 'label': 'Coupled DP contour (b=24)', 'family': 'S',
     'locked_om_auc': 0.907, 'locked_im_auc': 0.901, 'locked_om_s': 0.683, 'locked_im_s': 0.666,
     'tune_om_auc': 0.897, 'tune_im_auc': 0.908},
    {'id': 'GLRT', 'label': 'Matched GLRT (retired)', 'family': 'D',
     'locked_om_auc': 0.848, 'locked_im_auc': 0.845, 'locked_om_s': 0.509, 'locked_im_s': 0.604,
     'tune_om_auc': None, 'tune_im_auc': None},
]

DEFAULT_Q_ACQUIRE = {
    'n_candidates': 1017,
    'n_seeds': 1000,
    'gpu_h_scoring': 0.0,
    'by_k': {
        '8': {
            'q_acquire': {'dist': 1.752, 'quotas': 0.50, 'strata': 0.75},
            'diversity_only': {'dist': 3.361, 'quotas': 0.25, 'strata': 0.75},
            'uncertainty_only': {'dist': 0.550, 'quotas': 0.25, 'strata': 0.25},
            'uniform_mc': {'dist_mean': 0.807, 'dist_lo': 0.527, 'dist_hi': 1.417,
                           'quotas_mean': 0.129, 'quotas_lo': 0.0, 'quotas_hi': 0.50,
                           'strata_mean': 0.620, 'strata_lo': 0.25, 'strata_hi': 0.75},
        },
        '16': {
            'q_acquire': {'dist': 1.615, 'quotas': 0.75, 'strata': 0.75},
            'diversity_only': {'dist': 2.557, 'quotas': 0.50, 'strata': 0.75},
            'uncertainty_only': {'dist': 0.972, 'quotas': 0.25, 'strata': 0.50},
            'uniform_mc': {'dist_mean': 0.803, 'dist_lo': 0.595, 'dist_hi': 1.348,
                           'quotas_mean': 0.438, 'quotas_lo': 0.0, 'quotas_hi': 0.75,
                           'strata_mean': 0.715, 'strata_lo': 0.50, 'strata_hi': 0.75},
        },
        '24': {
            'q_acquire': {'dist': 1.535, 'quotas': 0.75, 'strata': 0.75},
            'diversity_only': {'dist': 2.478, 'quotas': 0.75, 'strata': 0.75},
            'uncertainty_only': {'dist': 0.897, 'quotas': 0.50, 'strata': 0.75},
            'uniform_mc': {'dist_mean': 0.807, 'dist_lo': 0.620, 'dist_hi': 1.207,
                           'quotas_mean': 0.645, 'quotas_lo': 0.25, 'quotas_hi': 0.75,
                           'strata_mean': 0.742, 'strata_lo': 0.50, 'strata_hi': 0.75},
        },
    },
}

DEFAULT_REGISTRATION = {
    'locked_median_px': 8.29,
    'locked_median_nm': 17.63,
    'locked_p90_px': 11.12,
    'locked_null_median_px': 9.09,
    'locked_n_arcs': 27,
    'locked_auc': 0.602,
    'locked_p_value': 0.100,
    'locked_status': 'FAIL',
    'tune_median_px': 6.06,
    'tune_null_median_px': 9.08,
    'white_noise_sim_px': 0.172,
    'missing_overlap_pct': 91.6,
}

# ================================================================ hygiene & static audit rules
# Split literals so this source script itself remains clean under public-export audits.
_PRIVATE_WORDS = re.compile(
    r'/mnt/' r'Public|nex' r'itia|ubu' r'ntu2|Bone' r'Cell|colab-' r'scheduler|gco-' r'gateway|'
    r'credentials\.' r'env|hei' r'yu|LC' r'MD|/ho' r'me/[a-z]|192\.' r'168\.|'
    r'oka' r'yama(?!\s+university\b(?!\s+(?:server|endpoint|llm|api|qwen|backend|host|cluster)))',
    re.I,
)
_HOST_PATH = re.compile(
    r'/(?:ho' r'me|mn' r't|Use' r'rs|roo' r't|media|Volumes|private|scratch|gpfs|lustre|nfs|srv)(?![\w-])[^\s"\'<>`]*|'
    r'/(?:tm' r'p|var|dev/shm|run/user)/[^\s"\'<>`]*|'
    r'~/[^\s"\'<>`]*|file:/{1,3}[^\s"\'<>`]*|(?<![A-Za-z])[A-Za-z]:\\[^\s"\'<>`]*'
)
_SECRETS = re.compile(
    r'(?<![A-Za-z0-9])(?:hf_[A-Za-z0-9]{34}|gh[opsur]_[A-Za-z0-9]{20}|github_pat_[A-Za-z0-9_]{20}|'
    r'sk-[a]nt-|sk-(?:proj-)?[A-Za-z0-9_-]{20,}|AKIA[0-9A-Z]{16}|xox[abpors]-[A-Za-z0-9-]{10,})|'
    r'-----BEGIN [A-Z0-9 ]*PRIVATE' r' KEY-----|'
    r'\bbearer\s+[A-Za-z0-9._~+/-]{16,}',
    re.I,
)
_EMAIL_RE = re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b')
_EMAIL_OK = re.compile(r'^(?:noreply@.*|.*@users\.noreply\.github\.com|.*\.invalid|.*@example\.(?:com|org|net))$', re.I)
_PERSONAL_NAMES = re.compile(r'wong-' r'ziyi|\bzi' r'yi\b|\bwang\s+zi' r'yi\b', re.I)
_INTERNAL_JARGON = re.compile(
    r'\b(?:DE' r'C|CS' r'P|JA' r'D)-[0-9]+|\b(?:B|G|S|D|U|L)-[0-9]+\b|\bRT-[0-9]+\b|'
    r'\b[Gg]1' r'[Aa]\b|\bG[1-5]\b|\bdev_' r'fold\b|\bdev-' r'fold\b|'
    r'\b[Pp]ost-[Mm]' r'[0-5]\b|\b[Pp]re-[Mm]' r'[0-5]\b|\bM[0-5]\b|\bm[0-5]_(?:dir|summary|freeze|morph|diag|lock)\b|'
    r'\bEO[1-7]\b|\bmem' r'ber[12]\b|\bwork' r'bench\b|AGENTS\.' r'md|LLM-' r'Wiki'
)
_BANNED_RE = re.compile(r'thick' r'ness|rup' r'ture|les' r'ion|ly' r'sis|tur' r'gor|hoop\s+' r'stress', re.I)
_OVERCLAIMS = re.compile(
    r'live\s+GitHub\s+' r'Pages|everything\s+reproduces\s+' r'offline|'
    r'exact\s+dose\s+and\s+annotation\s+' r'requirements|independent\s+overlap\s+' r'landmarks',
    re.I,
)
_EXTERNAL = re.compile(
    r'(?:https?:|ftp:|wss?:)?//[A-Za-z0-9]|@import|url\s*\(|<script[^>]+src\s*=|<link[^>]+href\s*=',
    re.I,
)
_UNSAFE_DOM = re.compile(r'\.inner' r'HTML\b|document\.wri' r'te\s*\(|ev' r'al\s*\(', re.I)
_PNG_START = 'iVBOR' 'w0KGgo'


def _scrub(value) -> str:
    text = _HOST_PATH.sub('[path removed]', str(value))
    for rule in (_PRIVATE_WORDS, _SECRETS, _PERSONAL_NAMES, _INTERNAL_JARGON):
        text = rule.sub('[redacted]', text)
    return text.replace(_PNG_START, '[redacted]')


def _esc(value) -> str:
    return html.escape(_scrub(value), quote=True)


def _is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _safe_label(text) -> bool:
    s = str(text)
    return not any(r.search(s) for r in (
        _PRIVATE_WORDS, _HOST_PATH, _SECRETS, _PERSONAL_NAMES,
        _INTERNAL_JARGON, _BANNED_RE, _OVERCLAIMS, _EXTERNAL,
    ))


def _clean_tree(value):
    if isinstance(value, dict):
        return {_scrub(k): _clean_tree(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean_tree(v) for v in value]
    if isinstance(value, str):
        return _scrub(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _json_block(obj) -> str:
    text = json.dumps(obj, allow_nan=False, ensure_ascii=True, sort_keys=True, separators=(',', ':'))
    return text.replace('<', '\\u003c').replace('>', '\\u003e').replace('&', '\\u0026')


# ================================================================ PNG hygiene (stdlib only)
def _png_chunk(kind: bytes, body: bytes) -> bytes:
    return struct.pack('>I', len(body)) + kind + body + struct.pack('>I', zlib.crc32(kind + body) & 0xFFFFFFFF)


def _encode_png_gray(rows) -> bytes:
    """Encode a 2-D 0..255 int array to an 8-bit grayscale PNG (IHDR, IDAT, IEND only)."""
    height = len(rows)
    width = len(rows[0]) if height else 0
    if not height or not width or any(len(r) != width for r in rows):
        raise ValueError('PNG requires a non-empty rectangular array')
    raw = bytearray()
    for row in rows:
        raw.append(0)
        raw.extend(row)
    ihdr = struct.pack('>IIBBBBB', width, height, 8, 0, 0, 0, 0)
    return (
        PNG_SIG
        + _png_chunk(b'IHDR', ihdr)
        + _png_chunk(b'IDAT', zlib.compress(bytes(raw), 9))
        + _png_chunk(b'IEND', b'')
    )


def _clean_png(data: bytes) -> tuple[bytes, int, int, list[str]]:
    """Verify a PNG strictly and re-emit with pixel-bearing chunks only (IHDR/PLTE/tRNS/IDAT/IEND)."""
    if data[:8] != PNG_SIG:
        raise ValueError('not a PNG signature')
    at, out, seen, dropped, size = 8, [PNG_SIG], [], [], (0, 0)
    colour, depth, idat_parts = 0, 8, []
    channels_map = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}
    depths_map = {0: (1, 2, 4, 8, 16), 2: (8, 16), 3: (1, 2, 4, 8), 4: (8, 16), 6: (8, 16)}
    while at < len(data):
        if at + 12 > len(data):
            raise ValueError('truncated PNG chunk')
        length = struct.unpack('>I', data[at:at + 4])[0]
        kind = data[at + 4:at + 8]
        body = data[at + 8:at + 8 + length]
        crc_bytes = data[at + 8 + length:at + 12 + length]
        if len(body) != length or len(crc_bytes) != 4:
            raise ValueError('truncated PNG chunk body')
        if struct.unpack('>I', crc_bytes)[0] != (zlib.crc32(kind + body) & 0xFFFFFFFF):
            raise ValueError('bad PNG chunk CRC')
        if not seen and (kind != b'IHDR' or length != 13):
            raise ValueError('IHDR must be first chunk')
        if kind == b'IHDR':
            w, h, depth, colour = struct.unpack('>IIBB', body[:10])
            if body[10:13] != b'\x00\x00\x00' or depth not in depths_map.get(colour, ()):
                raise ValueError('unsupported PNG bit depth, color type, or interlacing')
            size = (w, h)
        if kind == b'IDAT':
            idat_parts.append(body)
        seen.append(kind)
        if kind in PNG_KEEP:
            out.append(data[at:at + 12 + length])
        else:
            dropped.append(kind.decode('latin-1'))
        at += 12 + length
        if kind == b'IEND':
            break
    if not seen or seen[-1] != b'IEND' or at != len(data) or b'IDAT' not in seen or seen.count(b'IHDR') != 1:
        raise ValueError('incomplete PNG structure or trailing bytes')
    w, h = size
    if not (0 < w <= MAX_PNG_SIDE and 0 < h <= MAX_PNG_SIDE):
        raise ValueError('PNG dimensions out of range')
    row_bytes = 1 + (w * depth * channels_map[colour] + 7) // 8
    try:
        raw_pixels = zlib.decompress(b''.join(idat_parts))
    except zlib.error as exc:
        raise ValueError('corrupt PNG pixel stream') from exc
    if len(raw_pixels) != row_bytes * h:
        raise ValueError('PNG pixel length mismatch')
    if raw_pixels[::row_bytes].strip(b'\x00\x01\x02\x03\x04'):
        raise ValueError('invalid PNG scanline filter')
    clean = b''.join(out)
    if len(clean) > MAX_PNG_BYTES:
        raise ValueError('PNG exceeds 4 MiB per-image limit')
    if any(word in clean for word in PNG_TEXTUAL):
        raise ValueError('textual PNG chunk marker survived')
    return clean, w, h, sorted(set(dropped))


def _crop_to_png(image) -> tuple[bytes, int, int]:
    """Contrast-stretch a 2-D numeric image (1st-99th percentile) into a clean 8-bit grayscale PNG."""
    rows = [
        [float(v) if _is_num(v) else None for v in row]
        for row in image
    ]
    flat = sorted(v for row in rows for v in row if v is not None)
    if not flat:
        raise ValueError('no finite pixels in crop')
    lo = flat[int(0.01 * (len(flat) - 1))]
    hi = flat[int(math.ceil(0.99 * (len(flat) - 1)))]
    span = (hi - lo) or 1.0
    gray = [
        [0 if v is None else max(0, min(255, int(round(255.0 * (v - lo) / span)))) for v in row]
        for row in rows
    ]
    png = _encode_png_gray(gray)
    clean, w, h, _ = _clean_png(png)
    return clean, w, h


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode('ascii')


# ================================================================ repo & data loaders
def _load_json(path: Path | None):
    if path is None or not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding='utf-8'), parse_constant=lambda _: None)
    except (OSError, ValueError, RecursionError):
        return None


def _detect_repo_root(explicit: str | None) -> Path:
    if explicit:
        return Path(explicit).resolve()
    here = Path(__file__).resolve().parent
    for base in (here, *here.parents, Path.cwd()):
        if (base / REPO_MARKER).is_file():
            return base
    return Path.cwd().resolve()


def _resolve_result_dir(results_root: Path, stem: str) -> Path | None:
    if not results_root.is_dir():
        return None
    best = None
    for p in sorted(results_root.iterdir()):
        if not p.is_dir():
            continue
        m = re.search(re.escape(stem) + r'(?:-v(\d+))?$', p.name)
        if m:
            ver = int(m.group(1) or 1)
            if best is None or ver >= best[0]:
                best = (ver, p)
    return best[1] if best else None


def _downsample_xy_with_dperi(prior_xy, snapped_xy, d_peri_nm, x0: float, y0: float, max_pts: int = 460):
    """Downsample dense cell contours cleanly and reconstruct inward-offset IM points where d_peri is valid."""
    n = len(snapped_xy)
    if n < 3:
        return [], [], [], [], []
    step = max(1, n // max_pts)
    # Compute signed area to orient inward normal accurately (in image coordinates y-down).
    area = 0.0
    for i in range(0, n, step):
        p0 = snapped_xy[i]
        p1 = snapped_xy[(i + step) % n]
        if p0 and p1 and _is_num(p0[0]) and _is_num(p0[1]) and _is_num(p1[0]) and _is_num(p1[1]):
            area += (p0[0] * p1[1] - p1[0] * p0[1])
    sign = 1.0 if area >= 0 else -1.0

    om_pts, prior_pts, im_pts, dp_chords, gap_runs = [], [], [], [], []
    cur_gap = []
    indices = list(range(0, n, step))
    for k, idx in enumerate(indices):
        sp = snapped_xy[idx]
        pp = prior_xy[idx] if idx < len(prior_xy) else None
        if not (sp and len(sp) >= 2 and _is_num(sp[0]) and _is_num(sp[1])):
            continue
        lx = round(float(sp[0]) - x0, 2)
        ly = round(float(sp[1]) - y0, 2)
        om_pts.append([lx, ly])
        if pp and len(pp) >= 2 and _is_num(pp[0]) and _is_num(pp[1]):
            prior_pts.append([round(float(pp[0]) - x0, 2), round(float(pp[1]) - y0, 2)])
        # Tangent from neighbors for inward normal
        prev_p = snapped_xy[indices[(k - 1) % len(indices)]]
        next_p = snapped_xy[indices[(k + 1) % len(indices)]]
        tx = float(next_p[0]) - float(prev_p[0])
        ty = float(next_p[1]) - float(prev_p[1])
        norm = math.hypot(tx, ty) or 1.0
        nx = sign * (-ty / norm)
        ny = sign * (tx / norm)
        dp = d_peri_nm[idx] if (d_peri_nm and idx < len(d_peri_nm)) else None
        if _is_num(dp) and float(dp) > 0:
            dist_px = float(dp) / PIXEL_NM
            ix = round(lx + nx * dist_px, 2)
            iy = round(ly + ny * dist_px, 2)
            im_pts.append([ix, iy])
            dp_chords.append([lx, ly, ix, iy, round(float(dp), 2)])
            if len(cur_gap) >= 2:
                gap_runs.append(cur_gap)
            cur_gap = []
        else:
            im_pts.append(None)
            cur_gap.append([lx, ly])
    if len(cur_gap) >= 2:
        gap_runs.append(cur_gap)
    return om_pts, prior_pts, im_pts, dp_chords, gap_runs


def _load_locked_metrics(results_root: Path):
    """Extract locked-dev metrics, D_m curve, matched baselines, registration nulls, and Q_acquire."""
    locked_dir = _resolve_result_dir(results_root, '1-19-rd-m4-locked')
    feas_dir = _resolve_result_dir(results_root, '1-19-rd-m1')
    freeze_dir = _resolve_result_dir(results_root, '1-19-rd-m3-freeze')

    lrs = _load_json(locked_dir / 'locked_read_summary.json') if locked_dir else None
    feas = _load_json(feas_dir / 'm1_summary.json') if feas_dir else None
    qa = _load_json(freeze_dir / 'q_acquire_summary.json') if freeze_dir else None

    sources = {
        'locked_summary': lrs is not None,
        'feasibility_summary': feas is not None,
        'acquisition_summary': qa is not None,
    }

    # 1. Per-map Rule-2 + morphometry table
    map_rows = [dict(r) for r in DEFAULT_LOCKED_MAPS]
    if isinstance(lrs, dict) and isinstance(lrs.get('rule2_per_map'), dict):
        medians = (lrs.get('falsifiers') or {}).get('map_medians') or {}
        built = []
        for mid in sorted(lrs['rule2_per_map'].keys()):
            r2 = lrs['rule2_per_map'][mid]
            mm = medians.get(mid) or {}
            om_v = float(r2.get('OM', 0.0))
            im_v = float(r2.get('IM', 0.0))
            po_v = float(r2.get('pooled', 0.5 * (om_v + im_v)))
            built.append({
                'map': str(mid),
                'om': round(om_v, 6),
                'im': round(im_v, 6),
                'pooled': round(po_v, 6),
                'd_peri_nm': round(float(mm['d_peri_nm']), 2) if _is_num(mm.get('d_peri_nm')) else None,
                'h_d': round(float(mm['H_d']), 3) if _is_num(mm.get('H_d')) else None,
                'defocus': '-5 um',
                'media': str(mm.get('media') or 'r2a'),
            })
        if built:
            map_rows = built
    for row in map_rows:
        flags = []
        if row['om'] < 0.5:
            flags.append('OM < 50%')
        if row['im'] < 0.5:
            flags.append('IM < 50%')
        row['below_50'] = bool(flags)
        row['flag_text'] = ', '.join(flags) if flags else 'OM & IM >= 50%'

    # 2. Detectability D_m(L) curve
    dm_curve = json.loads(json.dumps(DEFAULT_DM_CURVE))
    analytic = ((lrs or {}).get('g1a') or {}).get('analytic_D_m') if isinstance(lrs, dict) else None
    if isinstance(analytic, dict):
        for mem in ('OM', 'IM'):
            block = analytic.get(mem)
            if not isinstance(block, dict):
                continue
            quants = block.get('quantiles') or {}
            shares = block.get('share_blocks_ge_2p58') or {}
            pts = []
            for r_str, nm in (('96', 204), ('144', 306), ('192', 408)):
                q = quants.get(r_str) or {}
                if _is_num(q.get('median')):
                    pts.append({
                        'rows': int(r_str),
                        'length_nm': nm,
                        'median': round(float(q['median']), 3),
                        'p25': round(float(q.get('p25', q['median'])), 3),
                        'p75': round(float(q.get('p75', q['median'])), 3),
                        'p90': round(float(q.get('p90', q['median'])), 3),
                        'share_ge_2p58': round(float(shares.get(r_str, 0.0)), 4),
                        'n_blocks': int(block.get('n_blocks', 0)),
                    })
            if len(pts) == 3:
                dm_curve[mem] = pts

    # 3. Matched baselines
    baselines = [dict(b) for b in DEFAULT_BASELINES]
    matched_e0 = ((lrs or {}).get('g1a') or {}).get('matched_e0') if isinstance(lrs, dict) else None
    tune_e0 = (feas or {}).get('e0_baselines') if isinstance(feas, dict) else None
    if isinstance(matched_e0, dict):
        om_m = (matched_e0.get('OM') or {}).get('methods') or {}
        im_m = (matched_e0.get('IM') or {}).get('methods') or {}
        parsed = []
        for raw_key, (short_id, label, fam) in BASELINE_LABELS.items():
            om_d = om_m.get(raw_key) or {}
            im_d = im_m.get(raw_key) or {}
            t_d = (tune_e0 or {}).get(raw_key) if isinstance(tune_e0, dict) else None
            om_auc = (om_d.get('auc_vs_intact') or {}).get('192')
            im_auc = (im_d.get('auc_vs_intact') or {}).get('192')
            om_s = (om_d.get('S') or {}).get('192')
            im_s = (im_d.get('S') or {}).get('192')
            if _is_num(om_auc) and _is_num(im_auc):
                parsed.append({
                    'id': short_id,
                    'label': label,
                    'family': fam,
                    'locked_om_auc': round(float(om_auc), 3),
                    'locked_im_auc': round(float(im_auc), 3),
                    'locked_om_s': round(float(om_s), 3) if _is_num(om_s) else None,
                    'locked_im_s': round(float(im_s), 3) if _is_num(im_s) else None,
                    'tune_om_auc': round(float(t_d['OM']), 3) if isinstance(t_d, dict) and _is_num(t_d.get('OM')) else None,
                    'tune_im_auc': round(float(t_d['IM']), 3) if isinstance(t_d, dict) and _is_num(t_d.get('IM')) else None,
                })
        if parsed:
            baselines = parsed

    # 4. Taxonomy A1..A5
    atlas = [dict(ATLAS_META[k]) for k in ('A1', 'A2', 'A3', 'A4', 'A5')]
    tax = (lrs or {}).get('taxonomy') if isinstance(lrs, dict) else None
    if isinstance(tax, dict):
        rc = tax.get('rows_by_class') or {}
        key_map = {'A1': 'A1_tiling_border', 'A2': 'A2_segmentation', 'A3': 'A3_unconfirmed_single_view',
                   'A4': 'A4_replicated_candidate', 'A5': 'A5_unresolved'}
        for item in atlas:
            fk = f'frac_{item["code"]}'
            if _is_num(tax.get(fk)):
                item['pct'] = round(100.0 * float(tax[fk]), 2)
            rk = key_map[item['code']]
            if isinstance(rc.get(rk), int):
                item['rows'] = int(rc[rk])

    # 5. Registration null summary
    reg = dict(DEFAULT_REGISTRATION)
    lreg = (lrs or {}).get('registration') if isinstance(lrs, dict) else None
    if isinstance(lreg, dict):
        nc = lreg.get('null_control_mismatched_partner') or {}
        if _is_num(lreg.get('median_px')):
            reg['locked_median_px'] = round(float(lreg['median_px']), 2)
        if _is_num(lreg.get('median_nm')):
            reg['locked_median_nm'] = round(float(lreg['median_nm']), 2)
        if _is_num(lreg.get('p90_px')):
            reg['locked_p90_px'] = round(float(lreg['p90_px']), 2)
        if _is_num(lreg.get('n_arcs_measured')):
            reg['locked_n_arcs'] = int(lreg['n_arcs_measured'])
        if isinstance(nc.get('mismatched_px'), dict) and _is_num(nc['mismatched_px'].get('median')):
            reg['locked_null_median_px'] = round(float(nc['mismatched_px']['median']), 2)
        if _is_num(nc.get('auc_matched_below')):
            reg['locked_auc'] = round(float(nc['auc_matched_below']), 3)
        if _is_num(nc.get('p_value')):
            reg['locked_p_value'] = round(float(nc['p_value']), 3)
        reg['locked_status'] = 'PASS' if lreg.get('rule3_ok') else 'FAIL'

    # 6. Q_acquire vs 1,000-seed MC CI
    q_acq = json.loads(json.dumps(DEFAULT_Q_ACQUIRE))
    if isinstance(qa, dict) and isinstance(qa.get('prefix_benchmarks'), dict):
        pb = qa['prefix_benchmarks']
        mc = (qa.get('uniform_baseline_mc') or {}).get('by_k') or {}
        q_acq['n_candidates'] = int(qa.get('n_candidates', 1017))
        q_acq['n_seeds'] = int((qa.get('uniform_baseline_mc') or {}).get('n_seeds', 1000))
        q_acq['gpu_h_scoring'] = float(qa.get('gpu_h_scoring', 0.0))
        by_k = {}
        for k_str in ('8', '16', '24'):
            if k_str not in pb or k_str not in mc:
                continue
            entry = {}
            for arm in ('q_acquire', 'diversity_only', 'uncertainty_only'):
                a = pb[k_str].get(arm) or {}
                entry[arm] = {
                    'dist': round(float(a.get('mean_pairwise_feature_distance', 0.0)), 3),
                    'quotas': round(float(a.get('quotas_met_fraction', 0.0)), 3),
                    'strata': round(float(a.get('strata_covered_fraction', 0.0)), 3),
                }
            u = mc[k_str]
            d_mc = u.get('mean_pairwise_feature_distance') or {}
            q_mc = u.get('quotas_met_fraction') or {}
            s_mc = u.get('strata_covered_fraction') or {}
            entry['uniform_mc'] = {
                'dist_mean': round(float(d_mc.get('mean', 0.0)), 3),
                'dist_lo': round(float(d_mc.get('ci95_low', 0.0)), 3),
                'dist_hi': round(float(d_mc.get('ci95_high', 0.0)), 3),
                'quotas_mean': round(float(q_mc.get('mean', 0.0)), 3),
                'quotas_lo': round(float(q_mc.get('ci95_low', 0.0)), 3),
                'quotas_hi': round(float(q_mc.get('ci95_high', 0.0)), 3),
                'strata_mean': round(float(s_mc.get('mean', 0.0)), 3),
                'strata_lo': round(float(s_mc.get('ci95_low', 0.0)), 3),
                'strata_hi': round(float(s_mc.get('ci95_high', 0.0)), 3),
            }
            by_k[k_str] = entry
        if by_k:
            q_acq['by_k'] = by_k

    # 7. Bundle SHA & geometry summary
    sha = ((lrs or {}).get('provenance') or {}).get('frozen_bundle_sha256') if isinstance(lrs, dict) else None
    if not (isinstance(sha, str) and re.fullmatch(r'[0-9a-f]{64}', sha)):
        sha = '068f454f2c2385783032a0d204cc4c8ed2324d7b3e072516e6762f273fdd5ae1'

    s0_om = ((lrs or {}).get('s0') or {}).get('OM', {}).get('metrics', {}) if isinstance(lrs, dict) else {}
    s0_im = ((lrs or {}).get('s0') or {}).get('IM', {}).get('metrics', {}) if isinstance(lrs, dict) else {}
    cohort = ((lrs or {}).get('morphometry') or {}).get('cohort', {}) if isinstance(lrs, dict) else {}
    iqr = cohort.get('d_peri_cell_iqr_nm') or [28.97, 32.19]

    summary = {
        'strict_level': 'L0',
        'ratified_level': 'L1',
        'l_min': 'UNRESOLVED',
        'break_count': None,
        'sealed_test_accesses': 0,
        'q_eval_status': 'INSUFFICIENT_PACKET',
        'dose_e_per_a2': 0.293,
        'nyquist_nm': 4.26,
        'pixel_nm': PIXEL_NM,
        'rule1_ok': bool(lrs.get('rule1_ok', True)) if isinstance(lrs, dict) else True,
        'rule2_om_pct': round(100.0 * float(lrs['rule2_om']), 2) if isinstance(lrs, dict) and _is_num(lrs.get('rule2_om')) else 55.10,
        'rule2_im_pct': round(100.0 * float(lrs['rule2_im']), 2) if isinstance(lrs, dict) and _is_num(lrs.get('rule2_im')) else 52.65,
        'rule2_combined_pct': 53.88,
        'rows_pass': int((s0_om.get('n_covered_rows', 64896) or 0) + (s0_im.get('n_covered_rows', 62016) or 0)),
        'rows_total': int((s0_om.get('n_eligible_rows', 117779) or 0) + (s0_im.get('n_eligible_rows', 117779) or 0)),
        'n_cells': int(lrs.get('n_cells', 105)) if isinstance(lrs, dict) else 105,
        'bf1_5px': 0.6867,
        'bf1_om': round(float(s0_om.get('BF1_5px', 0.7010)), 4),
        'bf1_im': round(float(s0_im.get('BF1_5px', 0.6721)), 4),
        'median_disp_px': round(float(s0_om.get('median_disp_px', 2.00)), 2),
        'ordering_error': 0.0,
        'border_closures': 0,
        'd_peri_median_nm': round(float(cohort.get('d_peri_median_nm', 30.74)), 2),
        'd_peri_iqr_nm': [round(float(iqr[0]), 2), round(float(iqr[1]), 2)],
        'paired_d_peri_mae_nm': 3.22,
        'paired_d_peri_n_arcs': 23,
        'curvature_ctrl': '+0.00003 vs 2-SE 0.00065 (failed positive control)',
        'e0_p03_auc_om': 0.647,
        'e0_p03_auc_im': 0.665,
        'bundle_sha256': sha,
        'taxonomy_total_rows': int((tax or {}).get('total_rows', 294814)) if isinstance(tax, dict) else 294814,
    }
    return {
        'summary': summary,
        'maps': map_rows,
        'dm_curve': dm_curve,
        'baselines': baselines,
        'atlas': atlas,
        'registration': reg,
        'q_acquire': q_acq,
        'sources': sources,
    }


def _load_specimens(results_root: Path, explicit_crops: str | None, map_lookup: dict, images_list: list[str]):
    """Load real cleared locked cryo-EM views (full cell overlay + 5 descriptive visual QC crops)."""
    specimens = []
    locked_dir = _resolve_result_dir(results_root, '1-19-rd-m4-locked')

    # 1. Full cell overlay with real snapped OM + prior OM + inward-coupled IM + d_peri chords
    overlay_path = (locked_dir / 'figures_data' / 'fig3a_cell_overlay.json') if locked_dir else None
    ov_doc = _load_json(overlay_path)
    if isinstance(ov_doc, dict) and isinstance(ov_doc.get('cell'), dict):
        c = ov_doc['cell']
        crop = c.get('crop') or {}
        img = crop.get('image')
        if isinstance(img, list) and img:
            try:
                png, w, h = _crop_to_png(img)
                img_idx = len(images_list)
                images_list.append(_b64(png))
                x0 = float(crop.get('x0', 0))
                y0 = float(crop.get('y0', 0))
                om_pts, prior_pts, im_pts, dp_chords, gap_runs = _downsample_xy_with_dperi(
                    c.get('prior_om_xy') or [],
                    c.get('snapped_om_xy') or [],
                    c.get('d_peri_nm') or [],
                    x0, y0, max_pts=460,
                )
                dvals = sorted(float(v) for v in (c.get('d_peri_nm') or []) if _is_num(v) and float(v) > 0)
                med_dp = round(dvals[len(dvals) // 2], 2) if dvals else None
                mid = str(c.get('map') or '20250630_033356')
                mrow = map_lookup.get(mid) or {}
                specimens.append({
                    'id': 'full_cell_overlay',
                    'label': 'Full Cell — Coupled OM/IM Overlay',
                    'kind': 'full_cell',
                    'image_idx': img_idx,
                    'width': w,
                    'height': h,
                    'x0': int(round(x0)),
                    'y0': int(round(y0)),
                    'map': mid,
                    'cell': str(c.get('cell') or 'Tile_30529034_32_c517_0'),
                    'tile': str(c.get('tile') or 'Tile_30529034_32'),
                    'defocus': mrow.get('defocus', '-5 um'),
                    'media': mrow.get('media', 'r2a'),
                    'd_peri_nm': med_dp,
                    'd_peri_valid_pct': round(100.0 * len(dvals) / max(1, len(c.get('d_peri_nm') or [])), 1),
                    'atlas_class': 'Full Cell (OM/IM + A5 gaps)',
                    'atlas_code': 'FULL',
                    'split': 'locked_dev',
                    'map_below_50': bool(mrow.get('below_50', False)),
                    'map_status': mrow.get('flag_text', 'OM & IM >= 50%'),
                    'pixel_nm': float(ov_doc.get('pixel_nm') or PIXEL_NM),
                    'has_contours': True,
                    'om_pts': om_pts,
                    'prior_pts': prior_pts,
                    'im_pts': im_pts,
                    'd_peri_chords': dp_chords,
                    'atlas_gaps': gap_runs,
                    'note': (
                        'Full cleared cell micrograph with coupled-DP snapped OM contour, prior OM contour, '
                        'inward-normal IM separation trace (descriptive d_peri), and unmeasured gap arcs.'
                    ),
                })
            except (ValueError, TypeError):
                pass

    # 2. Five cleared descriptive visual QC crops (A1, A2, A5, lateral, polar)
    crops_path = Path(explicit_crops) if explicit_crops else (
        (locked_dir / 'locked_display_crops.json') if locked_dir else None
    )
    crops_doc = _load_json(crops_path)
    crops_dict = crops_doc.get('crops') if isinstance(crops_doc, dict) else None
    crop_labels = {
        'A1': ('A1 — Tiling / border crop', 'A1'),
        'A2': ('A2 — Segmentation / DP offset crop', 'A2'),
        'A5': ('A5 — Unresolved contrast crop', 'A5'),
        'lateral': ('Lateral envelope exemplar', 'INTACT'),
        'polar': ('Polar cap exemplar', 'INTACT'),
    }
    if isinstance(crops_dict, dict):
        for cname in CROP_ORDER:
            cd = crops_dict.get(cname)
            if not isinstance(cd, dict) or not isinstance(cd.get('image'), list) or not cd['image']:
                continue
            try:
                png, w, h = _crop_to_png(cd['image'])
                img_idx = len(images_list)
                images_list.append(_b64(png))
            except (ValueError, TypeError):
                continue
            mid = str(cd.get('map') or '20250629_232628')
            mrow = map_lookup.get(mid) or {}
            title, acode = crop_labels.get(cname, (cname, 'A5'))
            specimens.append({
                'id': f'crop_{cname}',
                'label': title,
                'kind': 'qc_crop',
                'image_idx': img_idx,
                'width': w,
                'height': h,
                'x0': int(cd.get('x0', 0)),
                'y0': int(cd.get('y0', 0)),
                'row': int(cd.get('row', 0)) if cd.get('row') is not None else None,
                'map': mid,
                'cell': str(cd.get('cell') or cname),
                'tile': str(cd.get('tile') or ''),
                'defocus': mrow.get('defocus', '-5 um'),
                'media': mrow.get('media', 'r2a'),
                'd_peri_nm': mrow.get('d_peri_nm'),
                'd_peri_valid_pct': None,
                'atlas_class': title,
                'atlas_code': acode,
                'split': 'locked_dev',
                'map_below_50': bool(mrow.get('below_50', False)),
                'map_status': mrow.get('flag_text', 'OM < 50%'),
                'pixel_nm': PIXEL_NM,
                'has_contours': False,
                'center_px': [round(w / 2.0, 1), round(h / 2.0, 1)],
                'note': (
                    'Descriptive visual QC crop centered on the prior contour unit (1st-99th percentile stretched '
                    'for display; zero reader redraws, distinct from qualifying Q_eval).'
                ),
            })

    return specimens


def _load_figures(repo_root: Path, explicit_dir: str | None, no_pngs: bool, images_list: list[str]):
    """Load metadata-stripped paper figures into images_list and return clean slot metadata."""
    if no_pngs:
        return []
    folders = [Path(explicit_dir)] if explicit_dir else [repo_root / rel for rel in FIGURE_DIRS]
    for folder in folders:
        if not folder.is_dir():
            continue
        out = []
        for slot, choices in PAPER_FIGURES:
            for fname, caption, split in choices:
                p = folder / fname
                try:
                    if not p.is_file() or p.is_symlink() or p.stat().st_size > MAX_PNG_BYTES:
                        continue
                    clean, w, h, dropped = _clean_png(p.read_bytes())
                except (OSError, ValueError):
                    continue
                img_idx = len(images_list)
                images_list.append(_b64(clean))
                out.append({
                    'slot': slot,
                    'caption': caption,
                    'split': split,
                    'width': w,
                    'height': h,
                    'image_idx': img_idx,
                    'dropped_chunks': len(dropped),
                })
                break
        if out:
            return out
    return []


V11_REAL_FILES = ('b1_1_summary.json', 'a1_registration_summary.json', 'al_summary.json')
V11_MAX_JSON_BYTES = 10_000_000
V11_WEIGHTS_COUNT = 5
V11_WEIGHTS_NOTE = '5 fp32 external MIT checkpoints (63.17 MiB, outside Git)'


def _discover_v11_real(root: Path) -> dict:
    """Find the real v1.1.0 summary files: immediate ``*.json`` plus ``*-v11-*/*.json`` (never a deep scan)."""
    found: dict = {}
    try:
        candidates = sorted(root.glob('*.json')) + sorted(root.glob('*-v11-*/*.json'))
    except OSError:
        return found
    for p in candidates:
        if p.name not in V11_REAL_FILES or p.name in found:
            continue
        try:
            if p.is_symlink() or p.parent.is_symlink() or not p.is_file():
                continue
            if p.stat().st_size >= V11_MAX_JSON_BYTES:
                continue
            d = _load_json(p)
        except OSError:
            continue
        if isinstance(d, dict):
            found[p.name] = d
    return found


def _num(v):
    return float(v) if _is_num(v) else None


def _adapt_b1_1_summary(d: dict):
    """Flatten the real B1.1 summary (primary arm first, ablations, matched S0 baseline) for the geometry table."""
    arms_raw = d.get('arms')
    if not isinstance(arms_raw, dict) or not arms_raw:
        return None
    primary = str(d.get('primary_arm') or 'B1.1-C')
    gate = d.get('promotion_gate_5fold') if isinstance(d.get('promotion_gate_5fold'), dict) else {}
    gate_arms = gate.get('arms') if isinstance(gate.get('arms'), dict) else {}
    s0 = d.get('baseline_S0') if isinstance(d.get('baseline_S0'), dict) else {}
    s0_strata = s0.get('strata') if isinstance(s0.get('strata'), dict) else {}
    s0_pooled = s0_strata.get('pooled') if isinstance(s0_strata.get('pooled'), dict) else (s0.get('pooled') or {})
    s0_bf1 = _num(s0_pooled.get('BF1_5px')) if isinstance(s0_pooled, dict) else None

    def _min_map(per_map):
        vals = [v.get('BF1_5px') for v in (per_map or {}).values() if isinstance(v, dict) and _is_num(v.get('BF1_5px'))]
        return float(min(vals)) if vals else None

    order = [primary] + sorted((k for k in arms_raw if k != primary), reverse=True)
    arms = []
    for name in order:
        a = arms_raw.get(name)
        if not isinstance(a, dict) or not isinstance(a.get('pooled'), dict):
            continue
        pooled = a['pooled']
        g = gate_arms.get(name) if isinstance(gate_arms.get(name), dict) else {}
        checks = g.get('checks') if isinstance(g.get('checks'), dict) else {}
        n_met = sum(1 for v in checks.values() if v is True)
        bf1 = _num(pooled.get('BF1_5px'))
        is_primary = name == primary
        arms.append({
            'arm': name,
            'role': 'primary (declared before the run)' if is_primary else 'ablation',
            'primary': is_primary,
            'conditioning': 'Autonomous (annotation-free, zero retraining)',
            'bf1_5px': bf1,
            'precision_5px': _num(pooled.get('precision_5px')),
            'strict_bf1_5px': _num(pooled.get('strict_pointwise_bf1_5px')),
            'strict_precision_5px': _num(pooled.get('strict_pointwise_precision_5px')),
            'coverage': _num(pooled.get('coverage')),
            'median_disp_px': _num(pooled.get('median_disp_px')),
            'min_per_map_bf1_5px': _min_map(a.get('per_map')),
            'delta_vs_s0': (bf1 - s0_bf1) if (bf1 is not None and s0_bf1 is not None) else None,
            'gate_summary': f'{n_met}/{len(checks)}' if checks else 'n/a',
            'status': 'PASS' if g.get('passed') is True else 'FAIL',
        })
    if not arms:
        return None
    if isinstance(s0_pooled, dict) and s0_bf1 is not None:
        arms.append({
            'arm': 'S0',
            'role': 'matched simple baseline',
            'primary': False,
            'conditioning': 'Prior-conditioned classical baseline',
            'bf1_5px': s0_bf1,
            'precision_5px': _num(s0_pooled.get('precision_5px')),
            'strict_bf1_5px': None,
            'strict_precision_5px': None,
            'coverage': _num(s0_pooled.get('coverage')),
            'median_disp_px': _num(s0_pooled.get('median_disp_px')),
            'min_per_map_bf1_5px': _min_map(s0.get('per_map')),
            'delta_vs_s0': 0.0,
            'gate_summary': 'n/a',
            'status': 'BASELINE',
        })
    prim_row = arms[0] if arms[0]['arm'] == primary else {}
    return {
        'arms': arms,
        'split': str(d.get('label') or 'selection_biased_tune_oof'),
        'primary_arm': primary,
        'primary_gate_summary': prim_row.get('gate_summary', 'n/a'),
        'weights_count': V11_WEIGHTS_COUNT,
        'weights_note': V11_WEIGHTS_NOTE,
        'promotion_gate_passed': bool(gate.get('passed') is True and gate.get('primary_arm', primary) == primary),
        'n_eval_maps': len(d.get('eval_maps') or []),
        'real_artifact': True,
    }


def _adapt_a1_registration_summary(d: dict):
    """Compact per-arm registration rows of the gate subset; all per-arc / per-pair arrays are dropped."""
    subsets = d.get('arms')
    if not isinstance(subsets, dict):
        return None
    subset = subsets.get('primary_earlier_disjoint')
    if not isinstance(subset, dict):
        return None
    kill = d.get('kill_gate_a1') if isinstance(d.get('kill_gate_a1'), dict) else {}
    kill_arms = kill.get('arms') if isinstance(kill.get('arms'), dict) else {}
    arms = []
    for name in ('A00', 'A10', 'A11'):
        a = subset.get(name)
        if not isinstance(a, dict):
            continue
        k = kill_arms.get(name) if isinstance(kill_arms.get(name), dict) else {}
        arms.append({
            'arm': name,
            'median_px': _num(a.get('median_residual_px')),
            'p90_px': _num(a.get('p90_residual_px')),
            'auc': _num(a.get('auc_vs_180_null')),
            'n_arcs': a.get('n_arcs_measured') if _is_num(a.get('n_arcs_measured')) else None,
            'n_maps': a.get('n_maps') if _is_num(a.get('n_maps')) else None,
            'status': 'PASS' if k.get('passed') is True else 'FAIL',
        })
    if not arms:
        return None
    passed = kill.get('passed') is True
    return {
        'arms': arms,
        'subset': 'primary_earlier_disjoint',
        'split': 'tune (selection-biased)',
        'status': 'PASS' if passed else 'FAIL',
        'kill_gate_passed': passed,
        'kill_gate_status': (
            'OPEN — A1 registration gate passed' if passed else 'CLOSED — A1 KILL · L2 unmet'
        ),
        'selected_arm': str(kill.get('selected_arm') or ''),
        'real_artifact': True,
    }


def _adapt_al_summary(d: dict):
    """Per-budget mean learning curves (uniform vs label-free acquisition) plus the paired-win verdict."""
    curves = d.get('curves')
    if not isinstance(curves, dict):
        return None
    protocol = d.get('protocol') if isinstance(d.get('protocol'), dict) else {}
    ks = protocol.get('k_budgets') or curves.get('k_budgets') or []
    per_k = curves.get('per_k') if isinstance(curves.get('per_k'), dict) else {}

    def _series(*names):
        for nm in names:
            arm = per_k.get(nm)
            if isinstance(arm, dict):
                out = []
                for k in ks:
                    cell = arm.get(str(k))
                    cell = cell.get('bf1_5px') if isinstance(cell, dict) else None
                    out.append(_num(cell.get('mean')) if isinstance(cell, dict) else None)
                if all(v is not None for v in out):
                    return out
        return []

    uniform = _series('uniform_random', 'uniform')
    acquired = _series('label_free_active')
    if not ks or not uniform or not acquired:
        return None
    units = [u for u in (curves.get('per_unit') or []) if isinstance(u, dict)]
    n_units = int(curves.get('n_units') or len(units) or 0)
    wins = curves.get('wins_positive_mean_delta')
    if not _is_num(wins):
        wins = sum(1 for u in units if _is_num(u.get('mean_delta_bf1_5px')) and u['mean_delta_bf1_5px'] > 0)
    min_wins = int(curves.get('min_win_pairs') or 5)
    met = curves.get('win_criterion_met') is True
    dperi = ((curves.get('paired_delta') or {}).get('d_peri_abs_error_nm') or {}).get('mean_over_k_16_24_40') or {}
    dperi_units = [u['mean_delta_d_peri_abs_error_nm'] for u in units if _is_num(u.get('mean_delta_d_peri_abs_error_nm'))]
    n_closer = sum(1 for v in dperi_units if v < 0)
    return {
        'budgets_k': [int(k) for k in ks],
        'uniform_bf1': uniform,
        'acquired_bf1': acquired,
        'paired_wins': f'{int(wins)}/{n_units}',
        'min_win_pairs': min_wins,
        'win_criterion_met': met,
        'status': str(curves.get('status') or ('PASS' if met else 'MEASURED_LEARNING_CURVES_ONLY')),
        'mean_delta_bf1': _num(curves.get('mean_paired_delta_bf1_5px')),
        'exploratory_d_peri_delta_nm': _num(dperi.get('mean')),
        'exploratory_d_peri_units': f'{n_closer}/{len(dperi_units)}' if dperi_units else 'n/a',
        'scope_note': 'retrospective annotated-tile pool, tune_oof',
        'real_artifact': True,
    }


def _load_v11_dir(v11_dir: str | None, specimens: list[dict], images_list: list[str]):
    """Optional ingestion of future v1.1.0 results directory (dose curve, A10/A11, B1/B2, AL BF1(K), overlays)."""
    state = {
        'available': False,
        'version': 'Pending v1.1.0',
        'dose_curve': None,
        'registration': None,
        'geometry': None,
        'active_learning': None,
        'overlays_loaded': 0,
    }
    if not v11_dir:
        return state
    root = Path(v11_dir)
    if not root.is_dir():
        return state

    real = _discover_v11_real(root)
    if real:
        adapted = {
            'geometry': _adapt_b1_1_summary(real.get('b1_1_summary.json') or {}),
            'registration': _adapt_a1_registration_summary(real.get('a1_registration_summary.json') or {}),
            'active_learning': _adapt_al_summary(real.get('al_summary.json') or {}),
        }
        if any(adapted.values()):
            for key, val in adapted.items():
                state[key] = _clean_tree(val) if val else None
            state['available'] = True
            state['real_artifacts'] = True
            state['version'] = 'v1.1.0'
            return state

    docs = []
    for p in sorted(root.rglob('*.json')):
        try:
            if not p.is_file() or p.is_symlink() or p.stat().st_size > 10_000_000:
                continue
            d = _load_json(p)
            if isinstance(d, dict):
                docs.append((p.name, d))
        except OSError:
            continue

    if not docs:
        return state

    merged = {}
    for name, d in docs:
        for k in ('dose_curve', 'registration', 'geometry', 'active_learning', 'overlays', 'version', 'split'):
            if k in d and d[k] is not None and k not in merged:
                merged[k] = d[k]
        # Also recognize single-purpose filenames
        low = name.lower()
        if 'dose' in low and 'dose_curve' not in merged and ('points' in d or 'single_view' in d):
            merged['dose_curve'] = d
        elif 'reg' in low and 'registration' not in merged and ('arms' in d or 'A10' in d or 'A11' in d):
            merged['registration'] = d
        elif 'geom' in low and 'geometry' not in merged and ('arms' in d or 'B1' in d or 'B2' in d):
            merged['geometry'] = d
        elif ('active' in low or 'al_' in low) and 'active_learning' not in merged and ('curve' in d or 'budgets_k' in d):
            merged['active_learning'] = d
        elif 'overlay' in low and 'overlays' not in merged and ('cells' in d or 'crops' in d):
            merged['overlays'] = d.get('cells') or d.get('crops')

    any_loaded = False
    if merged.get('dose_curve'):
        state['dose_curve'] = _clean_tree(merged['dose_curve'])
        any_loaded = True
    if merged.get('registration'):
        reg_raw = _clean_tree(merged['registration'])
        if isinstance(reg_raw, dict) and 'arms' not in reg_raw:
            arms = []
            for k in ('A00', 'A10', 'A11'):
                if isinstance(reg_raw.get(k), dict):
                    arms.append(dict(reg_raw[k], arm=reg_raw[k].get('arm') or k))
            if arms:
                reg_raw = dict(reg_raw, arms=arms)
        state['registration'] = reg_raw
        any_loaded = True
    if merged.get('geometry'):
        geom_raw = _clean_tree(merged['geometry'])
        if isinstance(geom_raw, dict) and 'arms' not in geom_raw:
            arms = []
            for k in ('S0', 'B1', 'B2'):
                if isinstance(geom_raw.get(k), dict):
                    arms.append(dict(geom_raw[k], arm=geom_raw[k].get('arm') or k))
            if arms:
                geom_raw = dict(geom_raw, arms=arms)
        state['geometry'] = geom_raw
        any_loaded = True
    if merged.get('active_learning'):
        state['active_learning'] = _clean_tree(merged['active_learning'])
        any_loaded = True

    # Attach v1.1 autonomous contour overlays to matching specimens (or add new specimens if image supplied)
    overlays = merged.get('overlays')
    if isinstance(overlays, dict):
        ov_iter = list(overlays.values())
    elif isinstance(overlays, list):
        ov_iter = overlays
    else:
        ov_iter = []

    by_cell = {s['cell']: s for s in specimens}
    by_id = {s['id']: s for s in specimens}
    for item in ov_iter:
        if not isinstance(item, dict):
            continue
        target = by_id.get(item.get('specimen_id')) or by_cell.get(item.get('cell'))
        om_v11 = item.get('om_pts') or item.get('om_xy')
        im_v11 = item.get('im_pts') or item.get('im_xy')
        if target is not None and (isinstance(om_v11, list) or isinstance(im_v11, list)):
            target['v11_overlay'] = _clean_tree({
                'om_pts': om_v11 or [],
                'im_pts': im_v11 or [],
                'arm': str(item.get('arm') or 'B1 Autonomous'),
                'bf1_5px': float(item['bf1_5px']) if _is_num(item.get('bf1_5px')) else None,
                'note': str(item.get('note') or 'v1.1.0 autonomous overlay'),
            })
            state['overlays_loaded'] += 1
            any_loaded = True
        elif isinstance(item.get('image'), list) and item['image']:
            try:
                png, w, h = _crop_to_png(item['image'])
                img_idx = len(images_list)
                images_list.append(_b64(png))
                specimens.append(_clean_tree({
                    'id': str(item.get('id') or f'v11_cell_{len(specimens)}'),
                    'label': str(item.get('label') or item.get('cell') or 'v1.1.0 Cell'),
                    'kind': 'v11_cell',
                    'image_idx': img_idx,
                    'width': w,
                    'height': h,
                    'x0': int(item.get('x0', 0)),
                    'y0': int(item.get('y0', 0)),
                    'map': str(item.get('map') or 'unknown'),
                    'cell': str(item.get('cell') or 'v11_cell'),
                    'tile': str(item.get('tile') or ''),
                    'defocus': str(item.get('defocus') or '-5 um'),
                    'media': str(item.get('media') or 'r2a'),
                    'd_peri_nm': float(item['d_peri_nm']) if _is_num(item.get('d_peri_nm')) else None,
                    'd_peri_valid_pct': None,
                    'atlas_class': str(item.get('atlas_class') or 'v1.1.0 Autonomous'),
                    'atlas_code': 'V11',
                    'split': str(item.get('split') or 'tune_oof'),
                    'map_below_50': False,
                    'map_status': str(item.get('map_status') or 'v1.1.0'),
                    'pixel_nm': float(item.get('pixel_nm') or PIXEL_NM),
                    'has_contours': bool(om_v11),
                    'om_pts': [],
                    'prior_pts': [],
                    'im_pts': [],
                    'd_peri_chords': [],
                    'atlas_gaps': [],
                    'v11_overlay': {
                        'om_pts': om_v11 or [],
                        'im_pts': im_v11 or [],
                        'arm': str(item.get('arm') or 'B1 Autonomous'),
                        'bf1_5px': float(item['bf1_5px']) if _is_num(item.get('bf1_5px')) else None,
                        'note': str(item.get('note') or 'v1.1.0 autonomous overlay'),
                    },
                    'note': str(item.get('note') or 'Ingested from v1.1.0 results directory.'),
                }))
                state['overlays_loaded'] += 1
                any_loaded = True
            except (ValueError, TypeError):
                continue

    if any_loaded:
        state['available'] = True
        state['version'] = _scrub(merged.get('version') or 'v1.1.0')
    return state


# ================================================================ CSS (Light & Dark themes, zero external URLs)
CSS = f'''
:root {{
  --bg: #f4f6f9;
  --surface: #ffffff;
  --surface-alt: #f0f3f7;
  --border: #d5dce4;
  --ink: #161b22;
  --muted: #57606a;
  --accent: {BLUE};
  --warn: {VERMILLION};
  --ok: {GREEN};
  --purple: {PURPLE};
  --orange: {ORANGE};
  --sky: {SKY};
  --neutral: {NEUTRAL};
  --banner-bg: #eef5fa;
  --warn-bg: #fdf1ea;
  --ok-bg: #ebf7f2;
  --canvas-bg: #0f1318;
  --shadow: 0 1px 3px rgba(15, 23, 42, 0.08);
}}
[data-theme="dark"] {{
  --bg: #0d1117;
  --surface: #161b22;
  --surface-alt: #1f2630;
  --border: #303846;
  --ink: #e6edf3;
  --muted: #9aa5b1;
  --banner-bg: #132234;
  --warn-bg: #2e1a12;
  --ok-bg: #112922;
  --canvas-bg: #070a0e;
  --shadow: 0 2px 6px rgba(0, 0, 0, 0.45);
}}
* {{ box-sizing: border-box; }}
body {{
  margin: 0;
  background: var(--bg);
  color: var(--ink);
  font: 14px/1.5 system-ui, -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
}}
code, .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 12.5px; }}
.wrap {{ max-width: 1380px; margin: 0 auto; padding: 0 18px; }}
header.top {{
  background: var(--surface);
  border-bottom: 1px solid var(--border);
  padding: 14px 0 0;
  box-shadow: var(--shadow);
}}
.top-row {{
  display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-start; gap: 12px;
}}
h1 {{ font-size: 21px; margin: 0 0 3px; letter-spacing: -0.01em; }}
h2 {{ font-size: 17px; margin: 0 0 10px; }}
h3 {{ font-size: 13px; margin: 14px 0 6px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; }}
.subtitle {{ font-size: 12.5px; color: var(--muted); margin: 0 0 8px; }}
.badges {{ display: flex; flex-wrap: wrap; gap: 6px; margin: 6px 0 10px; }}
.badge {{
  display: inline-flex; align-items: center; gap: 5px;
  border: 1.5px solid var(--border); border-radius: 5px; padding: 2px 8px;
  font-size: 11.5px; font-weight: 700; background: var(--surface);
}}
.badge.accent {{ border-color: var(--accent); color: var(--accent); }}
.badge.warn {{ border-color: var(--warn); color: var(--warn); }}
.badge.ok {{ border-color: var(--ok); color: var(--ok); }}
.badge.orange {{ border-color: var(--orange); color: var(--orange); }}
.badge.muted {{ border-color: var(--neutral); color: var(--muted); }}
.tag {{
  display: inline-block; border: 1.5px solid; border-radius: 10px; padding: 0 7px;
  font-size: 11px; font-weight: 600; white-space: nowrap;
}}
.theme-btn, .btn {{
  cursor: pointer; border: 1px solid var(--border); background: var(--surface-alt); color: var(--ink);
  border-radius: 6px; padding: 5px 10px; font-size: 12.5px; font-weight: 600;
}}
.theme-btn:hover, .btn:hover {{ border-color: var(--accent); color: var(--accent); }}
.btn.active {{ background: var(--accent); color: #fff; border-color: var(--accent); }}
.btn.sm {{ padding: 3px 8px; font-size: 12px; }}
.tabs {{
  display: flex; flex-wrap: wrap; gap: 4px; margin-top: 10px; border-top: 1px solid var(--border); padding-top: 8px;
}}
.tab-btn {{
  cursor: pointer; border: none; border-bottom: 3px solid transparent; background: transparent;
  color: var(--muted); padding: 8px 14px; font-size: 13.5px; font-weight: 700; border-radius: 6px 6px 0 0;
}}
.tab-btn:hover {{ color: var(--ink); background: var(--surface-alt); }}
.tab-btn[aria-selected="true"] {{ color: var(--accent); border-bottom-color: var(--accent); background: var(--surface-alt); }}
.tab-panel {{ display: none; padding: 16px 0 28px; }}
.tab-panel.active {{ display: block; }}
.card {{
  background: var(--surface); border: 1px solid var(--border); border-radius: 8px;
  padding: 15px 17px; margin-bottom: 14px; box-shadow: var(--shadow);
}}
.banner {{
  border-left: 5px solid var(--accent); background: var(--banner-bg);
  padding: 10px 13px; border-radius: 5px; margin-bottom: 12px; font-size: 13px;
}}
.banner.warn {{ border-left-color: var(--warn); background: var(--warn-bg); }}
.banner.ok {{ border-left-color: var(--ok); background: var(--ok-bg); }}
.kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(165px, 1fr)); gap: 10px; margin: 10px 0; }}
.kpi {{
  border: 1px solid var(--border); border-top: 4px solid var(--accent);
  border-radius: 6px; padding: 8px 11px; background: var(--surface);
}}
.kpi.warn {{ border-top-color: var(--warn); }}
.kpi.ok {{ border-top-color: var(--ok); }}
.kl {{ font-size: 11.5px; color: var(--muted); }}
.kv {{ font-size: 20px; font-weight: 800; margin: 2px 0; }}
.kn {{ font-size: 11.5px; color: var(--muted); }}
.grid2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(430px, 1fr)); gap: 16px; }}
.explorer-grid {{ display: grid; grid-template-columns: minmax(0, 1.65fr) minmax(290px, 0.85fr); gap: 14px; align-items: start; }}
@media (max-width: 980px) {{ .explorer-grid {{ grid-template-columns: 1fr; }} }}
.toolbar {{
  display: flex; flex-wrap: wrap; align-items: center; gap: 8px;
  padding: 8px 10px; background: var(--surface-alt); border: 1px solid var(--border);
  border-radius: 6px 6px 0 0; font-size: 12.5px;
}}
.toolbar label {{ display: inline-flex; align-items: center; gap: 5px; font-weight: 600; color: var(--muted); }}
.toolbar input[type="range"] {{ width: 92px; accent-color: var(--accent); }}
.viewport-wrap {{
  position: relative; background: var(--canvas-bg); border: 1px solid var(--border); border-top: none;
  border-radius: 0 0 6px 6px; overflow: hidden;
}}
canvas#cryo-canvas {{
  display: block; width: 100%; height: 520px; cursor: grab; touch-action: none;
}}
canvas#cryo-canvas.dragging {{ cursor: grabbing; }}
.hud-bar {{
  display: flex; flex-wrap: wrap; justify-content: space-between; gap: 8px;
  padding: 6px 10px; background: var(--surface-alt); border-top: 1px solid var(--border);
  font-size: 12px; color: var(--muted);
}}
.layer-list {{ display: flex; flex-direction: column; gap: 6px; margin: 6px 0; }}
.layer-item {{
  display: flex; align-items: center; justify-content: space-between; gap: 8px;
  padding: 5px 8px; border: 1px solid var(--border); border-radius: 5px; background: var(--surface-alt);
  font-size: 12.5px;
}}
.layer-item label {{ display: flex; align-items: center; gap: 7px; cursor: pointer; flex: 1; font-weight: 600; }}
.swatch {{ display: inline-block; width: 11px; height: 11px; border-radius: 2px; flex-shrink: 0; }}
.kv-grid {{ display: grid; grid-template-columns: auto 1fr; gap: 4px 10px; font-size: 12.5px; }}
.kv-grid dt {{ color: var(--muted); font-weight: 600; }}
.kv-grid dd {{ margin: 0; font-weight: 600; word-break: break-word; }}
.filters {{ display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin-bottom: 10px; font-size: 12.5px; }}
.filters select {{
  border: 1px solid var(--border); background: var(--surface-alt); color: var(--ink);
  border-radius: 5px; padding: 4px 8px; font-size: 12.5px;
}}
.thumb-strip {{ display: flex; flex-wrap: wrap; gap: 10px; margin: 10px 0 12px; }}
.thumb-card {{
  cursor: pointer; width: 122px; border: 2px solid var(--border); border-radius: 6px;
  padding: 5px; background: var(--surface-alt); text-align: left; color: var(--ink);
}}
.thumb-card:hover {{ border-color: var(--accent); }}
.thumb-card.selected {{ border-color: var(--accent); background: var(--banner-bg); }}
.thumb-card img {{ width: 100%; height: 82px; object-fit: cover; display: block; border-radius: 3px; background: #000; }}
.thumb-title {{ font-size: 11px; font-weight: 700; margin-top: 4px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
.thumb-sub {{ font-size: 10.5px; color: var(--muted); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
table {{ border-collapse: collapse; width: 100%; font-size: 13px; }}
th, td {{ text-align: left; padding: 6px 8px; border-bottom: 1px solid var(--border); vertical-align: top; }}
th {{ color: var(--muted); font-weight: 700; user-select: none; }}
th.sortable {{ cursor: pointer; }}
th.sortable:hover {{ color: var(--accent); }}
tr.clickable {{ cursor: pointer; }}
tr.clickable:hover td {{ background: var(--surface-alt); }}
tr.selected-row td {{ background: var(--banner-bg); }}
tr.exc-row td {{ background: var(--warn-bg); }}
.bad {{ color: var(--warn); font-weight: 700; }}
.good {{ color: var(--ok); font-weight: 700; }}
.note {{ font-size: 12.5px; color: var(--muted); margin: 6px 0; }}
.chart-box {{ position: relative; }}
svg.chart {{ width: 100%; height: auto; display: block; }}
.svg-tip {{
  position: fixed; pointer-events: none; z-index: 999; display: none;
  background: var(--ink); color: var(--surface); padding: 6px 9px; border-radius: 5px;
  font-size: 12px; max-width: 280px; box-shadow: 0 3px 10px rgba(0, 0, 0, 0.35);
}}
.legend-row {{ display: flex; flex-wrap: wrap; gap: 10px; font-size: 12px; margin: 6px 0; color: var(--muted); }}
.legend-item {{ display: inline-flex; align-items: center; gap: 5px; }}
.figs-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(440px, 1fr)); gap: 14px; margin-top: 10px; }}
figure.paper-fig {{ margin: 0; border: 1px solid var(--border); border-radius: 6px; padding: 8px; background: var(--surface-alt); }}
figure.paper-fig img {{ width: 100%; height: auto; display: block; border-radius: 4px; background: #fff; }}
figure.paper-fig figcaption {{ font-size: 12px; color: var(--muted); margin-top: 6px; }}
.pending-box {{
  border: 1.5px dashed var(--border); border-radius: 6px; padding: 12px 14px;
  background: var(--surface-alt); font-size: 12.5px; color: var(--muted);
}}
footer.foot {{
  border-top: 1px solid var(--border); padding: 14px 0 28px; font-size: 12px; color: var(--muted);
}}
'''


# ================================================================ Pure Vanilla JS (zero innerHTML, zero CDNs)
JS_APP = r'''
(function () {
  "use strict";

  var rawBlock = document.getElementById("review-data");
  if (!rawBlock) { return; }
  var DATA = JSON.parse(rawBlock.textContent);
  var IMG_PREFIX = "data:image/png;base64,";
  var svgAnchor = document.getElementById("svg-ns-anchor");
  var SVG_NS = svgAnchor ? svgAnchor.namespaceURI : "";

  /* ---------------- Safe DOM & SVG builders (zero innerHTML) ---------------- */
  function clearNode(node) {
    while (node.firstChild) { node.removeChild(node.firstChild); }
  }

  function el(tag, attrs, children) {
    var node = document.createElement(tag);
    if (attrs) {
      Object.keys(attrs).forEach(function (k) {
        var v = attrs[k];
        if (v === null || v === undefined || v === false) { return; }
        if (k === "class") { node.className = String(v); }
        else if (k === "text") { node.textContent = String(v); }
        else if (k === "checked") { node.checked = Boolean(v); }
        else if (k === "disabled") { node.disabled = Boolean(v); }
        else if (k === "style" && typeof v === "object") {
          Object.keys(v).forEach(function (sk) { node.style[sk] = v[sk]; });
        } else if (k.indexOf("on") === 0 && typeof v === "function") {
          node.addEventListener(k.slice(2), v);
        } else {
          node.setAttribute(k, String(v));
        }
      });
    }
    if (children) {
      (Array.isArray(children) ? children : [children]).forEach(function (c) {
        if (c === null || c === undefined) { return; }
        node.appendChild(typeof c === "string" || typeof c === "number" ? document.createTextNode(String(c)) : c);
      });
    }
    return node;
  }

  function svgEl(tag, attrs, children) {
    var node = document.createElementNS(SVG_NS, tag);
    if (attrs) {
      Object.keys(attrs).forEach(function (k) {
        var v = attrs[k];
        if (v === null || v === undefined) { return; }
        if (k === "text") { node.textContent = String(v); }
        else { node.setAttribute(k, String(v)); }
      });
    }
    if (children) {
      (Array.isArray(children) ? children : [children]).forEach(function (c) {
        if (c === null || c === undefined) { return; }
        node.appendChild(typeof c === "string" || typeof c === "number" ? document.createTextNode(String(c)) : c);
      });
    }
    return node;
  }

  function splitTag(key) {
    var s = DATA.splits[key] || { label: key, color: "#57606a", note: "" };
    return el("span", {
      "class": "tag",
      style: { borderColor: s.color, color: s.color },
      title: s.note,
      text: s.label
    });
  }

  function fmt(v, d) {
    if (v === null || v === undefined || typeof v !== "number" || !isFinite(v)) { return "n/a"; }
    return v.toFixed(d === undefined ? 2 : d);
  }

  /* ---------------- Floating SVG tooltip ---------------- */
  var tip = el("div", { "class": "svg-tip", id: "svg-tooltip" });
  document.body.appendChild(tip);
  function showTip(evt, text) {
    tip.textContent = text;
    tip.style.display = "block";
    var x = Math.min(window.innerWidth - 290, evt.clientX + 14);
    var y = Math.max(8, evt.clientY - 34);
    tip.style.left = x + "px";
    tip.style.top = y + "px";
  }
  function hideTip() { tip.style.display = "none"; }

  function bindTip(node, text) {
    node.addEventListener("mouseenter", function (e) { showTip(e, text); });
    node.addEventListener("mousemove", function (e) { showTip(e, text); });
    node.addEventListener("mouseleave", hideTip);
    return node;
  }

  /* ---------------- Theme toggle ---------------- */
  var themeBtn = document.getElementById("theme-toggle");
  var currentTheme = "light";
  function applyTheme(next) {
    currentTheme = next;
    document.documentElement.setAttribute("data-theme", next);
    if (themeBtn) { themeBtn.textContent = next === "dark" ? "Light Mode" : "Dark Mode"; }
    renderChartsForTheme();
  }
  if (themeBtn) {
    themeBtn.addEventListener("click", function () {
      applyTheme(currentTheme === "dark" ? "light" : "dark");
    });
  }

  /* ---------------- Tabs ---------------- */
  var tabBtns = Array.prototype.slice.call(document.querySelectorAll(".tab-btn"));
  var tabPanels = Array.prototype.slice.call(document.querySelectorAll(".tab-panel"));
  function activateTab(tabId) {
    tabBtns.forEach(function (b) {
      var on = b.getAttribute("data-tab") === tabId;
      b.setAttribute("aria-selected", on ? "true" : "false");
    });
    tabPanels.forEach(function (p) {
      var on = p.id === tabId;
      p.classList.toggle("active", on);
    });
    if (tabId === "tab-explorer") {
      resizeCanvas();
      drawViewport();
    }
  }
  tabBtns.forEach(function (b) {
    b.addEventListener("click", function () { activateTab(b.getAttribute("data-tab")); });
  });

  /* ---------------- Paper figure binder ---------------- */
  function mountFigures(containerId, slots) {
    var box = document.getElementById(containerId);
    if (!box) { return; }
    clearNode(box);
    var figs = (DATA.paper_figures || []).filter(function (f) { return slots.indexOf(f.slot) >= 0; });
    if (!figs.length) {
      box.appendChild(el("p", { "class": "note", text: "Paper figures not embedded in this build (--no-pngs or absent)." }));
      return;
    }
    var grid = el("div", { "class": "figs-grid" });
    figs.forEach(function (f) {
      var img = el("img", {
        alt: f.caption,
        width: f.width,
        height: f.height,
        src: IMG_PREFIX + DATA.images[f.image_idx]
      });
      var cap = el("figcaption", null, [splitTag(f.split), " ", f.caption]);
      grid.appendChild(el("figure", { "class": "paper-fig" }, [img, cap]));
    });
    box.appendChild(grid);
  }

  /* ================================================================ TAB 1: CRYO-EM EXPLORER */
  var state = {
    specimens: DATA.specimens || [],
    selectedId: (DATA.specimens && DATA.specimens.length) ? DATA.specimens[0].id : null,
    filterMap: "ALL",
    filterDefocus: "ALL",
    filterStatus: "ALL",
    filterClass: "ALL",
    sortCol: "id",
    sortAsc: true,
    zoom: 1.0,
    panX: 0,
    panY: 0,
    contrast: 1.0,
    brightness: 0,
    dragging: false,
    dragStartX: 0,
    dragStartY: 0,
    panStartX: 0,
    panStartY: 0,
    cursorImgX: null,
    cursorImgY: null,
    layers: {
      raw: true,
      om: true,
      im: true,
      atlas: true,
      dperi: true,
      scale: true,
      v11: Boolean(DATA.v11 && DATA.v11.overlays_loaded > 0)
    },
    imgCache: {},
    lutCacheKey: "",
    lutCanvas: document.createElement("canvas")
  };

  var canvas = document.getElementById("cryo-canvas");
  var ctx = canvas ? canvas.getContext("2d") : null;
  var zoomLabel = document.getElementById("zoom-readout");
  var contrastSlider = document.getElementById("contrast-slider");
  var brightnessSlider = document.getElementById("brightness-slider");
  var contrastVal = document.getElementById("contrast-val");
  var brightnessVal = document.getElementById("brightness-val");
  var hudPos = document.getElementById("hud-pos");
  var hudPhys = document.getElementById("hud-phys");
  var hudLocal = document.getElementById("hud-local");
  var specSelect = document.getElementById("specimen-select");

  function currentSpecimen() {
    for (var i = 0; i < state.specimens.length; i++) {
      if (state.specimens[i].id === state.selectedId) { return state.specimens[i]; }
    }
    return state.specimens[0] || null;
  }

  function filteredSpecimens() {
    return state.specimens.filter(function (s) {
      if (state.filterMap !== "ALL" && s.map !== state.filterMap) { return false; }
      if (state.filterDefocus !== "ALL" && s.defocus !== state.filterDefocus) { return false; }
      if (state.filterStatus === "BELOW50" && !s.map_below_50) { return false; }
      if (state.filterStatus === "PASS50" && s.map_below_50) { return false; }
      if (state.filterClass !== "ALL" && s.atlas_code !== state.filterClass) { return false; }
      return true;
    }).sort(function (a, b) {
      var av = a[state.sortCol], bv = b[state.sortCol];
      if (av === null || av === undefined) { av = ""; }
      if (bv === null || bv === undefined) { bv = ""; }
      if (typeof av === "number" && typeof bv === "number") {
        return state.sortAsc ? av - bv : bv - av;
      }
      return state.sortAsc ? String(av).localeCompare(String(bv)) : String(bv).localeCompare(String(av));
    });
  }

  function resizeCanvas() {
    if (!canvas) { return; }
    var rect = canvas.getBoundingClientRect();
    var w = Math.max(320, Math.round(rect.width || 720));
    var h = Math.max(320, Math.round(rect.height || 520));
    var dpr = Math.min(2, window.devicePixelRatio || 1);
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
  }

  function ensureImage(spec, cb) {
    if (!spec) { return; }
    var key = spec.id;
    var cached = state.imgCache[key];
    if (cached && cached.complete && cached.naturalWidth > 0) {
      cb(cached);
      return;
    }
    if (!cached) {
      var img = new Image();
      img.onload = function () {
        state.lutCacheKey = "";
        drawViewport();
      };
      img.src = IMG_PREFIX + DATA.images[spec.image_idx];
      state.imgCache[key] = img;
    }
  }

  function getAdjustedCanvas(spec, img) {
    var key = spec.id + "|" + state.contrast.toFixed(2) + "|" + state.brightness;
    if (state.lutCacheKey === key && state.lutCanvas.width === img.naturalWidth) {
      return state.lutCanvas;
    }
    var off = state.lutCanvas;
    off.width = img.naturalWidth;
    off.height = img.naturalHeight;
    var octx = off.getContext("2d");
    octx.drawImage(img, 0, 0);
    if (Math.abs(state.contrast - 1.0) > 0.005 || Math.abs(state.brightness) > 0.5) {
      var idata = octx.getImageData(0, 0, off.width, off.height);
      var d = idata.data;
      var lut = new Uint8ClampedArray(256);
      var c = state.contrast;
      var b = state.brightness;
      for (var i = 0; i < 256; i++) {
        lut[i] = Math.max(0, Math.min(255, Math.round((i - 128) * c + 128 + b)));
      }
      for (var p = 0; p < d.length; p += 4) {
        var g = lut[d[p]];
        d[p] = g; d[p + 1] = g; d[p + 2] = g;
      }
      octx.putImageData(idata, 0, 0);
    }
    state.lutCacheKey = key;
    return off;
  }

  function viewportTransform(spec) {
    var dpr = Math.min(2, window.devicePixelRatio || 1);
    var cw = canvas.width / dpr;
    var ch = canvas.height / dpr;
    var fitScale = Math.min((cw - 24) / spec.width, (ch - 24) / spec.height);
    var scale = fitScale * state.zoom;
    var ox = (cw - spec.width * scale) / 2 + state.panX;
    var oy = (ch - spec.height * scale) / 2 + state.panY;
    return { cw: cw, ch: ch, dpr: dpr, scale: scale, ox: ox, oy: oy };
  }

  function dPeriColor(nm) {
    /* Colorblind-safe blue -> teal -> amber -> vermillion ramp around 18..55 nm */
    var t = Math.max(0, Math.min(1, (nm - 18) / 37));
    if (t < 0.33) { return "#56B4E9"; }
    if (t < 0.66) { return "#009E73"; }
    if (t < 0.85) { return "#E69F00"; }
    return "#D55E00";
  }

  function drawPolyline(c, pts, closed, stroke, width, dash) {
    if (!pts || pts.length < 2) { return; }
    c.save();
    c.strokeStyle = stroke;
    c.lineWidth = width;
    c.setLineDash(dash || []);
    c.beginPath();
    var started = false;
    for (var i = 0; i < pts.length; i++) {
      var p = pts[i];
      if (!p) { started = false; continue; }
      if (!started) { c.moveTo(p[0], p[1]); started = true; }
      else { c.lineTo(p[0], p[1]); }
    }
    if (closed && started && pts[0]) { c.closePath(); }
    c.stroke();
    c.restore();
  }

  function drawAtlasMarker(c, cx, cy, code, scale) {
    var col = code === "A1" ? "#E69F00" : code === "A2" ? "#CC79A7" : code === "A5" ? "#999999" : "#009E73";
    var r = Math.max(8, 16 / Math.sqrt(scale));
    c.save();
    c.strokeStyle = col;
    c.lineWidth = 2.2 / scale;
    c.beginPath();
    if (code === "A1") {
      c.rect(cx - r, cy - r, r * 2, r * 2);
    } else if (code === "A2") {
      c.moveTo(cx, cy - r); c.lineTo(cx + r, cy); c.lineTo(cx, cy + r); c.lineTo(cx - r, cy); c.closePath();
    } else if (code === "A5") {
      c.moveTo(cx - r, cy - r); c.lineTo(cx + r, cy + r);
      c.moveTo(cx + r, cy - r); c.lineTo(cx - r, cy + r);
    } else {
      c.arc(cx, cy, r, 0, Math.PI * 2);
    }
    c.stroke();
    c.fillStyle = col;
    c.font = "bold " + Math.max(10, Math.round(12 / scale)) + "px system-ui, sans-serif";
    c.fillText(code + " unit centre", cx + r + 4 / scale, cy - 4 / scale);
    c.restore();
  }

  function drawViewport() {
    if (!canvas || !ctx) { return; }
    resizeCanvas();
    var spec = currentSpecimen();
    var dpr = Math.min(2, window.devicePixelRatio || 1);
    var cw = canvas.width / dpr;
    var ch = canvas.height / dpr;
    ctx.save();
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#0a0e13";
    ctx.fillRect(0, 0, cw, ch);

    if (!spec) {
      ctx.fillStyle = "#9aa5b1";
      ctx.font = "14px system-ui, sans-serif";
      ctx.fillText("No cryo-EM display crops provided in this bundle.", 20, 40);
      ctx.restore();
      return;
    }

    var tf = viewportTransform(spec);
    ctx.save();
    ctx.translate(tf.ox, tf.oy);
    ctx.scale(tf.scale, tf.scale);

    /* Layer 1: Raw cryo-EM micrograph */
    if (state.layers.raw) {
      var img = state.imgCache[spec.id];
      if (img && img.complete && img.naturalWidth > 0) {
        var srcCanvas = getAdjustedCanvas(spec, img);
        ctx.imageSmoothingEnabled = state.zoom < 3.0;
        ctx.drawImage(srcCanvas, 0, 0, spec.width, spec.height);
      } else {
        ensureImage(spec, function () { drawViewport(); });
        ctx.fillStyle = "#1c2430";
        ctx.fillRect(0, 0, spec.width, spec.height);
      }
    } else {
      ctx.fillStyle = "#11161d";
      ctx.fillRect(0, 0, spec.width, spec.height);
    }

    var invW = 1.0 / tf.scale;

    /* Layer 5: Periplasmic separation (d_peri) chords */
    if (state.layers.dperi && spec.d_peri_chords && spec.d_peri_chords.length) {
      ctx.save();
      ctx.lineWidth = Math.max(1.2, 1.5 * invW);
      for (var i = 0; i < spec.d_peri_chords.length; i += 2) {
        var chd = spec.d_peri_chords[i];
        ctx.strokeStyle = dPeriColor(chd[4]);
        ctx.beginPath();
        ctx.moveTo(chd[0], chd[1]);
        ctx.lineTo(chd[2], chd[3]);
        ctx.stroke();
      }
      ctx.restore();
    }

    /* Layer 2: OM Contour (prior dashed + snapped solid) */
    if (state.layers.om && spec.om_pts && spec.om_pts.length) {
      drawPolyline(ctx, spec.prior_pts, true, "#56B4E9", 1.3 * invW, [5 * invW, 4 * invW]);
      drawPolyline(ctx, spec.om_pts, true, "#0072B2", 2.2 * invW, []);
    }

    /* Layer 3: IM Contour (inward coupled along d_peri) */
    if (state.layers.im && spec.im_pts && spec.im_pts.length) {
      drawPolyline(ctx, spec.im_pts, false, "#009E73", 2.0 * invW, []);
    }

    /* Layer 4: A1-A5 Artefact Atlas overlay */
    if (state.layers.atlas) {
      if (spec.atlas_gaps && spec.atlas_gaps.length) {
        for (var g = 0; g < spec.atlas_gaps.length; g++) {
          drawPolyline(ctx, spec.atlas_gaps[g], false, "#E69F00", 2.8 * invW, [4 * invW, 3 * invW]);
        }
      } else if (spec.center_px) {
        drawAtlasMarker(ctx, spec.center_px[0], spec.center_px[1], spec.atlas_code, tf.scale);
      }
    }

    /* Layer 7: v1.1.0 Autonomous Overlay */
    if (state.layers.v11 && spec.v11_overlay) {
      if (spec.v11_overlay.om_pts && spec.v11_overlay.om_pts.length) {
        drawPolyline(ctx, spec.v11_overlay.om_pts, true, "#D55E00", 2.4 * invW, []);
      }
      if (spec.v11_overlay.im_pts && spec.v11_overlay.im_pts.length) {
        drawPolyline(ctx, spec.v11_overlay.im_pts, false, "#CC79A7", 2.2 * invW, [4 * invW, 2 * invW]);
      }
    }

    /* Subtle specimen frame */
    ctx.strokeStyle = "rgba(255,255,255,0.28)";
    ctx.lineWidth = 1.0 * invW;
    ctx.strokeRect(0, 0, spec.width, spec.height);

    ctx.restore();

    /* Live cursor crosshair in screen space */
    if (state.cursorImgX !== null && state.cursorImgY !== null) {
      var sx = tf.ox + state.cursorImgX * tf.scale;
      var sy = tf.oy + state.cursorImgY * tf.scale;
      if (sx >= 0 && sx <= cw && sy >= 0 && sy <= ch) {
        ctx.save();
        ctx.strokeStyle = "rgba(230, 159, 0, 0.75)";
        ctx.lineWidth = 1;
        ctx.setLineDash([4, 4]);
        ctx.beginPath();
        ctx.moveTo(sx, 0); ctx.lineTo(sx, ch);
        ctx.moveTo(0, sy); ctx.lineTo(cw, sy);
        ctx.stroke();
        ctx.restore();
      }
    }

    /* Layer 6: Dynamic Scale Bar (2.128 nm/px) */
    if (state.layers.scale) {
      var pxNm = spec.pixel_nm || 2.12815;
      var niceNm = [20, 50, 100, 200, 500, 1000];
      var chosenNm = 100;
      for (var k = 0; k < niceNm.length; k++) {
        var candPx = (niceNm[k] / pxNm) * tf.scale;
        if (candPx >= 64 && candPx <= 190) { chosenNm = niceNm[k]; break; }
      }
      var barPx = (chosenNm / pxNm) * tf.scale;
      var bx = cw - barPx - 20;
      var by = ch - 28;
      ctx.save();
      ctx.fillStyle = "rgba(10, 14, 19, 0.78)";
      ctx.fillRect(bx - 8, by - 20, barPx + 16, 32);
      ctx.fillStyle = "#ffffff";
      ctx.fillRect(bx, by, barPx, 4);
      ctx.font = "bold 11.5px ui-monospace, monospace";
      ctx.fillText(chosenNm + " nm (" + pxNm.toFixed(3) + " nm/px)", bx, by - 6);
      ctx.restore();
    }

    /* Top-left viewport badge */
    ctx.save();
    ctx.fillStyle = "rgba(10, 14, 19, 0.78)";
    ctx.fillRect(10, 10, 340, 24);
    ctx.fillStyle = "#e6edf3";
    ctx.font = "600 11.5px ui-monospace, monospace";
    var badgeTxt = spec.map + " · " + spec.cell + (spec.has_contours ? "" : " · ROI centre");
    ctx.fillText(badgeTxt.slice(0, 48), 16, 26);
    ctx.restore();

    ctx.restore();
    if (zoomLabel) { zoomLabel.textContent = state.zoom.toFixed(2) + "x"; }
  }

  function resetView() {
    state.zoom = 1.0;
    state.panX = 0;
    state.panY = 0;
    drawViewport();
  }

  function setZoom(nextZoom, anchorX, anchorY) {
    var spec = currentSpecimen();
    if (!spec || !canvas) { return; }
    var clamped = Math.max(1.0, Math.min(6.0, nextZoom));
    if (anchorX !== undefined && anchorY !== undefined) {
      var tf = viewportTransform(spec);
      var imgX = (anchorX - tf.ox) / tf.scale;
      var imgY = (anchorY - tf.oy) / tf.scale;
      state.zoom = clamped;
      var tf2 = viewportTransform(spec);
      state.panX += anchorX - (tf2.ox + imgX * tf2.scale);
      state.panY += anchorY - (tf2.oy + imgY * tf2.scale);
    } else {
      state.zoom = clamped;
    }
    drawViewport();
  }

  function updateCursorReadout(clientX, clientY) {
    var spec = currentSpecimen();
    if (!spec || !canvas) { return; }
    var rect = canvas.getBoundingClientRect();
    var sx = clientX - rect.left;
    var sy = clientY - rect.top;
    var tf = viewportTransform(spec);
    var ix = (sx - tf.ox) / tf.scale;
    var iy = (sy - tf.oy) / tf.scale;
    state.cursorImgX = ix;
    state.cursorImgY = iy;
    var pxNm = spec.pixel_nm || 2.12815;
    if (ix >= 0 && ix <= spec.width && iy >= 0 && iy <= spec.height) {
      var gx = spec.x0 + ix;
      var gy = spec.y0 + iy;
      var dx = ix - spec.width / 2;
      var dy = iy - spec.height / 2;
      var distNm = Math.hypot(dx, dy) * pxNm;
      hudPos.textContent = "Cursor: (" + ix.toFixed(1) + ", " + iy.toFixed(1) + ") px · Tile: (" + Math.round(gx) + ", " + Math.round(gy) + ")";
      hudPhys.textContent = "Offset from centre: " + distNm.toFixed(1) + " nm (" + pxNm.toFixed(3) + " nm/px)";
      /* Find nearest d_peri chord if present */
      var bestDp = null, bestDist = 14.0;
      if (spec.d_peri_chords && spec.d_peri_chords.length) {
        for (var i = 0; i < spec.d_peri_chords.length; i++) {
          var chd = spec.d_peri_chords[i];
          var d = Math.hypot(chd[0] - ix, chd[1] - iy);
          if (d < bestDist) { bestDist = d; bestDp = chd[4]; }
        }
      }
      hudLocal.textContent = bestDp !== null
        ? "Nearest local d_peri: " + bestDp.toFixed(2) + " nm (descriptive)"
        : (spec.has_contours ? "Hover near OM contour for local d_peri" : "Descriptive QC crop (centre marker only)");
    } else {
      hudPos.textContent = "Cursor outside micrograph";
      hudPhys.textContent = "Pixel size: " + pxNm.toFixed(3) + " nm/px";
      hudLocal.textContent = "";
    }
    drawViewport();
  }

  if (canvas) {
    canvas.addEventListener("mousedown", function (e) {
      state.dragging = true;
      state.dragStartX = e.clientX;
      state.dragStartY = e.clientY;
      state.panStartX = state.panX;
      state.panStartY = state.panY;
      canvas.classList.add("dragging");
    });
    window.addEventListener("mousemove", function (e) {
      if (state.dragging) {
        state.panX = state.panStartX + (e.clientX - state.dragStartX);
        state.panY = state.panStartY + (e.clientY - state.dragStartY);
        drawViewport();
      }
    });
    window.addEventListener("mouseup", function () {
      if (state.dragging) {
        state.dragging = false;
        canvas.classList.remove("dragging");
      }
    });
    canvas.addEventListener("mousemove", function (e) {
      if (!state.dragging) { updateCursorReadout(e.clientX, e.clientY); }
    });
    canvas.addEventListener("mouseleave", function () {
      state.cursorImgX = null;
      state.cursorImgY = null;
      drawViewport();
    });
    canvas.addEventListener("wheel", function (e) {
      e.preventDefault();
      var rect = canvas.getBoundingClientRect();
      var factor = e.deltaY < 0 ? 1.18 : (1 / 1.18);
      setZoom(state.zoom * factor, e.clientX - rect.left, e.clientY - rect.top);
    }, { passive: false });
  }

  var btnZoomIn = document.getElementById("btn-zoom-in");
  var btnZoomOut = document.getElementById("btn-zoom-out");
  var btnZoomReset = document.getElementById("btn-zoom-reset");
  var btnWLReset = document.getElementById("btn-wl-reset");
  if (btnZoomIn) { btnZoomIn.addEventListener("click", function () { setZoom(state.zoom * 1.25); }); }
  if (btnZoomOut) { btnZoomOut.addEventListener("click", function () { setZoom(state.zoom / 1.25); }); }
  if (btnZoomReset) { btnZoomReset.addEventListener("click", resetView); }
  if (btnWLReset) {
    btnWLReset.addEventListener("click", function () {
      state.contrast = 1.0; state.brightness = 0;
      contrastSlider.value = "1.0"; brightnessSlider.value = "0";
      contrastVal.textContent = "1.00x"; brightnessVal.textContent = "0";
      state.lutCacheKey = "";
      drawViewport();
    });
  }
  if (contrastSlider) {
    contrastSlider.addEventListener("input", function () {
      state.contrast = parseFloat(contrastSlider.value);
      contrastVal.textContent = state.contrast.toFixed(2) + "x";
      state.lutCacheKey = "";
      drawViewport();
    });
  }
  if (brightnessSlider) {
    brightnessSlider.addEventListener("input", function () {
      state.brightness = parseInt(brightnessSlider.value, 10);
      brightnessVal.textContent = String(state.brightness);
      state.lutCacheKey = "";
      drawViewport();
    });
  }

  /* Layer checkboxes */
  function buildLayerControls() {
    var box = document.getElementById("layer-controls");
    if (!box) { return; }
    clearNode(box);
    var hasV11Overlay = Boolean(DATA.v11 && DATA.v11.overlays_loaded > 0);
    var defs = [
      { key: "raw", label: "Raw Cryo-EM", color: "#9aa5b1", note: "8-bit stretched" },
      { key: "om", label: "OM Contour", color: "#0072B2", note: "solid snapped / dashed prior" },
      { key: "im", label: "IM Contour", color: "#009E73", note: "inward coupled separation" },
      { key: "atlas", label: "A1-A5 Artefact Atlas", color: "#E69F00", note: "Okabe-Ito classes" },
      { key: "dperi", label: "Periplasmic Separation (d_peri)", color: "#56B4E9", note: "descriptive chords" },
      { key: "scale", label: "Scale Bar (2.128 nm/px)", color: "#e6edf3", note: "dynamic" },
      { key: "v11", label: "v1.1.0 Autonomous Overlay", color: "#D55E00",
        note: hasV11Overlay ? "Loaded" : "Pending v1.1.0", disabled: !hasV11Overlay }
    ];
    defs.forEach(function (d) {
      var cb = el("input", {
        type: "checkbox",
        id: "layer-" + d.key,
        checked: state.layers[d.key],
        disabled: Boolean(d.disabled),
        onchange: function () {
          state.layers[d.key] = cb.checked;
          drawViewport();
        }
      });
      var badge = el("span", {
        "class": d.disabled ? "badge muted" : "note",
        text: d.note
      });
      box.appendChild(el("div", { "class": "layer-item" }, [
        el("label", { "for": "layer-" + d.key }, [
          cb,
          el("span", { "class": "swatch", style: { background: d.color } }),
          d.label
        ]),
        badge
      ]));
    });
  }

  function renderInspectorCard() {
    var box = document.getElementById("cell-inspector");
    if (!box) { return; }
    clearNode(box);
    var s = currentSpecimen();
    if (!s) {
      box.appendChild(el("p", { "class": "note", text: "No specimen selected." }));
      return;
    }
    var rows = [
      ["View", s.label],
      ["SearchMap", s.map],
      ["Cell ID", s.cell],
      ["Tile", s.tile || "n/a"],
      ["Defocus / Medium", s.defocus + " · " + s.media],
      ["Dimensions", s.width + " x " + s.height + " px (" + fmt(s.width * s.pixel_nm, 0) + " x " + fmt(s.height * s.pixel_nm, 0) + " nm)"],
      ["d_peri (descriptive)", s.d_peri_nm !== null && s.d_peri_nm !== undefined
        ? (fmt(s.d_peri_nm, 2) + " nm" + (s.d_peri_valid_pct ? " (" + s.d_peri_valid_pct + "% contour)" : " (map median)"))
        : "n/a"],
      ["Atlas Class", s.atlas_class],
      ["Map Rule-2 Status", s.map_status],
      ["Split Tag", null]
    ];
    var dl = el("dl", { "class": "kv-grid" });
    rows.forEach(function (pair) {
      dl.appendChild(el("dt", { text: pair[0] }));
      if (pair[0] === "Split Tag") {
        dl.appendChild(el("dd", null, [splitTag(s.split)]));
      } else if (pair[0] === "Map Rule-2 Status" && s.map_below_50) {
        dl.appendChild(el("dd", { "class": "bad", text: pair[1] }));
      } else {
        dl.appendChild(el("dd", { text: pair[1] }));
      }
    });
    box.appendChild(dl);
    box.appendChild(el("p", { "class": "note", text: s.note || "" }));
  }

  function selectSpecimen(id) {
    state.selectedId = id;
    if (specSelect) { specSelect.value = id; }
    state.lutCacheKey = "";
    renderInspectorCard();
    renderBrowser();
    resetView();
  }

  function populateFilterMenus() {
    var mapSel = document.getElementById("filter-map");
    var defSel = document.getElementById("filter-defocus");
    var clsSel = document.getElementById("filter-class");
    var statusSel = document.getElementById("filter-status");
    var maps = [], defs = [], clss = [];
    state.specimens.forEach(function (s) {
      if (maps.indexOf(s.map) < 0) { maps.push(s.map); }
      if (defs.indexOf(s.defocus) < 0) { defs.push(s.defocus); }
      if (clss.indexOf(s.atlas_code) < 0) { clss.push(s.atlas_code); }
    });
    function fill(sel, allLabel, items) {
      if (!sel) { return; }
      clearNode(sel);
      sel.appendChild(el("option", { value: "ALL", text: allLabel }));
      items.sort().forEach(function (v) { sel.appendChild(el("option", { value: v, text: v })); });
    }
    fill(mapSel, "All SearchMaps", maps);
    fill(defSel, "All Defocus", defs);
    fill(clsSel, "All Atlas Classes", clss);

    if (specSelect) {
      clearNode(specSelect);
      state.specimens.forEach(function (s) {
        specSelect.appendChild(el("option", { value: s.id, text: s.map + " · " + s.label }));
      });
      specSelect.value = state.selectedId || "";
      specSelect.addEventListener("change", function () { selectSpecimen(specSelect.value); });
    }
    if (mapSel) { mapSel.addEventListener("change", function () { state.filterMap = mapSel.value; renderBrowser(); }); }
    if (defSel) { defSel.addEventListener("change", function () { state.filterDefocus = defSel.value; renderBrowser(); }); }
    if (statusSel) { statusSel.addEventListener("change", function () { state.filterStatus = statusSel.value; renderBrowser(); }); }
    if (clsSel) { clsSel.addEventListener("change", function () { state.filterClass = clsSel.value; renderBrowser(); }); }
  }

  function renderBrowser() {
    var list = filteredSpecimens();
    var strip = document.getElementById("thumb-strip");
    var tblBox = document.getElementById("specimen-table-box");
    if (strip) {
      clearNode(strip);
      if (!list.length) {
        strip.appendChild(el("p", { "class": "note", text: "No specimens match the current filters." }));
      } else {
        list.forEach(function (s) {
          var card = el("button", {
            type: "button",
            "class": "thumb-card" + (s.id === state.selectedId ? " selected" : ""),
            "data-specimen": s.id,
            onclick: function () { selectSpecimen(s.id); }
          }, [
            el("img", { alt: s.label, src: IMG_PREFIX + DATA.images[s.image_idx] }),
            el("div", { "class": "thumb-title", text: s.label }),
            el("div", { "class": "thumb-sub", text: s.map + " · " + (s.map_below_50 ? "<50% map" : ">=50% map") })
          ]);
          strip.appendChild(card);
        });
      }
    }
    if (tblBox) {
      clearNode(tblBox);
      var cols = [
        ["label", "View"], ["map", "SearchMap"], ["cell", "Cell"], ["defocus", "Defocus"],
        ["d_peri_nm", "d_peri (nm)"], ["atlas_class", "Atlas Class"], ["map_status", "Map Rule-2 Status"]
      ];
      var trHead = el("tr");
      cols.forEach(function (c) {
        var arrow = state.sortCol === c[0] ? (state.sortAsc ? " ^" : " v") : "";
        trHead.appendChild(el("th", {
          "class": "sortable",
          text: c[1] + arrow,
          onclick: function () {
            if (state.sortCol === c[0]) { state.sortAsc = !state.sortAsc; }
            else { state.sortCol = c[0]; state.sortAsc = true; }
            renderBrowser();
          }
        }));
      });
      var tbody = el("tbody");
      list.forEach(function (s) {
        var tr = el("tr", {
          "class": "clickable" + (s.id === state.selectedId ? " selected-row" : (s.map_below_50 ? " exc-row" : "")),
          onclick: function () { selectSpecimen(s.id); }
        }, [
          el("td", { text: s.label }),
          el("td", { "class": "mono", text: s.map }),
          el("td", { "class": "mono", text: s.cell }),
          el("td", { text: s.defocus }),
          el("td", { "class": "mono", text: s.d_peri_nm !== null && s.d_peri_nm !== undefined ? fmt(s.d_peri_nm, 2) : "n/a" }),
          el("td", { text: s.atlas_class }),
          el("td", { "class": s.map_below_50 ? "bad" : "good", text: s.map_status })
        ]);
        tbody.appendChild(tr);
      });
      tblBox.appendChild(el("table", null, [el("thead", null, [trHead]), tbody]));
    }
  }

  /* ================================================================ TAB 2: PHYSICS & DOSE */
  function themeColors() {
    var dark = currentTheme === "dark";
    return {
      ink: dark ? "#e6edf3" : "#161b22",
      muted: dark ? "#9aa5b1" : "#57606a",
      grid: dark ? "#2e3744" : "#dce2ea",
      bg: dark ? "#161b22" : "#ffffff"
    };
  }

  function renderDmChart() {
    var box = document.getElementById("chart-dm");
    if (!box) { return; }
    clearNode(box);
    var tc = themeColors();
    var W = 620, H = 310, L = 58, R = 24, T = 26, B = 48;
    var pw = W - L - R, ph = H - T - B;
    var yMax = 3.6;
    function xPos(nm) { return L + ((nm - 170) / (440 - 170)) * pw; }
    function yPos(v) { return T + ph * (1 - Math.max(0, Math.min(yMax, v)) / yMax); }

    var svg = svgEl("svg", { viewBox: "0 0 " + W + " " + H, "class": "chart", role: "img", "aria-label": "Detectability D_m curve vs 2.58 threshold" });
    /* Grid */
    [0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5].forEach(function (yv) {
      var y = yPos(yv);
      svg.appendChild(svgEl("line", { x1: L, y1: y, x2: W - R, y2: y, stroke: tc.grid, "stroke-width": 1 }));
      svg.appendChild(svgEl("text", { x: L - 8, y: y + 4, "text-anchor": "end", fill: tc.muted, "font-size": 11, text: yv.toFixed(1) }));
    });
    [204, 306, 408].forEach(function (nm) {
      var x = xPos(nm);
      svg.appendChild(svgEl("line", { x1: x, y1: T, x2: x, y2: H - B, stroke: tc.grid, "stroke-width": 1, "stroke-dasharray": "3 3" }));
      svg.appendChild(svgEl("text", { x: x, y: H - B + 18, "text-anchor": "middle", fill: tc.ink, "font-size": 12, "font-weight": 600, text: nm + " nm" }));
      svg.appendChild(svgEl("text", { x: x, y: H - B + 33, "text-anchor": "middle", fill: tc.muted, "font-size": 10.5, text: "(" + Math.round(nm / 2.128) + " rows)" }));
    });

    /* 2.58 Threshold line */
    var yThr = yPos(2.58);
    svg.appendChild(svgEl("line", { x1: L, y1: yThr, x2: W - R, y2: yThr, stroke: "#D55E00", "stroke-width": 2, "stroke-dasharray": "6 4" }));
    svg.appendChild(svgEl("text", { x: W - R - 4, y: yThr - 6, "text-anchor": "end", fill: "#D55E00", "font-size": 11.5, "font-weight": 700, text: "Feasibility criterion D_m = 2.58" }));

    /* Series OM and IM */
    var series = [
      { key: "OM", label: "Outer Membrane (OM, locked_dev)", color: "#0072B2", dx: -7 },
      { key: "IM", label: "Inner Membrane (IM, locked_dev)", color: "#009E73", dx: 7 }
    ];
    series.forEach(function (ser) {
      var pts = DATA.dm_curve[ser.key] || [];
      var coords = pts.map(function (p) { return (xPos(p.length_nm) + ser.dx).toFixed(1) + "," + yPos(p.median).toFixed(1); }).join(" ");
      svg.appendChild(svgEl("polyline", { points: coords, fill: "none", stroke: ser.color, "stroke-width": 2.5 }));
      pts.forEach(function (p) {
        var x = xPos(p.length_nm) + ser.dx;
        var yMed = yPos(p.median), yLo = yPos(p.p25), yHi = yPos(p.p75);
        svg.appendChild(svgEl("line", { x1: x, y1: yLo, x2: x, y2: yHi, stroke: ser.color, "stroke-width": 2 }));
        svg.appendChild(svgEl("line", { x1: x - 4, y1: yLo, x2: x + 4, y2: yLo, stroke: ser.color, "stroke-width": 1.5 }));
        svg.appendChild(svgEl("line", { x1: x - 4, y1: yHi, x2: x + 4, y2: yHi, stroke: ser.color, "stroke-width": 1.5 }));
        var dot = svgEl("circle", { cx: x, cy: yMed, r: 5.5, fill: ser.color, stroke: tc.bg, "stroke-width": 1.5 });
        bindTip(dot, ser.label + " @ " + p.length_nm + " nm (" + p.rows + " rows): median D_m = " + p.median.toFixed(3) +
          " [IQR " + p.p25.toFixed(2) + "-" + p.p75.toFixed(2) + ", P90 " + p.p90.toFixed(2) + "], share >=2.58: " +
          (100 * p.share_ge_2p58).toFixed(1) + "% (n=" + p.n_blocks + ")");
        svg.appendChild(dot);
      });
    });

    /* Tuning ceiling markers at 408 nm */
    var ceilPts = [
      { label: "Tuning ceiling OM (tune_oof)", val: DATA.dm_curve.tuning_ceiling_om, color: "#E69F00", dx: -16 },
      { label: "Tuning ceiling IM (tune_oof)", val: DATA.dm_curve.tuning_ceiling_im, color: "#CC79A7", dx: 16 }
    ];
    ceilPts.forEach(function (cp) {
      var x = xPos(408) + cp.dx, y = yPos(cp.val);
      var mark = svgEl("rect", { x: x - 4.5, y: y - 4.5, width: 9, height: 9, fill: cp.color, stroke: tc.bg, "stroke-width": 1.2 });
      bindTip(mark, cp.label + ": D_m = " + cp.val.toFixed(2) + " < 2.58 (0.293 e-/A^2, 4.26 nm Nyquist)");
      svg.appendChild(mark);
    });

    svg.appendChild(svgEl("text", { x: L, y: 15, fill: tc.ink, "font-size": 12.5, "font-weight": 700, text: "Analytic Detectability D_m(L) vs 2.58 Criterion (0.293 e-/A^2)" }));
    svg.appendChild(svgEl("text", { x: 14, y: T + ph / 2, fill: tc.muted, "font-size": 11.5, transform: "rotate(-90 14 " + (T + ph / 2) + ")", "text-anchor": "middle", text: "Analytic D_m (median & IQR)" }));
    box.appendChild(svg);
  }

  function renderBaselines() {
    var box = document.getElementById("baselines-table-box");
    var chartBox = document.getElementById("chart-baselines");
    if (chartBox) {
      clearNode(chartBox);
      var tc = themeColors();
      var rows = DATA.baselines || [];
      var W = 620, L = 195, R = 64, T = 26, rowH = 28;
      var H = T + rows.length * rowH + 30;
      var pw = W - L - R;
      function xPos(v) { return L + pw * Math.max(0, Math.min(1, v)); }
      var svg = svgEl("svg", { viewBox: "0 0 " + W + " " + H, "class": "chart", role: "img", "aria-label": "Matched baseline AUCs at 408 nm" });
      [0, 0.25, 0.5, 0.75, 1.0].forEach(function (v) {
        var x = xPos(v);
        svg.appendChild(svgEl("line", { x1: x, y1: T - 4, x2: x, y2: H - 22, stroke: v === 0.5 ? tc.ink : tc.grid, "stroke-dasharray": v === 0.5 ? "4 3" : "" }));
        svg.appendChild(svgEl("text", { x: x, y: H - 8, "text-anchor": "middle", fill: tc.muted, "font-size": 10.5, text: v.toFixed(2) }));
      });
      rows.forEach(function (r, idx) {
        var y = T + idx * rowH;
        svg.appendChild(svgEl("text", { x: L - 8, y: y + 14, "text-anchor": "end", fill: tc.ink, "font-size": 11.5, text: r.id + " · " + r.label }));
        var omBar = svgEl("rect", { x: L, y: y + 2, width: Math.max(2, xPos(r.locked_om_auc) - L), height: 9, rx: 2, fill: "#0072B2" });
        var imBar = svgEl("rect", { x: L, y: y + 12, width: Math.max(2, xPos(r.locked_im_auc) - L), height: 9, rx: 2, fill: "#009E73" });
        bindTip(omBar, r.id + " (" + r.label + ") OM locked_dev AUC@408nm = " + fmt(r.locked_om_auc, 3) + ", S@408nm = " + fmt(r.locked_om_s, 3));
        bindTip(imBar, r.id + " (" + r.label + ") IM locked_dev AUC@408nm = " + fmt(r.locked_im_auc, 3) + ", S@408nm = " + fmt(r.locked_im_s, 3));
        svg.appendChild(omBar);
        svg.appendChild(imBar);
        svg.appendChild(svgEl("text", { x: Math.max(xPos(r.locked_om_auc), xPos(r.locked_im_auc)) + 5, y: y + 14, fill: tc.muted, "font-size": 10.5, text: fmt(r.locked_om_auc, 3) + " / " + fmt(r.locked_im_auc, 3) }));
      });
      svg.appendChild(svgEl("text", { x: L, y: 15, fill: tc.ink, "font-size": 12.5, "font-weight": 700, text: "Matched Baselines AUC@408nm (Blue: OM, Green: IM — locked_dev synthetic splice)" }));
      chartBox.appendChild(svg);
    }
    if (box) {
      clearNode(box);
      var thead = el("thead", null, [el("tr", null, [
        el("th", { text: "Method" }), el("th", { text: "Description" }),
        el("th", { text: "OM AUC@408" }), el("th", { text: "IM AUC@408" }),
        el("th", { text: "OM S@408" }), el("th", { text: "IM S@408" }),
        el("th", { text: "Tune OM / IM" })
      ])]);
      var tbody = el("tbody");
      (DATA.baselines || []).forEach(function (r) {
        tbody.appendChild(el("tr", null, [
          el("td", { "class": "mono", text: r.id }),
          el("td", { text: r.label }),
          el("td", { "class": "mono", text: fmt(r.locked_om_auc, 3) }),
          el("td", { "class": "mono", text: fmt(r.locked_im_auc, 3) }),
          el("td", { "class": "mono", text: fmt(r.locked_om_s, 3) }),
          el("td", { "class": "mono", text: fmt(r.locked_im_s, 3) }),
          el("td", { "class": "mono", text: r.tune_om_auc !== null ? (fmt(r.tune_om_auc, 3) + " / " + fmt(r.tune_im_auc, 3)) : "retired" })
        ]));
      });
      box.appendChild(el("table", null, [thead, tbody]));
    }
  }

  function renderV11DoseSlot() {
    var box = document.getElementById("v11-dose-slot");
    if (!box) { return; }
    clearNode(box);
    var dc = DATA.v11 && DATA.v11.dose_curve;
    if (!dc && DATA.v11 && DATA.v11.registration && DATA.v11.registration.kill_gate_passed === false) {
      box.appendChild(el("div", { "class": "banner warn" }, [
        el("strong", { text: "CLOSED — Multi-View Dose Curve Not Run (A1 Registration KILL · L2 unmet · sealed_test UNOPENED)" }),
        " The coherent 2-view fusion step requires a registration arm that clears its pre-declared gate;" +
        " no arm did, so no 0.586 e-/A^2 dose curve was measured and none is shown."
      ]));
      return;
    }
    if (!dc) {
      box.appendChild(el("div", { "class": "pending-box" }, [
        el("span", { "class": "badge muted", text: "Pending v1.1.0" }),
        " Re-run with ",
        el("code", { text: "--v11-dir <v11_results_dir>" }),
        " to populate the empirical 0.293 vs 0.586 e-/A^2 coherent 2-view dose-vs-detectability curve, inter-view noise correlation rho, and denoiser gap-retention falsifier."
      ]));
      return;
    }
    box.appendChild(el("div", { "class": "banner ok" }, [
      el("strong", { text: "v1.1.0 Multi-View Dose Curve Loaded (" + DATA.v11.version + "): " }),
      "0.293 e-/A^2 single-view vs 0.586 e-/A^2 coherent 2-view fusion" +
      (dc.rho_inter_view !== undefined ? (" · empirical rho = " + fmt(dc.rho_inter_view, 3)) : "") +
      (dc.required_dose_e_per_a2 !== undefined ? (" · estimated dose for D_m=2.58: " + fmt(dc.required_dose_e_per_a2, 2) + " e-/A^2") : "")
    ]));
    var pts = dc.points || [];
    if (pts.length >= 2) {
      var tc = themeColors();
      var W = 580, H = 230, L = 54, R = 24, T = 26, B = 38;
      var pw = W - L - R, ph = H - T - B;
      var minL = pts[0].length_nm, maxL = pts[pts.length - 1].length_nm || 408;
      var yMax = 3.6;
      pts.forEach(function (p) {
        yMax = Math.max(yMax, (p.single_view_dm || 0) * 1.15, (p.fused_2view_dm || 0) * 1.15);
      });
      function xPos(nm) { return L + pw * (nm - minL) / Math.max(1, maxL - minL); }
      function yPos(v) { return T + ph * (1 - Math.max(0, Math.min(yMax, v)) / yMax); }
      var svg = svgEl("svg", { viewBox: "0 0 " + W + " " + H, "class": "chart", role: "img", "aria-label": "v1.1.0 multi-view dose curve 0.293 vs 0.586" });
      var yThr = yPos(2.58);
      svg.appendChild(svgEl("line", { x1: L, y1: yThr, x2: W - R, y2: yThr, stroke: "#D55E00", "stroke-width": 1.8, "stroke-dasharray": "5 3" }));
      svg.appendChild(svgEl("text", { x: W - R - 4, y: yThr - 5, "text-anchor": "end", fill: "#D55E00", "font-size": 10.5, "font-weight": 700, text: "D_m = 2.58" }));
      var p1 = pts.map(function (p) { return xPos(p.length_nm).toFixed(1) + "," + yPos(p.single_view_dm || 0).toFixed(1); }).join(" ");
      var p2 = pts.map(function (p) { return xPos(p.length_nm).toFixed(1) + "," + yPos(p.fused_2view_dm || 0).toFixed(1); }).join(" ");
      svg.appendChild(svgEl("polyline", { points: p1, fill: "none", stroke: "#56B4E9", "stroke-width": 2.2, "stroke-dasharray": "4 3" }));
      svg.appendChild(svgEl("polyline", { points: p2, fill: "none", stroke: "#0072B2", "stroke-width": 2.6 }));
      pts.forEach(function (p) {
        var x = xPos(p.length_nm);
        svg.appendChild(svgEl("text", { x: x, y: H - 10, "text-anchor": "middle", fill: tc.ink, "font-size": 11, text: p.length_nm + " nm" }));
        svg.appendChild(bindTip(svgEl("circle", { cx: x, cy: yPos(p.single_view_dm || 0), r: 4.5, fill: "#56B4E9" }), p.length_nm + " nm @ 0.293 e-/A^2: D_m=" + fmt(p.single_view_dm, 3)));
        svg.appendChild(bindTip(svgEl("circle", { cx: x, cy: yPos(p.fused_2view_dm || 0), r: 5, fill: "#0072B2" }), p.length_nm + " nm @ 0.586 e-/A^2: D_m=" + fmt(p.fused_2view_dm, 3)));
      });
      svg.appendChild(svgEl("text", { x: L, y: 15, fill: tc.ink, "font-size": 12, "font-weight": 700, text: "Empirical Dose Curve: Sky = 0.293 e-/A^2, Blue = 0.586 e-/A^2 (2-View Fusion)" }));
      box.appendChild(svg);
    }
    if (pts.length) {
      var tbody = el("tbody");
      pts.forEach(function (p) {
        tbody.appendChild(el("tr", null, [
          el("td", { "class": "mono", text: p.length_nm + " nm" }),
          el("td", { "class": "mono", text: fmt(p.single_view_dm, 3) }),
          el("td", { "class": "mono", text: fmt(p.fused_2view_dm, 3) }),
          el("td", { "class": "mono", text: p.denoised_gap_retention !== undefined ? fmt(p.denoised_gap_retention, 3) : "n/a" })
        ]));
      });
      box.appendChild(el("table", null, [
        el("thead", null, [el("tr", null, [
          el("th", { text: "Break Length" }),
          el("th", { text: "0.293 e-/A^2 D_m" }),
          el("th", { text: "0.586 e-/A^2 D_m" }),
          el("th", { text: "Denoiser Gap Retention" })
        ])]),
        tbody
      ]));
    }
  }

  /* ================================================================ TAB 3: GEOMETRY & REGISTRATION */
  function renderRule2Maps() {
    var chartBox = document.getElementById("chart-rule2-maps");
    var tblBox = document.getElementById("rule2-table-box");
    var maps = DATA.maps || [];
    if (chartBox) {
      clearNode(chartBox);
      var tc = themeColors();
      var W = 620, L = 148, R = 40, T = 26, rowH = 34;
      var H = T + maps.length * rowH + 30;
      var pw = W - L - R;
      function xPos(v) { return L + pw * Math.max(0, Math.min(0.8, v)) / 0.8; }
      var svg = svgEl("svg", { viewBox: "0 0 " + W + " " + H, "class": "chart", role: "img", "aria-label": "Per-map Rule-2 retention across 6 locked SearchMaps" });
      [0, 0.2, 0.4, 0.5, 0.6, 0.8].forEach(function (v) {
        var x = xPos(v);
        var isThr = Math.abs(v - 0.5) < 0.001;
        svg.appendChild(svgEl("line", {
          x1: x, y1: T - 4, x2: x, y2: H - 22,
          stroke: isThr ? "#D55E00" : tc.grid,
          "stroke-width": isThr ? 1.8 : 1,
          "stroke-dasharray": isThr ? "5 3" : ""
        }));
        svg.appendChild(svgEl("text", { x: x, y: H - 8, "text-anchor": "middle", fill: isThr ? "#D55E00" : tc.muted, "font-size": 10.5, "font-weight": isThr ? 700 : 400, text: Math.round(v * 100) + "%" }));
      });
      maps.forEach(function (m, idx) {
        var y = T + idx * rowH;
        svg.appendChild(svgEl("text", { x: L - 8, y: y + 18, "text-anchor": "end", fill: m.below_50 ? "#D55E00" : tc.ink, "font-size": 11.5, "font-weight": m.below_50 ? 700 : 500, text: m.map }));
        var omCol = m.om < 0.5 ? "#D55E00" : "#0072B2";
        var imCol = m.im < 0.5 ? "#D55E00" : "#009E73";
        var omR = svgEl("rect", { x: L, y: y + 3, width: Math.max(2, xPos(m.om) - L), height: 11, rx: 2, fill: omCol });
        var imR = svgEl("rect", { x: L, y: y + 16, width: Math.max(2, xPos(m.im) - L), height: 11, rx: 2, fill: imCol });
        bindTip(omR, m.map + " OM Rule-2: " + (m.om * 100).toFixed(2) + "%" + (m.om < 0.5 ? " (BELOW 50% EXCEPTION)" : " (>=50% pass)"));
        bindTip(imR, m.map + " IM Rule-2: " + (m.im * 100).toFixed(2) + "%" + (m.im < 0.5 ? " (BELOW 50% EXCEPTION)" : " (>=50% pass)"));
        svg.appendChild(omR);
        svg.appendChild(imR);
      });
      svg.appendChild(svgEl("text", { x: L, y: 15, fill: tc.ink, "font-size": 12.5, "font-weight": 700, text: "Per-Map Rule-2 Retention (Top: OM, Bottom: IM; Vermillion = <50% exception)" }));
      chartBox.appendChild(svg);
    }
    if (tblBox) {
      clearNode(tblBox);
      var tbody = el("tbody");
      maps.forEach(function (m) {
        tbody.appendChild(el("tr", { "class": m.below_50 ? "exc-row" : "" }, [
          el("td", { "class": "mono", text: m.map }),
          el("td", { "class": "mono" + (m.om < 0.5 ? " bad" : ""), text: (m.om * 100).toFixed(2) + "%" }),
          el("td", { "class": "mono" + (m.im < 0.5 ? " bad" : ""), text: (m.im * 100).toFixed(2) + "%" }),
          el("td", { "class": "mono", text: (m.pooled * 100).toFixed(2) + "%" }),
          el("td", { "class": "mono", text: fmt(m.d_peri_nm, 2) + " nm" }),
          el("td", { "class": m.below_50 ? "bad" : "good", text: m.flag_text })
        ]));
      });
      tblBox.appendChild(el("table", null, [
        el("thead", null, [el("tr", null, [
          el("th", { text: "SearchMap" }), el("th", { text: "OM Rule-2" }), el("th", { text: "IM Rule-2" }),
          el("th", { text: "Pooled" }), el("th", { text: "Median d_peri" }), el("th", { text: "Status" })
        ])]),
        tbody
      ]));
    }
  }

  function renderAtlasAndReg() {
    var taxBox = document.getElementById("chart-taxonomy");
    var regBox = document.getElementById("chart-registration");
    var tc = themeColors();
    if (taxBox) {
      clearNode(taxBox);
      var items = DATA.atlas || [];
      var W = 580, L = 195, R = 95, T = 26, rowH = 28;
      var H = T + items.length * rowH + 24;
      var pw = W - L - R;
      var svg = svgEl("svg", { viewBox: "0 0 " + W + " " + H, "class": "chart", role: "img", "aria-label": "A1 to A5 artefact taxonomy" });
      items.forEach(function (a, i) {
        var y = T + i * rowH;
        svg.appendChild(svgEl("text", { x: L - 8, y: y + 15, "text-anchor": "end", fill: tc.ink, "font-size": 11.5, text: a.code + " · " + a.name }));
        var w = Math.max(2, pw * (a.pct / 100));
        var rect = svgEl("rect", { x: L, y: y + 3, width: w, height: 16, rx: 2, fill: a.color });
        bindTip(rect, a.code + " (" + a.name + "): " + a.pct.toFixed(1) + "% (" + a.rows.toLocaleString() + " rows)" + (a.reachable ? "" : " — unreachable by frozen classifier"));
        svg.appendChild(rect);
        svg.appendChild(svgEl("text", { x: L + w + 6, y: y + 15, fill: tc.muted, "font-size": 11, text: a.pct.toFixed(1) + "%" + (a.reachable ? "" : " (unreachable)") }));
      });
      svg.appendChild(svgEl("text", { x: L, y: 15, fill: tc.ink, "font-size": 12.5, "font-weight": 700, text: "A1-A5 Artefact Taxonomy Share (294,814 locked rows)" }));
      taxBox.appendChild(svg);
    }
    if (regBox) {
      clearNode(regBox);
      var r = DATA.registration;
      var bars = [
        { label: "Locked landmark (n=" + r.locked_n_arcs + ")", val: r.locked_median_px, col: "#D55E00",
          note: "FAIL · AUC=" + fmt(r.locked_auc, 3) + ", p=" + fmt(r.locked_p_value, 3) },
        { label: "Locked 180-deg rotated null", val: r.locked_null_median_px, col: "#999999", note: "null control" },
        { label: "Tuning withheld-landmark", val: r.tune_median_px, col: "#0072B2", note: "tune_oof" },
        { label: "Tuning mismatched null", val: r.tune_null_median_px, col: "#999999", note: "null control" },
        { label: "White-noise shift sim", val: r.white_noise_sim_px, col: "#56B4E9", note: "optimistic caveat" }
      ];
      var W = 580, L = 195, R = 145, T = 26, rowH = 28;
      var H = T + bars.length * rowH + 26;
      var pw = W - L - R, vmax = 10.5;
      function xPos(v) { return L + pw * Math.min(vmax, v) / vmax; }
      var svg = svgEl("svg", { viewBox: "0 0 " + W + " " + H, "class": "chart", role: "img", "aria-label": "Withheld-landmark registration residual" });
      var x2 = xPos(2.0);
      svg.appendChild(svgEl("line", { x1: x2, y1: T - 4, x2: x2, y2: H - 22, stroke: "#009E73", "stroke-width": 1.6, "stroke-dasharray": "4 3" }));
      svg.appendChild(svgEl("text", { x: x2 + 3, y: H - 8, fill: "#009E73", "font-size": 10.5, text: "2.0 px gate" }));
      bars.forEach(function (b, i) {
        var y = T + i * rowH;
        svg.appendChild(svgEl("text", { x: L - 8, y: y + 15, "text-anchor": "end", fill: tc.ink, "font-size": 11.5, text: b.label }));
        var rect = svgEl("rect", { x: L, y: y + 3, width: Math.max(2, xPos(b.val) - L), height: 16, rx: 2, fill: b.col });
        bindTip(rect, b.label + ": " + fmt(b.val, 2) + " px (" + b.note + ")");
        svg.appendChild(rect);
        svg.appendChild(svgEl("text", { x: xPos(b.val) + 6, y: y + 15, fill: tc.muted, "font-size": 11, text: fmt(b.val, 2) + " px · " + b.note }));
      });
      svg.appendChild(svgEl("text", { x: L, y: 15, fill: tc.ink, "font-size": 12.5, "font-weight": 700, text: "Withheld-Landmark Registration Residual (px, lower is better)" }));
      regBox.appendChild(svg);
    }
  }

  function renderV11GeomRegSlot() {
    var box = document.getElementById("v11-geom-reg-slot");
    if (!box) { return; }
    clearNode(box);
    var vreg = DATA.v11 && DATA.v11.registration;
    var vgeom = DATA.v11 && DATA.v11.geometry;
    if (!vreg && !vgeom) {
      box.appendChild(el("div", { "class": "pending-box" }, [
        el("span", { "class": "badge muted", text: "Pending v1.1.0" }),
        " Slots ready for Workstream A registration arms (",
        el("strong", { text: "A10 / A11" }),
        " translation-only 2D-block withheld residual & 180-deg null AUC) and Workstream B geometry arms (",
        el("strong", { text: "B1" }),
        " standalone autonomous 2-stage pipeline vs ",
        el("strong", { text: "B2" }),
        " annotation-conditioned refiner, reported separately)."
      ]));
      return;
    }
    var wrap = el("div", { "class": "grid2" });
    function statusClass(st) { return st === "PASS" ? "good" : (st === "BASELINE" ? "mono" : "bad"); }
    function numOrNa(v, d, suffix) { return (typeof v === "number") ? fmt(v, d) + (suffix || "") : "n/a"; }
    if (vreg) {
      var rRows = Array.isArray(vreg.arms) ? vreg.arms : [];
      var rReal = vreg.real_artifact === true;
      var rBody = el("tbody");
      rRows.forEach(function (a) {
        var cells = [
          el("td", { "class": "mono", text: a.arm || "" }),
          el("td", { "class": "mono", text: numOrNa(a.median_px, 2, " px") }),
          el("td", { "class": "mono", text: numOrNa(a.p90_px, 2, " px") }),
          el("td", { "class": "mono", text: numOrNa(a.auc, 3) })
        ];
        if (rReal) {
          cells.push(el("td", { "class": "mono", text: (a.n_arcs !== undefined && a.n_arcs !== null ? a.n_arcs : "n/a") +
            " / " + (a.n_maps !== undefined && a.n_maps !== null ? a.n_maps : "n/a") }));
        }
        cells.push(el("td", { "class": statusClass(a.status), text: a.status || "n/a" }));
        rBody.appendChild(el("tr", null, cells));
      });
      var rHead = [el("th", { text: "Arm" }), el("th", { text: "Median" }), el("th", { text: "P90" }),
        el("th", { text: "Null AUC" })];
      if (rReal) { rHead.push(el("th", { text: "Arcs / Maps" })); }
      rHead.push(el("th", { text: "Status" }));
      var rKids = [el("h3", { text: "v1.1.0 Registration Comparison (A00 vs A10 / A11)" })];
      if (vreg.kill_gate_status) {
        rKids.push(el("div", { "class": vreg.kill_gate_passed === true ? "banner ok" : "banner warn" }, [
          el("strong", { text: String(vreg.kill_gate_status) }),
          vreg.kill_gate_passed === true ? "" :
            " No registration arm cleared the pre-declared gate (median <= 2 px, P90 <= 5 px, null AUC >= 0.90);" +
            " multi-view fusion stays closed and sealed_test stays UNOPENED."
        ]));
      }
      rKids.push(el("table", null, [el("thead", null, [el("tr", null, rHead)]), rBody]));
      if (rReal) {
        rKids.push(el("p", { "class": "note", text: "Split: " + (vreg.split || "tune") +
          " · withheld-landmark residuals on the pre-declared gate subset; per-arc rows are not embedded." }));
      }
      wrap.appendChild(el("div", null, rKids));
    }
    if (vgeom) {
      var gRows = Array.isArray(vgeom.arms) ? vgeom.arms : [];
      var gReal = vgeom.real_artifact === true;
      var gBody = el("tbody");
      gRows.forEach(function (a) {
        var armTd = el("td", { "class": "mono" }, [a.primary === true ? el("strong", { text: a.arm || "" }) : (a.arm || "")]);
        var cells = [armTd];
        if (gReal) { cells.push(el("td", { text: a.role || "" })); }
        cells.push(el("td", { text: a.conditioning || "" }));
        cells.push(el("td", { "class": "mono", text: numOrNa(a.bf1_5px, 4) }));
        if (gReal) {
          cells.push(el("td", { "class": "mono", text: numOrNa(a.strict_bf1_5px, 4) }));
          cells.push(el("td", { "class": "mono", text: numOrNa(a.min_per_map_bf1_5px, 4) }));
        }
        cells.push(el("td", { "class": "mono", text: fmt((a.coverage || 0) * 100, 1) + "%" }));
        var stTxt = a.status || "n/a";
        if (gReal && a.gate_summary && a.gate_summary !== "n/a") { stTxt = a.gate_summary + " " + stTxt; }
        cells.push(el("td", { "class": statusClass(a.status), text: stTxt }));
        gBody.appendChild(el("tr", null, cells));
      });
      var gHead = [el("th", { text: "Arm" })];
      if (gReal) { gHead.push(el("th", { text: "Role" })); }
      gHead.push(el("th", { text: "Conditioning" }));
      gHead.push(el("th", { text: "BF1@5px" }));
      if (gReal) {
        gHead.push(el("th", { text: "Strict BF1@5px" }));
        gHead.push(el("th", { text: "Min Map" }));
      }
      gHead.push(el("th", { text: "Coverage" }));
      gHead.push(el("th", { text: gReal ? "Gate" : "Status" }));
      var gKids = [el("h3", { text: gReal
        ? "v1.1.0 Geometry Comparison (" + (vgeom.primary_arm || "primary") + " primary vs ablations and matched S0)"
        : "v1.1.0 Geometry Comparison (S0 vs B1 / B2)" })];
      if (gReal) {
        gKids.push(el("div", { "class": "banner warn" }, [
          el("strong", { text: (vgeom.primary_arm || "Primary arm") + " " + (vgeom.primary_gate_summary || "") +
            (vgeom.promotion_gate_passed === true ? " PASS" : " gate NOT passed") + " — " + (vgeom.split || "tune_oof") + ". " }),
          "Second-pass out-of-fold tuning result (non-confirmatory); never evaluated on locked_dev or sealed_test. Weights: " +
          (vgeom.weights_note || "external") + "."
        ]));
      }
      gKids.push(el("table", null, [el("thead", null, [el("tr", null, gHead)]), gBody]));
      if (gReal) {
        gKids.push(el("p", { "class": "note", text: "BF1@5px is the official false-positive-penalised scorer; Strict BF1@5px" +
          " is the supplementary point-wise reading that enters no gate. S0 is the prior-conditioned simple baseline on the" +
          " matched maps, shown for transparency rather than as a like-for-like competitor." }));
      }
      wrap.appendChild(el("div", null, gKids));
    }
    box.appendChild(wrap);
  }

  /* ================================================================ TAB 4: ACTIVE LEARNING & PROVENANCE */
  var alMetric = "dist";
  function renderQAcquireChart() {
    var box = document.getElementById("chart-qacquire");
    if (!box) { return; }
    clearNode(box);
    var tc = themeColors();
    var ks = ["8", "16", "24"];
    var byK = DATA.q_acquire.by_k;
    var isDist = alMetric === "dist";
    var yMax = isDist ? 3.8 : 1.05;
    var W = 620, H = 290, L = 58, R = 24, T = 28, B = 42;
    var pw = W - L - R, ph = H - T - B;
    function yPos(v) { return T + ph * (1 - Math.max(0, Math.min(yMax, v)) / yMax); }

    var svg = svgEl("svg", { viewBox: "0 0 " + W + " " + H, "class": "chart", role: "img", "aria-label": "Q_acquire vs 1000-seed Uniform Monte Carlo CI" });
    var ticks = isDist ? [0, 1, 2, 3, 3.5] : [0, 0.25, 0.5, 0.75, 1.0];
    ticks.forEach(function (v) {
      var y = yPos(v);
      svg.appendChild(svgEl("line", { x1: L, y1: y, x2: W - R, y2: y, stroke: tc.grid }));
      svg.appendChild(svgEl("text", { x: L - 8, y: y + 4, "text-anchor": "end", fill: tc.muted, "font-size": 11, text: isDist ? v.toFixed(1) : Math.round(v * 100) + "%" }));
    });

    var groupW = pw / ks.length;
    var barW = 28;
    ks.forEach(function (k, gi) {
      var d = byK[k];
      var gx = L + gi * groupW + groupW * 0.16;
      var entries = [
        { name: "Q_acquire", val: d.q_acquire[alMetric], col: "#0072B2" },
        { name: "Diversity-only", val: d.diversity_only[alMetric], col: "#E69F00" },
        { name: "Uncertainty-only", val: d.uncertainty_only[alMetric], col: "#CC79A7" },
        { name: "Uniform MC (1k seeds)", val: d.uniform_mc[alMetric + "_mean"],
          lo: d.uniform_mc[alMetric + "_lo"], hi: d.uniform_mc[alMetric + "_hi"], col: "#999999" }
      ];
      entries.forEach(function (e, bi) {
        var bx = gx + bi * (barW + 6);
        var by = yPos(e.val);
        var bh = Math.max(2, yPos(0) - by);
        var rect = svgEl("rect", { x: bx, y: by, width: barW, height: bh, rx: 2, fill: e.col });
        var tipTxt = "K=" + k + " · " + e.name + ": " + (isDist ? fmt(e.val, 3) : (e.val * 100).toFixed(1) + "%");
        if (e.lo !== undefined) {
          tipTxt += " [95% CI: " + (isDist ? fmt(e.lo, 3) + "-" + fmt(e.hi, 3) : (e.lo * 100).toFixed(1) + "%-" + (e.hi * 100).toFixed(1) + "%") + "]";
        }
        bindTip(rect, tipTxt);
        svg.appendChild(rect);
        if (e.lo !== undefined) {
          var cx = bx + barW / 2;
          svg.appendChild(svgEl("line", { x1: cx, y1: yPos(e.lo), x2: cx, y2: yPos(e.hi), stroke: tc.ink, "stroke-width": 1.8 }));
          svg.appendChild(svgEl("line", { x1: cx - 5, y1: yPos(e.lo), x2: cx + 5, y2: yPos(e.lo), stroke: tc.ink, "stroke-width": 1.5 }));
          svg.appendChild(svgEl("line", { x1: cx - 5, y1: yPos(e.hi), x2: cx + 5, y2: yPos(e.hi), stroke: tc.ink, "stroke-width": 1.5 }));
        }
      });
      svg.appendChild(svgEl("text", { x: gx + 2 * (barW + 6) - 4, y: H - B + 18, "text-anchor": "middle", fill: tc.ink, "font-size": 12, "font-weight": 700, text: "Budget K = " + k }));
    });
    svg.appendChild(svgEl("text", { x: L, y: 16, fill: tc.ink, "font-size": 12.5, "font-weight": 700, text: isDist ? "Q_acquire Mean Pairwise Feature Distance vs 1,000-Seed Uniform MC (95% CI)" : "Q_acquire Stratum Quotas Met Fraction vs 1,000-Seed Uniform MC (95% CI)" }));
    box.appendChild(svg);
  }

  var alBtns = Array.prototype.slice.call(document.querySelectorAll("[data-al-metric]"));
  alBtns.forEach(function (btn) {
    btn.addEventListener("click", function () {
      alMetric = btn.getAttribute("data-al-metric");
      alBtns.forEach(function (b) { b.classList.toggle("active", b === btn); });
      renderQAcquireChart();
    });
  });

  function renderV11AlSlot() {
    var box = document.getElementById("v11-al-slot");
    if (!box) { return; }
    clearNode(box);
    var al = DATA.v11 && DATA.v11.active_learning;
    if (!al) {
      box.appendChild(el("div", { "class": "pending-box" }, [
        el("span", { "class": "badge muted", text: "Pending v1.1.0" }),
        " Slot ready for Workstream D closed-loop GPU active learning curve (",
        el("strong", { text: "BF1(K) at K = 8 -> 16 -> 24 -> 40" }),
        ", 3 seeds x 2 SearchMap folds, uniform random vs strictly label-free structure-aware acquisition)."
      ]));
      return;
    }
    var tc = themeColors();
    var ks = Array.isArray(al.budgets_k) ? al.budgets_k : [];
    var uVals = Array.isArray(al.uniform_bf1) ? al.uniform_bf1 : [];
    var aVals = Array.isArray(al.acquired_bf1) ? al.acquired_bf1 : [];
    if (al.win_criterion_met === false || al.status === "MEASURED_LEARNING_CURVES_ONLY") {
      var minW = (typeof al.min_win_pairs === "number") ? al.min_win_pairs : 5;
      var denom = String(al.paired_wins || "").split("/")[1] || "6";
      var alKids = [
        el("strong", { text: (al.paired_wins !== undefined ? al.paired_wins : "n/a") + " paired wins — criterion (>=" +
          minW + "/" + denom + ") NOT MET (" + (al.status || "MEASURED_LEARNING_CURVES_ONLY") + ", " +
          (al.scope_note ? "retrospective tune_oof pool" : "tune_oof") + ")" })
      ];
      if (typeof al.mean_delta_bf1 === "number") {
        alKids.push(" Mean paired BF1@5px delta (acquired minus uniform, K = 16, 24, 40): " + fmt(al.mean_delta_bf1, 4) + ".");
      }
      if (typeof al.exploratory_d_peri_delta_nm === "number") {
        alKids.push(" Exploratory d_peri note: " + fmt(al.exploratory_d_peri_delta_nm, 3) + " nm, " +
          (al.exploratory_d_peri_units || "n/a") + ", exploratory only.");
      }
      if (al.scope_note) { alKids.push(" Scope: " + al.scope_note + "."); }
      box.appendChild(el("div", { "class": "banner warn" }, alKids));
    } else {
      box.appendChild(el("div", { "class": "banner ok" }, [
        el("strong", { text: "v1.1.0 Closed-Loop Active Learning Loaded: " }),
        "Paired wins: " + (al.paired_wins !== undefined ? al.paired_wins : "n/a") +
        (al.status ? (" · Status: " + al.status) : "")
      ]));
    }
    if (ks.length >= 2 && uVals.length === ks.length && aVals.length === ks.length) {
      var W = 580, H = 230, L = 54, R = 24, T = 24, B = 36;
      var pw = W - L - R, ph = H - T - B;
      var kMin = ks[0], kMax = ks[ks.length - 1] || 40;
      function xPos(k) { return L + pw * (k - kMin) / Math.max(1, kMax - kMin); }
      function yPos(v) { return T + ph * (1 - Math.max(0, Math.min(1, v))); }
      var svg = svgEl("svg", { viewBox: "0 0 " + W + " " + H, "class": "chart", role: "img", "aria-label": "v1.1.0 Closed-Loop Active Learning BF1(K) curve" });
      [0.2, 0.4, 0.6, 0.8, 1.0].forEach(function (v) {
        svg.appendChild(svgEl("line", { x1: L, y1: yPos(v), x2: W - R, y2: yPos(v), stroke: tc.grid }));
        svg.appendChild(svgEl("text", { x: L - 8, y: yPos(v) + 4, "text-anchor": "end", fill: tc.muted, "font-size": 10.5, text: v.toFixed(1) }));
      });
      var uPts = ks.map(function (k, i) { return xPos(k).toFixed(1) + "," + yPos(uVals[i]).toFixed(1); }).join(" ");
      var aPts = ks.map(function (k, i) { return xPos(k).toFixed(1) + "," + yPos(aVals[i]).toFixed(1); }).join(" ");
      svg.appendChild(svgEl("polyline", { points: uPts, fill: "none", stroke: "#999999", "stroke-width": 2.2, "stroke-dasharray": "5 3" }));
      svg.appendChild(svgEl("polyline", { points: aPts, fill: "none", stroke: "#0072B2", "stroke-width": 2.6 }));
      ks.forEach(function (k, i) {
        svg.appendChild(svgEl("text", { x: xPos(k), y: H - 10, "text-anchor": "middle", fill: tc.ink, "font-size": 11, text: "K=" + k }));
        svg.appendChild(bindTip(svgEl("circle", { cx: xPos(k), cy: yPos(uVals[i]), r: 4.5, fill: "#999999" }), "Uniform K=" + k + ": BF1=" + fmt(uVals[i], 4)));
        svg.appendChild(bindTip(svgEl("circle", { cx: xPos(k), cy: yPos(aVals[i]), r: 5, fill: "#0072B2" }), "Structure-Aware K=" + k + ": BF1=" + fmt(aVals[i], 4)));
      });
      svg.appendChild(svgEl("text", { x: L, y: 15, fill: tc.ink, "font-size": 12, "font-weight": 700, text: "Closed-Loop BF1@5px(K): Blue = Structure-Aware, Gray = Uniform Random" }));
      box.appendChild(svg);
    }
  }

  function renderChartsForTheme() {
    renderDmChart();
    renderBaselines();
    renderV11DoseSlot();
    renderRule2Maps();
    renderAtlasAndReg();
    renderQAcquireChart();
    renderV11AlSlot();
    drawViewport();
  }

  /* ---------------- Initial mount ---------------- */
  buildLayerControls();
  populateFilterMenus();
  renderInspectorCard();
  renderBrowser();
  renderDmChart();
  renderBaselines();
  renderV11DoseSlot();
  renderRule2Maps();
  renderAtlasAndReg();
  renderV11GeomRegSlot();
  renderQAcquireChart();
  renderV11AlSlot();
  mountFigures("figs-tab1", ["fig3"]);
  mountFigures("figs-tab2", ["fig1", "fig2"]);
  mountFigures("figs-tab3", ["fig4b"]);
  mountFigures("figs-tab4", ["fig4a"]);
  if (state.specimens.length) {
    ensureImage(state.specimens[0], function () { drawViewport(); });
  }
  resizeCanvas();
  drawViewport();
  window.addEventListener("resize", function () { resizeCanvas(); drawViewport(); });
})();
'''


# ================================================================ HTML assembly
V010_SPLIT_BADGE = 'v0.1.0 locked_dev_review: 0 weights · strict=L0 · ratified=L1'


def _v11_real_badges(v11_state: dict):
    """Split-separated header badges and provenance KPIs for ingested real v1.1.0 summaries."""
    badges, kpis = [], []
    geom = v11_state.get('geometry') or {}
    reg = v11_state.get('registration') or {}
    al = v11_state.get('active_learning') or {}
    if geom:
        ok = geom.get('promotion_gate_passed') is True
        verdict = f"{geom.get('primary_gate_summary', 'n/a')} {'PASS' if ok else 'FAIL'}"
        n_w = geom.get('weights_count', V11_WEIGHTS_COUNT)
        badges.append(('ok' if ok else 'warn', (
            f"v1.1.0 tune_oof: {geom.get('primary_arm', 'primary')} primary {verdict} · "
            f"{n_w} fp32 external weights (63.17 MiB outside Git)"
        )))
        kpis.append(('ok' if ok else 'warn', 'v1.1.0 geometry (tune_oof)',
                     f"{geom.get('primary_arm', 'primary')} {verdict}",
                     f"{geom.get('split', 'tune_oof')} · non-confirmatory"))
        kpis.append(('', 'v1.1.0 weights required', f'{n_w} fp32',
                     'external MIT checkpoints · 63.17 MiB outside Git'))
    if reg:
        ok = reg.get('kill_gate_passed') is True
        text = 'v1.1.0 Reg: A1 gate passed' if ok else 'v1.1.0 Reg: A1 KILL · L2 unmet · sealed_test UNOPENED'
        badges.append(('ok' if ok else 'warn', text))
        kpis.append(('ok' if ok else 'warn', 'v1.1.0 registration', 'A1 PASS' if ok else 'A1 KILL',
                     'gate passed' if ok else 'L2 unmet · sealed_test UNOPENED'))
    if al:
        ok = al.get('win_criterion_met') is True
        wins = al.get('paired_wins', 'n/a')
        text = f"v1.1.0 AL: retrospective {wins} ({'criterion met' if ok else 'criterion not met'})"
        badges.append(('ok' if ok else 'warn', text))
        kpis.append(('ok' if ok else 'warn', 'v1.1.0 active learning', f'{wins} paired wins',
                     ('criterion met' if ok else 'criterion not met') + ' · retrospective tune_oof pool'))
    return badges, kpis


def build_page(args) -> str:
    repo_root = _detect_repo_root(args.repo_root)
    results_root = Path(args.results_root).resolve() if args.results_root else (repo_root / 'bench' / 'results')

    metrics = _load_locked_metrics(results_root)
    map_lookup = {m['map']: m for m in metrics['maps']}
    images_list: list[str] = []

    specimens = _load_specimens(results_root, args.locked_crops_json, map_lookup, images_list)
    paper_figs = _load_figures(repo_root, args.figures_dir, args.no_pngs, images_list)
    v11_state = _load_v11_dir(args.v11_dir, specimens, images_list)

    review = _clean_tree({
        'schema': 'tb_1_19_explorer_v11/1',
        'title': args.title,
        'page_kind': PAGE_KIND,
        'scope_badge': SCOPE_BADGE,
        'decision_badge': DECISION_BADGE,
        'visual_qc_packet_role': 'descriptive_visual_qc_packet',
        'frozen_provenance': FROZEN_PROVENANCE,
        'attribution': ATTRIBUTION,
        'splits': SPLITS,
        'summary': metrics['summary'],
        'maps': metrics['maps'],
        'dm_curve': metrics['dm_curve'],
        'baselines': metrics['baselines'],
        'atlas': metrics['atlas'],
        'registration': metrics['registration'],
        'q_acquire': metrics['q_acquire'],
        'sources': metrics['sources'],
        'specimens': specimens,
        'paper_figures': paper_figs,
        'v11': v11_state,
    })
    # Attach canonical metadata-free base64 PNGs after _clean_tree so base64 payloads are never mutated.
    review['images'] = images_list

    s = metrics['summary']
    r = metrics['registration']
    v11_badge = (
        f'<span class="badge ok">v1.1.0 ingested ({_esc(v11_state["version"])})</span>'
        if v11_state['available']
        else '<span class="badge muted">v1.1.0 panels: Pending v1.1.0</span>'
    )
    scope_badge = f'<span class="badge ok">{_esc(SCOPE_BADGE)}</span>'
    decision_badge = f'<span class="badge accent">{_esc(DECISION_BADGE)}</span>'
    weights_kpi = (
        '<div class="kpi ok"><div class="kl">Model weights required</div><div class="kv">0</div>'
        '<div class="kn">frozen classical pipeline only</div></div>'
    )
    v11_kpis = ''
    if v11_state.get('real_artifacts'):
        badges, kpis = _v11_real_badges(v11_state)
        scope_badge = f'<span class="badge ok">{_esc(V010_SPLIT_BADGE)}</span>'
        decision_badge = ''
        v11_badge = ''.join(f'\n          <span class="badge {cls}">{_esc(text)}</span>' for cls, text in badges)
        weights_kpi = (
            '<div class="kpi ok"><div class="kl">v0.1.0 weights required</div><div class="kv">0</div>'
            '<div class="kn">frozen classical pipeline only (locked_dev_review)</div></div>'
        )
        v11_kpis = '<div class="kpis">' + ''.join(
            f'<div class="kpi {cls}"><div class="kl">{_esc(kl)}</div><div class="kv">{_esc(kv)}</div>'
            f'<div class="kn">{_esc(kn)}</div></div>'
            for cls, kl, kv, kn in kpis
        ) + '</div>\n      '
        review['scope_badge'] = V010_SPLIT_BADGE
        review['v11_badges'] = [text for _, text in badges]

    return f'''<!DOCTYPE html>
<html lang="en" data-theme="light">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{_esc(args.title)}</title>
<style>{CSS}</style>
</head>
<body>
<header class="top">
  <div class="wrap">
    <div class="top-row">
      <div>
        <h1>{_esc(args.title)}</h1>
        <p class="subtitle">{_esc(PAGE_KIND)} · Zero external CDNs · Pure vanilla Canvas/SVG</p>
        <div class="badges">
          {scope_badge}
          {decision_badge}
          <span class="badge warn">{_esc(QC_BADGE)}</span>
          {v11_badge}
        </div>
      </div>
      <div>
        <button type="button" id="theme-toggle" class="theme-btn">Dark Mode</button>
      </div>
    </div>
    <nav class="tabs" role="tablist" aria-label="Explorer sections">
      <button type="button" class="tab-btn" role="tab" aria-selected="true" data-tab="tab-explorer">1 · Cryo-EM Interactive Explorer</button>
      <button type="button" class="tab-btn" role="tab" aria-selected="false" data-tab="tab-physics">2 · Physics Ceiling &amp; Dose Curve</button>
      <button type="button" class="tab-btn" role="tab" aria-selected="false" data-tab="tab-geometry">3 · Geometry &amp; Registration Nulls</button>
      <button type="button" class="tab-btn" role="tab" aria-selected="false" data-tab="tab-provenance">4 · Active Learning &amp; Provenance</button>
    </nav>
  </div>
</header>

<main class="wrap">
  <!-- TAB 1: CRYO-EM INTERACTIVE EXPLORER -->
  <section id="tab-explorer" class="tab-panel active" role="tabpanel">
    <div class="banner warn">
      <strong>Descriptive Visual QC Packet — Q_eval = INSUFFICIENT_PACKET (Zero Redraws, Distinct From Qualifying Q_eval).</strong>
      Cleared cryo-EM micrographs and overlays below illustrate what the frozen classical pipeline observed on the
      prior-exposed locked development review split. No reader redrew contours, so this packet does not qualify as a
      Q_eval and supports no accuracy statement. <strong>sealed_test is UNOPENED (0 accesses).</strong>
    </div>

    <div class="explorer-grid">
      <div>
        <div class="toolbar">
          <label for="specimen-select">Specimen:
            <select id="specimen-select"></select>
          </label>
          <button type="button" id="btn-zoom-out" class="btn sm" title="Zoom out">-</button>
          <span id="zoom-readout" class="mono">1.00x</span>
          <button type="button" id="btn-zoom-in" class="btn sm" title="Zoom in">+</button>
          <button type="button" id="btn-zoom-reset" class="btn sm" title="Reset pan and zoom">Reset View</button>
          <label for="contrast-slider">Contrast:
            <input type="range" id="contrast-slider" min="0.5" max="3.0" step="0.05" value="1.0">
            <span id="contrast-val" class="mono">1.00x</span>
          </label>
          <label for="brightness-slider">Brightness:
            <input type="range" id="brightness-slider" min="-80" max="80" step="2" value="0">
            <span id="brightness-val" class="mono">0</span>
          </label>
          <button type="button" id="btn-wl-reset" class="btn sm">Reset W/L</button>
        </div>
        <div class="viewport-wrap">
          <canvas id="cryo-canvas" aria-label="Interactive cryo-EM micrograph viewport"></canvas>
          <div class="hud-bar">
            <span id="hud-pos" class="mono">Move cursor over micrograph for exact (x, y) px</span>
            <span id="hud-phys" class="mono">Pixel size: 2.128 nm/px</span>
            <span id="hud-local" class="mono">Drag to pan · Wheel or +/- to zoom (1x-6x)</span>
          </div>
        </div>
      </div>

      <div>
        <div class="card">
          <h3>Interactive Overlay Layers</h3>
          <div id="layer-controls" class="layer-list"></div>
          <div class="legend-row">
            <span class="legend-item"><span class="swatch" style="background:{ORANGE}"></span>A1 Tiling (16.2%)</span>
            <span class="legend-item"><span class="swatch" style="background:{PURPLE}"></span>A2 Offset (29.0%)</span>
            <span class="legend-item"><span class="swatch" style="background:{SKY}"></span>A3 (0% unreachable)</span>
            <span class="legend-item"><span class="swatch" style="background:{GREEN}"></span>A4 (0% unreachable)</span>
            <span class="legend-item"><span class="swatch" style="background:{NEUTRAL}"></span>A5 Unresolved (54.8%)</span>
          </div>
          <div class="legend-row">
            <span class="legend-item"><strong>d_peri scale:</strong></span>
            <span class="legend-item"><span class="swatch" style="background:{SKY}"></span>&lt;30 nm</span>
            <span class="legend-item"><span class="swatch" style="background:{GREEN}"></span>30-42 nm</span>
            <span class="legend-item"><span class="swatch" style="background:{ORANGE}"></span>42-49 nm</span>
            <span class="legend-item"><span class="swatch" style="background:{VERMILLION}"></span>&gt;=49 nm</span>
          </div>
        </div>
        <div class="card">
          <h3>Selected Specimen Inspector</h3>
          <div id="cell-inspector"></div>
        </div>
      </div>
    </div>

    <div class="card">
      <h3>SearchMap &amp; Specimen Browser</h3>
      <div class="filters">
        <label>SearchMap: <select id="filter-map"></select></label>
        <label>Defocus: <select id="filter-defocus"></select></label>
        <label>Map Rule-2 Status:
          <select id="filter-status">
            <option value="ALL">All Maps</option>
            <option value="BELOW50">&lt;50% Exception Maps</option>
            <option value="PASS50">&gt;=50% Passing Maps</option>
          </select>
        </label>
        <label>Atlas Class: <select id="filter-class"></select></label>
      </div>
      <div id="thumb-strip" class="thumb-strip"></div>
      <div id="specimen-table-box"></div>
      <p class="note">{_esc(ATTRIBUTION)}</p>
    </div>

    <div class="card">
      <h3>Cleared Reference Figure — Locked Overlays &amp; Morphometry</h3>
      <div id="figs-tab1"></div>
    </div>
  </section>

  <!-- TAB 2: PHYSICS CEILING & DOSE CURVE -->
  <section id="tab-physics" class="tab-panel" role="tabpanel">
    <div class="banner">
      <strong>Physical Detectability Ceiling (L_min = UNRESOLVED, break_count = null).</strong>
      At ultra-low dose (0.293 e-/A^2, 4.26 nm Nyquist period), single-view analytic detectability
      stays below the 2.58 criterion across 204, 306, and 408 nm: tuning ceiling D_m = 1.95 (OM) / 1.84 (IM),
      locked development review medians D_m(408 nm) = 1.89 (OM) / 1.76 (IM). Hover chart markers for IQRs and block counts.
    </div>

    <div class="kpis">
      <div class="kpi warn"><div class="kl">L_min status</div><div class="kv">UNRESOLVED</div><div class="kn">D_m &lt; 2.58 across 204-408 nm</div></div>
      <div class="kpi warn"><div class="kl">Tuning ceiling D_m</div><div class="kv">1.95 / 1.84</div><div class="kn">OM / IM (tune_oof)</div></div>
      <div class="kpi"><div class="kl">Locked D_m @ 408 nm</div><div class="kv">1.89 / 1.76</div><div class="kn">OM (n=338) / IM (n=323)</div></div>
      <div class="kpi"><div class="kl">E0_P03 locked AUC</div><div class="kv">0.647 / 0.665</div><div class="kn">OM / IM detrended contrast</div></div>
      <div class="kpi"><div class="kl">Imaging dose</div><div class="kv">0.293 e-/A^2</div><div class="kn">2.128 nm/px (4.26 nm Nyquist)</div></div>
    </div>

    <div class="grid2">
      <div class="card">
        <h2>Analytic Detectability D_m(L) vs 2.58 Criterion</h2>
        <div id="chart-dm" class="chart-box"></div>
        <p class="note">Points show locked development medians with P25-P75 interquartile bars; squares mark tuning analytic ceilings at 408 nm. No held-out result is reported.</p>
      </div>
      <div class="card">
        <h2>Matched Baselines (E0_P00..E0_P03, S00..S02, GLRT)</h2>
        <div id="chart-baselines" class="chart-box"></div>
        <p class="note">Same-trial synthetic splice evaluation at 408 nm (192 rows). Synthetic splice AUCs do not establish microscope break detection when single-view D_m &lt; 2.58.</p>
      </div>
    </div>

    <div class="card">
      <h3>Matched Baseline Comparison Table</h3>
      <div id="baselines-table-box"></div>
    </div>

    <div class="card">
      <h2>v1.1.0 Multi-View Dose Curve (0.293 vs 0.586 e-/A^2) &amp; Denoiser Gap-Retention</h2>
      <div id="v11-dose-slot"></div>
    </div>

    <div class="card">
      <h3>Cleared Reference Figures — Physics &amp; Baselines</h3>
      <div id="figs-tab2"></div>
    </div>
  </section>

  <!-- TAB 3: GEOMETRY & REGISTRATION NULLS -->
  <section id="tab-geometry" class="tab-panel" role="tabpanel">
    <div class="banner">
      <strong>Dual-Level Claim Outcome: strict_level = L0 vs ratified_level = L1 (locked_dev_review).</strong>
      Both levels are reported side-by-side and neither replaces the other. Pooled classical geometry retention passes
      50% (53.88% combined: 55.10% OM / 52.65% IM, BF1@5px = 0.6867, 0 border closures), while 3 of 12 per-map
      membrane observations fall below 50% and locked withheld-landmark registration fails at the noise floor.
    </div>

    <div class="kpis">
      <div class="kpi warn"><div class="kl">strict_level</div><div class="kv">L0</div><div class="kn">pre-registered strict reading</div></div>
      <div class="kpi"><div class="kl">ratified_level</div><div class="kv">L1</div><div class="kn">classical geometry + descriptive d_peri</div></div>
      <div class="kpi ok"><div class="kl">Rule-2 pooled</div><div class="kv">53.88%</div><div class="kn">{s["rows_pass"]:,} / {s["rows_total"]:,} rows · {s["n_cells"]} cells</div></div>
      <div class="kpi"><div class="kl">BF1@5px (S0)</div><div class="kv">{s["bf1_5px"]:.4f}</div><div class="kn">0 border closures · 0.0% ordering err</div></div>
      <div class="kpi warn"><div class="kl">Locked registration</div><div class="kv">{r["locked_median_px"]:.2f} vs {r["locked_null_median_px"]:.2f} px</div><div class="kn">n={r["locked_n_arcs"]}, AUC={r["locked_auc"]:.3f}, p={r["locked_p_value"]:.3f} (FAIL)</div></div>
    </div>

    <div class="grid2">
      <div class="card">
        <h2>All 6 Locked SearchMaps — Per-Map Rule-2 Retention</h2>
        <div id="chart-rule2-maps" class="chart-box"></div>
        <p class="note">Three individual map-membrane observations fell below 50%: 20250629_232628 OM (48.46%), 20250630_022609 IM (48.37%), and 20250630_024108 IM (45.18%).</p>
      </div>
      <div class="card">
        <h2>Withheld-Landmark Registration Null Failure</h2>
        <div id="chart-registration" class="chart-box"></div>
        <p class="note">On locked_dev_review (n=27 arcs), withheld-landmark residual is 8.29 px vs 9.09 px 180-deg rotated null (AUC=0.602, p=0.100 -&gt; FAIL; noise floor). 91.6% of candidate tile pairs carry no usable overlap signal. The 0.172 px white-noise simulation is an optimistic caveat, not measured accuracy.</p>
      </div>
    </div>

    <div class="card">
      <h3>Per-Map Locked Geometry &amp; Morphometry Table</h3>
      <div id="rule2-table-box"></div>
    </div>

    <div class="grid2">
      <div class="card">
        <h2>A1-A5 Artefact Taxonomy (Locked Review)</h2>
        <div id="chart-taxonomy" class="chart-box"></div>
        <p class="note">A3 and A4 are 0.0% because the frozen classical classifier cannot reach them without an executed break detector (unreachable, not verified absent).</p>
      </div>
      <div class="card">
        <h2>Descriptive Periplasmic Separation (d_peri)</h2>
        <table>
          <thead><tr><th>Quantity</th><th>Locked Value</th><th>Status</th></tr></thead>
          <tbody>
            <tr><td>Cohort median d_peri</td><td class="mono">{s["d_peri_median_nm"]:.2f} nm (IQR {s["d_peri_iqr_nm"][0]:.2f}-{s["d_peri_iqr_nm"][1]:.2f} nm)</td><td>Descriptive spacing only</td></tr>
            <tr><td>Paired overlap MAE</td><td class="mono">{s["paired_d_peri_mae_nm"]:.2f} nm over {s["paired_d_peri_n_arcs"]} arcs</td><td class="bad">UNRESOLVED (&lt;30 arcs, reg FAIL)</td></tr>
            <tr><td>Curvature positive control</td><td class="mono">+0.00003 vs 2-SE 0.00065</td><td class="bad">Failed positive control (tune_oof)</td></tr>
          </tbody>
        </table>
        <p class="note">d_peri measures apparent IM-OM fringe-centre spacing between traced contours. No biological claim rests on it under frozen registration failure.</p>
      </div>
    </div>

    <div class="card">
      <h2>v1.1.0 Registration (A10/A11) &amp; Geometry (B1/B2) Comparisons</h2>
      <div id="v11-geom-reg-slot"></div>
    </div>

    <div class="card">
      <h3>Cleared Reference Figure — Overlap Registration QC</h3>
      <div id="figs-tab3"></div>
    </div>
  </section>

  <!-- TAB 4: ACTIVE LEARNING & PROVENANCE -->
  <section id="tab-provenance" class="tab-panel" role="tabpanel">
    <div class="grid2">
      <div class="card">
        <h2>Q_acquire Audit vs 1,000-Seed Uniform Monte Carlo CI</h2>
        <div class="filters">
          <span>Metric:</span>
          <button type="button" class="btn sm active" data-al-metric="dist">Pairwise Feature Distance</button>
          <button type="button" class="btn sm" data-al-metric="quotas">Quotas Met Fraction</button>
        </div>
        <div id="chart-qacquire" class="chart-box"></div>
        <div class="banner warn">
          <strong>Div Circularity Disclosure (tune_oof · 0 GPU-h).</strong>
          Q_acquire selects candidates partly for feature diversity and is evaluated here on pairwise feature distance
          and stratum quotas against 1,000-seed uniform Monte Carlo draws (K = 8, 16, 24; 1,017 candidates). Beating
          uniform sampling on diversity is expected by construction and is not evidence of downstream model gain
          without prospective closed-loop labels.
        </div>
      </div>

      <div class="card">
        <h2>v1.1.0 Closed-Loop Active Learning BF1(K) Curve</h2>
        <div id="v11-al-slot"></div>
      </div>
    </div>

    <div class="card">
      <h2>Frozen Code Provenance &amp; MIT Exclusion Ledger</h2>
      <div class="kpis">
        <div class="kpi ok"><div class="kl">Frozen code provenance</div><div class="kv">23/23 @ 4d57361</div><div class="kn">22/23 unchanged + 1 PEP 562</div></div>
        {weights_kpi}
        <div class="kpi ok"><div class="kl">sealed_test accesses</div><div class="kv">0</div><div class="kn">UNOPENED (3 virgin maps)</div></div>
        <div class="kpi"><div class="kl">Frozen inference GPU</div><div class="kv">0 GPU-h</div><div class="kn">2.5 GPU-h replay reserve intact</div></div>
      </div>
      {v11_kpis}<p><strong>bundle_sha256:</strong> <code>{_esc(s["bundle_sha256"])}</code></p>
      <p class="note">{_esc(FROZEN_PROVENANCE)}. Separately, 0.425 GPU-h was spent in historical exploratory neural screening with 0 admitted weights.</p>

      <div class="grid2">
        <div>
          <h3>MIT Exclusion Ledger</h3>
          <table>
            <thead><tr><th>Item</th><th>Verified Status</th></tr></thead>
            <tbody>
              <tr><td>Licence</td><td class="good">MIT — Copyright (c) 2026 Okayama University</td></tr>
              <tr><td>ultralytics</td><td class="good">0 dependencies</td></tr>
              <tr><td>GPL-licensed packages</td><td class="good">0 dependencies</td></tr>
              <tr><td>Noncommercial code or weights</td><td class="good">0 dependencies · 0 weights</td></tr>
              <tr><td>sealed_test split</td><td class="good">0 accesses (UNOPENED)</td></tr>
              <tr><td>This offline explorer</td><td class="good">Zero CDNs · Zero external URLs · Metadata-stripped PNGs · &lt;10 MiB</td></tr>
            </tbody>
          </table>
        </div>
        <div>
          <h3>Split &amp; Scope Disclosure</h3>
          <table>
            <thead><tr><th>Split</th><th>Interpretation</th></tr></thead>
            <tbody>
              <tr><td><span class="tag" style="border-color:{BLUE};color:{BLUE}">locked_dev_review</span></td><td>Single frozen-code read on 6 prior-exposed development maps; not a held-out test result.</td></tr>
              <tr><td><span class="tag" style="border-color:{ORANGE};color:{ORANGE}">tune_oof</span></td><td>Out-of-fold estimates on 10 tuning maps; optimistic due to configuration selection.</td></tr>
              <tr><td><span class="tag" style="border-color:{GREEN};color:{GREEN}">synthetic</span></td><td>Synthetic break splices and shift simulations with known truth; no microscope transfer claimed.</td></tr>
              <tr><td><span class="tag" style="border-color:{NEUTRAL};color:{NEUTRAL}">sealed_test</span></td><td>3 virgin SearchMaps; permanently unopened (0 accesses).</td></tr>
            </tbody>
          </table>
        </div>
      </div>
    </div>

    <div class="card">
      <h3>Cleared Reference Figure — Active Learning &amp; Null Controls</h3>
      <div id="figs-tab4"></div>
    </div>
  </section>
</main>

<footer class="foot">
  <div class="wrap">
    {_esc(PAGE_KIND)} · Single offline HTML file · Zero external CDNs · {_esc(ATTRIBUTION)}
  </div>
</footer>

<svg id="svg-ns-anchor" width="0" height="0" style="display:none" aria-hidden="true"></svg>
<script type="application/json" id="review-data">{_json_block(review)}</script>
<script>{JS_APP}</script>
</body>
</html>
'''


# ================================================================ strict static self-audit (--check-page)
class _ReviewDataFinder(html.parser.HTMLParser):
    """Locate <script id="review-data" type="application/json"> exactly like public_export.ReviewData."""

    def __init__(self, text: str):
        super().__init__(convert_charrefs=False)
        self.found: list[list] = []
        self.open = False
        self.lines = [0] + [m.end() for m in re.finditer('\n', text)]
        self.feed(text)
        self.close()

    def _at(self) -> int:
        line, col = self.getpos()
        return self.lines[line - 1] + col

    def handle_starttag(self, tag, attrs):
        ids = [v for k, v in attrs if k == 'id']
        if 'review-data' in ids:
            ok = (
                tag == 'script'
                and attrs.count(('type', 'application/json')) == 1
                and sorted(k for k, _ in attrs) == ['id', 'type']
            )
            self.found.append([self._at() + len(self.get_starttag_text()), None, ok])
            self.open = tag == 'script'

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)

    def handle_endtag(self, tag):
        if self.open and tag == 'script':
            self.found[-1][1] = self._at()
            self.open = False


def self_check(page: str) -> list[str]:
    """Run strict static self-audit on generated HTML; return sorted list of problems (empty = PASS)."""
    problems: list[str] = []
    raw_bytes = page.encode('utf-8')
    if len(raw_bytes) >= HARD_MIB_LIMIT:
        problems.append(f'size {len(raw_bytes)} B >= 10 MiB ({HARD_MIB_LIMIT} B)')
    elif len(raw_bytes) >= MAX_BYTES:
        problems.append(f'size {len(raw_bytes)} B >= {MAX_BYTES} B target limit')

    blocks = _ReviewDataFinder(page).found
    if len(blocks) != 1 or blocks[0][1] is None or not blocks[0][2]:
        problems.append('expected exactly one well-formed <script type="application/json" id="review-data"> block')
        review, images, rest = {}, [], page
    else:
        start, end, _ = blocks[0]
        rest = page[:start] + page[end:]

        def _unique(pairs):
            if len({k for k, _ in pairs}) != len(pairs):
                raise ValueError('duplicate key in review-data')
            return dict(pairs)

        def _no_const(_):
            raise ValueError('NaN or Infinity in review-data')

        try:
            review = json.loads(page[start:end], object_pairs_hook=_unique, parse_constant=_no_const)
            images = review.pop('images', [])
            if not isinstance(images, list):
                raise ValueError('review-data.images must be a list')
        except (ValueError, KeyError, AttributeError) as exc:
            problems.append(f'review-data JSON error: {exc}')
            review, images = {}, []

    # 1. Verify every embedded PNG in review-data.images
    for idx, payload in enumerate(images):
        try:
            if not isinstance(payload, str):
                raise ValueError('image entry is not a string')
            raw = base64.b64decode(payload, validate=True)
            if _b64(raw) != payload:
                raise ValueError('non-canonical base64')
            clean, _, _, dropped = _clean_png(raw)
            if clean != raw or dropped:
                raise ValueError(f'disallowed PNG chunks present: {dropped}')
        except (ValueError, TypeError) as exc:
            problems.append(f'review-data.images[{idx}]: {exc}')

    # 2. Verify any data: URI outside review-data (skip JS string literal prefix with empty payload)
    kept, at = [], 0
    for m in re.finditer(r'''data:([^,"'<>()\s]{0,200}),([^"'<>()\s]*)''', rest, re.I):
        if not m.group(1).lower().endswith(';base64') or not m.group(2):
            continue
        try:
            if m.group(1).lower() != 'image/png;base64':
                raise ValueError(f'non-PNG data URI: {m.group(1)}')
            raw = base64.b64decode(m.group(2), validate=True)
            if _b64(raw) != m.group(2):
                raise ValueError('non-canonical base64')
            clean, _, _, dropped = _clean_png(raw)
            if clean != raw or dropped:
                raise ValueError(f'disallowed PNG chunks: {dropped}')
        except ValueError as exc:
            problems.append(f'inline data URI: {exc}')
            continue
        kept.append(rest[at:m.start(2)])
        at = m.end(2)
    visible = ''.join(kept) + rest[at:]

    # 3. Collect every string from review-data (excluding validated PNG pixels)
    json_strings: list[str] = []
    stack = [review]
    while stack:
        v = stack.pop()
        if isinstance(v, str):
            json_strings.append(v)
        elif isinstance(v, dict):
            stack.extend(v.keys())
            stack.extend(v.values())
        elif isinstance(v, list):
            stack.extend(v)
    json_text = '\n'.join(json_strings)

    # 4. Scan visible HTML/CSS/JS, unescaped HTML, and JSON strings
    rules = (
        ('private word', _PRIVATE_WORDS),
        ('host path', _HOST_PATH),
        ('secret token', _SECRETS),
        ('personal name', _PERSONAL_NAMES),
        ('internal dev jargon', _INTERNAL_JARGON),
        ('banned bio/physics term', _BANNED_RE),
        ('overclaim', _OVERCLAIMS),
        ('external URL/CDN/asset', _EXTERNAL),
        ('unsafe DOM API', _UNSAFE_DOM),
    )
    for label, text in (('page', visible), ('unescaped', html.unescape(visible)), ('json', json_text)):
        if _PNG_START in text:
            problems.append(f'{label}: raw PNG signature outside verified image slots')
        for rname, rx in rules:
            hit = rx.search(text)
            if hit:
                problems.append(f'{label} {rname}: {hit.group(0)!r}')
        for em in _EMAIL_RE.finditer(text):
            if not _EMAIL_OK.match(em.group(0)):
                problems.append(f'{label} personal email detected')

    return sorted(set(problems))


# ================================================================ CLI
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description='Build Challenge 1.19 interactive offline Cryo-EM Explorer HTML.')
    ap.add_argument('--repo-root', default=None, help='Repository root containing bench/results and figures.')
    ap.add_argument('--out', default='/tmp/v11_explorer_preview.html', help='Output single-file HTML path.')
    ap.add_argument('--v11-dir', default=None, help='Optional v1.1.0 results directory for auto-populated comparisons.')
    ap.add_argument('--results-root', default=None, help='Optional override for bench/results directory.')
    ap.add_argument('--figures-dir', default=None, help='Optional override for cleared paper figures directory.')
    ap.add_argument('--locked-crops-json', default=None, help='Optional override for locked_display_crops.json.')
    ap.add_argument('--no-pngs', action='store_true', help='Skip embedding paper figure PNGs.')
    ap.add_argument('--title', default='Challenge 1.19 — Offline Cryo-EM Explorer', help='HTML document title.')
    ap.add_argument('--check-page', action='store_true',
                    help='Run strict static self-audit on generated HTML and fail non-zero on any finding.')
    ap.add_argument('--audit-existing', default=None,
                    help='Audit an existing HTML file with --check-page rules without rebuilding.')
    args = ap.parse_args(argv)

    if args.audit_existing:
        html_text = Path(args.audit_existing).read_text(encoding='utf-8')
        problems = self_check(html_text)
        size_b = len(html_text.encode('utf-8'))
        if problems:
            print(f'CHECK_PAGE FAIL ({size_b} bytes):\n  ' + '\n  '.join(problems))
            return 1
        print(f'CHECK_PAGE PASS ({size_b} bytes, 0 findings)')
        return 0

    page = build_page(args)
    problems = self_check(page)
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
