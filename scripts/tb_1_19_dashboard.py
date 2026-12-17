#!/usr/bin/env python3
# Copyright (c) 2026 Okayama University
# SPDX-License-Identifier: MIT
"""Challenge 1.19 offline reviewer dashboard: one self-contained static HTML page (a release artifact).

    python tb_1_19_dashboard.py [--out runs/replay/review.html] [--results-root bench/results]
        [--m1-dir D] [--m3-morph-dir D] [--m3-diag-dir D] [--m3-freeze-dir D] [--m4-dir D]
        [--figures-dir D] [--locked-crops-json F] [--no-pngs] [--title "..."]

Six panels: (1) outcome, dual-level banner and scope & split disclosure; (2) feasibility detectability and same-trial
baselines; (3) classical geometry audit, A1..A5 taxonomy and descriptive d_peri; (4) withheld-landmark registration
and Q_acquire audit; (5) descriptive visual QC packet with crops; (6) reproducibility and exclusion ledger.

Standard library only. Pure HTML + CSS + inline SVG, no script other than the inert ``review-data`` JSON block, so
the page reads fully with JS disabled. No external URL, font or asset. The only ``data:`` URIs are verified,
metadata-free PNGs. Every interpolated string goes through ``_esc`` and the finished page is self-checked before it
is written. Headline numbers are the frozen record of the locked reads; optional result folders add curves and
provenance and render "not provided in this bundle" when absent.

Paper figures are read from ``--figures-dir``. Without the flag the page looks in ``docs/assets`` of the repository
(the layout of a public clone) and then in ``submission/challenge_1_19/figures``. Each figure slot prefers the
locked figure and falls back to the earlier one; every PNG is verified and stripped of metadata before it is
embedded. Result JSON is never embedded: only the small metadata block and the display PNGs are.
"""
from __future__ import annotations

import argparse
import base64
import html
import json
import math
import re
import struct
import zlib
from pathlib import Path

# ================================================================ constants
BLUE, VERMILLION, GREEN, PURPLE, ORANGE, SKY = '#0072B2', '#D55E00', '#009E73', '#CC79A7', '#E69F00', '#56B4E9'
INK, MUTED, GRID = '#1b1f24', '#5b6470', '#d5dae0'
MAX_BYTES = 20_000_000                                              # hard public limit of one page
TARGET_BYTES = 15 * 1024 * 1024                                     # the page itself refuses to grow past 15 MiB
REPO_MARKER = Path('src') / 'mic_agent' / 'tilebac_1_19' / '__init__.py'
FIGURE_DIRS = (Path('docs') / 'assets', Path('submission') / 'challenge_1_19' / 'figures')
PAGE_KIND = 'Offline Reviewer Dashboard (static HTML release artifact)'
SCOPE_BADGE = 'dev-only v0.1.x-dev · 0 model weights · sealed_test untouched'
DECISION_BADGE = 'strict=L0 · ratified=L1 · locked_dev_review'
QC_BADGE = 'descriptive_visual_qc_packet'
ABSENT = 'not provided in this bundle'
PNG_SIG = b'\x89PNG\r\n\x1a\n'
PNG_KEEP = (b'IHDR', b'PLTE', b'tRNS', b'IDAT', b'IEND')          # everything else (text, profile, EXIF) is dropped
PNG_TEXTUAL = (b'tEXt', b'iTXt', b'zTXt', b'iCCP', b'eXIf')
NM_PER_PX_ASSUMED = 2.13                                            # half of the 4.26 nm Nyquist period
D_M_THRESHOLD = 2.58
# One row per figure slot: (slot, ((file name, caption, split), ...)) with the preferred file first.
PAPER_FIGURES = (
    ('fig1', (('fig1_m1_physics_and_hazards_paper.png', 'Fig. 1 — Ultralow-dose physics and imaging hazards',
               'tune_oof'),)),
    ('fig2', (('fig2_m4_locked_ceiling_and_baselines_paper.png',
               'Fig. 2 — Locked detectability ceiling and baselines', 'locked_dev'),
              ('fig2_m1_detectability_and_baselines_paper.png', 'Fig. 2 — Detectability ceiling and baselines',
               'synthetic'))),
    ('fig3', (('fig3_m4_locked_overlays_paper.png', 'Fig. 3 — Locked cryo-EM overlays and morphometry',
               'locked_dev'),
              ('fig3_m3_overlays_morphometry_paper.png', 'Fig. 3 — Cryo-EM overlays and morphometry', 'tune_oof'))),
    ('fig4a', (('fig4a_m3_active_learning_and_nulls_paper.png',
                'Fig. 4a — Active learning queue and null controls', 'tune_oof'),)),
    ('fig4b', (('fig4b_m1_overlap_reg_qc_paper.png', 'Fig. 4b — Overlap registration quality control',
                'tune_oof'),)),
)
CROP_ORDER = ('A1', 'A2', 'A5', 'lateral', 'polar')
SPLITS = {
    'tune_oof': ('tune_oof (selection-biased)', ORANGE,
                 'out-of-fold values on the tuning folds; settings were selected on these folds, so the values are '
                 'optimistic'),
    'locked_dev': ('locked_dev_review (prior-exposed)', BLUE,
                   'locked development review split read once with frozen code; these maps were seen during '
                   'earlier review, so this is not a held-out result'),
    'synthetic': ('synthetic', GREEN, 'simulated images with known truth; no transfer to the microscope is measured'),
    'sealed_test': ('sealed_test (unopened)', MUTED, 'never read: 0 accesses'),
}
RESULT_DIRS = (('m1', 'Feasibility & baselines', ('1-19-rd-m1',)),
               ('m3_morph', 'Envelope morphometry', ('1-19-rd-m3-morph',)),
               ('m3_diag', 'Registration & null controls', ('1-19-rd-m3-diagnostics',)),
               ('m3_freeze', 'Frozen bundle & AL queue', ('1-19-rd-m3-freeze',)),
               ('m4', 'Locked dev review', ('1-19-rd-m4-locked',)))
# Plain bar labels of the same-trial baselines (the raw keys stay in the review-data block).
BASELINE_LABELS = {
    'P00_legacy_5px_snr': 'Naive 5-px rule (P00)',
    'P01_ridge_untuned': 'Untuned ridge detector (P01)',
    'P02_frozen_v1_raw_ncc': 'Raw NCC template (P02)',
    'P03_detrended_local_contrast': 'Detrended contrast (P03)',
    'S00_raw_open_polygon': 'Raw open polygon (S00)',
    'S01_ridge_snap': 'Ridge-snapped contour (S01)',
    'S02_coupled_dp_b24': 'Coupled DP contour b=24 (S02)',
}
LABEL_CHARS = 32                                                    # what fits left of the bars of ``_svg_bars``
FROZEN_EXPORT_NOTE = ('22/23 unchanged + 1 PEP 562 static-import refactor (__init__.py, zero algorithmic change) '
                      'in public MIT export')
FROZEN_PROVENANCE = '23/23 byte-identical at 4d57361; ' + FROZEN_EXPORT_NOTE
LOCKED_REGISTRATION = {'median_px': 8.29, 'rotated_null_median_px': 9.09, 'n_arcs': 27, 'auc': 0.602,
                       'p_value': 0.100, 'status': 'FAIL'}

# ---- word hygiene. Literals are split so that this source file never matches the audits it runs.
_PRIVATE_WORDS = re.compile(
    r'/mnt/' r'Public|nex' r'itia|ubu' r'ntu2|Bone' r'Cell|colab-' r'scheduler|gco-' r'gateway|credentials\.' r'env|'
    r'hei' r'yu|LC' r'MD|/ho' r'me/' r'[a-z]|192\.' r'168\.'
    r'|oka' r'yama(?!\s+university\b(?!\s+(?:server|endpoint|llm|api|qwen|backend|host|cluster)))', re.I)
_PAGES_PRIVATE = re.compile(r'/ho' r'me/|/Users/|/mnt/|/root/|[A-Za-z]:\\+Users\\|file:/+|'
                            r'(?<![A-Za-z0-9])(?:hf_[A-Za-z0-9]{34}|gh[opsur]_[A-Za-z0-9]{20}|sk-[a]nt-)|'
                            r'-----BEGIN [A-Z ]*PRIVATE' r' KEY')
_SOP_TOKENS = re.compile(r'DE' r'C-|CS' r'P-|JA' r'D-|LC' r'MD|mem' r'ber1|mem' r'ber2|work' r'bench')
_BANNED_RE = re.compile(r'thick' r'ness|rup' r'ture|les' r'ion|ly' r'sis|tur' r'gor|hoop\s+' r'stress', re.I)
_OVERCLAIMS = re.compile(r'live\s+GitHub\s+' r'Pages|everything\s+reproduces\s+' r'offline|'
                         r'exact\s+dose\s+and\s+annotation\s+' r'requirements|independent\s+overlap\s+' r'landmarks',
                         re.I)
_EXTERNAL = re.compile(r'(?:https?:|ftp:|wss?:)?//[A-Za-z0-9]|@import|url\s*\(', re.I)
_PATH_TAIL = r"[^\s\"'<>`]*"
_HOST_PATH = re.compile(
    r"/(?:home|mnt|Users|root|media|Volumes|private|scratch|gpfs|lustre|nfs|srv)(?![\w-])" + _PATH_TAIL +
    r"|/(?:tmp|var|dev/shm|run/user)/" + _PATH_TAIL + r"|~/" + _PATH_TAIL + r"|file:/{1,3}" + _PATH_TAIL +
    r"|(?<![A-Za-z])[A-Za-z]:\\" + _PATH_TAIL)
PATH_PLACEHOLDER, WORD_PLACEHOLDER = '[host path removed]', '[redacted]'
_PNG_START = 'iVBOR' 'w0KGgo'


def _scrub(value) -> str:
    """Host paths and private or internal words out of any value, as plain text."""
    text = _HOST_PATH.sub(PATH_PLACEHOLDER, str(value))
    for rule in (_PRIVATE_WORDS, _PAGES_PRIVATE, _SOP_TOKENS):
        text = rule.sub(WORD_PLACEHOLDER, text)
    return text.replace(_PNG_START, WORD_PLACEHOLDER)


def _esc(value) -> str:
    """The only way text reaches the page: scrub, then HTML-escape (quotes included)."""
    return html.escape(_scrub(value), quote=True)


def _num(value, digits=3) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return 'n/a'
    return f'{value:.{digits}f}'


# ================================================================ PNG: encode, verify, embed
def _png_chunk(kind: bytes, body: bytes) -> bytes:
    return struct.pack('>I', len(body)) + kind + body + struct.pack('>I', zlib.crc32(kind + body) & 0xFFFFFFFF)


def _encode_png_gray_or_rgb(rows) -> bytes:
    """Rows of 0..255 ints (gray) or of (r, g, b) triples (RGB) to an 8-bit PNG holding IHDR, IDAT and IEND only."""
    height, width = len(rows), len(rows[0]) if rows else 0
    if not height or not width or any(len(r) != width for r in rows):
        raise ValueError('a PNG needs a non-empty rectangular array')
    rgb = isinstance(rows[0][0], (list, tuple))
    raw = bytearray()
    for row in rows:
        raw.append(0)                                               # filter type 0 (none) on every scanline
        raw += bytes(c for px in row for c in px) if rgb else bytes(row)
    if len(raw) != height * (1 + width * (3 if rgb else 1)):
        raise ValueError('RGB pixels need exactly three channels')
    ihdr = struct.pack('>IIBBBBB', width, height, 8, 2 if rgb else 0, 0, 0, 0)
    return (PNG_SIG + _png_chunk(b'IHDR', ihdr) + _png_chunk(b'IDAT', zlib.compress(bytes(raw), 9)) +
            _png_chunk(b'IEND', b''))


def _clean_png(data: bytes):
    """Verify a PNG (signature, chunk order, lengths, CRCs) and re-emit it with only the pixel-bearing chunks.
    Returns (clean bytes, width, height, names of dropped chunks); raises ValueError on anything malformed."""
    if data[:8] != PNG_SIG:
        raise ValueError('not a PNG signature')
    at, out, seen, dropped, size = 8, [PNG_SIG], [], [], (0, 0)
    while at < len(data):
        if at + 12 > len(data):
            raise ValueError('truncated chunk')
        length, kind = struct.unpack('>I', data[at:at + 4])[0], data[at + 4:at + 8]
        body, crc = data[at + 8:at + 8 + length], data[at + 8 + length:at + 12 + length]
        if len(body) != length or len(crc) != 4 or struct.unpack('>I', crc)[0] != zlib.crc32(kind + body) & 0xFFFFFFFF:
            raise ValueError('bad chunk length or CRC')
        if not seen and (kind != b'IHDR' or length != 13):
            raise ValueError('IHDR is not first')
        if kind == b'IHDR':
            size = struct.unpack('>II', body[:8])
        seen.append(kind)
        if kind in PNG_KEEP:
            out.append(data[at:at + 12 + length])
        else:
            dropped.append(kind.decode('latin-1'))
        at += 12 + length
        if kind == b'IEND':
            break
    if not seen or seen[-1] != b'IEND' or at != len(data) or b'IDAT' not in seen or seen.count(b'IHDR') != 1:
        raise ValueError('missing IDAT or IEND, or bytes after IEND')
    if not 0 < size[0] <= 8192 or not 0 < size[1] <= 8192:
        raise ValueError('image side outside the public limit')
    clean = b''.join(out)
    if len(clean) > 4 * 1024 * 1024:
        raise ValueError('image file over the public 4 MiB limit')
    if any(word in clean for word in PNG_TEXTUAL):
        raise ValueError('a textual chunk name survives in the pixel stream')
    return clean, size[0], size[1], sorted(set(dropped))


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode('ascii')


def _crop_to_png(image):
    """A numeric 2-D array to an 8-bit grayscale PNG, stretched between its 1st and 99th percentiles."""
    rows = [[float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None
             for v in row] for row in image]
    flat = sorted(v for row in rows for v in row if v is not None)
    if not flat:
        raise ValueError('no finite pixel')
    lo, hi = flat[int(0.01 * (len(flat) - 1))], flat[int(math.ceil(0.99 * (len(flat) - 1)))]
    span = (hi - lo) or 1.0
    gray = [[0 if v is None else max(0, min(255, int(round(255 * (v - lo) / span)))) for v in row] for row in rows]
    return _encode_png_gray_or_rgb(gray), len(gray[0]), len(gray)


# ================================================================ loading
def _load_json(path):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'), parse_constant=lambda _: None)
    except (OSError, ValueError, RecursionError):
        return None


def _resolve_dir(explicit, root: Path, stems):
    """An explicit folder, or the newest sibling under the results root whose name carries the stem
    (``...-m1``, ``...-m1-v3``: the highest ``-vN`` wins)."""
    if explicit:
        return Path(explicit) if Path(explicit).is_dir() else None
    best = None
    try:
        names = sorted(p.name for p in root.iterdir() if p.is_dir())
    except OSError:
        return None
    for name in names:
        for stem in stems:
            m = re.search(re.escape(stem) + r'(?:-v(\d+))?$', name)
            if m and (best is None or int(m[1] or 1) >= best[0]):
                best = (int(m[1] or 1), root / name)
    return best[1] if best else None


def _small_jsons(folder, limit=2_000_000):
    if folder is None:
        return []
    out = []
    try:
        files = sorted(p for p in folder.iterdir() if p.suffix == '.json' and p.is_file())
    except OSError:
        return []
    for p in files:
        try:
            if p.stat().st_size <= limit and 'crops' not in p.name:
                doc = _load_json(p)
                if doc is not None:
                    out.append((p.name, doc))
        except OSError:
            continue
    return out


def _walk(value):
    """Every (key, value) pair of a parsed JSON document, depth first, without recursion."""
    stack = [value]
    while stack:
        v = stack.pop()
        if isinstance(v, dict):
            for k, child in v.items():
                yield k, child
                stack.append(child)
        elif isinstance(v, list):
            stack += v


def _is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _find_first(docs, key_re, accept):
    rule = re.compile(key_re)
    for _, doc in docs:
        for k, v in _walk(doc):
            if rule.search(str(k)) and accept(v):
                return v
    return None


def _baseline_aucs(docs):
    """The first mapping that names several P0x / S0x same-trial baselines with one AUC each."""
    rule = re.compile(r'^[PS]0\d(?:_|$)')
    for _, doc in docs:
        for _, v in [('', doc), *_walk(doc)]:
            if not isinstance(v, dict):
                continue
            named, fields = {}, set()
            for k, child in v.items():
                if not rule.match(str(k)) or not _safe_label(k):
                    continue
                if _is_num(child):
                    named[str(k)] = float(child)
                elif (isinstance(child, dict) and 'auc_vs_intact' in child
                      and isinstance(child['auc_vs_intact'], dict)
                      and _is_num(child['auc_vs_intact'].get('192'))):
                    named[str(k)] = float(child['auc_vs_intact']['192'])
                    fields.add('auc_vs_intact@192')
                elif isinstance(child, dict):
                    hit = next(((kk, c) for kk, c in child.items() if 'auc' in str(kk).lower() and _is_num(c)), None)
                    if hit is not None and _safe_label(hit[0]):
                        named[str(k)] = float(hit[1])
                        fields.add(str(hit[0]))
            if len(named) >= 3 and len(fields) <= 1 and all(0.0 <= a <= 1.0 for a in named.values()):
                return dict(sorted(named.items())), (fields.pop() if fields else 'direct value')
    return {}, None


def _safe_label(text) -> bool:
    """A label read from a result file is shown only when no word rule would refuse the page for it."""
    return not any(rule.search(str(text)) for rule in (_PRIVATE_WORDS, _PAGES_PRIVATE, _SOP_TOKENS, _BANNED_RE,
                                                       _OVERCLAIMS, _EXTERNAL, _HOST_PATH))


def _d_m_curve(docs):
    """Best effort: a ``D_m`` mapping whose leaves are numbers, flattened to (label, value) points."""
    for key_re in (r'^analytic_D_m_median$', r'^D_m$', r'^analytic_D_m$'):
        found = _find_first(docs, key_re, lambda v: isinstance(v, dict) and bool(v))
        if not found:
            continue
        points, stack = [], [('', found)]
        while stack and len(points) < 24:
            label, v = stack.pop(0)
            if _is_num(v):
                points.append((label, float(v)))
            elif isinstance(v, dict):
                stack += [((label + ' ' + str(k)).strip(), c) for k, c in v.items()]
        points = [(label, value) for label, value in points if _safe_label(label)]
        if 2 <= len(points) <= 24:
            return points
    return []


def _load_crops(path):
    """[(name, png bytes, width, height, meta)] from the locked crop file, in the fixed display order."""
    doc = _load_json(path) if path and Path(path).is_file() else None
    crops = doc.get('crops') if isinstance(doc, dict) else None
    if not isinstance(crops, dict):
        return [], bool(doc)
    out = []
    for name in CROP_ORDER:
        crop = crops.get(name)
        if not isinstance(crop, dict) or not isinstance(crop.get('image'), list) or not crop['image']:
            continue
        try:
            png, width, height = _crop_to_png(crop['image'])
            png = _clean_png(png)[0]
        except (ValueError, TypeError):
            continue
        meta = {k: crop.get(k) for k in ('map', 'cell', 'tile', 'size_px')}
        scale = next((crop.get(k) for k in ('nm_per_px', 'pixel_nm', 'pixel_size_nm') if _is_num(crop.get(k))), None)
        meta['nm_per_px'], meta['nm_per_px_assumed'] = (scale, False) if scale else (NM_PER_PX_ASSUMED, True)
        out.append((name, png, width, height, meta))
    return out, True


def _repo_root():
    """The folder that holds the package, searched upward from this file and then from the working directory."""
    here = Path(__file__).resolve().parent
    for base in (here, *here.parents, Path.cwd()):
        if (base / REPO_MARKER).is_file():
            return base
    return None


def _figure_folders(explicit):
    """``--figures-dir`` alone when given; otherwise docs/assets, then the submission figures, of the repository
    (and of the working directory when the repository root cannot be found)."""
    if explicit:
        return [Path(explicit)]
    folders = []
    for base in (_repo_root(), Path.cwd()):
        for rel in FIGURE_DIRS if base is not None else ():
            if base / rel not in folders:
                folders.append(base / rel)
    return folders


def _read_figure(path):
    """(clean bytes, width, height, dropped chunks) of one PNG, or None when it is absent, linked or malformed."""
    try:
        if not path.is_file() or path.is_symlink() or path.stat().st_size > 4 * 1024 * 1024:
            return None
        return _clean_png(path.read_bytes())
    except (OSError, ValueError):
        return None                                                  # skipped silently, as an absent file is


def _load_figures(explicit, no_pngs):
    """[(slot, caption, split, png bytes, width, height, dropped chunks, file name)] of the cleared paper figures.
    The first folder that yields any figure is used; inside it each slot takes its first readable file."""
    if no_pngs:
        return [], None
    for folder in _figure_folders(explicit):
        if not folder.is_dir():
            continue
        out = []
        for slot, choices in PAPER_FIGURES:
            for name, caption, split in choices:
                got = _read_figure(folder / name)
                if got is not None:
                    out.append((slot, caption, split, *got, name))
                    break
        if out:
            return out, folder
    return [], None


# ================================================================ HTML and SVG pieces
def _tag(split):
    label, color, note = SPLITS[split]
    return f'<span class="tag" style="border-color:{color};color:{color}" title="{_esc(note)}">{_esc(label)}</span>'


def _kpi(label, value, note='', tone=''):
    return (f'<div class="kpi {tone}"><div class="kl">{_esc(label)}</div><div class="kv">{_esc(value)}</div>'
            f'<div class="kn">{_esc(note)}</div></div>')


def _table(head, rows, cls=''):
    body = ''.join('<tr>' + ''.join(f'<td>{c}</td>' for c in row) + '</tr>' for row in rows)
    return (f'<table class="{cls}"><thead><tr>' + ''.join(f'<th>{_esc(h)}</th>' for h in head) +
            f'</tr></thead><tbody>{body}</tbody></table>')


def _svg_bars(title, items, vmax, unit='', ref=None, ref_label='', digits=2, width=640):
    """Horizontal bars. ``items``: (label, value or None, color, note). A dashed reference line is optional."""
    left, right, bar, gap, top = 220, 150, 18, 9, 30
    plot = width - left - right
    height = top + len(items) * (bar + gap) + 26
    x = lambda v: left + plot * max(0.0, min(1.0, v / vmax))        # noqa: E731
    parts = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{_esc(title)}" class="chart">',
             f'<title>{_esc(title)}</title>',
             f'<text x="{left}" y="16" class="st">{_esc(title)}</text>']
    for tick in range(5):
        v = vmax * tick / 4
        parts.append(f'<line x1="{x(v):.1f}" y1="{top - 4}" x2="{x(v):.1f}" y2="{height - 22}" stroke="{GRID}"/>'
                     f'<text x="{x(v):.1f}" y="{height - 8}" class="sa" text-anchor="middle">'
                     f'{_esc(_num(v, digits))}{_esc(unit)}</text>')
    for n, (label, value, color, note) in enumerate(items):
        y = top + n * (bar + gap)
        parts.append(f'<text x="{left - 8}" y="{y + 13}" class="sl" text-anchor="end">{_esc(label)}</text>')
        if value is None:
            parts.append(f'<text x="{left + 4}" y="{y + 13}" class="sn">{_esc(note or ABSENT)}</text>')
            continue
        parts.append(f'<rect x="{left}" y="{y}" width="{max(1.5, x(value) - left):.1f}" height="{bar}" rx="2" '
                     f'fill="{color}"/>'
                     f'<text x="{x(value) + 6:.1f}" y="{y + 13}" class="sv">{_esc(_num(value, digits))}{_esc(unit)}'
                     f'{" — " + _esc(note) if note else ""}</text>')
    if ref is not None:
        parts.append(f'<line x1="{x(ref):.1f}" y1="{top - 8}" x2="{x(ref):.1f}" y2="{height - 22}" stroke="{INK}" '
                     f'stroke-width="1.5" stroke-dasharray="5 3"/>'
                     f'<text x="{x(ref) + 4:.1f}" y="{top - 10}" class="sa">{_esc(ref_label)}</text>')
    return ''.join(parts) + '</svg>'


def _figure(payload, width, height, caption, split, extra=''):
    return (f'<figure><img alt="{_esc(caption)}" width="{int(width)}" height="{int(height)}" '
            f'src="data:image/png;base64,{payload}"><figcaption>{_tag(split)} {_esc(caption)}{extra}</figcaption>'
            f'</figure>')


def _slot_figures(figs, slots):
    return ''.join(_figure(_b64(png), w, h, cap, split) for slot, cap, split, png, w, h, _, _ in figs
                   if slot in slots)


def _badge(text, color=INK):
    return f'<span class="badge" style="border-color:{color};color:{color}">{_esc(text)}</span>'


# ================================================================ panels
def _panel1():
    kpis = ''.join((
        _kpi('strict_level', 'L0', 'pre-registered strict reading', 'warn'),
        _kpi('ratified_level', 'L1', 'ratified reading; both are shown, neither replaces the other'),
        _kpi('L_min', 'UNRESOLVED', 'D_m = 1.95 OM / 1.84 IM < 2.58', 'warn'),
        _kpi('break_count', 'null', 'no count is reported'),
        _kpi('sealed_test', 'UNOPENED', '0 accesses'),
    ))
    splits = _table(('split', 'what it is', 'how to read it'), [
        (_tag(k), _esc(SPLITS[k][0]), _esc(SPLITS[k][2])) for k in ('tune_oof', 'locked_dev', 'synthetic', 'sealed_test')])
    return f'''<section id="p1"><h2>1 · Executive outcome, dual-level banner and scope &amp; split disclosure</h2>
<div class="banner"><b>Dual-level outcome.</b> strict_level = <b>L0</b> versus ratified_level = <b>L1</b>. The page
reports both. The minimum resolvable break length <b>L_min is UNRESOLVED</b>: the tuned detectability
D_m = 1.95 (OM) / 1.84 (IM) stays below the 2.58 criterion at 0.293 e-/A^2 with a 4.26 nm Nyquist period.
break_count = null. The sealed_test split is UNOPENED (0 accesses).</div>
<div class="disclosure"><b>Scope &amp; split disclosure.</b> Feasibility and registration figures marked {_tag('synthetic')} come
from simulated images with known truth; no transfer to the instrument is measured. Values marked
{_tag('tune_oof')} are optimistic because settings were chosen on those folds. Values marked {_tag('locked_dev')}
come from a single frozen-code read of the locked development review split, on maps that earlier review had
already seen. No held-out
result exists on this page.</div>
<div class="kpis">{kpis}</div>
<h3>Split definitions</h3>{splits}</section>'''


def _panel2(ctx, figs):
    d_items = [('Tuning ceiling D_m — OM', 1.95, VERMILLION, 'below 2.58'),
               ('Tuning ceiling D_m — IM', 1.84, VERMILLION, 'below 2.58')]
    for label, value in ctx['d_m_curve']:
        d_items.append((f'Analytic D_m · {label} rows'[:LABEL_CHARS], value,
                        BLUE if value >= D_M_THRESHOLD else SKY, ''))
    vmax = max([3.2] + [v * 1.15 for _, v, _, _ in d_items if v is not None])
    chart_d = _svg_bars('Detectability D_m against the 2.58 criterion', d_items, vmax, ref=D_M_THRESHOLD,
                        ref_label='criterion 2.58')
    if ctx['d_m_curve']:
        note_d = ('Rows labelled "Analytic D_m" are read from the feasibility summary of this bundle (synthetic, '
                  'analytic). The two "Tuning ceiling" rows are the tuning analytic D_m ceiling.')
    else:
        note_d = (f'Analytic D_m(L) curve: {ABSENT}; the two tuning analytic D_m ceiling values are the frozen '
                  f'record.')
    a_items = [(BASELINE_LABELS.get(name, name)[:LABEL_CHARS], auc, GREEN if name.startswith('P') else PURPLE, '')
               for name, auc in ctx['baselines'].items()]
    if not a_items:
        a_items = [('Matched simple baselines', None, MUTED, ABSENT)]
    kernel = ctx['kernel_ablation']
    a_items.append(('empirical-kernel ablation', kernel, ORANGE, '') if kernel is not None else
                   ('empirical-kernel ablation', None, MUTED, ABSENT))
    a_items += [('Calibrated E0_P03 — OM', 0.647, BLUE, 'locked_dev'),
                ('Calibrated E0_P03 — IM', 0.665, BLUE, 'locked_dev')]
    chart_a = _svg_bars('AUC: same-trial baselines (synthetic) & E0_P03 (locked dev)', a_items, 1.0, ref=0.5,
                        ref_label='chance 0.5', digits=3)
    pics = _slot_figures(figs, ('fig1', 'fig2'))
    return f'''<section id="p2"><h2>2 · Feasibility detectability and same-trial baselines</h2>
<p>{_tag('synthetic')} Synthetic feasibility and matched simple baselines · {_tag('locked_dev')} Calibrated
detrended contrast (E0_P03). The simple baselines are shown next to the tuned detector on the same trials. Synthetic AUCs and the locked-dev AUCs are different
splits and are not comparable as a gain.</p>
<div class="grid2"><div>{chart_d}<p class="note">{_esc(note_d)}</p></div>
<div>{chart_a}<p class="note">Calibrated detrended contrast (E0_P03) locked-dev AUC: 0.647 (OM), 0.665 (IM).
Green: P-series; purple: S-series; orange: ablation; blue: locked read.
{_esc('Baseline AUCs are read from the feasibility summary, field "' +
ctx['baseline_field'] + '" (first matching table).' if ctx['baselines'] else '')}</p></div></div>
{('<div class="figs">' + pics + '</div>') if pics else f'<p class="note">Paper figures 1 and 2: {ABSENT}.</p>'}
</section>'''


def _panel3():
    rule = _table(('check', 'value', 'split'), [
        ('Rule 1', '<b>True</b>', _tag('locked_dev')),
        ('Rule 2 pooled — OM', '55.10%', _tag('locked_dev')),
        ('Rule 2 pooled — IM', '52.65%', _tag('locked_dev')),
        ('Rule 2 pooled — combined', '<b>53.88%</b> (126,912 / 235,558 rows, 105 cells)', _tag('locked_dev')),
        ('BF1@5px', '0.6867', _tag('locked_dev')),
        ('border closures', '0', _tag('locked_dev')),
    ])
    exceptions = _table(('map', 'membrane', 'Rule 2 share', 'flag'), [
        ('20250629_232628', 'OM', '48.46%', '<span class="bad">below 50%</span>'),
        ('20250630_022609', 'IM', '48.37%', '<span class="bad">below 50%</span>'),
        ('20250630_024108', 'IM', '45.18%', '<span class="bad">below 50%</span>'),
    ], 'exc')
    taxonomy = _svg_bars('Locked A1..A5 artefact taxonomy share (locked development review)', [
        ('A1', 16.2, BLUE, ''), ('A2', 29.0, ORANGE, ''), ('A3', 0.0, MUTED, '0% unreachable'),
        ('A4', 0.0, MUTED, '0% unreachable'), ('A5', 54.8, GREEN, '')], 100.0, unit='%', digits=1)
    return f'''<section id="p3"><h2>3 · Classical geometry audit, A1..A5 taxonomy and descriptive d_peri</h2>
<p>{_tag('locked_dev')} Locked development review split, run once with frozen code.</p>
<div class="grid2"><div><h3>Rule 1 and Rule 2</h3>{rule}
<h3>Per-map exception disclosure</h3>
<p class="note">The pooled Rule 2 value passes 50%, but three per-map observations do not. All three are listed.</p>
{exceptions}</div>
<div>{taxonomy}<p class="note">A3 and A4 are 0% because the frozen classifier cannot reach them on this read
(unreachable), not because those classes were looked for and found absent.</p>
<h3>Descriptive d_peri</h3>
{_table(('quantity', 'value', 'status'), [
    ('cohort median d_peri', '30.74 nm', 'descriptive only'),
    ('paired MAE', '3.22 nm over 23 arcs', '<span class="bad">UNRESOLVED</span>'),
    ('Curvature positive control (kappa@102nm)', '+0.00003 against 2-SE 0.00065',
     '<span class="bad">failed positive control</span> ' + _tag('tune_oof')),
])}
<p class="note">d_peri is a descriptive spacing between the two traced contours. No biological claim rests on it:
the paired error is unresolved and the curvature positive control did not recover its planted signal.</p></div></div>
</section>'''


def _panel4(figs):
    reg = _svg_bars('Withheld-landmark residual (px), lower is better', [
        ('Tuning withheld-landmark', 6.06, BLUE, ''),
        ('Tuning mismatched-partner null', 9.08, MUTED, 'null'),
        ('White-noise shift simulation', 0.172, SKY, 'optimistic caveat'),
        ('Locked landmark (n=27)', LOCKED_REGISTRATION['median_px'], VERMILLION, 'FAIL, p=0.100'),
        ('Locked 180-deg rotated null', LOCKED_REGISTRATION['rotated_null_median_px'], MUTED, 'null')],
        10.0, unit=' px')
    pics = _slot_figures(figs, ('fig4a', 'fig4b'))
    return f'''<section id="p4"><h2>4 · Withheld-landmark registration and Q_acquire audit</h2>
<div class="grid2"><div>{reg}
<p class="note">{_tag('synthetic')} {_tag('tune_oof')} On tuning overlaps, the 6.06 px withheld-landmark residual is
smaller than the 9.08 px mismatched-partner null, whereas the 0.172 px white-noise simulation is optimistic and not a
measured accuracy. {_tag('locked_dev')} On locked development review (n=27 arcs), the independent withheld-landmark
residual is 8.29 px vs 9.09 px 180-deg rotated null (AUC=0.602, p=0.100 -&gt; FAIL; noise floor). The tuning
landmarks are withheld from the fit but are drawn from the same overlaps, so they are not an external reference.</p>
<p class="note"><b>91.6%</b> of candidate tile pairs carry no usable overlap signal (missing overlap signal).</p></div>
<div><h3>Q_acquire audit</h3>
{_table(('budget', 'comparison', 'caveat'), [
    ('K = 8', 'diversity against 1k-seed uniform Monte Carlo', 'Div circularity'),
    ('K = 16', 'diversity against 1k-seed uniform Monte Carlo', 'Div circularity'),
    ('K = 24', 'diversity against 1k-seed uniform Monte Carlo', 'Div circularity'),
])}
<p class="note"><b>Div circularity disclosure.</b> Q_acquire selects for diversity and is then scored on a
diversity measure (Div). Beating a uniform draw on Div is therefore expected by construction and is not evidence of
better downstream annotation value. {_tag('tune_oof')}</p></div></div>
{('<div class="figs">' + pics + '</div>') if pics else f'<p class="note">Paper figures 4a and 4b: {ABSENT}.</p>'}
</section>'''


def _panel5(crops, crops_given, figs):
    cards = []
    for name, png, width, height, meta in crops:
        bar_nm = 100.0
        frac = bar_nm / (meta['nm_per_px'] * width)
        while frac > 0.6 and bar_nm > 5:
            bar_nm, frac = bar_nm / 2, frac / 2
        coords = ' · '.join(f'{k} {meta[k]}' for k in ('map', 'cell', 'tile', 'size_px') if meta.get(k) is not None)
        scale = (f'<div class="scale"><span style="width:{100 * frac:.2f}%"></span>{_esc(_num(bar_nm, 0))} nm'
                 f'{" (assumed " + _esc(_num(meta["nm_per_px"], 2)) + " nm/px)" if meta["nm_per_px_assumed"] else ""}'
                 f'</div>')
        cards.append(f'<figure class="crop"><img alt="{_esc("locked crop " + name)}" width="{width}" '
                     f'height="{height}" src="data:image/png;base64,{_b64(png)}">{scale}<figcaption><b>{_esc(name)}'
                     f'</b> {_tag("locked_dev")}<br>{_esc(coords or "coordinates " + ABSENT)}</figcaption></figure>')
    if cards:
        crop_html = '<div class="crops">' + ''.join(cards) + '</div>'
        if len(cards) < len(CROP_ORDER):
            crop_html += (f'<p class="note">{len(cards)} of {len(CROP_ORDER)} crops could be read; the others are '
                          f'{ABSENT}.</p>')
    else:
        why = 'the crop file held no readable crop' if crops_given else 'the locked crop file was not given'
        crop_html = f'<p class="placeholder">Locked display crops: {ABSENT} ({_esc(why)}).</p>'
    pics = _slot_figures(figs, ('fig3',))
    return f'''<section id="p5"><h2>5 · Descriptive visual QC packet and cryo-EM crops</h2>
<div class="banner warn">{_badge(QC_BADGE, VERMILLION)} <b>Descriptive Visual QC Packet — INSUFFICIENT_PACKET
(Zero Redraws, Distinct From Qualifying Q_eval)</b><br>This panel is the {_esc(QC_BADGE)}: crops that illustrate
what the frozen pipeline saw. It is kept separate from a qualifying Q_eval. No reader redrew any contour, so the
packet does not qualify as a Q_eval and supports no accuracy statement.</div>
{crop_html}
<p class="note">Crops are contrast-stretched (1st to 99th percentile) for display only and encoded here as plain
8-bit grayscale PNGs with no metadata. Scale bars marked "assumed" use half the 4.26 nm Nyquist period as the pixel
size and are approximate.</p>
<p class="credit">Image data: ORNL, DOI 10.13139/ORNLNCCS/3025229; tiles from
Lynnicia/TileBac-ultralow-dose-montage-tiles@32dcc646.</p>
{('<div class="figs">' + pics + '</div>') if pics else f'<p class="note">Paper figure 3: {ABSENT}.</p>'}
</section>'''


def _panel6(ctx, figs, fig_dir_found):
    sha = ctx['bundle_sha256'] or '068f454f...'
    sources = [(_esc(label), _esc(f'{len(docs)} JSON file(s) read') if found else f'<i>{ABSENT}</i>')
               for label, found, docs in ctx['sources']]
    sources.append(('paper figures', _esc(f'{len(figs)} of {len(PAPER_FIGURES)} embedded') if figs else
                    f'<i>{ABSENT}</i>'))
    return f'''<section id="p6"><h2>6 · Reproducibility, frozen code provenance and MIT exclusion ledger</h2>
<div class="kpis">{_kpi('frozen code provenance', '23/23 @ 4d57361', FROZEN_EXPORT_NOTE)}
{_kpi('inference', '0 GPU-h', '2.5 GPU-h reserve intact')}
{_kpi('model weights required', '0', 'classical pipeline only')}
{_kpi('sealed_test accesses', '0', 'unopened')}</div>
<p>bundle_sha256: <code>{_esc(sha)}</code></p>
<p class="note">23/23 frozen algorithm files are byte-identical at the locked evaluation commit (4d57361). In the
public MIT export, 22/23 remain unchanged on disk and 1 package initializer
(src/mic_agent/tilebac_1_19/__init__.py) uses a post-M4 PEP 562 static-import refactor (zero algorithmic change),
alongside 5/5 unchanged execution-layer files.</p>
<div class="grid2"><div><h3>MIT exclusion ledger</h3>
{_table(('item', 'status'), [
    ('licence', 'MIT — Copyright (c) 2026 Okayama University'),
    ('ultralytics', 'zero dependencies'),
    ('GPL-licensed code', 'zero dependencies'),
    ('noncommercial-licensed code or weights', 'zero dependencies'),
    ('this page', 'standard library only; no script runs; no external URL, font or asset'),
])}</div>
<div><h3>Inputs found when this page was built</h3>{_table(('source', 'status'), sources)}
<p class="note">Headline numbers on this page are the frozen record of the locked reads. Result folders, when
present, add the synthetic detectability curve, the baseline AUCs and the full bundle hash. What a clean clone can replay is limited to
the frozen classical code on the files it ships; raw crops and sealed data are not part of a lean clone.</p></div></div>
</section>'''


CSS = f'''
*{{box-sizing:border-box}}
body{{margin:0;background:#f6f7f9;color:{INK};font:15px/1.5 system-ui,-apple-system,"Segoe UI",Helvetica,Arial,sans-serif}}
header,main,footer{{max-width:1240px;margin:0 auto;padding:0 20px}}
header{{padding-top:22px}} h1{{font-size:24px;margin:0 0 4px}} h2{{font-size:18px;margin:0 0 10px}}
h3{{font-size:14px;margin:16px 0 6px;color:{MUTED};text-transform:uppercase;letter-spacing:.04em}}
nav{{margin:10px 0 0;font-size:13px}} nav a{{color:{BLUE};margin-right:14px;text-decoration:none}}
section{{background:#fff;border:1px solid {GRID};border-radius:8px;padding:18px 20px;margin:16px 0}}
.banner{{border-left:5px solid {BLUE};background:#eef5fa;padding:10px 14px;border-radius:4px;margin:0 0 10px}}
.banner.warn,.disclosure{{border-left:5px solid {VERMILLION};background:#fbf1ea;padding:10px 14px;border-radius:4px;margin:0 0 10px}}
.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px;margin:12px 0}}
.kpi{{border:1px solid {GRID};border-top:4px solid {BLUE};border-radius:6px;padding:8px 12px}}
.kpi.warn{{border-top-color:{VERMILLION}}} .kl{{font-size:12px;color:{MUTED}}} .kv{{font-size:22px;font-weight:700}}
.kn{{font-size:12px;color:{MUTED}}}
.grid2{{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:22px}}
table{{border-collapse:collapse;width:100%;font-size:13.5px}} th,td{{text-align:left;padding:5px 8px;border-bottom:1px solid {GRID};vertical-align:top}}
th{{color:{MUTED};font-weight:600}} table.exc td{{background:#fbf1ea}}
.bad{{color:{VERMILLION};font-weight:700}} .note{{font-size:13px;color:{MUTED};margin:6px 0}}
.placeholder{{border:1px dashed {MUTED};border-radius:6px;padding:14px;color:{MUTED};text-align:center}}
.tag{{display:inline-block;border:1.5px solid;border-radius:10px;padding:0 8px;font-size:11.5px;font-weight:600;white-space:nowrap;background:#fff}}
.badge{{display:inline-block;border:1.5px solid;border-radius:4px;padding:1px 9px;font-size:12px;font-weight:700;background:#fff;margin:0 6px 4px 0}}
.kind{{font-size:13px;color:{MUTED};margin:0 0 8px}} .badges{{margin:0 0 6px}}
.chart{{width:100%;height:auto;max-width:680px}} .st{{font-size:13px;font-weight:700;fill:{INK}}}
.sl{{font-size:12px;fill:{INK}}} .sv{{font-size:12px;fill:{INK}}} .sa{{font-size:11px;fill:{MUTED}}} .sn{{font-size:12px;fill:{MUTED};font-style:italic}}
figure{{margin:0}} figcaption{{font-size:12.5px;color:{MUTED};margin-top:4px}}
.figs{{display:grid;grid-template-columns:repeat(auto-fit,minmax(460px,1fr));gap:16px;margin-top:14px}}
.figs img{{width:100%;height:auto;border:1px solid {GRID};border-radius:4px}}
.crops{{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:14px;margin:12px 0}}
.crop img{{width:100%;height:auto;image-rendering:pixelated;border:1px solid {INK};display:block}}
.scale{{font-size:11.5px;color:{INK};margin-top:4px}} .scale span{{display:block;height:4px;background:{INK};margin-bottom:2px}}
.credit{{font-size:12.5px}} code{{font-size:12.5px;word-break:break-all;background:#f0f2f4;padding:1px 4px;border-radius:3px}}
footer{{font-size:12px;color:{MUTED};padding-bottom:30px}}
'''


# ================================================================ page assembly and self-check
def _json_block(review) -> str:
    """Strict JSON (no NaN, no duplicate keys by construction), safe inside a script element."""
    text = json.dumps(review, allow_nan=False, ensure_ascii=True, sort_keys=True, separators=(',', ':'))
    return text.replace('<', '\\u003c').replace('>', '\\u003e').replace('&', '\\u0026')


def _clean_tree(value):
    """Scrub every key and string of the metadata; non-finite numbers become null."""
    if isinstance(value, dict):
        return {_scrub(k): _clean_tree(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean_tree(v) for v in value]
    if isinstance(value, str):
        return _scrub(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def build_page(args) -> str:
    root = Path(args.results_root)
    explicit = {'m1': args.m1_dir, 'm3_morph': args.m3_morph_dir, 'm3_diag': args.m3_diag_dir,
                'm3_freeze': args.m3_freeze_dir, 'm4': args.m4_dir}
    docs_by, sources = {}, []
    for key, label, stems in RESULT_DIRS:
        folder = _resolve_dir(explicit[key], root, stems)
        docs_by[key] = _small_jsons(folder)
        sources.append((label, folder is not None, docs_by[key]))
    sha = _find_first(docs_by['m4'] + docs_by['m3_freeze'], r'^(?:frozen_)?bundle_sha256$',
                      lambda v: isinstance(v, str) and re.fullmatch(r'068f454f[0-9a-f]{56}', v) is not None)
    baselines, baseline_field = _baseline_aucs(docs_by['m1'])
    ctx = {'sources': sources, 'bundle_sha256': sha, 'baselines': baselines, 'baseline_field': baseline_field,
           'd_m_curve': _d_m_curve(docs_by['m1']),
           'kernel_ablation': _find_first(docs_by['m1'], r'empirical_kernel.*auc|auc.*empirical_kernel',
                                          lambda v: _is_num(v) and 0 <= v <= 1)}

    crops_path = args.locked_crops_json
    crops, crops_given = _load_crops(crops_path) if crops_path else ([], False)
    figs, fig_dir = _load_figures(args.figures_dir, args.no_pngs)

    review = _clean_tree({
        'schema': 'tb_1_19_review/1', 'title': args.title,
        'image_names': [name for name, *_ in crops],
        'crops': {name: dict(meta, width=w, height=h, split='locked_dev') for name, _, w, h, meta in crops},
        'paper_figures': [{'slot': slot, 'file': name, 'split': split, 'width': w, 'height': h,
                           'dropped_chunks': dropped} for slot, _, split, _, w, h, dropped, name in figs],
        'page_kind': PAGE_KIND, 'scope_badge': SCOPE_BADGE, 'decision_badge': DECISION_BADGE,
        'visual_qc_packet_role': QC_BADGE,
        'outcome': {'strict_level': 'L0', 'ratified_level': 'L1', 'L_min': 'UNRESOLVED', 'break_count': None,
                    'sealed_test_accesses': 0, 'D_m_OM': 1.95, 'D_m_IM': 1.84, 'D_m_criterion': D_M_THRESHOLD,
                    'dose_e_per_A2': 0.293, 'nyquist_nm': 4.26},
        'locked_dev': {'rule1': True, 'rule2_OM_pct': 55.10, 'rule2_IM_pct': 52.65, 'rule2_combined_pct': 53.88,
                       'rows_pass': 126912, 'rows_total': 235558, 'cells': 105, 'bf1_at_5px': 0.6867,
                       'border_closures': 0, 'E0_P03_auc_OM': 0.647, 'E0_P03_auc_IM': 0.665,
                       'below_50pct_maps': [['20250629_232628', 'OM', 48.46], ['20250630_022609', 'IM', 48.37],
                                            ['20250630_024108', 'IM', 45.18]],
                       'taxonomy_pct': {'A1': 16.2, 'A2': 29.0, 'A3': 0.0, 'A4': 0.0, 'A5': 54.8}},
        'splits': {k: v[0] for k, v in SPLITS.items()},
        'm1_baseline_aucs': ctx['baselines'], 'm1_d_m_points': [[a, b] for a, b in ctx['d_m_curve']],
        'bundle_sha256': sha or '068f454f...', 'frozen_lock': FROZEN_PROVENANCE, 'gpu_hours': 0, 'model_weights': 0,
        'locked_registration': dict(LOCKED_REGISTRATION),
        'sources_found': {label: found for label, found, _ in sources},
    })
    # the locked crops; paper figures sit in <img>. Set after _clean_tree so _scrub never rewrites base64 payloads.
    review['images'] = [_b64(png) for _, png, _, _, _ in crops]

    nav = ''.join(f'<a href="#p{n}">{n} · {_esc(t)}</a>' for n, t in enumerate(
        ('Outcome', 'Detectability', 'Geometry audit', 'Registration', 'Visual QC', 'Reproducibility'), 1))
    return f'''<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{_esc(args.title)}</title><style>{CSS}</style></head><body>
<header><h1>{_esc(args.title)}</h1>
<p class="kind">{_esc(PAGE_KIND)}</p>
<div class="badges">{_badge(SCOPE_BADGE, GREEN)}{_badge(DECISION_BADGE, BLUE)}</div>
<div>{_tag('tune_oof')} {_tag('locked_dev')} {_tag('synthetic')} {_tag('sealed_test')} — every number below carries
one of these split tags. No held-out result is reported.</div><nav>{nav}</nav></header>
<main>
{_panel1()}
{_panel2(ctx, figs)}
{_panel3()}
{_panel4(figs)}
{_panel5(crops, crops_given, figs)}
{_panel6(ctx, figs, fig_dir)}
</main>
<footer>{_esc(PAGE_KIND)}. Single offline file. No script runs; the block below is inert JSON for machine checks.</footer>
<script type="application/json" id="review-data">{_json_block(review)}</script>
</body></html>
'''


def self_check(page: str):
    """The problems that would make a public check refuse the page (empty when clean)."""
    problems = []
    data = page.encode('utf-8')
    if len(data) >= MAX_BYTES:
        problems.append(f'page is {len(data)} bytes, not under {MAX_BYTES}')
    elif len(data) > TARGET_BYTES:
        problems.append(f'page is {len(data)} bytes, over the {TARGET_BYTES} byte target of this page')
    blocks = re.findall(r'<script type="application/json" id="review-data">(.*?)</script>', page, re.S)
    if len(blocks) != 1 or page.count('review-data') != 1 or len(re.findall(r'<script\b', page, re.I)) != 1:
        problems.append('expected exactly one review-data block and no other script')
    review, images = {}, []
    if len(blocks) == 1:
        def unique(pairs):
            if len({k for k, _ in pairs}) != len(pairs):
                raise ValueError('duplicate key')
            return dict(pairs)

        def constant(_):
            raise ValueError('NaN or Infinity')
        try:
            review = json.loads(blocks[0], object_pairs_hook=unique, parse_constant=constant)
            images = review.pop('images')
            if not isinstance(images, list):
                raise ValueError('images is not a list')
        except (ValueError, KeyError, AttributeError) as exc:
            problems.append(f'review-data: {exc}')
            review, images = {}, []
    for payload in images:
        try:
            raw = base64.b64decode(payload, validate=True)
            if _b64(raw) != payload or _clean_png(raw)[0] != raw:
                raise ValueError('not a canonical metadata-free PNG')
        except (ValueError, TypeError) as exc:
            problems.append(f'review-data image: {exc}')
    rest = page if len(blocks) != 1 else page.replace(blocks[0], '', 1)
    kept, at = [], 0
    for m in re.finditer(r'''data:([^,"'<>()\s]{0,200}),([^"'<>()\s]*)''', rest, re.I):
        try:
            if m[1].lower() != 'image/png;base64':
                raise ValueError('a data: URI that is not image/png;base64')
            raw = base64.b64decode(m[2], validate=True)
            if _b64(raw) != m[2] or _clean_png(raw)[0] != raw:
                raise ValueError('not a canonical metadata-free PNG')
        except ValueError as exc:
            problems.append(f'embedded image: {exc}')
            continue
        kept.append(rest[at:m.start(2)])
        at = m.end(2)
    visible = ''.join(kept) + rest[at:]
    stack, strings = [review], []
    while stack:
        v = stack.pop()
        if isinstance(v, str):
            strings.append(v)
        elif isinstance(v, dict):
            stack += [*v.keys(), *v.values()]
        elif isinstance(v, list):
            stack += v
    for text in (visible, html.unescape(visible), '\n'.join(strings)):
        if _PNG_START in text:
            problems.append('a PNG outside the checked image slots')
        for name, rule in (('private word', _PRIVATE_WORDS), ('host path or token', _PAGES_PRIVATE),
                           ('internal token', _SOP_TOKENS), ('banned word', _BANNED_RE),
                           ('overclaim', _OVERCLAIMS), ('external reference', _EXTERNAL)):
            m = rule.search(text)
            if m:
                problems.append(f'{name}: {m[0]!r}')
    return sorted(set(problems))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', default='runs/replay/review.html')
    ap.add_argument('--results-root', default='bench/results')
    for flag in ('--m1-dir', '--m3-morph-dir', '--m3-diag-dir', '--m3-freeze-dir', '--m4-dir', '--figures-dir',
                 '--locked-crops-json'):
        ap.add_argument(flag, default=None)
    ap.add_argument('--no-pngs', action='store_true', help='do not embed the paper figure PNGs')
    ap.add_argument('--title', default='Challenge 1.19 — reviewer dashboard (frozen classical pipeline)')
    args = ap.parse_args(argv)
    page = build_page(args)
    problems = self_check(page)
    if problems:
        print('refused, nothing written:\n  ' + '\n  '.join(problems))
        return 1
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(page.encode('utf-8'))
    print(f'wrote {out.name}: {len(page.encode("utf-8"))} bytes, {page.count("data:image/png;base64,")} embedded PNG(s)')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
