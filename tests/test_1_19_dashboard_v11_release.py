# Copyright (c) 2026 Okayama University
# SPDX-License-Identifier: MIT
"""Verification suite for the Challenge 1.19 v1.1.0 release build of the offline Cryo-EM Explorer.

The page is built once from the committed summaries with the release builder. The tests then check its size and
hygiene, the exact parity of the locked re-read and external-weights values with the committed files, the release
disclosure check (also on altered pages), the JavaScript syntax with Node, and the interactive chart and tables in
headless Chrome.
"""
from __future__ import annotations

import base64
import html
import importlib.util
import json
import os
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / 'src'
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

try:
    from mic_agent import public_export
except ImportError:  # a clean clone may ship without the export checker
    public_export = None

RELEASE_REL = 'scripts/tb_1_19_dashboard_v11_release.py'
RELEASE_SCRIPT = REPO_ROOT / RELEASE_REL
THIS_REL = 'tests/test_1_19_dashboard_v11_release.py'
RESULTS = REPO_ROOT / 'bench' / 'results'
LOCKED_REREAD = RESULTS / '2026-12-17-1-19-v11-locked-reread' / 'locked_reread_summary.json'
WEIGHTS_MANIFEST = RESULTS / '2026-12-17-1-19-v11-export-kit' / 'weights_manifest_v11.json'
REG_SUMMARY = RESULTS / '2026-12-17-1-19-v11-reg' / 'a1_registration_summary.json'
B1_1_SUMMARY = RESULTS / '2026-12-17-1-19-v11-b1-1' / 'b1_1_summary.json'
AL_SUMMARY = RESULTS / '2026-12-17-1-19-v11-al' / 'al_summary.json'

HEADER = '# Copyright (c) 2026 Okayama University\n# SPDX-License-Identifier: MIT\n'
BANNED_WORDS = ('DE' 'C-', 'CS' 'P-', 'JA' 'D-', 'LC' 'MD', 'member' '1', 'member' '2', 'work' 'bench', '/mn' 't/',
                '/ho' 'me/')
BANNED_NAME = 'oka' 'yama'
PNG_ALLOWED = {b'IHDR', b'PLTE', b'tRNS', b'IDAT', b'IEND'}
SEALED_PHRASE = 'A1 = KILL -> L2 unmet -> sealed_test permanently excluded'
BASELINE = 'v0.1.0 4d57361 S0'
MAP_IDS = ['20250629_232628', '20250630_013149', '20250630_022609', '20250630_024108', '20250630_033356',
           '20250630_035030']


def _load_release_module():
    spec = importlib.util.spec_from_file_location('tb_1_19_dashboard_v11_release', RELEASE_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


REL = _load_release_module()
BASE = REL.base_dash


def _paper_png_count() -> int:
    """Paper-figure slots the builder can fill in this checkout (first figure folder that holds any)."""
    for rel in BASE.FIGURE_DIRS:
        folder = REPO_ROOT / rel
        n = sum(1 for _, choices in BASE.PAPER_FIGURES if any((folder / c[0]).is_file() for c in choices))
        if n:
            return n
    return 0


# A clean clone may ship without the raw display crops and the full-cell overlay source; the paper figures
# then still give the page its images.
HAS_RAW_CROPS = any(RESULTS.glob('*-locked/locked_display_crops.json'))
HAS_RAW_OVERLAY = any(RESULTS.glob('*-locked/figures_data/fig3a_cell_overlay.json'))
PAPER_PNGS_PRESENT = _paper_png_count()


def _json(path: Path):
    return json.loads(path.read_text(encoding='utf-8'))


def _review(page: str) -> dict:
    m = re.search(r'<script type="application/json" id="review-data">(.*?)</script>', page, re.S)
    assert m is not None, 'review-data script block missing'
    return json.loads(m.group(1))


def _app_js(page: str) -> str:
    scripts = re.findall(r'<script(?![^>]*application/json)[^>]*>(.*?)</script>', page, re.S)
    assert len(scripts) == 1, f'expected exactly 1 app <script>, got {len(scripts)}'
    return scripts[0]


def _visible_text(page: str) -> str:
    """The text a reader sees in the static page: no scripts, no styles, no tags, white space collapsed."""
    body = re.sub(r'<(script|style)\b[^>]*>.*?</\1>', ' ', page, flags=re.S)
    return re.sub(r'\s+', ' ', html.unescape(re.sub(r'<[^>]+>', ' ', body)))


def _strip_outside_review_data(page: str, phrase: str) -> tuple:
    """Remove ``phrase`` (plain and HTML-escaped) everywhere except inside the review-data block."""
    m = re.search(r'<script type="application/json" id="review-data">(.*?)</script>', page, re.S)
    assert m is not None
    head, blob, tail = page[:m.start(1)], m.group(1), page[m.end(1):]
    forms = {phrase, html.escape(phrase, quote=False), html.escape(phrase, quote=True)}
    count = sum(part.count(form) for part in (head, tail) for form in forms)
    for form in sorted(forms, key=len, reverse=True):
        head, tail = head.replace(form, 'REMOVED'), tail.replace(form, 'REMOVED')
    return count, head + blob + tail


def _png_chunk_types(raw: bytes) -> list:
    assert raw[:8] == b'\x89PNG\r\n\x1a\n'
    pos, kinds = 8, []
    while pos < len(raw):
        ln = struct.unpack('>I', raw[pos:pos + 4])[0]
        kind = raw[pos + 4:pos + 8]
        kinds.append(kind)
        pos += 12 + ln
        if kind == b'IEND':
            break
    assert pos == len(raw)
    return kinds


def _find_chrome():
    for name in ('google-chrome', 'chromium', 'chromium-browser'):
        hit = shutil.which(name)
        if hit:
            return hit
    return None


def _f(v, digits: int = 4) -> str:
    return f'{v:.{digits}f}'


def _signed(v, digits: int = 4) -> str:
    return f'{v:+.{digits}f}'


def _pct(v, digits: int = 2) -> str:
    return f'{100.0 * v:.{digits}f}%'


# ================================================================ fixtures
@pytest.fixture(scope='module')
def release_page(tmp_path_factory) -> Path:
    """The real release page, built through the command line from a working folder outside the repository."""
    for p in (LOCKED_REREAD, WEIGHTS_MANIFEST, B1_1_SUMMARY, REG_SUMMARY, AL_SUMMARY):
        assert p.is_file(), f'release record missing from this checkout: {p.name}'      # never skipped
    base = tmp_path_factory.mktemp('v11_release')
    out = base / 'release.html'
    proc = subprocess.run(
        [sys.executable, str(RELEASE_SCRIPT), '--repo-root', str(REPO_ROOT), '--v11-dir', 'bench/results',
         '--out', str(out), '--check-page'],
        capture_output=True, text=True, timeout=300, cwd=str(base),
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert 'CHECK_PAGE PASS' in proc.stdout
    assert out.is_file()
    return out


@pytest.fixture(scope='module')
def page(release_page: Path) -> str:
    return release_page.read_text(encoding='utf-8')


@pytest.fixture(scope='module')
def v11(page: str) -> dict:
    return _review(page)['v11']


@pytest.fixture(scope='module')
def summary() -> dict:
    return _json(LOCKED_REREAD)


@pytest.fixture(scope='module')
def manifest() -> dict:
    return _json(WEIGHTS_MANIFEST)


# ================================================================ sources and page hygiene
def test_release_sources_have_mit_header_and_no_private_words():
    for rel in (RELEASE_REL, THIS_REL):
        text = (REPO_ROOT / rel).read_text(encoding='utf-8')
        assert text.startswith(HEADER), rel
        for word in BANNED_WORDS:
            assert word not in text, (rel, word)
        assert BANNED_NAME not in text.replace('Okayama University', '').lower(), rel
    if public_export is None:
        return
    for rel in (RELEASE_REL, THIS_REL):
        scan = {'findings': [], 'warnings': []}
        public_export._scan_content(rel, (REPO_ROOT / rel).read_bytes(), scan)
        assert scan['findings'] == [], rel
    out = {'findings': [], 'warnings': []}
    public_export._check_python(REPO_ROOT, [RELEASE_REL, 'scripts/tb_1_19_dashboard_v11.py', THIS_REL], out)
    assert out['findings'] == []


def test_release_build_size_and_hygiene(release_page: Path, page: str):
    raw = release_page.read_bytes()
    assert len(raw) < 10_000_000 < 10 * 1024 * 1024          # < 10 MB, hence also < 10 MiB
    assert len(raw) < BASE.MAX_BYTES < BASE.HARD_MIB_LIMIT

    assert page.count('https://') == 0 and page.count('http://') == 0
    assert page.count('.innerHTML') == 0
    assert not re.search(r'<script[^>]+src\s*=|<link[^>]+href\s*=|@import|url\s*\(', page)
    assert BASE.self_check(page) == []
    assert REL.release_check(page) == []
    assert REL.main(['--audit-existing', str(release_page)]) == 0

    review = _review(page)
    assert review['v11']['available'] is True and review['v11']['real_artifacts'] is True
    assert review['v11']['version'] == 'v1.1.0'
    if public_export is not None:
        _, fields, problems, good = public_export.check_page(raw)
        assert problems == {} and len(fields) == 0
        assert good == len(review['images'])
        if PAPER_PNGS_PRESENT >= 5:
            # The paper figures alone give five images; raw display crops add more when they are in the checkout.
            assert good >= (6 if HAS_RAW_CROPS and HAS_RAW_OVERLAY else 5)
        scan = {'findings': [], 'warnings': []}
        public_export._scan_content('docs/dashboard/index.html', raw, scan)
        assert scan['findings'] == []


def test_release_embedded_png_chunk_hygiene(page: str):
    images = _review(page)['images']
    if PAPER_PNGS_PRESENT >= 5:
        assert len(images) >= (6 if HAS_RAW_CROPS and HAS_RAW_OVERLAY else 5)
    elif HAS_RAW_CROPS and HAS_RAW_OVERLAY:
        assert len(images) >= 1
    for idx, payload in enumerate(images):
        raw = base64.b64decode(payload, validate=True)
        chunks = _png_chunk_types(raw)
        assert chunks[0] == b'IHDR' and chunks[-1] == b'IEND'
        assert set(chunks) <= PNG_ALLOWED, f'images[{idx}] has disallowed chunks: {set(chunks) - PNG_ALLOWED}'
    # No per-tile prediction array of the re-read is embedded: the v1.1.0 block stays small.
    assert len(json.dumps(_review(page)['v11'])) < 40_000


# ================================================================ locked re-read: exact numeric parity
def test_locked_reread_falsification_values_equal_the_committed_summary(v11: dict, summary: dict, page: str):
    lr = v11['locked_reread']
    fals, v0 = summary['falsification'], summary['v0_1_0_4d57361']
    prim = summary['arms']['B1.1-C']
    abl = summary['arms']['B1.1-B']

    assert lr['label'] == summary['label'] == 'prior_exposed_reread (falsification comparison vs v0.1.0 4d57361)'
    assert lr['split'] == summary['split'] == 'locked_dev (six SearchMaps), prior-exposed re-read'
    assert lr['status'] == fals['status'] == 'FALSIFICATION_BAR_MET'
    assert lr['passed'] is True is fals['passed']
    assert lr['consequence'] == fals['consequence']
    assert lr['primary_arm'] == summary['primary_arm'] == 'B1.1-C'
    assert lr['ablation_arm'] == 'B1.1-B' and lr['ablation_note'] == summary['ablation_note']
    assert lr['baseline_method'] == BASELINE and lr['baseline_note'] == v0['note']
    assert lr['comparison_caveat'] == summary['comparison_caveat']
    assert lr['ensemble_disclosure'] == summary['ensemble_disclosure']
    assert lr['ensemble_rule'] == summary['ensemble_rule'] == 'equal_1_over_5_inverse_tta4_fp32'
    assert lr['metric'] == summary['metric']
    assert lr['thresholds'] == summary['thresholds'] == {'t_bnd': 0.35, 't_int': 0.5}
    assert lr['tta'] == summary['tta'] == 4 and lr['training_epochs'] == summary['training_epochs'] == 0
    assert lr['frozen_bundle_sha256'] == summary['frozen_bundle_sha256'] == summary['authorized_bundle_sha256']
    assert lr['checkpoint_sha256'] == summary['checkpoint_sha256'] and len(lr['checkpoint_sha256']) == 5
    assert lr['predictions_persisted_before_reference_open'] is True
    assert lr['sealed_test_touched'] is False is summary['sealed_test_touched']
    assert lr['tune_touched'] is False is summary['tune_touched']
    assert lr['n_maps'] == 6 == fals['values']['n_maps'] and lr['n_arcs'] == prim['n_arcs'] == 50
    assert lr['n_tiles_scored'] == prim['n_tiles'] == 90
    assert lr['n_tiles_predicted'] == summary['n_tiles_predicted'] == 294
    assert lr['n_eligible_rows'] == prim['pooled']['n_eligible_rows'] == 235558
    assert lr['wall_s'] == summary['wall_s'] and lr['device'] == summary['device']

    # The four pre-declared checks, in a fixed order, each met and with its measured value.
    assert lr['checks'] == [
        {'check': 'delta_pooled_bf1_5px>=0.03', 'met': True, 'value': '+0.0757'},
        {'check': 'maps_won>=5/6', 'met': True, 'value': '6/6'},
        {'check': 'border_closures==0', 'met': True, 'value': '0'},
        {'check': 'ordering_error<=0.02', 'met': True, 'value': '0.0'},
    ]
    assert set(fals['checks']) == {c['check'] for c in lr['checks']} and all(fals['checks'].values())

    # Pooled / OM / IM rows: every number is the committed value, unchanged.
    rows = {(r['method'], r['stratum']): r for r in lr['rows']}
    assert list(rows) == [(BASELINE, 'pooled'), ('B1.1-C', 'pooled'), ('B1.1-C', 'OM'), ('B1.1-C', 'IM'),
                          ('B1.1-B', 'pooled'), ('B1.1-B', 'OM'), ('B1.1-B', 'IM')]
    keys = (('bf1_5px', 'BF1_5px'), ('precision_5px', 'precision_5px'), ('recall_5px', 'recall_5px'),
            ('coverage', 'coverage'), ('median_disp_px', 'median_disp_px'), ('ordering_error', 'ordering_error'),
            ('border_closures', 'border_closures'))
    strict_keys = ('strict_pointwise_bf1_5px', 'strict_pointwise_precision_5px', 'paired_bf1_5px')
    base_row = rows[(BASELINE, 'pooled')]
    for ours, theirs in keys:
        assert base_row[ours] == v0['pooled'][theirs], ours
    for key in strict_keys:                       # v0.1.0 recorded no strict value; none is invented
        assert base_row[key] is None
    assert base_row['role'] == 'baseline' and base_row['delta_vs_v010'] is None and base_row['maps_won'] is None
    for arm_name, arm, role in (('B1.1-C', prim, 'primary'), ('B1.1-B', abl, 'ablation')):
        for stratum in ('pooled', 'OM', 'IM'):
            row, src = rows[(arm_name, stratum)], arm[stratum]
            assert row['role'] == role
            for ours, theirs in keys:
                assert row[ours] == src[theirs], (arm_name, stratum, ours)
            for key in strict_keys:
                assert row[key] == src[key], (arm_name, stratum, key)
    c, b = rows[('B1.1-C', 'pooled')], rows[('B1.1-B', 'pooled')]
    assert c['delta_vs_v010'] == fals['values']['delta_pooled_bf1_5px']
    assert c['delta_vs_v010'] == pytest.approx(c['bf1_5px'] - base_row['bf1_5px'], abs=1e-12)
    assert c['maps_won'] == '6/6' == f"{fals['values']['maps_won']}/{fals['values']['n_maps']}"
    assert b['delta_vs_v010'] == pytest.approx(b['bf1_5px'] - base_row['bf1_5px'], abs=1e-12)
    assert b['maps_won'] == '6/6'
    assert b['kind'] == 'declared ablation row, strictly non-promotable, NOT switched to'
    assert c['kind'] == 'primary arm, annotation-free'

    # The headline numbers, as rounded for display.
    assert _f(c['bf1_5px']) == '0.7623' and _f(base_row['bf1_5px']) == '0.6867'
    assert _signed(c['delta_vs_v010']) == '+0.0757'
    assert _f(base_row['precision_5px']) == '0.9675' and _f(c['precision_5px']) == '0.8451'
    assert _f(c['strict_pointwise_precision_5px']) == '0.5744'
    assert _f(c['strict_pointwise_bf1_5px']) == '0.6287' and _f(c['paired_bf1_5px']) == '0.5808'
    assert _f(b['bf1_5px']) == '0.7690' and b['bf1_5px'] > c['bf1_5px']
    assert _pct(c['coverage']) == '80.57%' and _pct(base_row['coverage']) == '53.88%'

    # Six map rows, in SearchMap order.
    assert [m['map'] for m in lr['maps']] == MAP_IDS == prim['maps']
    for m in lr['maps']:
        mid = m['map']
        pc, pb, pv, pf = prim['per_map'][mid], abl['per_map'][mid], v0['per_map'][mid], fals['per_map'][mid]
        assert m['bf1_5px'] == pc['BF1_5px'] == pf['bf1_5px']
        assert m['v010_bf1_5px'] == pv['BF1_5px'] == pf['v0_1_0_bf1_5px'] == v0['per_map_bf1_5px'][mid]
        assert m['delta'] == pf['delta'] and m['won'] is True is pf['won']
        assert m['delta'] == pytest.approx(m['bf1_5px'] - m['v010_bf1_5px'], abs=1e-12)
        assert m['v010_coverage'] == pv['coverage']
        for key in ('precision_5px', 'recall_5px', 'coverage', 'median_disp_px', 'ordering_error', 'border_closures',
                    'strict_pointwise_bf1_5px', 'strict_pointwise_precision_5px', 'paired_bf1_5px'):
            assert m[key] == pc[key], (mid, key)
        assert m['eligible_rows'] == pc['n_eligible_rows']
        assert m['scored_tiles'] == summary['reference_counts'][mid]['scored_tiles']
        assert m['paired_arcs'] == summary['reference_counts'][mid]['paired_arcs']
        assert m['ablation_bf1_5px'] == pb['BF1_5px'] and m['ablation_coverage'] == pb['coverage']
        assert m['ablation_strict_pointwise_bf1_5px'] == pb['strict_pointwise_bf1_5px']
        assert m['ablation_won'] is True
    assert sum(m['paired_arcs'] for m in lr['maps']) == 50 and sum(m['scored_tiles'] for m in lr['maps']) == 90

    # The same values are readable in the static page text.
    text = _visible_text(page)
    for needle in (
        'B1.1-C FALSIFICATION_BAR_MET: pooled official BF1@5px 0.7623 vs 0.6867 (+0.0757), 6/6 SearchMaps higher.',
        'v1.1.0 B1.1-C FALSIFICATION_BAR_MET (0.7623 vs 0.6867, 6/6) · 5 fp32 external MIT weights '
        '(63.17 MiB outside Git)',
        'prior_exposed_reread (falsification comparison vs v0.1.0 4d57361)',
        'How to read this (prior-exposed, not held-out).',
        'B1.1-B is a declared ablation row: strictly non-promotable and NOT switched to.',
        'It scores 0.7690 pooled BF1@5px (6/6 maps higher than v0.1.0',
        'strict precision 0.5744 · supplementary, enters no check',
        'strict = n/a (oracle/annotation-prior)',
        '0.9675', '0.8451', '0.6287', '0.5808', '80.57% vs 53.88%',
        'delta_pooled_bf1_5px>=0.03 : met (measured +0.0757)', 'maps_won>=5/6 : met (measured 6/6)',
        summary['comparison_caveat'], summary['ensemble_disclosure'],
    ):
        assert needle in text, f'missing in page text: {needle!r}'
    for m in lr['maps']:
        for shown in (_f(m['bf1_5px']), _f(m['v010_bf1_5px']), _signed(m['delta']),
                      _f(m['strict_pointwise_bf1_5px']), _f(m['ablation_bf1_5px'])):
            assert shown in text, (m['map'], shown)
    assert 'B1.1-B was promoted' not in text and 'held-out estimate' in text


def test_locked_reread_morphometry_values_equal_the_committed_summary(v11: dict, summary: dict, page: str):
    mo = v11['locked_reread']['morphometry']
    src = summary['autonomous_morphometry']
    den, seg, runs = src['pooled']['denominators'], src['pooled']['segments'], src['pooled']['runs']
    assert mo['config'] == src['config'] == 'M23' and mo['arm'] == src['arm'] == 'B1.1-C'
    assert mo['support'] == src['support']
    for key in ('n_maps', 'n_tiles', 'n_tiles_with_stage2_run', 'n_tiles_with_valid_segment', 'tile_abstention_rate',
                'n_runs', 'n_runs_measured', 'run_abstention_rate', 'n_segments_valid', 'n_segments_possible',
                'n_valid_rows', 'n_rows', 'row_abstention_rate'):
        assert mo[key] == den[key], key
    pairs = (('d_peri_nm', 'd_peri_nm', 'd_peri_median_nm'), ('d_peri_dp_nm', 'd_peri_dp_nm', 'd_peri_dp_median_nm'),
             ('h_d', 'H_d', 'H_d'), ('kappa_abs_102', 'kappa_abs_102', 'kappa_abs_102'),
             ('kappa_abs_204', 'kappa_abs_204', 'kappa_abs_204'), ('kappa_abs_408', 'kappa_abs_408', 'kappa_abs_408'))
    for ours, seg_key, run_key in pairs:
        for block, source, n_key in ((mo['segments'][ours], seg[seg_key], 'n_segments'),
                                     (mo['runs'][ours], runs[run_key], 'n_runs')):
            assert block == {'median': source['median'], 'iqr': source['IQR'], 'p25': source['P25'],
                             'p75': source['P75'], 'n': source[n_key]}, (ours, n_key)

    # Display values: M23 d_peri 29.60 nm per segment / 29.63 nm per run, H_d 0.238 / 0.311, 42.18% tile abstention.
    assert _f(mo['segments']['d_peri_nm']['median'], 2) == '29.60' and _f(mo['runs']['d_peri_nm']['median'], 2) == '29.63'
    assert _f(mo['segments']['h_d']['median'], 3) == '0.238' and _f(mo['runs']['h_d']['median'], 3) == '0.311'
    assert _pct(mo['tile_abstention_rate']) == '42.18%'
    assert (mo['n_tiles'], mo['n_tiles_with_valid_segment'], mo['n_runs'], mo['n_runs_measured']) == (294, 170, 523, 486)
    assert [mo['segments'][k]['n'] for k in ('kappa_abs_102', 'kappa_abs_204', 'kappa_abs_408')] == [2537, 2427, 1898]
    assert [mo['runs'][k]['n'] for k in ('kappa_abs_102', 'kappa_abs_204', 'kappa_abs_408')] == [485, 381, 276]
    assert mo['sampling_disclosure'] == (
        'v0.1.0 M20 morphometry is cell-level (n=79 annotated cells), while v1.1.0 M23 is run/segment-level '
        'sampling (n=6 maps) of annotation-free traces. The sampling units differ, so the two sets of medians are '
        'not a like-for-like comparison.')
    assert mo['calibration_disclosure'].startswith('Uncalibrated single-view descriptive readouts')
    assert 'A1 ended in KILL and level L2 stays unmet' in mo['calibration_disclosure']

    text = _visible_text(page)
    for needle in (
        'Autonomous M23 Morphometry — B1.1-C, Annotation-Free (locked re-read)',
        '29.60 nm, IQR 8.53 (n=2,538)', '29.63 nm, IQR 5.77 (n=486)',
        '0.238, IQR 0.156 (n=2,538)', '0.311, IQR 0.122 (n=486)',
        '|kappa| @ 102 nm (1/nm)', '|kappa| @ 204 nm (1/nm)', '|kappa| @ 408 nm (1/nm)',
        f"{_f(seg['kappa_abs_102']['median'], 6)}, IQR {_f(seg['kappa_abs_102']['IQR'], 6)} (n=2,537)",
        f"{_f(seg['kappa_abs_204']['median'], 6)}, IQR {_f(seg['kappa_abs_204']['IQR'], 6)} (n=2,427)",
        f"{_f(seg['kappa_abs_408']['median'], 6)}, IQR {_f(seg['kappa_abs_408']['IQR'], 6)} (n=1,898)",
        f"{_f(runs['kappa_abs_102']['median'], 6)}, IQR {_f(runs['kappa_abs_102']['IQR'], 6)} (n=485)",
        f"{_f(runs['kappa_abs_204']['median'], 6)}, IQR {_f(runs['kappa_abs_204']['IQR'], 6)} (n=381)",
        f"{_f(runs['kappa_abs_408']['median'], 6)}, IQR {_f(runs['kappa_abs_408']['IQR'], 6)} (n=276)",
        'Tile abstention 42.18%', 'M20 vs M23 sampling.', mo['sampling_disclosure'], mo['calibration_disclosure'],
        'descriptive · uncalibrated single view',
    ):
        assert needle in text, f'missing in page text: {needle!r}'


def test_external_weights_values_equal_the_committed_manifest(v11: dict, summary: dict, manifest: dict, page: str):
    w = v11['weights']
    assert w['manifest_ingested'] is True
    assert w['manifest_relpath'] == 'bench/results/2026-12-17-1-19-v11-export-kit/weights_manifest_v11.json'
    assert (REPO_ROOT / w['manifest_relpath']) == WEIGHTS_MANIFEST
    assert w['fetch_script'] == 'scripts/fetch_v11_weights.py' and (REPO_ROOT / w['fetch_script']).is_file()
    assert w['checkpoints'] == [
        {'filename': c['filename'], 'fold': c['fold'], 'bytes': c['bytes'], 'sha256': c['sha256']}
        for c in manifest['checkpoints']]
    assert len(w['checkpoints']) == 5
    assert w['total_bytes'] == manifest['total_bytes'] == 66237432 == sum(c['bytes'] for c in w['checkpoints'])
    assert w['total_mib'] == manifest['total_mib'] == 63.17
    assert w['license'] == manifest['license'] == 'MIT'
    assert w['copyright'] == manifest['copyright'] == 'Copyright (c) 2026 Okayama University'
    assert w['dtype'] == manifest['dtype'] == 'float32' and w['version'] == manifest['version'] == '1.1.0'
    assert w['in_git'] is False is manifest['in_git']
    assert w['release_published'] is False and manifest['release_url_base'] is None
    assert w['frozen_bundle_sha256'] == manifest['frozen_bundle_sha256'] == summary['frozen_bundle_sha256']
    assert w['matches_frozen_bundle'] is True and w['matches_reread'] is True
    assert w['matches_reread_checkpoints'] == '5/5'
    assert {str(c['fold']): c['sha256'] for c in w['checkpoints']} == summary['checkpoint_sha256']
    prov = manifest['data_and_training_provenance']
    assert w['provenance'] == {
        'dataset_doi': prov['dataset_doi'], 'tiles_repo': prov['tiles_repo'], 'tiles_commit': prov['tiles_commit'],
        'training_scheme': prov['training_scheme'], 'locked_dev_maps_used_in_training': 0,
        'sealed_test_maps_used_in_training': 0}
    assert 'url' not in json.dumps(w) and 'source_relpath' not in json.dumps(w)   # no address, no local path

    text = _visible_text(page)
    for needle in (
        'v1.1.0 External Weights Provenance (MIT, outside Git)',
        'Manifest cross-check: 5/5 digests equal the checkpoints used by the locked re-read; frozen bundle digest '
        'matches.',
        'Licence MIT — Copyright (c) 2026 Okayama University.',
        'not published yet; publishing is a human act',
        '66,237,432 B = 63.17 MiB in 5 float32 files, outside Git (in_git = false)',
        'python scripts/fetch_v11_weights.py --from-dir DIR --out weights_v11',
        'python scripts/fetch_v11_weights.py --out weights_v11 --verify-only',
        w['manifest_relpath'], w['frozen_bundle_sha256'], prov['dataset_doi'], prov['tiles_commit'],
        '0 locked · 0 sealed', SEALED_PHRASE, 'equal_1_over_5_inverse_tta4_fp32',
    ):
        assert needle in text, f'missing in page text: {needle!r}'
    for c in manifest['checkpoints']:
        assert f"{c['filename']} {c['fold']} {c['bytes']:,} {c['sha256']}" in text


def test_release_badges_and_cross_workstream_statuses(v11: dict, page: str):
    reg, al, lr = v11['registration'], v11['active_learning'], v11['locked_reread']
    assert _json(REG_SUMMARY)['kill_gate_a1']['status'] == 'KILL'
    assert reg['kill_gate_passed'] is False and lr['sealed_test_touched'] is False
    assert al['status'] == 'MEASURED_LEARNING_CURVES_ONLY' == _json(AL_SUMMARY)['curves']['status']
    assert al['win_criterion_met'] is False and al['paired_wins'] == '3/6'

    header = _visible_text(re.search(r'<header\b.*?</header>', page, re.S).group(0))
    for needle in (
        'v0.1.0 locked_dev_review: 0 weights · strict=L0 · ratified=L1',
        'descriptive_visual_qc_packet · Q_eval = INSUFFICIENT_PACKET',
        'v1.1.0 tune_oof: B1.1-C primary 7/7 PASS · 5 fp32 external weights (63.17 MiB outside Git)',
        'prior_exposed_reread (falsification comparison vs v0.1.0 4d57361)',
        'v1.1.0 B1.1-C FALSIFICATION_BAR_MET (0.7623 vs 0.6867, 6/6) · 5 fp32 external MIT weights '
        '(63.17 MiB outside Git)',
        SEALED_PHRASE,
        'Workstream D AL strictly MEASURED_LEARNING_CURVES_ONLY (3/6 positive BF1, mean delta -0.0030, exploratory '
        'd_peri -1.034 nm 5/6, retrospective tune pool)',
    ):
        assert needle in header, f'missing header badge: {needle!r}'
    text = _visible_text(page)
    assert text.count('INSUFFICIENT_PACKET') >= 2 and text.count(SEALED_PHRASE) >= 2
    assert 'the pre-declared win criterion was not met and no acquisition gain is claimed' in text
    assert REL.required_disclosures(v11) and SEALED_PHRASE in REL.required_disclosures(v11)
    assert 'MEASURED_LEARNING_CURVES_ONLY' in REL.required_disclosures(v11)


# ================================================================ release_check on altered pages
def test_release_check_rejects_a_page_without_a_required_disclosure(v11: dict, page: str):
    needles = REL.required_disclosures(v11)
    assert len(needles) == len(set(needles)) >= 16
    for expected in ('prior_exposed_reread (falsification comparison vs v0.1.0 4d57361)', 'FALSIFICATION_BAR_MET',
                     'prior-exposed', 'not held-out', 'strictly non-promotable', 'n/a (oracle/annotation-prior)',
                     'scripts/fetch_v11_weights.py', 'M20', 'M23', 'Uncalibrated single-view', SEALED_PHRASE,
                     'MEASURED_LEARNING_CURVES_ONLY', v11['locked_reread']['frozen_bundle_sha256'],
                     v11['locked_reread']['comparison_caveat'], v11['locked_reread']['ensemble_disclosure']):
        assert expected in needles, expected
    for needle in needles:
        count, altered = _strip_outside_review_data(page, needle)
        assert count >= 1, needle
        problems = REL.release_check(altered)
        assert f'release disclosure missing: {needle!r}' in problems, needle

    # The shorter phrases inside the sealed-split statement are covered as well.
    for fragment in ('A1 = KILL', 'KILL', 'sealed_test permanently excluded', 'L2 unmet'):
        count, altered = _strip_outside_review_data(page, fragment)
        assert count >= 1
        assert f'release disclosure missing: {SEALED_PHRASE!r}' in REL.release_check(altered), fragment


def test_release_check_rejects_a_page_without_insufficient_packet(page: str):
    count, altered = _strip_outside_review_data(page, 'INSUFFICIENT_PACKET')
    assert count >= 2
    assert REL.release_check(altered) != []


def test_release_check_rejects_injected_banned_content(page: str, tmp_path: Path):
    assert page.count('</footer>') == 1 and page.count('</head>') == 1
    cases = {
        'external_script': page.replace('</head>', '<script src="https://cdn.example.com/x.js"></script></head>'),
        'external_link': page.replace('</footer>', '<a href="https://example.com/more">more</a></footer>'),
        'host_path': page.replace('</footer>', 'see /mn' 't/Public/secret</footer>'),
        'user_path': page.replace('</footer>', 'see /ho' 'me/alice/work</footer>'),
        'rule_id': page.replace('</footer>', 'rule B-8 applies</footer>'),
        'decision_id': page.replace('</footer>', 'see DE' 'C-28</footer>'),
        'internal_split_name': page.replace('</footer>', 'the dev_' 'fold split</footer>'),
        'milestone_jargon': page.replace('</footer>', 'the M4 read</footer>'),
        'team_note_name': page.replace('</footer>', 'see member' '2 notes</footer>'),
        'internal_repo_word': page.replace('</footer>', 'the private work' 'bench</footer>'),
        'lab_pod_name': page.replace('</footer>', 'ran on LC' 'MD</footer>'),
        'banned_bio_word': page.replace('</footer>', 'wall thick' 'ness</footer>'),
        'overclaim': page.replace('</footer>', 'everything reproduces offline</footer>'),
        'unsafe_dom': page.replace('</footer>', '</footer><script>document.body.innerHTML = "a";</script>'),
        'oversize': page + ' ' * (BASE.MAX_BYTES - len(page.encode('utf-8')) + 64),
    }
    for label, altered in cases.items():
        assert altered != page, label
        assert REL.release_check(altered), f'release_check failed to reject {label}'

    # A PNG with a text chunk, and the command line on an altered file.
    good_png = BASE._encode_png_gray([[10, 20], [30, 40]])
    bad_png = good_png[:-12] + BASE._png_chunk(b'tEXt', b'Author\x00Hidden') + good_png[-12:]
    with_png = page.replace('</footer>', f'<img src="data:image/png;base64,{BASE._b64(bad_png)}"></footer>')
    assert REL.release_check(with_png)
    bad_file = tmp_path / 'altered.html'
    bad_file.write_text(_strip_outside_review_data(page, 'not held-out')[1], encoding='utf-8')
    assert REL.main(['--audit-existing', str(bad_file)]) == 1
    bad_file.write_text(cases['external_script'], encoding='utf-8')
    assert REL.main(['--audit-existing', str(bad_file)]) == 1


def _partial_results(tmp_path: Path) -> Path:
    v11_dir = tmp_path / 'results'
    (v11_dir / '2026-12-17-1-19-v11-al').mkdir(parents=True)
    shutil.copy(AL_SUMMARY, v11_dir / '2026-12-17-1-19-v11-al' / 'al_summary.json')
    return v11_dir


def test_release_build_without_the_locked_reread_stays_valid_with_dev_optional(tmp_path: Path, capsys):
    """With ``--dev-optional`` a results folder without the re-read summary still gives a page that passes; it says
    the read is not there. The strict default refuses the same folder and the same page."""
    v11_dir = _partial_results(tmp_path)
    out = tmp_path / 'partial.html'
    build = ['--repo-root', str(REPO_ROOT), '--v11-dir', str(v11_dir), '--out', str(out), '--no-pngs', '--check-page']
    assert REL.main(build) == 1 and not out.exists()                        # strict default: no page
    refused = capsys.readouterr().out
    assert 'RELEASE FAIL' in refused and 'locked_reread_summary.json is missing' in refused
    rc = REL.main(build + ['--dev-optional'])
    assert rc == 0
    text = out.read_text(encoding='utf-8')
    v11 = _review(text)['v11']
    assert 'locked_reread' not in v11 and 'weights' not in v11
    assert REL.required_disclosures(v11) == [] and REL.release_check(text, strict_release=False) == []
    assert 'No locked re-read summary was found.' in _visible_text(text)
    assert 'FALSIFICATION_BAR_MET' not in text and 'id="v11-weights-card"' not in text

    # The partial page itself: refused by the strict audit, accepted only with the explicit opt-out.
    problems = REL.release_check(text)
    assert 'strict release: the page holds no locked_reread record' in problems
    assert 'strict release: the page holds no weights record' in problems
    assert 'strict release: the page carries no release disclosure' in problems
    capsys.readouterr()
    assert REL.main(['--audit-existing', str(out)]) == 1
    assert 'strict release: the page holds no locked_reread record' in capsys.readouterr().out
    assert REL.main(['--audit-existing', str(out), '--dev-optional']) == 0


def test_strict_release_check_rejects_a_page_stripped_of_a_record(page: str, tmp_path: Path):
    assert REL.strict_page_problems(_review(page)['v11']) == []
    match = re.search(r'(<script type="application/json" id="review-data">)(.*?)(</script>)', page, re.S)
    assert match is not None
    for key in REL.STRICT_STATE_KEYS:
        review = json.loads(match.group(2))
        del review['v11'][key]
        block = json.dumps(review, separators=(',', ':')).replace('</', '<\\/')
        altered = page[:match.start(2)] + block + page[match.end(2):]
        assert _review(altered)['v11'].get(key) is None
        assert f'strict release: the page holds no {key} record' in REL.release_check(altered), key
        assert f'strict release: the page holds no {key} record' not in REL.release_check(altered, False), key
    for flag in ('manifest_ingested', 'matches_reread', 'matches_frozen_bundle'):
        review = json.loads(match.group(2))
        review['v11']['weights'][flag] = False
        assert f'strict release: weights.{flag} is not true' in REL.strict_page_problems(review['v11'])
    review = json.loads(match.group(2))
    review['v11']['locked_reread']['status'] = 'FALSIFICATION_BAR_NOT_MET'
    assert any('locked re-read is not' in item for item in REL.strict_page_problems(review['v11']))
    assert len(REL.strict_page_problems({})) == len(REL.STRICT_STATE_KEYS) + 1
    stripped = tmp_path / 'stripped.html'
    review = json.loads(match.group(2))
    del review['v11']['locked_reread']
    stripped.write_text(page[:match.start(2)] + json.dumps(review).replace('</', '<\\/') + page[match.end(2):],
                        encoding='utf-8')
    assert REL.main(['--audit-existing', str(stripped)]) == 1


# ================================================================ strict release mode: the five committed records
class ReleaseTree:
    """A small repository root and a results folder that hold only the five release records, at their paths."""

    def __init__(self, base: Path):
        self.repo = base / 'repo'
        self.repo.mkdir(parents=True)
        self.results = base / 'results'
        self.out = base / 'page.html'
        for rel in REL.CANONICAL_RELPATHS.values():
            target = self.results / rel
            target.parent.mkdir(parents=True)
            shutil.copy(RESULTS / rel, target)

    def path(self, key: str) -> Path:
        return self.results / REL.CANONICAL_RELPATHS[key]

    def edit(self, key: str, change) -> None:
        doc = _json(self.path(key))
        change(doc)
        self.path(key).write_text(json.dumps(doc, indent=1), encoding='utf-8')

    def build(self, *extra) -> int:
        return REL.main(['--repo-root', str(self.repo), '--results-root', str(RESULTS), '--v11-dir',
                         str(self.results), '--out', str(self.out), '--no-pngs', '--check-page', *extra])

    def refused(self, capsys, needle: str) -> None:
        capsys.readouterr()
        assert self.build() == 1
        said = capsys.readouterr().out
        assert 'RELEASE FAIL' in said and needle in said, said
        assert not self.out.exists()


def test_strict_release_builds_from_the_committed_paths(tmp_path: Path, capsys):
    assert sorted(REL.CANONICAL_RELPATHS.values()) == sorted(
        p.relative_to(RESULTS).as_posix() for p in (LOCKED_REREAD, WEIGHTS_MANIFEST, B1_1_SUMMARY, REG_SUMMARY,
                                                    AL_SUMMARY))
    tree = ReleaseTree(tmp_path)
    assert tree.build() == 0
    assert 'CHECK_PAGE PASS' in capsys.readouterr().out
    text = tree.out.read_text(encoding='utf-8')
    v11 = _review(text)['v11']
    assert all(v11.get(key) for key in REL.STRICT_STATE_KEYS)
    assert v11['weights']['manifest_ingested'] is True and v11['weights']['matches_reread'] is True
    assert v11['weights']['matches_frozen_bundle'] is True
    assert REL.release_check(text) == [] and REL.main(['--audit-existing', str(tree.out)]) == 0
    # The records of the page are the adapted committed documents, nothing else.
    records = REL.load_release_records(tree.results, tree.repo)
    assert {key: v11[key] for key in REL.STRICT_STATE_KEYS} == records
    # Without --v11-dir the strict build reads the results folder of the repository.
    default_out = tmp_path / 'default.html'
    assert REL.main(['--repo-root', str(REPO_ROOT), '--out', str(default_out), '--no-pngs', '--check-page']) == 0
    assert _review(default_out.read_text(encoding='utf-8'))['v11']['locked_reread'] == v11['locked_reread']
    # A second copy with the same bytes, and a root copy of the manifest with the same bytes, change nothing.
    twin = tree.results / '2026-12-01-1-19-v11-aaa'
    twin.mkdir()
    shutil.copy(tree.path('b1_1'), twin / 'b1_1_summary.json')
    shutil.copy(tree.path('weights'), tree.repo / 'weights_manifest_v11.json')
    tree.out.unlink()
    assert tree.build() == 0 and tree.out.read_text(encoding='utf-8') == text


@pytest.mark.parametrize('key', ['locked_reread', 'b1_1', 'registration', 'active_learning', 'weights'])
def test_strict_release_fails_closed_without_a_committed_record(tmp_path: Path, capsys, key: str):
    tree = ReleaseTree(tmp_path)
    name = tree.path(key).name
    tree.path(key).unlink()
    tree.refused(capsys, f'{name} is missing')
    # The same file somewhere else in the folder is no substitute for the committed path.
    elsewhere = tree.results / '2026-12-18-1-19-v11-other'
    elsewhere.mkdir()
    shutil.copy(RESULTS / REL.CANONICAL_RELPATHS[key], elsewhere / name)
    tree.refused(capsys, f'{name} is missing')
    shutil.copy(RESULTS / REL.CANONICAL_RELPATHS[key], tree.results / name)
    tree.refused(capsys, f'{name} is missing')


def _decoy_doc(key: str) -> dict:
    doc = _json(RESULTS / REL.CANONICAL_RELPATHS[key])
    doc['decoy'] = True
    return doc


@pytest.mark.parametrize('key', ['locked_reread', 'b1_1', 'registration', 'active_learning', 'weights'])
@pytest.mark.parametrize('place', ['earlier_folder', 'later_folder', 'results_root'])
def test_strict_release_fails_closed_on_a_decoy_record(tmp_path: Path, capsys, key: str, place: str):
    tree = ReleaseTree(tmp_path)
    name = tree.path(key).name
    folder = {'earlier_folder': tree.results / '2026-12-01-1-19-v11-aaa',
              'later_folder': tree.results / '2026-12-31-1-19-v11-zzz', 'results_root': tree.results}[place]
    folder.mkdir(exist_ok=True)
    (folder / name).write_text(json.dumps(_decoy_doc(key)), encoding='utf-8')
    tree.refused(capsys, f'is a second {name} that differs')
    # The opt-out still builds a page from such a folder; it is then a development page, not a release.
    assert tree.build('--dev-optional') == 0


def _swap_digest(doc: dict) -> None:
    doc['checkpoints'][3]['sha256'] = doc['checkpoints'][2]['sha256']


BAD_RECORDS = {
    'reread_schema': ('locked_reread', lambda d: d.update(schema='tb_1_19_v11_locked_reread_summary_v0'), 'schema is'),
    'reread_label': ('locked_reread', lambda d: d.update(label='held_out'), 'label is'),
    'reread_arm': ('locked_reread', lambda d: d.update(primary_arm='B1.1-B'), 'primary_arm is'),
    'reread_status': ('locked_reread', lambda d: d['falsification'].update(status='FALSIFICATION_BAR_NOT_MET'),
                      'status is'),
    'reread_not_passed': ('locked_reread', lambda d: d['falsification'].update(passed=False), 'passed is'),
    'reread_no_arms': ('locked_reread', lambda d: d.pop('arms'), 'does not hold the expected record'),
    'weights_schema': ('weights', lambda d: d.update(schema='weights_v0'), 'schema is'),
    'weights_digest': ('weights', _swap_digest, 'does not list the checkpoint digests of the re-read (4/5)'),
    'weights_bundle': ('weights', lambda d: d.update(frozen_bundle_sha256='0' * 64), 'names another frozen bundle'),
    'weights_no_checkpoints': ('weights', lambda d: d.update(checkpoints=[]), 'does not hold the expected record'),
    'b1_1_schema': ('b1_1', lambda d: d.update(schema='b1_1_v0'), 'schema is'),
    'b1_1_arm': ('b1_1', lambda d: d.update(primary_arm='B1.1-A'), 'primary_arm is'),
    'b1_1_no_arms': ('b1_1', lambda d: d.update(arms={}), 'does not hold the expected record'),
    'registration_no_arms': ('registration', lambda d: d.pop('arms'), 'does not hold the expected record'),
    'al_schema': ('active_learning', lambda d: d.update(schema='al_v0'), 'schema is'),
    'al_no_curves': ('active_learning', lambda d: d.pop('curves'), 'does not hold the expected record'),
}


@pytest.mark.parametrize('case', sorted(BAD_RECORDS))
def test_strict_release_fails_closed_on_a_bad_committed_record(tmp_path: Path, capsys, case: str):
    tree = ReleaseTree(tmp_path)
    key, change, needle = BAD_RECORDS[case]
    tree.edit(key, change)
    tree.refused(capsys, needle)


def test_strict_release_fails_closed_on_unreadable_or_linked_records(tmp_path: Path, capsys, monkeypatch):
    tree = ReleaseTree(tmp_path / 'a')
    tree.path('active_learning').write_text('{"schema": ', encoding='utf-8')
    tree.refused(capsys, 'al_summary.json is not valid JSON')
    tree.path('active_learning').write_text('[1, 2]', encoding='utf-8')
    tree.refused(capsys, 'al_summary.json is not a JSON object')

    tree = ReleaseTree(tmp_path / 'b')
    monkeypatch.setattr(REL, 'V11_MAX_JSON_BYTES', tree.path('locked_reread').stat().st_size)
    tree.refused(capsys, 'locked_reread_summary.json has')
    monkeypatch.undo()

    missing = ReleaseTree(tmp_path / 'c')
    shutil.rmtree(missing.results)
    missing.refused(capsys, 'does not exist')

    tree = ReleaseTree(tmp_path / 'd')
    real = tmp_path / 'd' / 'real_summary.json'
    shutil.move(str(tree.path('registration')), str(real))
    try:
        os.symlink(real, tree.path('registration'))
    except (OSError, NotImplementedError):
        return
    tree.refused(capsys, 'reached through a symbolic link')
    tree = ReleaseTree(tmp_path / 'e')
    folder = tree.path('b1_1').parent
    shutil.move(str(folder), str(tmp_path / 'e' / 'real_folder'))
    os.symlink(tmp_path / 'e' / 'real_folder', folder)
    tree.refused(capsys, 'reached through a symbolic link')


def test_strict_release_fails_closed_on_a_different_root_manifest_copy(tmp_path: Path, capsys):
    tree = ReleaseTree(tmp_path)
    copy = tree.repo / 'weights_manifest_v11.json'
    doc = _json(tree.path('weights'))
    doc['release_url_base'] = 'https://example.com/other'
    copy.write_text(json.dumps(doc, indent=1), encoding='utf-8')
    tree.refused(capsys, 'at the repository root is not byte-identical')
    copy.write_bytes(tree.path('weights').read_bytes() + b'\n')
    tree.refused(capsys, 'at the repository root is not byte-identical')
    # The committed copy changed while the root copy still holds the shipped bytes.
    shutil.copy(WEIGHTS_MANIFEST, copy)
    tree.edit('weights', lambda d: d.update(release_url_base='https://example.com/other'))
    tree.refused(capsys, 'at the repository root is not byte-identical')
    copy.unlink()
    try:
        os.symlink(tree.path('weights'), copy)
    except (OSError, NotImplementedError):
        return
    tree.refused(capsys, 'at the repository root is not a regular file')


# ================================================================ MF-4: frozen outcomes of the release
def _flip_gate_passed(doc: dict) -> None:
    doc['kill_gate_a1']['passed'] = True


def _flip_gate_status(doc: dict) -> None:
    doc['kill_gate_a1']['status'] = 'PASS'


def _flip_arm_passed(doc: dict) -> None:
    doc['kill_gate_a1']['arms']['A11']['passed'] = True


def _drop_arm(doc: dict) -> None:
    del doc['kill_gate_a1']['arms']['A10']


def _flip_al_win(doc: dict) -> None:
    doc['curves']['win_criterion_met'] = True


FROZEN_OUTCOME_FLIPS = {
    'a1_gate_passed': ('registration', _flip_gate_passed, 'kill_gate_a1: passed is True, expected False'),
    'a1_gate_passed_int': ('registration', lambda d: d['kill_gate_a1'].update(passed=0),
                           'kill_gate_a1: passed is 0, expected False'),
    'a1_gate_status': ('registration', _flip_gate_status, "kill_gate_a1: status is 'PASS', expected 'KILL'"),
    'a1_arm_passed': ('registration', _flip_arm_passed, 'kill_gate_a1 arms A11: passed is True, expected False'),
    'a1_arm_missing': ('registration', _drop_arm, 'kill_gate_a1 arms lacks A10'),
    'a1_gate_missing': ('registration', lambda d: d.pop('kill_gate_a1'), 'kill_gate_a1 is missing'),
    'a1_gate_empty': ('registration', lambda d: d.update(kill_gate_a1={}), 'kill_gate_a1 is missing'),
    'reread_sealed_touched': ('locked_reread', lambda d: d.update(sealed_test_touched=True),
                              'sealed_test_touched is True, expected False'),
    'reread_tune_touched': ('locked_reread', lambda d: d.update(tune_touched=True),
                            'tune_touched is True, expected False'),
    'al_win_criterion_met': ('active_learning', _flip_al_win, 'win_criterion_met is True, expected False'),
}


@pytest.mark.parametrize('case', sorted(FROZEN_OUTCOME_FLIPS))
def test_strict_release_refuses_a_flipped_frozen_outcome(tmp_path: Path, capsys, case: str):
    """MF-4: a committed record that keeps its full structure but reports another outcome is refused."""
    tree = ReleaseTree(tmp_path)
    key, change, needle = FROZEN_OUTCOME_FLIPS[case]
    before = _json(tree.path(key))
    tree.edit(key, change)
    after = _json(tree.path(key))
    if case not in ('a1_arm_missing', 'a1_gate_missing', 'a1_gate_empty'):
        assert _shape(before) == _shape(after)                       # only a value changed, the schema is whole
    with pytest.raises(ValueError, match='frozen outcome'):
        REL.load_release_records(tree.results, tree.repo)
    tree.refused(capsys, needle)


def _shape(node):
    """The key structure of a JSON document without its leaf values."""
    if isinstance(node, dict):
        return {k: _shape(v) for k, v in node.items()}
    if isinstance(node, list):
        return [_shape(v) for v in node]
    return None


def test_strict_release_refuses_a1_gate_passed_and_dev_optional_still_builds(tmp_path: Path, capsys):
    """MF-4 (a): only ``kill_gate_a1.passed`` flipped. Strict mode writes nothing; ``--dev-optional`` builds."""
    tree = ReleaseTree(tmp_path)
    assert REL.load_release_records(tree.results, tree.repo)['registration']['kill_gate_passed'] is False
    tree.edit('registration', _flip_gate_passed)
    with pytest.raises(ValueError, match='kill_gate_a1: passed is True, expected False'):
        REL.load_release_records(tree.results, tree.repo)
    capsys.readouterr()
    assert tree.build() == 1 and not tree.out.exists()
    assert 'RELEASE FAIL' in capsys.readouterr().out
    assert tree.build('--dev-optional') == 0 and tree.out.exists()
    text = tree.out.read_text(encoding='utf-8')
    assert _review(text)['v11']['registration']['kill_gate_passed'] is True
    assert REL.release_check(text, strict_release=False) == []
    # The development page is not a release: the strict audit of the same file refuses it.
    assert any('registration.kill_gate_passed is True' in item for item in REL.release_check(text))
    assert REL.main(['--audit-existing', str(tree.out)]) == 1
    assert REL.main(['--audit-existing', str(tree.out), '--dev-optional']) == 0


def _alter_review(page: str, change) -> tuple:
    match = re.search(r'(<script type="application/json" id="review-data">)(.*?)(</script>)', page, re.S)
    assert match is not None
    review = json.loads(match.group(2))
    change(review['v11'])
    block = json.dumps(review, separators=(',', ':')).replace('</', '<\\/')
    return page[:match.start(2)] + block + page[match.end(2):], review['v11']


REVIEW_FLIPS = {
    'kill_gate_passed': (lambda v: v['registration'].update(kill_gate_passed=True),
                         'strict release: registration.kill_gate_passed is True, expected False (frozen outcome)'),
    'kill_gate_passed_stripped': (lambda v: v['registration'].pop('kill_gate_passed'),
                                  'strict release: registration.kill_gate_passed is None, expected False '
                                  '(frozen outcome)'),
    'kill_gate_passed_int': (lambda v: v['registration'].update(kill_gate_passed=0),
                             'strict release: registration.kill_gate_passed is 0, expected False (frozen outcome)'),
    'registration_status': (lambda v: v['registration'].update(status='PASS'),
                            "strict release: registration.status is 'PASS', expected 'FAIL' (frozen outcome)"),
    'sealed_test_touched': (lambda v: v['locked_reread'].update(sealed_test_touched=True),
                            'strict release: locked_reread.sealed_test_touched is True, expected False '
                            '(frozen outcome)'),
    'sealed_test_touched_stripped': (lambda v: v['locked_reread'].pop('sealed_test_touched'),
                                     'strict release: locked_reread.sealed_test_touched is None, expected False '
                                     '(frozen outcome)'),
    'al_status': (lambda v: v['active_learning'].update(status='PASS'),
                  "strict release: active_learning.status is 'PASS', expected 'MEASURED_LEARNING_CURVES_ONLY' "
                  '(frozen outcome)'),
    'al_win': (lambda v: v['active_learning'].update(win_criterion_met=True),
               'strict release: active_learning.win_criterion_met is True, expected False (frozen outcome)'),
}


@pytest.mark.parametrize('case', sorted(REVIEW_FLIPS))
def test_strict_release_check_rejects_a_flipped_outcome_in_review_data(page: str, tmp_path: Path, case: str):
    """MF-4 (d): the embedded ``#review-data`` of a finished page cannot report another outcome either."""
    assert REL.release_check(page, strict_release=True) == []
    change, problem = REVIEW_FLIPS[case]
    altered, v11 = _alter_review(page, change)
    assert _review(altered)['v11'] == v11
    assert problem in REL.strict_page_problems(v11)
    assert problem in REL.release_check(altered, strict_release=True)
    assert problem not in REL.release_check(altered, strict_release=False)
    target = tmp_path / 'altered.html'
    target.write_text(altered, encoding='utf-8')
    assert REL.main(['--audit-existing', str(target)]) == 1


def test_strict_release_requires_the_sealed_and_al_statements_unconditionally(page: str):
    """MF-4: in strict mode the two statements are required whatever the embedded data says."""
    v11 = _review(page)['v11']
    for state in (v11, {}, {'locked_reread': v11['locked_reread']}):
        needles = REL.required_disclosures(state, strict_release=True)
        assert SEALED_PHRASE in needles and REL.AL_STATUS_ONLY in needles
    assert REL.required_disclosures({}) == []
    loose = dict(v11, registration=dict(v11['registration'], kill_gate_passed=True),
                 active_learning=dict(v11['active_learning'], status='PASS'))
    assert SEALED_PHRASE not in REL.required_disclosures(loose)
    assert REL.AL_STATUS_ONLY not in REL.required_disclosures(loose)
    # Flipped data and both statements removed from the visible page: the strict check still asks for them.
    altered, _ = _alter_review(page, lambda v: (v['registration'].update(kill_gate_passed=True),
                                                 v['active_learning'].update(status='PASS')))
    match = re.search(r'<script type="application/json" id="review-data">.*?</script>', altered, re.S)
    head, block, tail = altered[:match.start()], match.group(0), altered[match.end():]

    def hide(text: str) -> str:
        for needle in (SEALED_PHRASE, html.escape(SEALED_PHRASE), REL.AL_STATUS_ONLY):
            text = text.replace(needle, 'x')
        return text

    hidden = hide(head) + block + hide(tail)
    assert SEALED_PHRASE not in _visible_text(hidden) and REL.AL_STATUS_ONLY not in _visible_text(hidden)
    problems = REL.release_check(hidden, strict_release=True)
    assert f'release disclosure missing: {SEALED_PHRASE!r}' in problems
    assert f'release disclosure missing: {REL.AL_STATUS_ONLY!r}' in problems
    loose_problems = REL.release_check(hidden, strict_release=False)
    assert f'release disclosure missing: {SEALED_PHRASE!r}' not in loose_problems
    assert f'release disclosure missing: {REL.AL_STATUS_ONLY!r}' not in loose_problems


# ================================================================ JavaScript: syntax and headless Chrome
def test_release_inline_js_syntax_with_node(page: str, tmp_path: Path):
    node = shutil.which('node')
    if not node:
        pytest.skip('node not installed')
    js_file = tmp_path / 'release_app.js'
    js_file.write_text(_app_js(page), encoding='utf-8')
    proc = subprocess.run([node, '--check', str(js_file)], capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, f'node --check failed: {proc.stderr}'
    assert 'function renderRereadChart()' in _app_js(page) and 'bindRereadControls();' in _app_js(page)


PRE_HOOK = (
    '<script>window.__INIT_ERRORS__=[];'
    'window.addEventListener("error",function(e){window.__INIT_ERRORS__.push(e.message);});'
    'window.addEventListener("unhandledrejection",function(e){window.__INIT_ERRORS__.push(String(e.reason));});'
    '</script>'
)

PROBE = r'''
<script>
(function () {
  var errors = (window.__INIT_ERRORS__ || []).slice();
  var consoleErrors = [];
  ["error", "warn"].forEach(function (level) {
    var orig = console[level];
    console[level] = function () {
      consoleErrors.push(level + ": " + Array.prototype.join.call(arguments, " "));
      orig.apply(console, arguments);
    };
  });
  function all(sel) { return Array.prototype.slice.call(document.querySelectorAll(sel)); }
  function count(sel) { return all(sel).length; }
  function text(sel) { var n = document.querySelector(sel); return n ? n.textContent.replace(/\s+/g, " ").trim() : null; }
  function norm(n) { return n.textContent.replace(/\s+/g, " ").trim(); }
  /* Text of a node with its child elements joined by one space (adjacent blocks carry no whitespace). */
  function parts(n) {
    if (!n.children.length) { return norm(n); }
    return Array.prototype.map.call(n.children, norm).filter(function (t) { return t; }).join(" ");
  }
  function cells(sel) {
    return all(sel).map(function (tr) {
      return Array.prototype.map.call(tr.children, function (td) { return td.textContent.replace(/\s+/g, " ").trim(); });
    });
  }
  function pressed() {
    var out = {};
    all("[data-reread-series]").forEach(function (b) { out[b.getAttribute("data-reread-series")] = b.getAttribute("aria-pressed"); });
    return out;
  }
  function snap() {
    return {
      svgs: count("#chart-reread-maps svg.chart"),
      s0: count("#chart-reread-maps .reread-s0"),
      official: count("#chart-reread-maps .reread-official"),
      strict: count("#chart-reread-maps .reread-strict"),
      ablation: count("#chart-reread-maps .reread-ablation"),
      links: count("#chart-reread-maps .reread-link"),
      hits: count("#chart-reread-maps .reread-hit"),
      order: all("#chart-reread-maps .reread-hit").map(function (n) { return n.getAttribute("data-map"); }),
      deltas: all("#chart-reread-maps .reread-delta").map(function (n) { return n.textContent; }),
      selected_marks: count("#chart-reread-maps .reread-selected"),
      selected_rows: all("#reread-map-table tbody tr.selected-row").map(function (n) { return n.getAttribute("data-map"); }),
      pressed: pressed(),
      sort_active: all("[data-reread-sort].active").map(function (n) { return n.getAttribute("data-reread-sort"); })
    };
  }
  function series(key) { document.querySelector('[data-reread-series="' + key + '"]').click(); }
  function hit(mapId) { return document.querySelector('#chart-reread-maps .reread-hit[data-map="' + mapId + '"]'); }

  setTimeout(function () {
    var res = { errors: errors, console_errors: consoleErrors, checks: {} };
    var k = res.checks;
    try {
      /* Tab 3: the locked re-read card, its chart and its tables */
      document.querySelector('.tab-btn[data-tab="tab-geometry"]').click();
      k.tab_geometry_active = document.getElementById("tab-geometry").classList.contains("active");
      k.reread_card_in_tab3 = count("#tab-geometry #v11-locked-reread-card");
      k.morph_card_in_tab3 = count("#tab-geometry #v11-morph-card");
      k.chart_in_card = count("#v11-locked-reread-card #chart-reread-maps svg.chart");
      k.chart_label = document.querySelector("#chart-reread-maps svg.chart").getAttribute("aria-label");
      k.chart_role = document.querySelector("#chart-reread-maps svg.chart").getAttribute("role");
      k.chart_width = document.querySelector("#chart-reread-maps svg.chart").getBoundingClientRect().width;
      k.chart_title = all("#chart-reread-maps svg.chart text").map(function (n) { return n.textContent; });
      k.legend_buttons = all("[data-reread-series]").map(function (b) { return b.textContent.replace(/\s+/g, " ").trim(); });
      k.initial = snap();
      k.first_hit_label = hit(k.initial.order[0]).getAttribute("aria-label");
      k.pooled_hit_label = hit("pooled").getAttribute("aria-label");

      /* Legend buttons: ablation on, strict off, baseline off, then back */
      series("ablation");
      k.ablation_on = snap();
      k.ablation_tip = hit(k.initial.order[0]).getAttribute("aria-label");
      series("strict");
      k.strict_off = snap();
      series("s0");
      k.s0_off = snap();
      series("official");
      k.official_off = snap();
      series("official"); series("s0"); series("strict");
      k.restored = snap();

      /* Sort toggle */
      document.querySelector('[data-reread-sort="delta"]').click();
      k.sorted_delta = snap();
      document.querySelector('[data-reread-sort="map"]').click();
      k.sorted_map = snap();
      document.querySelector('[data-reread-sort="delta"]').click();

      /* Row selection from the table, from the chart and from the keyboard */
      var rows = all("#reread-map-table tr.clickable");
      k.clickable_rows = rows.map(function (tr) { return tr.getAttribute("data-map"); });
      rows[2].click();
      k.select_row2 = snap();
      rows[4].click();
      k.select_row4 = snap();
      rows[4].click();
      k.deselect_row4 = snap();
      hit(k.clickable_rows[1]).dispatchEvent(new MouseEvent("click", { bubbles: true }));
      k.select_from_chart = snap();
      hit(k.clickable_rows[1]).dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true }));
      k.deselect_by_key = snap();
      hit("pooled").dispatchEvent(new KeyboardEvent("keydown", { key: " ", bubbles: true }));
      k.select_pooled = snap();
      document.querySelector('#reread-map-table tr.pooled-row').click();
      k.deselect_pooled = snap();

      /* Tooltip on hover and on keyboard focus */
      var h0 = hit(k.clickable_rows[0]);
      h0.dispatchEvent(new MouseEvent("mouseenter", { clientX: 200, clientY: 200 }));
      k.tip_hover = { text: document.getElementById("svg-tooltip").textContent, display: document.getElementById("svg-tooltip").style.display };
      h0.dispatchEvent(new MouseEvent("mouseleave", {}));
      k.tip_after_leave = document.getElementById("svg-tooltip").style.display;
      h0.dispatchEvent(new FocusEvent("focus"));
      k.tip_focus = document.getElementById("svg-tooltip").style.display;
      h0.dispatchEvent(new FocusEvent("blur"));
      k.tip_after_blur = document.getElementById("svg-tooltip").style.display;
      k.hit_tabindex = h0.getAttribute("tabindex");
      k.hit_role = h0.getAttribute("role");

      /* Theme toggle redraws the chart and keeps the view state */
      rows[0].click();
      document.getElementById("theme-toggle").click();
      k.dark_theme = document.documentElement.getAttribute("data-theme");
      k.dark = snap();
      document.getElementById("theme-toggle").click();
      rows[0].click();
      document.querySelector('[data-reread-sort="map"]').click();
      series("ablation");
      k.final = snap();

      /* Static tables of tab 3 */
      k.map_table = cells("#reread-map-table tbody tr");
      k.map_table_head = cells("#reread-map-table thead tr")[0];
      k.detail_table = cells("#reread-detail-table tbody tr");
      k.strata_table = cells("#reread-strata-table tbody tr");
      k.strata_names = all("#reread-strata-table tbody tr").map(function (tr) { return parts(tr.children[0]); });
      k.ablation_strata_rows = count("#reread-strata-table tbody tr.ablation-row");
      k.morph_table = cells("#reread-morph-table tbody tr");
      k.morph_table_head = cells("#reread-morph-table thead tr")[0];
      k.morph_card = text("#v11-morph-card");
      k.reread_card = text("#v11-locked-reread-card");
      k.reread_kpis = count("#v11-locked-reread-card .kpi");
      k.morph_kpis = count("#v11-morph-card .kpi");
      k.morph_kpi_text = all("#v11-morph-card .kpi").map(parts);
      k.checks_list = all("#v11-locked-reread-card ul.checks li").map(function (n) { return n.textContent.replace(/\s+/g, " ").trim(); });
      var det = document.querySelector("#v11-locked-reread-card details.more");
      det.open = true;
      k.detail_visible = document.getElementById("reread-detail-table").getBoundingClientRect().height > 0;

      /* Tab 4: the external weights card */
      document.querySelector('.tab-btn[data-tab="tab-provenance"]').click();
      k.tab_provenance_active = document.getElementById("tab-provenance").classList.contains("active");
      k.weights_card_in_tab4 = count("#tab-provenance #v11-weights-card");
      k.weights_table = cells("#weights-table tbody tr");
      k.weights_table_head = cells("#weights-table thead tr")[0];
      k.weights_table_visible = document.getElementById("weights-table").getBoundingClientRect().height > 0;
      k.protocol_table = cells("#weights-protocol-table tbody tr");
      k.weights_card = text("#v11-weights-card");
      k.weights_banners = all("#v11-weights-card .banner").map(function (n) { return n.className; });

      /* Header badges, and the frozen explorer still works next to the release additions */
      k.header_badges = all("header .badges .badge").map(function (n) { return n.textContent.replace(/\s+/g, " ").trim(); });
      k.svg_charts = count("svg.chart");
      document.querySelector('.tab-btn[data-tab="tab-explorer"]').click();
      k.tab_explorer_active = document.getElementById("tab-explorer").classList.contains("active");
      document.getElementById("btn-zoom-in").click();
      k.zoom_in = document.getElementById("zoom-readout").textContent;
      k.external_nodes = count("script[src], link[href], img[src^='http'], iframe");
    } catch (err) {
      res.errors = errors.concat(["probe: " + String(err && err.stack ? err.stack : err)]);
    }
    var out = document.createElement("pre");
    out.id = "chrome-probe-json";
    out.textContent = JSON.stringify(res);
    document.body.appendChild(out);
  }, 450);
})();
</script>
'''


@pytest.fixture(scope='module')
def probe(page: str, tmp_path_factory) -> dict:
    """One headless Chrome run on the release page; returns the probe checks after asserting zero errors."""
    chrome = _find_chrome()
    if not chrome:
        pytest.skip('headless Chrome/Chromium not installed')
    assert page.count('</head>') == 1 and page.count('</body>') == 1
    patched = page.replace('</head>', PRE_HOOK + '</head>').replace('</body>', PROBE + '</body>')
    probe_file = tmp_path_factory.mktemp('v11_release_probe') / 'probe_release.html'
    probe_file.write_text(patched, encoding='utf-8')
    proc = subprocess.run(
        [chrome, '--headless=new', '--no-sandbox', '--disable-gpu', '--window-size=1400,1000',
         '--virtual-time-budget=4000', '--dump-dom', probe_file.as_uri()],
        capture_output=True, text=True, timeout=120,
    )
    m = re.search(r'<pre id="chrome-probe-json">(.*?)</pre>', proc.stdout, re.S)
    assert m is not None, f'headless Chrome probe produced no JSON (rc={proc.returncode}, err={proc.stderr[:300]})'
    result = json.loads(html.unescape(m.group(1)))  # --dump-dom serialises text nodes HTML-escaped
    assert result['errors'] == [], f'JS runtime errors: {result["errors"]}'
    assert result['console_errors'] == [], f'console errors: {result["console_errors"]}'
    return result['checks']


def test_headless_chrome_reread_chart_interactions(probe: dict, v11: dict):
    lr = v11['locked_reread']
    by_delta = [m['map'] for m in sorted(lr['maps'], key=lambda m: -m['delta'])]
    assert by_delta[0] == '20250630_024108' and by_delta != MAP_IDS
    c = next(r for r in lr['rows'] if r['role'] == 'primary' and r['stratum'] == 'pooled')
    deltas = [_signed(m['delta']) for m in lr['maps']] + [_signed(c['delta_vs_v010'])]

    assert probe['tab_geometry_active'] is True
    assert probe['reread_card_in_tab3'] == 1 and probe['morph_card_in_tab3'] == 1 and probe['chart_in_card'] == 1
    assert probe['chart_role'] == 'img' and probe['chart_width'] > 200
    assert probe['chart_label'] == ('Per-SearchMap BF1@5px of the locked re-read: v0.1.0 4d57361 S0 versus B1.1-C '
                                    'official and strict readings')
    assert 'BF1@5px per SearchMap, locked re-read (n = 6 maps)' in probe['chart_title']
    assert any(t.startswith('BF1@5px (axis starts at 0.') for t in probe['chart_title'])
    assert probe['legend_buttons'] == [
        'v0.1.0 4d57361 S0 (annotation-conditioned)', 'B1.1-C official', 'B1.1-C strict (supplementary)',
        'B1.1-B official (non-promotable ablation)']

    on = {'s0': 'true', 'official': 'true', 'strict': 'true', 'ablation': 'false'}
    full = {'svgs': 1, 's0': 7, 'official': 7, 'strict': 7, 'ablation': 0, 'links': 7, 'hits': 7,
            'order': MAP_IDS + ['pooled'], 'deltas': deltas, 'selected_marks': 0, 'selected_rows': [],
            'pressed': on, 'sort_active': ['map']}
    assert probe['initial'] == full
    # The ablation series is off at first and can be switched on; it stays labelled as non-promotable.
    assert probe['ablation_on'] == dict(full, ablation=7, pressed=dict(on, ablation='true'))
    assert 'B1.1-B' not in probe['first_hit_label'] or '(non-promotable ablation)' in probe['first_hit_label']
    assert probe['ablation_tip'].endswith('(non-promotable ablation)')
    assert probe['strict_off'] == dict(full, ablation=7, strict=0, pressed=dict(on, ablation='true', strict='false'))
    assert probe['s0_off'] == dict(full, ablation=7, strict=0, s0=0, links=0,
                                   pressed=dict(on, ablation='true', strict='false', s0='false'))
    assert probe['official_off'] == dict(
        full, ablation=7, strict=0, s0=0, links=0, official=0,
        pressed={'s0': 'false', 'official': 'false', 'strict': 'false', 'ablation': 'true'})
    assert probe['restored'] == dict(full, ablation=7, pressed=dict(on, ablation='true'))

    # Sort toggle: largest difference first, pooled row always last; and back.
    sorted_deltas = [_signed(m['delta']) for m in sorted(lr['maps'], key=lambda m: -m['delta'])] + [deltas[-1]]
    by_delta_view = dict(full, ablation=7, pressed=dict(on, ablation='true'), order=by_delta + ['pooled'],
                         deltas=sorted_deltas, sort_active=['delta'])
    assert probe['sorted_delta'] == by_delta_view
    assert probe['sorted_map'] == dict(full, ablation=7, pressed=dict(on, ablation='true'))

    # Selection: table row -> chart highlight, chart click and keyboard -> table row; a second click clears it.
    assert probe['clickable_rows'] == MAP_IDS
    assert probe['select_row2'] == dict(by_delta_view, selected_marks=1, selected_rows=[MAP_IDS[2]])
    assert probe['select_row4'] == dict(by_delta_view, selected_marks=1, selected_rows=[MAP_IDS[4]])
    assert probe['deselect_row4'] == by_delta_view
    assert probe['select_from_chart'] == dict(by_delta_view, selected_marks=1, selected_rows=[MAP_IDS[1]])
    assert probe['deselect_by_key'] == by_delta_view
    assert probe['select_pooled'] == dict(by_delta_view, selected_marks=1, selected_rows=['pooled'])
    assert probe['deselect_pooled'] == by_delta_view

    # Tooltip text carries the exact values; it shows on hover and on keyboard focus.
    m0 = lr['maps'][0]
    tip = (f"{m0['map']}: B1.1-C official BF1@5px {_f(m0['bf1_5px'])} · v0.1.0 4d57361 S0 {_f(m0['v010_bf1_5px'])} · "
           f"difference {_signed(m0['delta'])} · B1.1-C strict {_f(m0['strict_pointwise_bf1_5px'])} (supplementary) · "
           f"B1.1-B {_f(m0['ablation_bf1_5px'])} (non-promotable ablation)")
    assert probe['tip_hover'] == {'text': tip, 'display': 'block'}
    assert probe['first_hit_label'] == tip
    assert probe['pooled_hit_label'].startswith('Pooled (6 maps): B1.1-C official BF1@5px 0.7623 · '
                                                'v0.1.0 4d57361 S0 0.6867 · difference +0.0757 · B1.1-C strict 0.6287')
    assert probe['tip_after_leave'] == 'none' and probe['tip_focus'] == 'block' and probe['tip_after_blur'] == 'none'
    assert probe['hit_tabindex'] == '0' and probe['hit_role'] == 'button'

    # Theme change redraws the same view; the final state is the initial one.
    assert probe['dark_theme'] == 'dark'
    assert probe['dark'] == dict(by_delta_view, selected_marks=1, selected_rows=[MAP_IDS[0]])
    assert probe['final'] == full


def test_headless_chrome_reread_tables_render_the_committed_values(probe: dict, v11: dict):
    lr = v11['locked_reread']
    rows = {(r['role'], r['stratum']): r for r in lr['rows']}
    c, s, b = rows[('primary', 'pooled')], rows[('baseline', 'pooled')], rows[('ablation', 'pooled')]

    assert probe['map_table_head'] == ['SearchMap', 'v0.1.0S0', 'B1.1-Cofficial', 'Diff.', 'Higher', 'B1.1-Cstrict',
                                       'B1.1-Ccoverage', 'B1.1-Bablation']
    expected = [[m['map'], _f(m['v010_bf1_5px']), _f(m['bf1_5px']), _signed(m['delta']), 'yes',
                 _f(m['strict_pointwise_bf1_5px']), _pct(m['coverage']), _f(m['ablation_bf1_5px'])]
                for m in lr['maps']]
    expected.append(['Pooled (6 maps)', '0.6867', '0.7623', '+0.0757', '6/6', '0.6287', '80.57%', '0.7690'])
    assert probe['map_table'] == expected

    assert len(probe['detail_table']) == 6 and probe['detail_visible'] is True
    for row, m in zip(probe['detail_table'], lr['maps']):
        assert row == [
            m['map'], f"{m['scored_tiles']:,} / {m['paired_arcs']:,}", f"{m['eligible_rows']:,}",
            f"{_f(m['v010_bf1_5px'])} / {_pct(m['v010_coverage'])}",
            f"{_f(m['precision_5px'])} / {_f(m['recall_5px'])}",
            f"{_pct(m['coverage'])} / {_f(m['median_disp_px'], 2)} px",
            f"{_f(m['ordering_error'], 1)} / {m['border_closures']:,}",
            f"{_f(m['strict_pointwise_bf1_5px'])} / {_f(m['strict_pointwise_precision_5px'])}",
            _f(m['paired_bf1_5px']),
            f"{_f(m['ablation_bf1_5px'])} / {_pct(m['ablation_coverage'])} / "
            f"{_f(m['ablation_strict_pointwise_bf1_5px'])}",
        ]

    # The first cell holds a name element and a description element with no whitespace between them, so the
    # probe reads that cell as its child texts joined by one space.
    names = probe['strata_names']
    assert len(names) == len(probe['strata_table']) and all(n.strip() for n in names)
    strata = [[name] + row[1:] for name, row in zip(names, probe['strata_table'])]
    assert len(strata) == 7 and probe['ablation_strata_rows'] == 3
    assert strata[0] == ['v0.1.0 4d57361 S0 annotation-conditioned classical baseline, locked read of v0.1.0',
                         'pooled', '0.6867', '—', '—', '0.9675', '0.5322', '53.88%', '2.00 px', '0.0', '0', 'n/a',
                         'n/a', 'n/a']
    assert strata[1] == ['B1.1-C primary arm, annotation-free', 'pooled', '0.7623', '+0.0757', '6/6', '0.8451',
                         '0.6943', '80.57%', '1.63 px', '0.0', '0', '0.6287', '0.5744', '0.5808']
    assert strata[4] == ['B1.1-B declared ablation row, strictly non-promotable, NOT switched to', 'pooled', '0.7690',
                         '+0.0823', '6/6', '0.8478', '0.7036', '81.15%', '1.61 px', '0.0', '0', '0.6384', '0.5842',
                         '0.6190']
    for shown, row in zip(strata, lr['rows']):
        assert shown[1] == row['stratum'] and shown[2] == _f(row['bf1_5px']) and shown[5] == _f(row['precision_5px'])
        assert shown[6] == _f(row['recall_5px']) and shown[7] == _pct(row['coverage'])
    assert (_f(s['bf1_5px']), _f(c['bf1_5px']), _f(b['bf1_5px'])) == ('0.6867', '0.7623', '0.7690')

    assert probe['reread_kpis'] == 6
    assert probe['checks_list'] == [
        'delta_pooled_bf1_5px>=0.03: met (measured +0.0757)', 'maps_won>=5/6: met (measured 6/6)',
        'border_closures==0: met (measured 0)', 'ordering_error<=0.02: met (measured 0.0)']
    card = probe['reread_card']
    for needle in ('v1.1.0 Locked Re-Read — Falsification Comparison vs v0.1.0 (prior-exposed)',
                   'B1.1-C FALSIFICATION_BAR_MET: pooled official BF1@5px 0.7623 vs 0.6867 (+0.0757), 6/6 '
                   'SearchMaps higher.',
                   'How to read this (prior-exposed, not held-out).', '4/4 checks met',
                   'B1.1-B is a declared ablation row: strictly non-promotable and NOT switched to.',
                   'strict = n/a (oracle/annotation-prior)', lr['comparison_caveat'], lr['ensemble_disclosure']):
        assert needle in card, f'missing rendered text: {needle!r}'


def test_headless_chrome_morphometry_and_weights_tables(probe: dict, v11: dict, manifest: dict):
    mo = v11['locked_reread']['morphometry']

    def cell(stat: dict, digits: int, unit: str = '') -> str:
        return f"{_f(stat['median'], digits)}{unit}, IQR {_f(stat['iqr'], digits)} (n={stat['n']:,})"

    assert probe['morph_table_head'] == ['Quantity (median)', 'Per segment', 'Per run']
    spec = (('d_peri (nm)', 'd_peri_nm', 2, ' nm'), ('d_peri_dp (nm)', 'd_peri_dp_nm', 2, ' nm'), ('H_d', 'h_d', 3, ''),
            ('|kappa| @ 102 nm (1/nm)', 'kappa_abs_102', 6, ''), ('|kappa| @ 204 nm (1/nm)', 'kappa_abs_204', 6, ''),
            ('|kappa| @ 408 nm (1/nm)', 'kappa_abs_408', 6, ''))
    assert probe['morph_table'] == [
        [label, cell(mo['segments'][key], digits, unit), cell(mo['runs'][key], digits, unit)]
        for label, key, digits, unit in spec]
    assert probe['morph_table'][0] == ['d_peri (nm)', '29.60 nm, IQR 8.53 (n=2,538)', '29.63 nm, IQR 5.77 (n=486)']
    assert probe['morph_table'][2] == ['H_d', '0.238, IQR 0.156 (n=2,538)', '0.311, IQR 0.122 (n=486)']
    assert probe['morph_kpis'] == 5
    # Each KPI card is label, value and note elements with no whitespace between them: read them joined.
    kpi_text = probe['morph_kpi_text']
    assert len(kpi_text) == 5
    for kpi, start in zip(kpi_text, ('Tiles traced 294 ', 'Tile abstention 42.18% tiles without a valid segment',
                                     'Runs measured 486/523 7.07% run abstention (short runs)',
                                     'Valid segments 2,538 of ', 'Valid rows 240,190/241,668 ')):
        assert kpi.startswith(start), f'KPI card text {kpi!r} does not start with {start!r}'
    for needle in ('Autonomous M23 Morphometry — B1.1-C, Annotation-Free (locked re-read)', 'Tile abstention',
                   '42.18%', '486/523', '7.07% run abstention (short runs)', '2,538', '240,190/241,668',
                   'M20 vs M23 sampling.', mo['sampling_disclosure'], mo['calibration_disclosure']):
        assert needle in probe['morph_card'], f'missing rendered text: {needle!r}'

    # Tab 4: the external weights table shows exactly the manifest rows.
    assert probe['tab_provenance_active'] is True and probe['weights_card_in_tab4'] == 1
    assert probe['weights_table_visible'] is True
    assert probe['weights_table_head'] == ['File', 'Fold', 'Bytes', 'SHA-256']
    assert probe['weights_table'] == [
        [c['filename'], str(c['fold']), f"{c['bytes']:,}", c['sha256']] for c in manifest['checkpoints']]
    assert sum(int(r[2].replace(',', '')) for r in probe['weights_table']) == 66237432
    assert probe['weights_banners'] == ['banner ok', 'banner warn']
    protocol = {row[0]: row[1] for row in probe['protocol_table']}
    prov = manifest['data_and_training_provenance']
    assert protocol['Image data'] == f"ORNL, DOI {prov['dataset_doi']}"
    assert protocol['Tiles'] == f"{prov['tiles_repo']} at commit {prov['tiles_commit']}"
    assert protocol['Training scheme'] == prov['training_scheme']
    assert protocol['Locked or sealed maps used in training'] == '0 locked · 0 sealed'
    assert protocol['Ensemble rule'] == 'equal_1_over_5_inverse_tta4_fp32'
    assert protocol['Thresholds / TTA'] == 't_int = 0.5, t_bnd = 0.35, TTA 4'
    assert protocol['Training epochs in the re-read'] == '0'
    assert protocol['Predictions hashed before references opened'] == 'true'
    assert protocol['sealed_test touched / tune touched'] == 'false / false'
    assert protocol['Sealed split'] == SEALED_PHRASE
    assert protocol['Re-read run'] == '294 tiles predicted on cuda; 536.5 s prediction + 10.6 s scoring'
    card = probe['weights_card']
    for needle in ('v1.1.0 External Weights Provenance (MIT, outside Git)',
                   'Manifest cross-check: 5/5 digests equal the checkpoints used by the locked re-read; frozen '
                   'bundle digest matches.',
                   'Licence MIT — Copyright (c) 2026 Okayama University.',
                   f"frozen_bundle_sha256: {manifest['frozen_bundle_sha256']}",
                   'Total: 66,237,432 B = 63.17 MiB in 5 float32 files, outside Git (in_git = false)',
                   'Workstream D AL strictly MEASURED_LEARNING_CURVES_ONLY (3/6 positive BF1, mean delta -0.0030, '
                   'exploratory d_peri -1.034 nm 5/6, retrospective tune pool).'):
        assert needle in card, f'missing rendered text: {needle!r}'

    # Header badges and the frozen explorer next to the release additions.
    badges = probe['header_badges']
    assert 'prior_exposed_reread (falsification comparison vs v0.1.0 4d57361)' in badges
    assert ('v1.1.0 B1.1-C FALSIFICATION_BAR_MET (0.7623 vs 0.6867, 6/6) · 5 fp32 external MIT weights '
            '(63.17 MiB outside Git)') in badges
    assert SEALED_PHRASE in badges
    assert 'descriptive_visual_qc_packet · Q_eval = INSUFFICIENT_PACKET' in badges
    assert any(t.startswith('Workstream D AL strictly MEASURED_LEARNING_CURVES_ONLY') for t in badges)
    assert probe['svg_charts'] == 8          # 7 charts of the frozen explorer on real v1.1.0 summaries + the re-read
    assert probe['tab_explorer_active'] is True
    if HAS_RAW_CROPS and HAS_RAW_OVERLAY:
        assert probe['zoom_in'] == '1.25x'
    else:  # clean clone: with no raw view loaded the viewer may stay at its initial zoom
        assert probe['zoom_in'] in ('1.25x', '1.00x')
    assert probe['external_nodes'] == 0
