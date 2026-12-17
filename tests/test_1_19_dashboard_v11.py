# Copyright (c) 2026 Okayama University
# SPDX-License-Identifier: MIT
"""Verification suite for Challenge 1.19 v1.1.0 interactive offline Cryo-EM Explorer."""
from __future__ import annotations

import base64
import html
import importlib.util
import json
import re
import shutil
import struct
import subprocess
import sys
import zlib
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / 'scripts' / 'tb_1_19_dashboard_v11.py'
SRC_DIR = REPO_ROOT / 'src'
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

try:
    from mic_agent import public_export  # noqa: E402
except ImportError:  # a clean clone may ship without the export checker
    public_export = None

# A clean clone may ship without the raw display crops; assertions that need them stay exact when present.
HAS_RAW_CROPS = (REPO_ROOT / 'bench' / 'results' / '2026-12-16-1-19-rd-m4-locked' / 'locked_display_crops.json').is_file()
HAS_PAPER_PNGS = any(
    sum(1 for p in (REPO_ROOT / rel).glob('fig*_paper.png')) >= 5
    for rel in (Path('docs') / 'assets', Path('submission') / 'challenge_1_19' / 'figures')
)


def _load_mod():
    spec = importlib.util.spec_from_file_location('tb_1_19_dashboard_v11', SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


DASH = _load_mod()


def _extract_review_data(html_text: str) -> dict:
    m = re.search(r'<script type="application/json" id="review-data">(.*?)</script>', html_text, re.S)
    assert m is not None, 'review-data script block missing'
    return json.loads(m.group(1))


def _extract_app_js(html_text: str) -> str:
    scripts = re.findall(r'<script(?![^>]*application/json)[^>]*>(.*?)</script>', html_text, re.S)
    assert len(scripts) == 1, f'expected exactly 1 app <script>, got {len(scripts)}'
    return scripts[0]


def _png_chunk_types(raw: bytes) -> list[bytes]:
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


def _find_chrome() -> str | None:
    for name in ('google-chrome', 'chromium', 'chromium-browser'):
        hit = shutil.which(name)
        if hit:
            return hit
    return None


@pytest.fixture(scope='module')
def built_default_html(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp('v11_default') / 'explorer.html'
    rc = DASH.main(['--repo-root', str(REPO_ROOT), '--out', str(out), '--check-page'])
    assert rc == 0
    assert out.is_file()
    return out


@pytest.fixture(scope='module')
def built_v11_html(tmp_path_factory) -> Path:
    base = tmp_path_factory.mktemp('v11_ingested')
    v11_dir = base / 'v11_results'
    v11_dir.mkdir()
    payload = {
        'version': 'v1.1.0-rc1',
        'dose_curve': {
            'rho_inter_view': 0.042,
            'required_dose_e_per_a2': 0.78,
            'points': [
                {'length_nm': 102, 'single_view_dm': 0.42, 'fused_2view_dm': 0.58, 'denoised_gap_retention': 0.91},
                {'length_nm': 204, 'single_view_dm': 0.73, 'fused_2view_dm': 1.02, 'denoised_gap_retention': 0.94},
                {'length_nm': 306, 'single_view_dm': 1.04, 'fused_2view_dm': 1.46, 'denoised_gap_retention': 0.96},
                {'length_nm': 408, 'single_view_dm': 1.89, 'fused_2view_dm': 2.61, 'denoised_gap_retention': 0.97},
            ],
        },
        'registration': {
            'A00': {'median_px': 8.29, 'p90_px': 11.12, 'auc': 0.602, 'status': 'FAIL'},
            'A10': {'median_px': 1.45, 'p90_px': 3.20, 'auc': 0.942, 'status': 'PASS'},
            'A11': {'median_px': 1.18, 'p90_px': 2.85, 'auc': 0.961, 'status': 'PASS'},
        },
        'geometry': {
            'S0': {'conditioning': 'Prior-conditioned', 'bf1_5px': 0.6867, 'coverage': 0.5388, 'status': 'L1'},
            'B1': {'conditioning': 'Autonomous (zero prior)', 'bf1_5px': 0.7810, 'coverage': 0.7420, 'status': 'PASS'},
            'B2': {'conditioning': 'Annotation-conditioned refiner', 'bf1_5px': 0.7950, 'coverage': 0.8120, 'status': 'PASS'},
        },
        'active_learning': {
            'budgets_k': [8, 16, 24, 40],
            'uniform_bf1': [0.58, 0.65, 0.70, 0.74],
            'acquired_bf1': [0.62, 0.70, 0.74, 0.77],
            'paired_wins': '5/6',
            'status': 'PASS',
        },
        'overlays': [
            {
                'cell': 'Tile_30529034_32_c517_0',
                'arm': 'B1 Autonomous',
                'bf1_5px': 0.785,
                'om_pts': [[120, 120], [820, 120], [820, 720], [120, 720]],
                'im_pts': [[145, 145], [795, 145], [795, 695], [145, 695]],
                'note': 'Autonomous 2-stage predicted OM/IM contours.',
            },
            {
                'id': 'v11_synth_cell',
                'label': 'v1.1.0 Synthetic Check Crop',
                'map': '20250630_035030',
                'cell': 'Tile_v11_synth_c1',
                'tile': 'Tile_v11_synth',
                'defocus': '-10 um',
                'media': 'MOPSglu',
                'd_peri_nm': 31.4,
                'split': 'tune_oof',
                'image': [[(r + c) % 256 for c in range(32)] for r in range(32)],
                'om_pts': [[4, 4], [28, 4], [28, 28], [4, 28]],
                'im_pts': [[8, 8], [24, 8], [24, 24], [8, 24]],
            },
        ],
    }
    (v11_dir / 'v11_summary.json').write_text(json.dumps(payload), encoding='utf-8')
    out = base / 'explorer_v11.html'
    rc = DASH.main([
        '--repo-root', str(REPO_ROOT),
        '--v11-dir', str(v11_dir),
        '--out', str(out),
        '--check-page',
    ])
    assert rc == 0
    return out


def test_default_build_size_hygiene_and_locked_facts(built_default_html: Path):
    raw = built_default_html.read_bytes()
    assert len(raw) < DASH.MAX_BYTES < DASH.HARD_MIB_LIMIT

    html_text = raw.decode('utf-8')
    assert DASH.self_check(html_text) == []

    # Official repo public_export.check_page and _scan_content must also pass with 0 findings.
    if public_export is not None:
        _, fields, problems, good = public_export.check_page(raw)
        assert problems == {}
        assert len(fields) == 0
        if HAS_RAW_CROPS:
            assert good >= 6  # at least full cell + 5 crops (+ 5 paper figures when present)
        elif HAS_PAPER_PNGS:
            assert good >= 5  # clean clone: the paper figures alone

        scan_html = {'findings': [], 'warnings': []}
        public_export._scan_content('docs/dashboard/index.html', raw, scan_html)
        assert scan_html['findings'] == []

        scan_py = {'findings': [], 'warnings': []}
        public_export._scan_content('scripts/tb_1_19_dashboard_v11.py', SCRIPT_PATH.read_bytes(), scan_py)
        assert scan_py['findings'] == []

    # Verify required scientific facts & disclosures are present in the single offline page.
    for required in (
        'strict=L0',
        'ratified=L1',
        'INSUFFICIENT_PACKET',
        '2.58',
        '8.29',
        '9.09',
        '0.602',
        '0.100',
        'FAIL',
        '20250629_232628',
        '20250630_022609',
        '20250630_024108',
        '48.46%',
        '48.37%',
        '45.18%',
        '23/23 @ 4d57361',
        '22/23 unchanged + 1 PEP 562',
        'sealed_test',
        '10.13139/ORNLNCCS/3025229',
        'Pending v1.1.0',
    ):
        assert required in html_text, f'missing expected content: {required!r}'

    # Zero unsafe DOM sinks or external references anywhere in source.
    assert '.innerHTML' not in html_text
    assert 'https://' not in html_text
    assert 'http://' not in html_text


def test_embedded_png_chunk_hygiene(built_default_html: Path):
    review = _extract_review_data(built_default_html.read_text(encoding='utf-8'))
    images = review['images']
    if HAS_RAW_CROPS:
        assert len(images) >= 6
    elif HAS_PAPER_PNGS:
        assert len(images) >= 5  # clean clone: the paper figures alone
    allowed = {b'IHDR', b'PLTE', b'tRNS', b'IDAT', b'IEND'}
    for idx, payload in enumerate(images):
        raw = base64.b64decode(payload, validate=True)
        chunks = _png_chunk_types(raw)
        assert chunks[0] == b'IHDR' and chunks[-1] == b'IEND'
        assert set(chunks) <= allowed, f'images[{idx}] has disallowed chunks: {set(chunks) - allowed}'


def test_self_check_rejects_all_forbidden_patterns(built_default_html: Path, tmp_path: Path):
    clean = built_default_html.read_text(encoding='utf-8')
    assert DASH.self_check(clean) == []

    bad_cases = [
        ('external_cdn', clean.replace('</head>', '<script src="https://cdn.example.com/x.js"></script></head>')),
        ('private_path', clean.replace('Offline', 'Offline /mn' 't/Public/secret')),
        ('home_path', clean.replace('Offline', 'Offline /ho' 'me/alice/work')),
        ('jargon_rule_id', clean.replace('Offline', 'Offline B-8 note')),
        ('jargon_g1a', clean.replace('Offline', 'Offline G1a screen')),
        ('jargon_dev_fold', clean.replace('Offline', 'Offline dev_fold split')),
        ('jargon_m1', clean.replace('Offline', 'Offline M1 summary')),
        ('jargon_m4', clean.replace('Offline', 'Offline M4 read')),
        ('jargon_post_m4', clean.replace('Offline', 'Offline post-M4 refactor')),
        ('personal_name', clean.replace('Offline', 'Offline wong-' 'ziyi')),
        ('banned_bio_word', clean.replace('Offline', 'Offline wall thickness')),
        ('unsafe_innerhtml', clean.replace('</script>', 'var x=document.body; x.innerHTML="a";</script>', 1)),
        ('oversize', clean + (' ' * (DASH.MAX_BYTES - len(clean.encode('utf-8')) + 64))),
    ]
    for label, mutated in bad_cases:
        findings = DASH.self_check(mutated)
        assert findings, f'self_check failed to reject {label}'

    # Inject a PNG with a disallowed tEXt chunk and confirm rejection.
    good_png = DASH._encode_png_gray([[10, 20], [30, 40]])
    text_chunk = DASH._png_chunk(b'tEXt', b'Author\x00Hidden')
    bad_png = good_png[:-12] + text_chunk + good_png[-12:]
    mut_png = clean.replace('</footer>', f'<img src="data:image/png;base64,{DASH._b64(bad_png)}"></footer>')
    assert DASH.self_check(mut_png), 'self_check failed to reject PNG with tEXt chunk'

    # CLI --audit-existing must return non-zero on bad HTML.
    bad_file = tmp_path / 'bad.html'
    bad_file.write_text(bad_cases[0][1], encoding='utf-8')
    assert DASH.main(['--audit-existing', str(bad_file)]) == 1


def test_v11_dir_ingestion_and_graceful_empty_mode(built_v11_html: Path, tmp_path: Path):
    raw = built_v11_html.read_bytes()
    assert len(raw) < DASH.MAX_BYTES
    html_text = raw.decode('utf-8')
    assert DASH.self_check(html_text) == []
    if public_export is not None:
        _, fields, problems, _ = public_export.check_page(raw)
        assert problems == {} and len(fields) == 0

    review = _extract_review_data(html_text)
    assert review['v11']['available'] is True
    assert review['v11']['version'] == 'v1.1.0-rc1'
    if HAS_RAW_CROPS:
        assert review['v11']['overlays_loaded'] == 2
    else:  # clean clone: the overlay drawn on a raw view has no view to attach to; the synthetic crop loads
        assert review['v11']['overlays_loaded'] == 1
    assert len(review['v11']['dose_curve']['points']) == 4
    assert len(review['v11']['registration']['arms']) == 3
    assert len(review['v11']['geometry']['arms']) == 3
    assert review['v11']['active_learning']['budgets_k'] == [8, 16, 24, 40]

    # Graceful empty / --no-pngs mode without bench/results must still pass check_page.
    empty_root = tmp_path / 'empty_repo'
    empty_root.mkdir()
    out_empty = tmp_path / 'empty.html'
    rc = DASH.main(['--repo-root', str(empty_root), '--out', str(out_empty), '--no-pngs', '--check-page'])
    assert rc == 0
    assert DASH.self_check(out_empty.read_text(encoding='utf-8')) == []


def test_inline_js_syntax_with_node(built_default_html: Path, tmp_path: Path):
    node = shutil.which('node')
    if not node:
        pytest.skip('node not installed')
    js_code = _extract_app_js(built_default_html.read_text(encoding='utf-8'))
    js_file = tmp_path / 'explorer_app.js'
    js_file.write_text(js_code, encoding='utf-8')
    proc = subprocess.run([node, '--check', str(js_file)], capture_output=True, text=True, timeout=15)
    assert proc.returncode == 0, f'node --check failed: {proc.stderr}'


def _run_chrome_dom_probe(html_path: Path, tmp_path: Path, expect_v11: bool) -> dict:
    chrome = _find_chrome()
    if not chrome:
        pytest.skip('headless Chrome/Chromium not installed')

    html_text = html_path.read_text(encoding='utf-8')
    pre_hook = (
        '<script>window.__INIT_ERRORS__=[];'
        'window.addEventListener("error",function(e){window.__INIT_ERRORS__.push(e.message);});'
        'window.addEventListener("unhandledrejection",function(e){window.__INIT_ERRORS__.push(String(e.reason));});'
        '</script>'
    )
    probe = r'''
<script>
(function () {
  var errors = (window.__INIT_ERRORS__ || []).slice();
  var origErr = console.error;
  console.error = function () {
    errors.push("console.error: " + Array.prototype.join.call(arguments, " "));
    origErr.apply(console, arguments);
  };
  setTimeout(function () {
    try {
      var res = { errors: errors, checks: {} };
      var c = document.getElementById("cryo-canvas");
      var ctx = c.getContext("2d");
      var d = ctx.getImageData(0, 0, c.width, c.height).data;
      var nonBg = 0;
      for (var i = 0; i < d.length; i += 16) {
        if (d[i] !== 10 || d[i + 1] !== 14 || d[i + 2] !== 19) { nonBg++; }
      }
      res.checks.canvas_non_bg = nonBg;

      /* Zoom +, -, Reset, wheel, and drag pan */
      document.getElementById("btn-zoom-in").click();
      res.checks.zoom_in = document.getElementById("zoom-readout").textContent;
      document.getElementById("btn-zoom-out").click();
      document.getElementById("btn-zoom-reset").click();
      res.checks.zoom_reset = document.getElementById("zoom-readout").textContent;

      var rect = c.getBoundingClientRect();
      c.dispatchEvent(new MouseEvent("mousedown", { clientX: rect.left + 100, clientY: rect.top + 100 }));
      window.dispatchEvent(new MouseEvent("mousemove", { clientX: rect.left + 140, clientY: rect.top + 120 }));
      window.dispatchEvent(new MouseEvent("mouseup", {}));
      c.dispatchEvent(new MouseEvent("mousemove", { clientX: rect.left + rect.width / 2, clientY: rect.top + rect.height / 2 }));
      res.checks.hud_pos = document.getElementById("hud-pos").textContent;
      res.checks.hud_phys = document.getElementById("hud-phys").textContent;

      /* Contrast / brightness sliders */
      var cs = document.getElementById("contrast-slider");
      cs.value = "1.6"; cs.dispatchEvent(new Event("input"));
      var bs = document.getElementById("brightness-slider");
      bs.value = "20"; bs.dispatchEvent(new Event("input"));
      res.checks.contrast = document.getElementById("contrast-val").textContent;
      res.checks.brightness = document.getElementById("brightness-val").textContent;
      document.getElementById("btn-wl-reset").click();

      /* Layer checkboxes */
      var v11Cb = document.getElementById("layer-v11");
      res.checks.v11_disabled = v11Cb.disabled;
      ["raw", "om", "im", "atlas", "dperi", "scale"].forEach(function (k) {
        var cb = document.getElementById("layer-" + k);
        cb.click(); cb.click();
      });

      /* Filters, sorting, thumbnail click */
      var thumbs = document.querySelectorAll(".thumb-card");
      res.checks.thumb_count = thumbs.length;
      if (thumbs.length > 1) { thumbs[1].click(); }
      var stSel = document.getElementById("filter-status");
      stSel.value = "BELOW50"; stSel.dispatchEvent(new Event("change"));
      res.checks.below50_count = document.querySelectorAll(".thumb-card").length;
      stSel.value = "ALL"; stSel.dispatchEvent(new Event("change"));
      res.checks.strip_text = document.getElementById("thumb-strip").textContent;
      res.checks.inspector_text = document.getElementById("cell-inspector").textContent;
      res.checks.figure_imgs = document.querySelectorAll(".figs-grid img").length;
      res.checks.figure_absent_notes = Array.prototype.filter.call(document.querySelectorAll("p.note"), function (n) {
        return n.textContent.indexOf("Paper figures not embedded in this build") === 0;
      }).length;
      var sortTh = document.querySelector("th.sortable");
      if (sortTh) { sortTh.click(); sortTh.click(); }

      /* Tab switching & SVG DOM checks */
      ["tab-physics", "tab-geometry", "tab-provenance", "tab-explorer"].forEach(function (tid) {
        document.querySelector('.tab-btn[data-tab="' + tid + '"]').click();
        res.checks["tab_" + tid] = document.getElementById(tid).classList.contains("active");
      });
      res.checks.svg_count = document.querySelectorAll("svg.chart").length;
      res.checks.dm_circles = document.querySelectorAll("#chart-dm circle").length;
      res.checks.rule2_rects = document.querySelectorAll("#chart-rule2-maps rect").length;
      res.checks.qacq_rects = document.querySelectorAll("#chart-qacquire rect").length;
      res.checks.v11_dose_svgs = document.querySelectorAll("#v11-dose-slot svg.chart").length;
      res.checks.v11_al_svgs = document.querySelectorAll("#v11-al-slot svg.chart").length;
      res.checks.v11_dose_warn = document.querySelectorAll("#v11-dose-slot .banner.warn").length;
      res.checks.v11_dose_text = document.getElementById("v11-dose-slot").textContent;
      res.checks.v11_al_warn = document.querySelectorAll("#v11-al-slot .banner.warn").length;
      res.checks.v11_al_ok = document.querySelectorAll("#v11-al-slot .banner.ok").length;
      res.checks.v11_al_text = document.getElementById("v11-al-slot").textContent;
      res.checks.v11_geom_text = document.getElementById("v11-geom-reg-slot").textContent;
      res.checks.v11_geom_warn = document.querySelectorAll("#v11-geom-reg-slot .banner.warn").length;
      res.checks.v11_geom_tables = document.querySelectorAll("#v11-geom-reg-slot table").length;
      res.checks.v11_geom_rows = document.querySelectorAll("#v11-geom-reg-slot tbody tr").length;
      res.checks.header_badges = document.querySelector("header .badges").textContent;

      /* Theme toggle + AL metric toggle */
      document.getElementById("theme-toggle").click();
      res.checks.dark_theme = document.documentElement.getAttribute("data-theme");
      document.getElementById("theme-toggle").click();
      document.querySelector('[data-al-metric="quotas"]').click();

      var out = document.createElement("pre");
      out.id = "chrome-probe-json";
      out.textContent = JSON.stringify(res);
      document.body.appendChild(out);
    } catch (err) {
      var outE = document.createElement("pre");
      outE.id = "chrome-probe-json";
      outE.textContent = JSON.stringify({ errors: errors.concat([String(err)]), checks: {} });
      document.body.appendChild(outE);
    }
  }, 450);
})();
</script>
'''
    patched = html_text.replace('</head>', pre_hook + '</head>').replace('</body>', probe + '</body>')
    probe_file = tmp_path / (f'probe_{html_path.stem}.html')
    probe_file.write_text(patched, encoding='utf-8')
    proc = subprocess.run(
        [
            chrome, '--headless=new', '--no-sandbox', '--disable-gpu',
            '--virtual-time-budget=2500', '--dump-dom', f'file://{probe_file}',
        ],
        capture_output=True, text=True, timeout=60,
    )
    m = re.search(r'<pre id="chrome-probe-json">(.*?)</pre>', proc.stdout, re.S)
    assert m is not None, f'headless Chrome probe produced no JSON (rc={proc.returncode}, err={proc.stderr[:300]})'
    result = json.loads(html.unescape(m.group(1)))  # --dump-dom serialises text nodes HTML-escaped
    assert result['errors'] == [], f'JS runtime errors: {result["errors"]}'
    return result['checks']


EMPTY_STRIP_TEXT = 'No specimens match the current filters.'
EMPTY_INSPECTOR_TEXT = 'No specimen selected.'
EMPTY_HUD_TEXT = 'Move cursor over micrograph for exact (x, y) px'


def _assert_raw_view_state(checks: dict, n_views: int, n_below50: int) -> None:
    """At least one raw view is embedded: the canvas shows it and every thumbnail is listed."""
    assert n_views > 0
    assert checks['canvas_non_bg'] > 1000
    assert checks['thumb_count'] == n_views
    assert checks['below50_count'] == n_below50
    assert checks['zoom_in'] == '1.25x'
    assert 'px' in checks['hud_pos'] and 'nm' in checks['hud_phys']
    assert EMPTY_STRIP_TEXT not in checks['strip_text']
    assert checks['inspector_text'] != EMPTY_INSPECTOR_TEXT


def _assert_empty_view_state(checks: dict) -> None:
    """No raw view is embedded (a clean clone ships without the display crops): the exact empty state.

    The canvas then holds the background and one line of placeholder text
    ("No cryo-EM display crops provided in this bundle."), so the count of sampled non-background pixels is
    above 0 (the text was drawn) and far below the count of any embedded micrograph. The exact count depends on
    the installed font, so it is bounded on both sides and the DOM texts are compared exactly.
    """
    assert checks['thumb_count'] == 0
    assert checks['below50_count'] == 0
    assert checks['strip_text'] == EMPTY_STRIP_TEXT
    assert checks['inspector_text'] == EMPTY_INSPECTOR_TEXT
    assert 0 < checks['canvas_non_bg'] < 1000
    assert checks['zoom_in'] == '1.00x'  # the zoom control has no view to act on
    assert checks['hud_pos'] == EMPTY_HUD_TEXT


def _assert_figure_state(checks: dict) -> None:
    """The paper figures are either all rendered or replaced by the stated note, never silently missing."""
    if HAS_PAPER_PNGS:
        assert checks['figure_imgs'] == 5
        assert checks['figure_absent_notes'] == 0
    else:
        assert checks['figure_imgs'] == 0
        assert checks['figure_absent_notes'] >= 1


def test_headless_chrome_dom_interactions_default(built_default_html: Path, tmp_path: Path):
    checks = _run_chrome_dom_probe(built_default_html, tmp_path, expect_v11=False)
    if HAS_RAW_CROPS:
        _assert_raw_view_state(checks, n_views=6, n_below50=5)
    else:  # clean clone without the raw display crops
        _assert_empty_view_state(checks)
    _assert_figure_state(checks)
    assert checks['zoom_reset'] == '1.00x'
    assert checks['contrast'] == '1.60x'
    assert checks['brightness'] == '20'
    assert checks['v11_disabled'] is True
    assert checks['tab_tab-physics'] is True
    assert checks['tab_tab-geometry'] is True
    assert checks['tab_tab-provenance'] is True
    assert checks['tab_tab-explorer'] is True
    assert checks['svg_count'] == 6
    assert checks['dm_circles'] == 6
    assert checks['rule2_rects'] == 12
    assert checks['qacq_rects'] == 12
    assert checks['v11_dose_svgs'] == 0
    assert checks['v11_al_svgs'] == 0
    assert checks['dark_theme'] == 'dark'


def test_headless_chrome_dom_interactions_v11(built_v11_html: Path, tmp_path: Path):
    checks = _run_chrome_dom_probe(built_v11_html, tmp_path, expect_v11=True)
    assert checks['v11_disabled'] is False
    if HAS_RAW_CROPS:
        _assert_raw_view_state(checks, n_views=7, n_below50=5)
    else:  # clean clone: the one synthetic check crop of the fixture brings its own 32 x 32 px image
        _assert_raw_view_state(checks, n_views=1, n_below50=0)
        assert checks['strip_text'].startswith('v1.1.0 Synthetic Check Crop')
    _assert_figure_state(checks)
    assert checks['v11_dose_svgs'] == 1
    assert checks['v11_al_svgs'] == 1
    assert checks['svg_count'] == 8


# ---------------------------------------------------------------- real v1.1.0 artifact integration
REAL_RESULTS = REPO_ROOT / 'bench' / 'results'
REAL_B1_1 = REAL_RESULTS / '2026-12-17-1-19-v11-b1-1' / 'b1_1_summary.json'
REAL_REG = REAL_RESULTS / '2026-12-17-1-19-v11-reg' / 'a1_registration_summary.json'
REAL_AL = REAL_RESULTS / '2026-12-17-1-19-v11-al' / 'al_summary.json'


@pytest.fixture(scope='module')
def built_real_html(tmp_path_factory) -> Path:
    for p in (REAL_B1_1, REAL_REG, REAL_AL):
        assert p.is_file(), f'committed v1.1.0 summary missing: {p}'
    out = tmp_path_factory.mktemp('v11_real') / 'explorer_real.html'
    rc = DASH.main([
        '--repo-root', str(REPO_ROOT),
        '--v11-dir', str(REAL_RESULTS),
        '--out', str(out),
        '--check-page',
    ])
    assert rc == 0
    return out


def test_real_v11_artifacts_adapter_values_and_hygiene(built_real_html: Path):
    raw = built_real_html.read_bytes()
    assert len(raw) < 10_000_000
    assert len(raw) < DASH.MAX_BYTES < DASH.HARD_MIB_LIMIT
    html_text = raw.decode('utf-8')
    assert DASH.self_check(html_text) == []
    if public_export is not None:
        _, fields, problems, _ = public_export.check_page(raw)
        assert problems == {} and len(fields) == 0
        scan = {'findings': [], 'warnings': []}
        public_export._scan_content('docs/dashboard/index.html', raw, scan)
        assert scan['findings'] == []
        scan_py = {'findings': [], 'warnings': []}
        public_export._scan_content('scripts/tb_1_19_dashboard_v11.py', SCRIPT_PATH.read_bytes(), scan_py)
        assert scan_py['findings'] == []

    v11 = _extract_review_data(html_text)['v11']
    assert v11['available'] is True and v11['real_artifacts'] is True
    assert v11['dose_curve'] is None and v11['overlays_loaded'] == 0

    # Geometry: values must equal the committed summary, primary arm first, matched S0 last.
    src = json.loads(REAL_B1_1.read_text(encoding='utf-8'))
    geom = v11['geometry']
    assert [a['arm'] for a in geom['arms']] == ['B1.1-C', 'B1.1-B', 'B1.1-A', 'S0']
    assert geom['primary_arm'] == src['primary_arm'] == 'B1.1-C'
    assert geom['split'] == 'selection_biased_tune_oof'
    assert geom['weights_count'] == 5 == len(src['checkpoint_sha256s'])
    assert geom['weights_note'] == '5 fp32 external MIT checkpoints (63.17 MiB, outside Git)'
    assert geom['promotion_gate_passed'] is True
    by_arm = {a['arm']: a for a in geom['arms']}
    s0_bf1 = src['baseline_S0']['strata']['pooled']['BF1_5px']
    for name in ('B1.1-C', 'B1.1-B', 'B1.1-A'):
        pooled = src['arms'][name]['pooled']
        row = by_arm[name]
        assert row['bf1_5px'] == pooled['BF1_5px']
        assert row['strict_bf1_5px'] == pooled['strict_pointwise_bf1_5px']
        assert row['strict_precision_5px'] == pooled['strict_pointwise_precision_5px']
        assert row['coverage'] == pooled['coverage']
        assert row['median_disp_px'] == pooled['median_disp_px']
        assert row['min_per_map_bf1_5px'] == min(v['BF1_5px'] for v in src['arms'][name]['per_map'].values())
        assert row['delta_vs_s0'] == pytest.approx(pooled['BF1_5px'] - s0_bf1, abs=1e-12)
        assert row['status'] == src['promotion_gate_5fold']['arms'][name]['status']
    assert by_arm['B1.1-C']['gate_summary'] == '7/7' and by_arm['B1.1-C']['status'] == 'PASS'
    assert by_arm['B1.1-C']['primary'] is True and by_arm['B1.1-B']['role'] == 'ablation'
    assert by_arm['B1.1-A']['gate_summary'] == '6/7' and by_arm['B1.1-A']['status'] == 'FAIL'
    assert by_arm['S0']['status'] == 'BASELINE' and by_arm['S0']['bf1_5px'] == s0_bf1
    assert round(by_arm['B1.1-C']['bf1_5px'], 4) == 0.7548
    assert round(by_arm['B1.1-C']['strict_bf1_5px'], 4) == 0.6408

    # Registration: compact arms list from the gate subset; no raw per-arc / per-pair arrays.
    rsrc = json.loads(REAL_REG.read_text(encoding='utf-8'))
    reg = v11['registration']
    assert isinstance(reg['arms'], list) and [a['arm'] for a in reg['arms']] == ['A00', 'A10', 'A11']
    for row in reg['arms']:
        a = rsrc['arms']['primary_earlier_disjoint'][row['arm']]
        assert row['median_px'] == a['median_residual_px']
        assert row['p90_px'] == a['p90_residual_px']
        assert row['auc'] == a['auc_vs_180_null']
        assert row['n_arcs'] == a['n_arcs_measured'] and row['n_maps'] == a['n_maps']
        assert row['status'] == 'FAIL'
    assert rsrc['kill_gate_a1']['status'] == 'KILL'
    assert reg['status'] == 'FAIL' and reg['kill_gate_passed'] is False
    assert reg['kill_gate_status'] == 'CLOSED — A1 KILL · L2 unmet'
    for banned_key in ('arcs', 'pairs', 'per_map', 'residuals', 'known_shift_rows', 'bit_identity'):
        assert banned_key not in reg
    assert len(json.dumps(reg)) < 2000

    # Active learning: measured curves and an honest verdict derived from the committed summary.
    asrc = json.loads(REAL_AL.read_text(encoding='utf-8'))
    curves = asrc['curves']
    al = v11['active_learning']
    assert al['budgets_k'] == asrc['protocol']['k_budgets'] == [8, 16, 24, 40]
    assert al['uniform_bf1'] == [curves['per_k']['uniform'][str(k)]['bf1_5px']['mean'] for k in al['budgets_k']]
    assert al['acquired_bf1'] == [
        curves['per_k']['label_free_active'][str(k)]['bf1_5px']['mean'] for k in al['budgets_k']
    ]
    assert al['paired_wins'] == '3/6' == f"{curves['wins_positive_mean_delta']}/{curves['n_units']}"
    assert al['win_criterion_met'] is False is curves['win_criterion_met']
    assert al['status'] == 'MEASURED_LEARNING_CURVES_ONLY' == curves['status']
    assert al['mean_delta_bf1'] == curves['mean_paired_delta_bf1_5px']
    assert round(al['mean_delta_bf1'], 4) == -0.0030
    assert round(al['exploratory_d_peri_delta_nm'], 3) == -1.034
    assert al['exploratory_d_peri_units'] == '5/6'
    assert al['scope_note'] == 'retrospective annotated-tile pool, tune_oof'

    # Split-separated header badges and provenance KPIs; no blanket zero-weights claim.
    for required in (
        'v0.1.0 locked_dev_review: 0 weights · strict=L0 · ratified=L1',
        'v1.1.0 tune_oof: B1.1-C primary 7/7 PASS · 5 fp32 external weights (63.17 MiB outside Git)',
        'v1.1.0 Reg: A1 KILL · L2 unmet · sealed_test UNOPENED',
        'v1.1.0 AL: retrospective 3/6 (criterion not met)',
        'v0.1.0 weights required',
        'v1.1.0 weights required',
        '23/23 @ 4d57361',
    ):
        assert required in html_text, f'missing expected content: {required!r}'
    assert '0 model weights' not in html_text
    assert 'Model weights required' not in html_text
    assert '.innerHTML' not in html_text and 'https://' not in html_text and 'http://' not in html_text


def test_real_v11_discovery_ignores_non_v11_and_oversize_json(tmp_path: Path):
    root = tmp_path / 'results'
    (root / '2026-12-17-1-19-v11-al').mkdir(parents=True)
    (root / '2026-12-16-1-19-rd-m4-locked').mkdir()
    (root / '2026-12-17-1-19-v11-big').mkdir()
    (root / '2026-12-17-1-19-v11-al' / 'deep').mkdir()
    shutil.copy(REAL_AL, root / '2026-12-17-1-19-v11-al' / 'al_summary.json')
    # Same file names outside the v11 pattern, too deep, or oversize must never be ingested.
    decoy = {'arms': {'B1.1-C': {'pooled': {'BF1_5px': 0.999}}}, 'primary_arm': 'B1.1-C'}
    (root / '2026-12-16-1-19-rd-m4-locked' / 'b1_1_summary.json').write_text(json.dumps(decoy), encoding='utf-8')
    (root / '2026-12-17-1-19-v11-al' / 'deep' / 'b1_1_summary.json').write_text(json.dumps(decoy), encoding='utf-8')
    big = dict(decoy, pad='x' * DASH.V11_MAX_JSON_BYTES)
    (root / '2026-12-17-1-19-v11-big' / 'b1_1_summary.json').write_text(json.dumps(big), encoding='utf-8')
    (root / '2026-12-17-1-19-v11-al' / 'frozen_bundle.json').write_text(
        json.dumps({'version': 'v9.9.9-decoy', 'geometry': {'S0': {'bf1_5px': 0.1}}}), encoding='utf-8')

    found = DASH._discover_v11_real(root)
    assert sorted(found) == ['al_summary.json']
    state = DASH._load_v11_dir(str(root), [], [])
    assert state['available'] is True and state['real_artifacts'] is True
    assert state['version'] == 'v1.1.0'
    assert state['geometry'] is None and state['registration'] is None and state['dose_curve'] is None
    assert state['active_learning']['paired_wins'] == '3/6'

    # A folder that directly holds a real summary is also recognised.
    direct = DASH._load_v11_dir(str(root / '2026-12-17-1-19-v11-al'), [], [])
    assert direct['real_artifacts'] is True and direct['active_learning']['win_criterion_met'] is False


def test_headless_chrome_real_v11_artifacts(built_real_html: Path, tmp_path: Path):
    assert Path('/usr/bin/google-chrome').is_file() or _find_chrome(), 'headless Chrome is required for this test'
    checks = _run_chrome_dom_probe(built_real_html, tmp_path, expect_v11=True)
    assert checks['v11_disabled'] is True  # no overlays are embedded from the summaries
    if HAS_RAW_CROPS:
        _assert_raw_view_state(checks, n_views=6, n_below50=5)
    else:  # clean clone without the raw display crops
        _assert_empty_view_state(checks)
    _assert_figure_state(checks)
    assert checks['svg_count'] == 7  # 6 default charts + the measured AL curve; no dose-curve chart
    for tab in ('tab-physics', 'tab-geometry', 'tab-provenance', 'tab-explorer'):
        assert checks[f'tab_{tab}'] is True

    # Dose slot: honest closed banner, no chart.
    assert checks['v11_dose_svgs'] == 0 and checks['v11_dose_warn'] == 1
    assert (
        'CLOSED — Multi-View Dose Curve Not Run (A1 Registration KILL · L2 unmet · sealed_test UNOPENED)'
        in checks['v11_dose_text']
    )

    # AL slot: warn banner (never an ok banner), measured curve drawn.
    assert checks['v11_al_warn'] == 1 and checks['v11_al_ok'] == 0 and checks['v11_al_svgs'] == 1
    assert (
        '3/6 paired wins — criterion (>=5/6) NOT MET (MEASURED_LEARNING_CURVES_ONLY, retrospective tune_oof pool)'
        in checks['v11_al_text']
    )
    assert '-1.034 nm, 5/6, exploratory only' in checks['v11_al_text']
    assert '-0.0030' in checks['v11_al_text']

    # Geometry / registration slot: two tables, 3 registration + 4 geometry rows, real values.
    assert checks['v11_geom_tables'] == 2 and checks['v11_geom_rows'] == 7
    assert checks['v11_geom_warn'] == 2
    geom_text = checks['v11_geom_text']
    for required in (
        'CLOSED — A1 KILL · L2 unmet',
        'B1.1-C 7/7 PASS — selection_biased_tune_oof',
        '5 fp32 external MIT checkpoints (63.17 MiB, outside Git)',
        'Strict BF1@5px', 'Min Map',
        '0.7548', '0.6408', '0.6071', '7/7 PASS',
        '0.7607', '0.6461', '6/7 FAIL', '0.7047', 'BASELINE',
        '4.70 px', '4.16 px', '2.29 px', '0.732', '0.736', '0.773',
    ):
        assert required in geom_text, f'missing rendered value: {required!r}'

    badges = checks['header_badges']
    assert 'v0.1.0 locked_dev_review: 0 weights' in badges
    assert 'B1.1-C primary 7/7 PASS · 5 fp32 external weights' in badges
    assert 'A1 KILL · L2 unmet · sealed_test UNOPENED' in badges
    assert 'retrospective 3/6 (criterion not met)' in badges
    assert '0 model weights' not in badges
