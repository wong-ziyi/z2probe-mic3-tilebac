# Copyright (c) 2026 Okayama University
# SPDX-License-Identifier: MIT
"""Checks of the Challenge 1.19 v1.1.0 external weights manifest and of ``scripts/fetch_v11_weights.py``.

The fetcher is exercised through its command line on a small synthetic manifest (local folders and a loopback HTTP
server), so no network and no real checkpoint is needed. One further test verifies the five real float32 checkpoints
offline when they are present and is skipped in a clean clone.
"""
from __future__ import annotations

import ast
import hashlib
import http.server
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import threading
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

FETCH_REL = 'scripts/fetch_v11_weights.py'
MANIFEST_REL = 'bench/results/2026-12-17-1-19-v11-export-kit/weights_manifest_v11.json'
FETCH = REPO_ROOT / FETCH_REL
MANIFEST = REPO_ROOT / MANIFEST_REL
FROZEN_BUNDLE = REPO_ROOT / 'bench/results/2026-12-17-1-19-v11-freeze/frozen_bundle.json'
LOCKED_REREAD = REPO_ROOT / 'bench/results/2026-12-17-1-19-v11-locked-reread/locked_reread_summary.json'
REAL_CKPT_DIRS = (REPO_ROOT / 'runs/1_19_v11/checkpoints/b1_r1', REPO_ROOT / 'runs/1_19_v11/checkpoints/b1_5fold')

SCHEMA = 'tb_1_19_v11_weights_manifest_v1'
REPORT_SCHEMA = 'tb_1_19_v11_weights_fetch_report_v1'
TOTAL_BYTES = 66_237_432
NEW_FILES = (FETCH_REL, 'tests/test_1_19_v11_weights.py', 'tests/test_1_19_dashboard_v11_release.py')
HEADER = '# Copyright (c) 2026 Okayama University\n# SPDX-License-Identifier: MIT\n'
ALLOWED_IMPORTS = {'__future__', 'argparse', 'hashlib', 'json', 'os', 'pathlib', 're', 'shutil', 'sys', 'tempfile',
                   'urllib.parse', 'urllib.request'}
# Words that must never appear in released code; each is split so that this file does not contain them either.
BANNED_WORDS = ('DE' 'C-', 'CS' 'P-', 'JA' 'D-', 'LC' 'MD', 'member' '1', 'member' '2', 'work' 'bench', '/mn' 't/',
                '/ho' 'me/')
BANNED_NAME = 'oka' 'yama'
PASS_STATUSES = {'verified', 'already_verified', 'copied_verified', 'downloaded_verified'}


def _load_fetch_module():
    spec = importlib.util.spec_from_file_location('fetch_v11_weights', FETCH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


FETCH_MOD = _load_fetch_module()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json(path: Path):
    return json.loads(path.read_text(encoding='utf-8'))


def _run(*args, cwd=None, script: Path = FETCH) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if not k.lower().endswith('_proxy')}
    return subprocess.run([sys.executable, str(script), *map(str, args)], capture_output=True, text=True,
                          timeout=180, cwd=cwd, env=env)


def _report(proc: subprocess.CompletedProcess) -> dict:
    report = json.loads(proc.stdout)
    assert report['schema'] == REPORT_SCHEMA
    assert report['exit_code'] == proc.returncode and report['ok'] is (proc.returncode == 0)
    return report


def _listing(folder: Path) -> list:
    return sorted(p.name for p in folder.iterdir()) if folder.is_dir() else []


def _symlink(target: Path, link: Path) -> None:
    try:
        os.symlink(target, link, target_is_directory=target.is_dir())
    except (OSError, NotImplementedError):
        pytest.skip('symbolic links are not available here')


# ================================================================ synthetic fixture
SYNTH_SIZES = (3_001, 70_001, 5, (1 << 20) + 4_097, 2 << 20)  # crosses and exactly meets the 1 MiB chunk size


def _payload(name: str, size: int) -> bytes:
    seed = hashlib.sha256(name.encode('utf-8')).digest()
    return (seed * (size // len(seed) + 1))[:size]


class Synth:
    """Five small synthetic checkpoints in ``src`` and a manifest that describes them."""

    def __init__(self, root: Path):
        self.root = root
        self.src = root / 'src_weights'
        self.src.mkdir()
        self.out = root / 'out_weights'
        self.names = [f'synth_fold_{i}.pt' for i in range(len(SYNTH_SIZES))]
        self.data = {n: _payload(n, s) for n, s in zip(self.names, SYNTH_SIZES)}
        for name, blob in self.data.items():
            (self.src / name).write_bytes(blob)
        self.doc = {
            'schema': SCHEMA,
            'version': '0.0.0-synthetic',
            'release_url_base': None,
            'total_bytes': sum(SYNTH_SIZES),
            'checkpoints': [
                {'filename': n, 'fold': i, 'bytes': len(self.data[n]),
                 'sha256': hashlib.sha256(self.data[n]).hexdigest(), 'url': None}
                for i, n in enumerate(self.names)
            ],
        }
        self.manifest = self.write_manifest(self.doc)

    def write_manifest(self, doc, name: str = 'synthetic_manifest.json') -> Path:
        path = self.root / name
        path.write_text(doc if isinstance(doc, str) else json.dumps(doc), encoding='utf-8')
        return path

    def assert_out_is_exact(self, folder: Path = None) -> None:
        folder = folder or self.out
        assert _listing(folder) == self.names
        for name in self.names:
            assert (folder / name).read_bytes() == self.data[name]
            assert not (folder / name).is_symlink()


@pytest.fixture()
def synth(tmp_path: Path) -> Synth:
    return Synth(tmp_path)


class _Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):  # keep the test output quiet
        pass

    def do_GET(self):  # noqa: N802  name fixed by the base class
        self.server.hits.append(self.path)
        route = self.server.routes.get(self.path)
        if route is None:
            self.send_error(404)
            return
        status, headers, body = route
        self.send_response(status)
        for key, value in headers.items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture()
def server(synth: Synth):
    """A loopback HTTP server with one sub-path per behaviour; ``bad`` is the single file served wrongly."""
    srv = http.server.ThreadingHTTPServer(('127.0.0.1', 0), _Handler)
    srv.hits, srv.routes = [], {}
    bad = synth.names[1]
    for name, blob in synth.data.items():
        good = (200, {'Content-Length': str(len(blob))}, blob)
        flipped = blob[:-1] + bytes([blob[-1] ^ 0x01])
        variants = {
            'good': good,
            'tampered': (200, {'Content-Length': str(len(blob))}, flipped),
            'wronglen': (200, {'Content-Length': str(len(blob) + 3)}, blob + b'abc'),
            'nolen_long': (200, {}, blob + b'x' * 10),
            'nolen_short': (200, {}, blob[:-2]),
            'truncated': (200, {'Content-Length': str(len(blob))}, blob[:-7]),
            'redir_ok': (302, {'Location': f'/good/{name}'}, b''),
            'redir_http': (302, {'Location': f'http://example.com/{name}'}, b''),
            'redir_ftp': (302, {'Location': f'ftp://example.com/{name}'}, b''),
            'redir_file': (302, {'Location': 'file:///etc/hostname'}, b''),
        }
        for kind, route in variants.items():
            srv.routes[f'/{kind}/{name}'] = good if (name != bad and not kind.startswith('redir_ok')) else route
        srv.routes[f'/notfound/{name}'] = good if name != bad else None
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    srv.base = f'http://127.0.0.1:{srv.server_address[1]}'
    srv.bad = bad
    try:
        yield srv
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=10)


# ================================================================ release hygiene of the new files
def test_new_files_have_mit_header_and_no_private_words():
    for rel in NEW_FILES:
        text = (REPO_ROOT / rel).read_text(encoding='utf-8')
        assert text.startswith(HEADER), rel
        for word in BANNED_WORDS:
            assert word not in text, (rel, word)
        assert BANNED_NAME not in text.replace('Okayama University', '').lower(), rel
        ast.parse(text, filename=rel, feature_version=(3, 10))
    manifest_text = MANIFEST.read_text(encoding='utf-8')
    for word in BANNED_WORDS:
        assert word not in manifest_text, word
    assert BANNED_NAME not in manifest_text.replace('Okayama University', '').lower()


def test_fetch_script_uses_only_the_allowed_standard_library():
    tree = ast.parse(FETCH.read_text(encoding='utf-8'))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0
            imported.add(node.module)
        elif isinstance(node, ast.Call):
            fn = node.func
            name = fn.attr if isinstance(fn, ast.Attribute) else fn.id if isinstance(fn, ast.Name) else ''
            assert name not in ('import_module', '__import__', 'eval', 'exec'), name
    assert imported <= ALLOWED_IMPORTS, imported - ALLOWED_IMPORTS


def test_public_export_scans_are_clean():
    if public_export is None:
        pytest.skip('mic_agent.public_export is not part of this checkout')
    for rel in (*NEW_FILES, MANIFEST_REL):
        out = {'findings': [], 'warnings': []}
        public_export._scan_content(rel, (REPO_ROOT / rel).read_bytes(), out)
        assert out['findings'] == [], rel
    out = {'findings': [], 'warnings': []}
    public_export._check_python(REPO_ROOT, list(NEW_FILES), out)
    assert out['findings'] == []


# ================================================================ the committed manifest
def test_manifest_declares_external_mit_float32_weights():
    doc = _json(MANIFEST)
    assert doc['schema'] == SCHEMA
    assert doc['in_git'] is False
    assert doc['license'] == 'MIT'
    assert doc['copyright'] == 'Copyright (c) 2026 Okayama University'
    assert doc['dtype'] == 'float32'
    assert doc['total_bytes'] == TOTAL_BYTES
    assert doc['total_mib'] == 63.17 == round(TOTAL_BYTES / (1024 * 1024), 2)
    assert doc['release_url_base'] is None  # nothing is published by the repository itself
    ckpts = doc['checkpoints']
    assert [c['filename'] for c in ckpts] == [f'b1_fold_{i}.pt' for i in range(5)]
    assert [c['fold'] for c in ckpts] == [0, 1, 2, 3, 4]
    assert sum(c['bytes'] for c in ckpts) == TOTAL_BYTES
    assert len({c['sha256'] for c in ckpts}) == 5
    for c in ckpts:
        assert c['in_git'] is False and c['dtype'] == 'float32' and c['url'] is None
    # The fetcher's own validation accepts the committed manifest unchanged.
    entries = FETCH_MOD.validate_manifest(doc)
    assert [(e['filename'], e['bytes'], e['sha256']) for e in entries] == [
        (c['filename'], c['bytes'], c['sha256']) for c in ckpts]
    assert not any(p.suffix == '.pt' for p in MANIFEST.parent.iterdir())  # the kit folder holds no weights
    prov = doc['data_and_training_provenance']
    assert prov['locked_dev_maps_used_in_training'] == 0 and prov['sealed_test_maps_used_in_training'] == 0


def test_manifest_matches_frozen_bundle():
    doc = _json(MANIFEST)
    bundle_path = REPO_ROOT / doc['frozen_bundle_path']
    assert bundle_path == FROZEN_BUNDLE
    if not bundle_path.is_file():
        pytest.skip('the frozen bundle is not part of this checkout')
    assert doc['frozen_bundle_sha256'] == _sha256(bundle_path)
    bundle = _json(bundle_path)
    assert bundle['checkpoints_total_bytes'] == doc['total_bytes'] == TOTAL_BYTES
    assert bundle['checkpoints_total_mib'] == doc['total_mib'] == 63.17
    assert sorted(bundle['checkpoints']) == ['0', '1', '2', '3', '4']
    matched = 0
    for c in doc['checkpoints']:
        frozen = bundle['checkpoints'][str(c['fold'])]
        assert c['sha256'] == frozen['sha256']
        assert c['bytes'] == frozen['bytes']
        assert c['source_relpath'] == frozen['path'] and Path(frozen['path']).name == c['filename']
        assert frozen['in_git'] is False and frozen['dtype'] == c['dtype'] == 'float32'
        matched += 1
    assert matched == 5
    if LOCKED_REREAD.is_file():  # the same five files are the ones the locked re-read loaded
        reread = _json(LOCKED_REREAD)
        assert reread['frozen_bundle_sha256'] == doc['frozen_bundle_sha256']
        assert reread['checkpoint_sha256'] == {str(c['fold']): c['sha256'] for c in doc['checkpoints']}


def test_manifest_matches_split_folds():
    doc = _json(MANIFEST)
    prov = doc['data_and_training_provenance']
    split_path = REPO_ROOT / prov['split_path']
    if not split_path.is_file():
        pytest.skip('the split file is not part of this checkout')
    assert prov['split_sha256'] == _sha256(split_path)
    split = _json(split_path)
    folds = {f['fold']: f for f in split['folds']}
    assert sorted(folds) == [0, 1, 2, 3, 4]
    tune = sorted(m for group in split['groups'] for m in group)
    assert prov['tune_maps'] == tune and len(tune) == split['counts']['tune'] == 10
    held_back = set(split['locked_dev']) | set(split['sealed_test'])
    for c in doc['checkpoints']:
        roles = c['split_roles']
        assert set(roles) == {'fit', 'early_stop', 'calibration', 'eval'}
        used = []
        for role, maps in roles.items():
            assert maps == folds[c['fold']][role], (c['filename'], role)
            used += maps
        assert sorted(used) == tune          # each fold uses every tune map exactly once
        assert not set(used) & held_back     # and no locked or sealed map


# ================================================================ --from-dir
def test_from_dir_copies_and_verifies_all_files(synth: Synth):
    proc = _run('--manifest', synth.manifest, '--out', synth.out, '--from-dir', synth.src, '--json')
    assert proc.returncode == 0, proc.stderr
    report = _report(proc)
    assert report['mode'] == 'from-dir'
    assert report['n_expected'] == report['n_verified'] == 5
    assert report['bytes_expected'] == report['bytes_verified'] == sum(SYNTH_SIZES)
    assert report['manifest_sha256'] == _sha256(synth.manifest)
    assert [f['filename'] for f in report['files']] == synth.names
    for row, entry in zip(report['files'], synth.doc['checkpoints']):
        assert row['status'] == 'copied_verified' and row['ok'] is True
        assert (row['bytes'], row['sha256']) == (entry['bytes'], entry['sha256'])
    assert report['unexpected_entries'] == [] and report['error'] is None
    synth.assert_out_is_exact()

    # A second run keeps the verified files (same inode, same mtime) and reports them as already verified.
    before = {n: ((synth.out / n).stat().st_ino, (synth.out / n).stat().st_mtime_ns) for n in synth.names}
    again = _run('--manifest', synth.manifest, '--out', synth.out, '--from-dir', synth.src, '--json')
    assert again.returncode == 0
    assert {f['status'] for f in _report(again)['files']} == {'already_verified'}
    assert before == {n: ((synth.out / n).stat().st_ino, (synth.out / n).stat().st_mtime_ns) for n in synth.names}

    # Without --json the report is plain text and still ends in PASS.
    text = _run('--manifest', synth.manifest, '--out', synth.out, '--verify-only')
    assert text.returncode == 0 and 'PASS: 5/5 checkpoints verified' in text.stdout


def test_from_dir_searches_several_folders_in_order(synth: Synth, tmp_path: Path):
    second = tmp_path / 'second_src'
    second.mkdir()
    for name in synth.names[2:]:
        shutil.move(str(synth.src / name), str(second / name))
    proc = _run('--manifest', synth.manifest, '--out', synth.out, '--from-dir', synth.src, second, '--json')
    assert proc.returncode == 0, proc.stderr
    sources = [Path(f['source']).parent for f in _report(proc)['files']]
    assert sources == [synth.src, synth.src, second, second, second]
    synth.assert_out_is_exact()


@pytest.mark.parametrize('damage, status', [
    ('flip_last_byte', 'sha256_mismatch'),
    ('flip_first_byte', 'sha256_mismatch'),
    ('one_byte_short', 'size_mismatch'),
    ('one_byte_long', 'size_mismatch'),
    ('empty', 'size_mismatch'),
    ('missing', 'missing_source'),
])
def test_from_dir_refuses_a_damaged_source_and_leaves_no_residue(synth: Synth, damage: str, status: str):
    bad = synth.names[3]  # the multi-chunk file
    blob = synth.data[bad]
    damaged = {
        'flip_last_byte': blob[:-1] + bytes([blob[-1] ^ 0x80]),
        'flip_first_byte': bytes([blob[0] ^ 0x01]) + blob[1:],
        'one_byte_short': blob[:-1],
        'one_byte_long': blob + b'\x00',
        'empty': b'',
    }
    if damage == 'missing':
        (synth.src / bad).unlink()
    else:
        (synth.src / bad).write_bytes(damaged[damage])
    proc = _run('--manifest', synth.manifest, '--out', synth.out, '--from-dir', synth.src, '--json')
    assert proc.returncode == 1, proc.stderr
    report = _report(proc)
    by_name = {f['filename']: f for f in report['files']}
    assert by_name[bad]['status'] == status and by_name[bad]['ok'] is False
    assert report['n_verified'] == 4 and 'FAIL: 4/5' in proc.stderr
    # The damaged file never reaches --out, no .part file stays behind, the other four are intact.
    assert _listing(synth.out) == [n for n in synth.names if n != bad]
    for name in _listing(synth.out):
        assert (synth.out / name).read_bytes() == synth.data[name]


def test_from_dir_with_nothing_usable_leaves_no_output_folder(synth: Synth, tmp_path: Path):
    empty = tmp_path / 'empty_src'
    empty.mkdir()
    proc = _run('--manifest', synth.manifest, '--out', synth.out, '--from-dir', empty, '--json')
    assert proc.returncode == 1
    assert {f['status'] for f in _report(proc)['files']} == {'missing_source'}
    assert not synth.out.exists()
    # A --from-dir that is not a folder is a bad argument.
    gone = _run('--manifest', synth.manifest, '--out', synth.out, '--from-dir', tmp_path / 'no_such_folder')
    assert gone.returncode == 2 and 'REFUSED' in gone.stderr and not synth.out.exists()


def test_a_verified_file_is_never_overwritten_and_a_bad_one_is_only_replaced_by_verified_bytes(synth: Synth):
    assert _run('--manifest', synth.manifest, '--out', synth.out, '--from-dir', synth.src).returncode == 0
    keep, stale = synth.names[0], synth.names[2]
    inode = (synth.out / keep).stat().st_ino
    # Source of ``keep`` is now damaged, but --out already holds a verified copy: it is kept, not touched.
    (synth.src / keep).write_bytes(b'damaged source')
    (synth.out / stale).write_bytes(b'stale bytes that do not verify')
    proc = _run('--manifest', synth.manifest, '--out', synth.out, '--from-dir', synth.src, '--json')
    assert proc.returncode == 0, proc.stderr
    by_name = {f['filename']: f for f in _report(proc)['files']}
    assert by_name[keep]['status'] == 'already_verified' and (synth.out / keep).stat().st_ino == inode
    assert by_name[stale]['status'] == 'copied_verified' and 'replaced' in by_name[stale]['detail']
    synth.assert_out_is_exact()

    # A bad file in --out plus a bad source: refused; the fetcher writes nothing and leaves no .part file.
    (synth.out / keep).write_bytes(b'stale again')
    proc = _run('--manifest', synth.manifest, '--out', synth.out, '--from-dir', synth.src, '--json')
    assert proc.returncode == 1
    row = {f['filename']: f for f in _report(proc)['files']}[keep]
    assert row['status'] == 'size_mismatch' and 'does not verify' in row['detail']
    assert _listing(synth.out) == synth.names and (synth.out / keep).read_bytes() == b'stale again'
    assert _run('--manifest', synth.manifest, '--out', synth.out, '--verify-only').returncode == 1


def test_symbolic_links_are_refused(synth: Synth, tmp_path: Path):
    # 1. A --from-dir source file that is a link (even to the right bytes).
    real = tmp_path / 'real_store'
    real.mkdir()
    linked = synth.names[4]
    shutil.move(str(synth.src / linked), str(real / linked))
    _symlink(real / linked, synth.src / linked)
    proc = _run('--manifest', synth.manifest, '--out', synth.out, '--from-dir', synth.src, '--json')
    assert proc.returncode == 1
    by_name = {f['filename']: f for f in _report(proc)['files']}
    assert by_name[linked]['status'] == 'refused_symlink'
    assert _listing(synth.out) == synth.names[:4]

    # 2. --out itself is a link, or lies below a linked folder: refused before anything is written.
    target = tmp_path / 'link_target'
    target.mkdir()
    _symlink(target, tmp_path / 'out_link')
    for out in (tmp_path / 'out_link', tmp_path / 'out_link' / 'nested'):
        for mode in (['--from-dir', real], ['--verify-only']):
            proc = _run('--manifest', synth.manifest, '--out', out, *mode)
            assert proc.returncode == 2 and 'symbolic link' in proc.stderr
    assert _listing(target) == []

    # 3. A destination name inside --out that is a link is neither followed nor replaced.
    (synth.src / linked).unlink()
    shutil.move(str(real / linked), str(synth.src / linked))
    outside = tmp_path / 'outside.pt'
    outside.write_bytes(synth.data[linked])
    _symlink(outside, synth.out / linked)
    for mode in (['--from-dir', synth.src], ['--verify-only']):
        proc = _run('--manifest', synth.manifest, '--out', synth.out, *mode, '--json')
        assert proc.returncode == 1
        by_name = {f['filename']: f for f in _report(proc)['files']}
        assert by_name[linked]['status'] == 'refused_symlink'
    assert (synth.out / linked).is_symlink() and outside.read_bytes() == synth.data[linked]


# ================================================================ --base-url (loopback HTTP server)
def test_base_url_downloads_and_verifies_all_files(synth: Synth, server):
    proc = _run('--manifest', synth.manifest, '--out', synth.out, '--base-url', server.base + '/good/',
                '--allow-http-localhost', '--timeout', '20', '--json')
    assert proc.returncode == 0, proc.stderr
    report = _report(proc)
    assert report['mode'] == 'download' and report['n_verified'] == 5
    assert [f['status'] for f in report['files']] == ['downloaded_verified'] * 5
    assert [f['source'] for f in report['files']] == [f'{server.base}/good/{n}' for n in synth.names]
    assert server.hits == [f'/good/{n}' for n in synth.names]
    synth.assert_out_is_exact()
    assert _run('--manifest', synth.manifest, '--out', synth.out, '--verify-only').returncode == 0


def test_base_url_follows_a_redirect_that_stays_inside_the_policy(synth: Synth, server):
    proc = _run('--manifest', synth.manifest, '--out', synth.out, '--base-url', server.base + '/redir_ok',
                '--allow-http-localhost', '--timeout', '20', '--json')
    assert proc.returncode == 0, proc.stderr
    assert f'/good/{server.bad}' in server.hits and f'/redir_ok/{server.bad}' in server.hits
    synth.assert_out_is_exact()


@pytest.mark.parametrize('kind, statuses', [
    ('tampered', {'sha256_mismatch'}),
    ('wronglen', {'size_mismatch'}),
    ('nolen_long', {'size_mismatch'}),
    ('nolen_short', {'size_mismatch'}),
    ('truncated', {'size_mismatch', 'fetch_error'}),
    ('notfound', {'fetch_error'}),
    ('redir_http', {'fetch_error'}),
    ('redir_ftp', {'fetch_error'}),
    ('redir_file', {'fetch_error'}),
])
def test_base_url_refuses_a_bad_payload_and_leaves_no_residue(synth: Synth, server, kind: str, statuses: set):
    proc = _run('--manifest', synth.manifest, '--out', synth.out, '--base-url', f'{server.base}/{kind}',
                '--allow-http-localhost', '--timeout', '20', '--json')
    assert proc.returncode == 1, proc.stderr
    report = _report(proc)
    rows = report['files']
    assert rows[0]['status'] == 'downloaded_verified'
    assert rows[1]['filename'] == server.bad and rows[1]['status'] in statuses and rows[1]['ok'] is False
    # The run stops at the first download failure: later files are neither requested nor written.
    assert [r['status'] for r in rows[2:]] == ['not_attempted'] * 3
    assert server.hits == [f'/{kind}/{synth.names[0]}', f'/{kind}/{server.bad}']
    assert _listing(synth.out) == [synth.names[0]]
    assert (synth.out / synth.names[0]).read_bytes() == synth.data[synth.names[0]]
    assert report['n_verified'] == 1


def test_failed_first_download_leaves_no_output_folder(synth: Synth, server):
    proc = _run('--manifest', synth.manifest, '--out', synth.out, '--base-url', server.base + '/no_such_prefix',
                '--allow-http-localhost', '--timeout', '20', '--json')
    assert proc.returncode == 1
    assert _report(proc)['files'][0]['status'] == 'fetch_error'
    assert not synth.out.exists()


def test_manifest_addresses_are_used_when_base_url_is_omitted(synth: Synth, server):
    # Without any address the download mode is a bad argument.
    proc = _run('--manifest', synth.manifest, '--out', synth.out, '--allow-http-localhost')
    assert proc.returncode == 2 and 'no address' in proc.stderr and not synth.out.exists()

    per_file = json.loads(json.dumps(synth.doc))
    for c in per_file['checkpoints']:
        c['url'] = f'{server.base}/good/{c["filename"]}'
    manifest = synth.write_manifest(per_file, 'per_file_urls.json')
    proc = _run('--manifest', manifest, '--out', synth.out, '--allow-http-localhost', '--json')
    assert proc.returncode == 0, proc.stderr
    synth.assert_out_is_exact()
    # The same manifest without the opt-in is refused before any request is made.
    hits = len(server.hits)
    refused = _run('--manifest', manifest, '--out', synth.root / 'out_b', '--json')
    assert refused.returncode == 2 and len(server.hits) == hits and not (synth.root / 'out_b').exists()

    based = json.loads(json.dumps(synth.doc))
    based['release_url_base'] = server.base + '/good'
    manifest = synth.write_manifest(based, 'release_base.json')
    out_c = synth.root / 'out_c'
    proc = _run('--manifest', manifest, '--out', out_c, '--allow-http-localhost', '--json')
    assert proc.returncode == 0, proc.stderr
    synth.assert_out_is_exact(out_c)


URL_REFUSALS = [
    (['--base-url', 'http://example.com/weights'], 'plain http'),
    (['--base-url', 'http://example.com/weights', '--allow-http-localhost'], 'plain http'),
    (['--base-url', 'http://127.0.0.1:9/weights'], 'plain http'),                      # opt-in missing
    (['--base-url', 'http://localhost.example.com/w', '--allow-http-localhost'], 'plain http'),
    (['--base-url', 'http://127.0.0.1.example.com/w', '--allow-http-localhost'], 'plain http'),
    (['--base-url', 'http://127.0.0.2:9/w', '--allow-http-localhost'], 'plain http'),
    (['--base-url', 'file:///tmp/weights'], 'scheme'),
    (['--base-url', 'file:///tmp/weights', '--allow-http-localhost'], 'scheme'),
    (['--base-url', 'file://localhost/tmp/weights', '--allow-http-localhost'], 'scheme'),
    (['--base-url', 'ftp://example.com/weights'], 'scheme'),
    (['--base-url', 'data:application/octet-stream;base64,AAAA'], 'scheme'),
    (['--base-url', '/tmp/weights'], 'scheme'),
    (['--base-url', 'example.com/weights'], 'scheme'),
    (['--base-url', 'https:///weights'], 'no host'),
    (['--base-url', 'http:///weights', '--allow-http-localhost'], 'no host'),
    (['--base-url', 'https://'], 'no host'),
    (['--base-url', ''], 'empty'),
    (['--base-url', 'https://user:secret@example.com/w'], 'user name or password'),
    (['--base-url', 'http://localhost@example.com/w', '--allow-http-localhost'], 'user name or password'),
    (['--base-url', 'https://example.com/w?x=1'], 'query'),
    (['--base-url', 'https://example.com/a b'], 'white space'),
    (['--base-url', 'http://localhost\\@example.com/w', '--allow-http-localhost'], 'backslash'),
    (['--base-url', 'https://example.com:notaport/w'], 'cannot be parsed'),
]


@pytest.mark.parametrize('extra, reason', URL_REFUSALS)
def test_refused_addresses_exit_2_before_anything_is_written(synth: Synth, extra: list, reason: str):
    proc = _run('--manifest', synth.manifest, '--out', synth.out, *extra, '--timeout', '5', '--json')
    assert proc.returncode == 2, (proc.stdout, proc.stderr)
    report = _report(proc)
    assert reason in report['error'] and 'REFUSED' in proc.stderr
    assert report['files'] == [] and report['n_verified'] == 0
    assert not synth.out.exists()


def test_check_url_policy_table():
    check, refused = FETCH_MOD.check_url, FETCH_MOD.Refused
    assert check('https://example.com/releases/download/v1.1.0/b1_fold_0.pt', False)
    assert check('HTTPS://Example.com/x.pt', False)
    assert check('http://localhost:8000/x.pt', True) and check('http://127.0.0.1/x.pt', True)
    for url in ('http://localhost:8000/x.pt', 'http://127.0.0.1/x.pt'):
        with pytest.raises(refused):
            check(url, False)
    for url in ('http://[::1]/x.pt', 'http://0.0.0.0/x.pt', 'http://LOCALHOST.evil.example/x.pt', 'file:///x.pt',
                'https:///x.pt', 'gopher://example.com/x', '', None, 'https://example.com/x\n.pt'):
        with pytest.raises(refused):
            check(url, True)


# ================================================================ --verify-only
def test_verify_only_pass_and_refusals(synth: Synth):
    # Nothing there yet: every file is missing; --verify-only never creates the folder.
    proc = _run('--manifest', synth.manifest, '--out', synth.out, '--verify-only', '--json')
    assert proc.returncode == 1 and {f['status'] for f in _report(proc)['files']} == {'missing'}
    assert not synth.out.exists()

    assert _run('--manifest', synth.manifest, '--out', synth.out, '--from-dir', synth.src).returncode == 0
    proc = _run('--manifest', synth.manifest, '--out', synth.out, '--verify-only', '--json')
    assert proc.returncode == 0, proc.stderr
    report = _report(proc)
    assert report['mode'] == 'verify-only' and report['n_verified'] == 5
    assert {f['status'] for f in report['files']} == {'verified'}

    name = synth.names[1]
    blob = synth.data[name]
    cases = {
        'sha256_mismatch': blob[:100] + bytes([blob[100] ^ 0x04]) + blob[101:],   # same length, one bit flipped
        'size_mismatch': blob + b'\n',
    }
    for status, damaged in cases.items():
        (synth.out / name).write_bytes(damaged)
        proc = _run('--manifest', synth.manifest, '--out', synth.out, '--verify-only', '--json')
        assert proc.returncode == 1
        report = _report(proc)
        assert {f['filename']: f['status'] for f in report['files']}[name] == status
        assert report['n_verified'] == 4
        assert (synth.out / name).read_bytes() == damaged          # --verify-only changes nothing
    (synth.out / name).unlink()
    proc = _run('--manifest', synth.manifest, '--out', synth.out, '--verify-only', '--json')
    assert proc.returncode == 1
    assert {f['filename']: f['status'] for f in _report(proc)['files']}[name] == 'missing'

    # A link in place of the file is refused even when it points at the right bytes.
    _symlink(synth.src / name, synth.out / name)
    proc = _run('--manifest', synth.manifest, '--out', synth.out, '--verify-only', '--json')
    assert proc.returncode != 0
    assert {f['filename']: f['status'] for f in _report(proc)['files']}[name] == 'refused_symlink'

    # A folder in place of the file, and an entry that is not in the manifest (reported, never a pass by itself).
    (synth.out / name).unlink()
    (synth.out / name).mkdir()
    (synth.out / 'stray.bin').write_bytes(b'?')
    proc = _run('--manifest', synth.manifest, '--out', synth.out, '--verify-only', '--json')
    assert proc.returncode == 1
    report = _report(proc)
    assert {f['filename']: f['status'] for f in report['files']}[name] == 'not_a_regular_file'
    assert report['unexpected_entries'] == ['stray.bin']


# ================================================================ bad manifests and bad arguments
def _mutated(doc: dict, **changes) -> dict:
    out = json.loads(json.dumps(doc))
    for key, value in changes.items():
        if key.startswith('ckpt_'):
            out['checkpoints'][0][key[5:]] = value
        else:
            out[key] = value
    return out


BAD_MANIFESTS = {
    'wrong_schema': lambda d: _mutated(d, schema='tb_1_19_v11_weights_manifest_v0'),
    'no_schema': lambda d: {k: v for k, v in d.items() if k != 'schema'},
    'empty_checkpoints': lambda d: _mutated(d, checkpoints=[], total_bytes=None),
    'checkpoints_not_a_list': lambda d: _mutated(d, checkpoints={'0': d['checkpoints'][0]}),
    'checkpoint_not_an_object': lambda d: _mutated(d, checkpoints=['synth_fold_0.pt']),
    'name_parent_escape': lambda d: _mutated(d, ckpt_filename='../escape.pt'),
    'name_with_folder': lambda d: _mutated(d, ckpt_filename='sub/fold.pt'),
    'name_absolute': lambda d: _mutated(d, ckpt_filename='/tmp/fold.pt'),
    'name_double_dot': lambda d: _mutated(d, ckpt_filename='fold..pt'),
    'name_wrong_suffix': lambda d: _mutated(d, ckpt_filename='fold.bin'),
    'name_trailing_newline': lambda d: _mutated(d, ckpt_filename='fold.pt\n'),
    'name_with_space': lambda d: _mutated(d, ckpt_filename='fold 0.pt'),
    'name_not_text': lambda d: _mutated(d, ckpt_filename=7),
    'name_repeated': lambda d: _mutated(d, ckpt_filename=d['checkpoints'][1]['filename'].upper()[:-3] + '.pt'),
    'bytes_zero': lambda d: _mutated(d, ckpt_bytes=0),
    'bytes_negative': lambda d: _mutated(d, ckpt_bytes=-5),
    'bytes_float': lambda d: _mutated(d, ckpt_bytes=3001.0),
    'bytes_text': lambda d: _mutated(d, ckpt_bytes='3001'),
    'bytes_bool': lambda d: _mutated(d, ckpt_bytes=True),
    'bytes_missing': lambda d: _mutated(d, ckpt_bytes=None),
    'sha_uppercase': lambda d: _mutated(d, ckpt_sha256=d['checkpoints'][0]['sha256'].upper()),
    'sha_63_digits': lambda d: _mutated(d, ckpt_sha256=d['checkpoints'][0]['sha256'][:-1]),
    'sha_65_digits': lambda d: _mutated(d, ckpt_sha256=d['checkpoints'][0]['sha256'] + '0'),
    'sha_not_hex': lambda d: _mutated(d, ckpt_sha256='g' * 64),
    'sha_missing': lambda d: _mutated(d, ckpt_sha256=None),
    'url_not_text': lambda d: _mutated(d, ckpt_url=5),
    'total_bytes_off_by_one': lambda d: _mutated(d, total_bytes=d['total_bytes'] + 1),
    'total_bytes_text': lambda d: _mutated(d, total_bytes=str(d['total_bytes'])),
    'not_an_object': lambda d: [d],
    'not_json': lambda d: '{"schema": ',
    'duplicate_key': lambda d: json.dumps(d)[:-1] + ', "schema": "' + SCHEMA + '"}',
}


@pytest.mark.parametrize('case', sorted(BAD_MANIFESTS))
def test_bad_manifest_exits_2_before_anything_is_read_or_written(synth: Synth, case: str):
    manifest = synth.write_manifest(BAD_MANIFESTS[case](synth.doc), f'bad_{case}.json')
    for mode in (['--from-dir', synth.src], ['--verify-only']):
        proc = _run('--manifest', manifest, '--out', synth.out, *mode, '--json')
        assert proc.returncode == 2, (case, proc.stdout, proc.stderr)
        report = _report(proc)
        assert report['error'] and 'manifest' in report['error'] and report['files'] == []
        assert 'REFUSED' in proc.stderr
    assert not synth.out.exists()
    assert not (synth.root / 'escape.pt').exists()


def test_total_bytes_is_optional_but_checked_when_present(synth: Synth):
    without = {k: v for k, v in synth.doc.items() if k != 'total_bytes'}
    manifest = synth.write_manifest(without, 'no_total.json')
    assert _run('--manifest', manifest, '--out', synth.out, '--from-dir', synth.src).returncode == 0
    synth.assert_out_is_exact()


def test_bad_arguments_exit_2(synth: Synth, tmp_path: Path):
    base = ['--manifest', synth.manifest, '--out', synth.out]
    bad_args = [
        ['--manifest', synth.manifest, '--from-dir', synth.src],                       # --out is required
        base + ['--verify-only', '--from-dir', synth.src],
        base + ['--verify-only', '--base-url', 'https://example.com/w'],
        base + ['--from-dir', synth.src, '--base-url', 'https://example.com/w'],
        base + ['--from-dir'],
        base + ['--from-dir', synth.src, '--timeout', '0'],
        base + ['--from-dir', synth.src, '--timeout', '-3'],
        base + ['--from-dir', synth.src, '--timeout', 'nan'],
        base + ['--from-dir', synth.src, '--timeout', 'soon'],
        base + ['--from-dir', synth.src, '--no-such-option'],
        ['--manifest', tmp_path / 'no_such_manifest.json', '--out', synth.out, '--from-dir', synth.src],
        ['--manifest', synth.manifest, '--out', '', '--from-dir', synth.src],
        ['--manifest', synth.manifest, '--out', synth.manifest, '--from-dir', synth.src],  # --out is a file
    ]
    for args in bad_args:
        proc = _run(*args)
        assert proc.returncode == 2, (args, proc.stdout, proc.stderr)
    assert not synth.out.exists()
    assert _json(synth.manifest) == synth.doc


class Kit:
    """A copy of the fetch script in an isolated folder tree, so that the default lookup never sees the repository."""

    def __init__(self, root: Path):
        self.root = root / 'kit'
        (self.root / 'scripts').mkdir(parents=True)
        self.script = self.root / 'scripts' / 'fetch_v11_weights.py'
        shutil.copy(FETCH, self.script)
        self.nested = self.root / MANIFEST_REL
        self.flat = self.root / 'weights_manifest_v11.json'
        self.out = root / 'kit_out'

    def put(self, where: Path, blob: bytes = None) -> Path:
        where.parent.mkdir(parents=True, exist_ok=True)
        where.write_bytes(MANIFEST.read_bytes() if blob is None else blob)
        return where

    def run(self, *args, cwd: Path = None) -> subprocess.CompletedProcess:
        return _run('--out', self.out, *args, cwd=cwd or self.root, script=self.script)


def _altered_real_manifest(**changes) -> bytes:
    """The shipped manifest with a change that still passes ``validate_manifest``."""
    doc = _json(MANIFEST)
    doc.update(changes or {'release_url_base': 'https://example.com/other'})
    return json.dumps(doc, indent=1).encode('utf-8')


def test_fetch_script_pins_the_shipped_manifest():
    doc = _json(MANIFEST)
    assert FETCH_MOD.TRUSTED_MANIFEST_SHA256 == _sha256(MANIFEST)
    assert FETCH_MOD.TRUSTED_FROZEN_BUNDLE_SHA256 == _sha256(FROZEN_BUNDLE) == doc['frozen_bundle_sha256']
    assert FETCH_MOD.TRUSTED_CHECKPOINTS == {(c['filename'], c['bytes'], c['sha256']) for c in doc['checkpoints']}
    assert len(FETCH_MOD.TRUSTED_CHECKPOINTS) == 5
    bundle = _json(FROZEN_BUNDLE)
    assert {(Path(c['path']).name, c['bytes'], c['sha256']) for c in bundle['checkpoints'].values()} \
        == FETCH_MOD.TRUSTED_CHECKPOINTS
    assert not (REPO_ROOT / 'weights_manifest_v11.json').exists() \
        or _sha256(REPO_ROOT / 'weights_manifest_v11.json') == FETCH_MOD.TRUSTED_MANIFEST_SHA256


def test_default_manifest_is_found_without_the_option(synth: Synth, tmp_path: Path):
    # In the repository, the committed manifest is the default.
    proc = _run('--out', synth.out, '--verify-only', '--json', cwd=tmp_path)
    assert proc.returncode == 1
    report = _report(proc)
    assert Path(report['manifest']) == MANIFEST and report['manifest_sha256'] == _sha256(MANIFEST)
    assert report['bytes_expected'] == TOTAL_BYTES and report['n_expected'] == 5

    # A copy of the script outside the repository: exit 2 when no default location exists, then
    # ./weights_manifest_v11.json, then (preferred) the committed location below the working folder.
    kit = Kit(tmp_path)
    none = kit.run('--from-dir', synth.src)
    assert none.returncode == 2 and 'no weights manifest found' in none.stderr
    kit.put(kit.flat)
    flat = kit.run('--verify-only', '--json')
    assert flat.returncode == 1, flat.stderr                      # authenticated; the five files are just absent
    report = _report(flat)
    assert Path(report['manifest']) == kit.flat and report['manifest_sha256'] == _sha256(MANIFEST)
    assert {f['status'] for f in report['files']} == {'missing'}
    kit.put(kit.nested)
    deep = kit.run('--verify-only', '--json')
    assert deep.returncode == 1 and Path(_report(deep)['manifest']) == kit.nested
    # The same from another working folder: the copies next to the script are still found and compared.
    other = tmp_path / 'elsewhere'
    other.mkdir()
    far = kit.run('--verify-only', '--json', cwd=other)
    assert far.returncode == 1 and Path(_report(far)['manifest']) == kit.nested
    assert not kit.out.exists()


def test_default_manifest_refuses_a_root_copy_that_differs_from_the_committed_copy(synth: Synth, tmp_path: Path):
    kit = Kit(tmp_path)
    kit.put(kit.nested)
    kit.put(kit.flat, _altered_real_manifest())
    other = tmp_path / 'elsewhere'
    other.mkdir()
    for cwd in (kit.root, other):
        for mode in (['--verify-only'], ['--from-dir', synth.src], ['--base-url', 'https://example.com/w']):
            proc = kit.run(*mode, '--json', cwd=cwd)
            assert proc.returncode == 2, (mode, proc.stderr)
            assert 'duplicate-manifest mismatch' in _report(proc)['error']
    # A synthetic manifest as the root copy is refused the same way: it can never shadow the committed one.
    kit.put(kit.flat, synth.manifest.read_bytes())
    proc = kit.run('--from-dir', synth.src)
    assert proc.returncode == 2 and 'duplicate-manifest mismatch' in proc.stderr
    assert not kit.out.exists()
    assert kit.nested.read_bytes() == MANIFEST.read_bytes()


def test_default_manifest_refuses_an_altered_committed_copy(synth: Synth, tmp_path: Path):
    altered = _altered_real_manifest()
    # 1. The nested copy is altered, the root copy is the shipped one: the copies differ.
    kit = Kit(tmp_path / 'a')
    kit.put(kit.nested, altered)
    kit.put(kit.flat)
    proc = kit.run('--verify-only')
    assert proc.returncode == 2 and 'duplicate-manifest mismatch' in proc.stderr
    # 2. Both copies are altered, each in another way.
    kit.put(kit.flat, _altered_real_manifest(version='9.9.9'))
    proc = kit.run('--verify-only')
    assert proc.returncode == 2 and 'duplicate-manifest mismatch' in proc.stderr
    # 3. Both copies are altered in the same way: they agree, but they are not the pinned manifest.
    kit.put(kit.flat, altered)
    proc = kit.run('--verify-only')
    assert proc.returncode == 2 and 'not the shipped v1.1.0 manifest' in proc.stderr
    # 4. The working folder holds an altered nested copy while the folder of the script holds the shipped one.
    kit = Kit(tmp_path / 'b')
    kit.put(kit.nested)
    work = tmp_path / 'b' / 'work'
    kit.put(work / MANIFEST_REL, altered)
    proc = kit.run('--verify-only', cwd=work)
    assert proc.returncode == 2 and 'duplicate-manifest mismatch' in proc.stderr
    assert not kit.out.exists()


def test_default_manifest_refuses_a_single_tampered_copy(synth: Synth, tmp_path: Path):
    real = _json(MANIFEST)
    swapped = json.loads(json.dumps(real))
    swapped['checkpoints'][0]['sha256'] = 'a' * 64
    cases = {
        'synthetic': synth.manifest.read_bytes(),
        'altered': _altered_real_manifest(),
        'reformatted': json.dumps(real).encode('utf-8'),          # same content, other bytes
        'digest': json.dumps(swapped, indent=1).encode('utf-8'),
    }
    for idx, (case, blob) in enumerate(cases.items()):
        for place_nested in (False, True):
            kit = Kit(tmp_path / f'{idx}_{int(place_nested)}')
            kit.put(kit.nested if place_nested else kit.flat, blob)
            for mode in (['--verify-only'], ['--from-dir', synth.src]):
                proc = kit.run(*mode, '--json')
                assert proc.returncode == 2, (case, mode, proc.stderr)
                assert 'not the shipped v1.1.0 manifest' in _report(proc)['error'], case
            assert not kit.out.exists()
    # The same bytes are still usable on purpose, through the explicit option.
    kit = Kit(tmp_path / 'explicit')
    proc = kit.run('--manifest', synth.manifest, '--from-dir', synth.src)
    assert proc.returncode == 0, proc.stderr
    synth.assert_out_is_exact(kit.out)
    # An empty --manifest value is an explicit (bad) path, never a way around the pin.
    kit.put(kit.flat, synth.manifest.read_bytes())
    proc = kit.run('--manifest', '', '--verify-only')
    assert proc.returncode == 2


def test_default_manifest_checks_fail_closed_inside_the_module(monkeypatch, tmp_path: Path):
    doc, entries, digest = FETCH_MOD.load_manifest(MANIFEST)
    FETCH_MOD.check_trusted_manifest(doc, entries, digest, MANIFEST)
    with pytest.raises(FETCH_MOD.Refused):
        FETCH_MOD.check_trusted_manifest(doc, entries, 'b' * 64, MANIFEST)
    with pytest.raises(FETCH_MOD.Refused):
        FETCH_MOD.check_trusted_manifest(dict(doc, frozen_bundle_sha256='c' * 64), entries, digest, MANIFEST)
    with pytest.raises(FETCH_MOD.Refused):
        FETCH_MOD.check_trusted_manifest({k: v for k, v in doc.items() if k != 'frozen_bundle_sha256'}, entries,
                                         digest, MANIFEST)
    with pytest.raises(FETCH_MOD.Refused):
        FETCH_MOD.check_trusted_manifest(doc, entries[:4], digest, MANIFEST)
    with pytest.raises(FETCH_MOD.Refused):
        FETCH_MOD.check_trusted_manifest(doc, [dict(entries[0], bytes=entries[0]['bytes'] + 1), *entries[1:]],
                                         digest, MANIFEST)


def test_default_manifest_refuses_symbolic_links_and_non_files(synth: Synth, tmp_path: Path):
    # 1. The default manifest itself is a link, even to the shipped bytes.
    kit = Kit(tmp_path / 'a')
    _symlink(MANIFEST, kit.flat)
    proc = kit.run('--verify-only')
    assert proc.returncode == 2 and 'symbolic link' in proc.stderr
    # 2. A folder above the committed location is a link.
    kit = Kit(tmp_path / 'b')
    store = tmp_path / 'b' / 'store'
    kit.put(store / '2026-12-17-1-19-v11-export-kit' / 'weights_manifest_v11.json')
    (kit.root / 'bench').mkdir()
    _symlink(store, kit.root / 'bench' / 'results')
    proc = kit.run('--verify-only')
    assert proc.returncode == 2 and 'symbolic link' in proc.stderr
    # 3. A shipped root copy does not hide a linked committed location.
    kit.put(kit.flat)
    proc = kit.run('--verify-only')
    assert proc.returncode == 2 and 'symbolic link' in proc.stderr
    # 4. A default location that is a folder.
    kit = Kit(tmp_path / 'c')
    kit.flat.mkdir()
    proc = kit.run('--verify-only')
    assert proc.returncode == 2 and 'not a regular file' in proc.stderr


def test_from_dir_refuses_a_folder_below_a_symbolic_link(synth: Synth, tmp_path: Path):
    real_parent = tmp_path / 'real_parent'
    (real_parent / 'weights').mkdir(parents=True)
    for name, blob in synth.data.items():
        (real_parent / 'weights' / name).write_bytes(blob)
    _symlink(real_parent, tmp_path / 'linked_parent')
    through = tmp_path / 'linked_parent' / 'weights'
    assert through.is_dir() and not through.is_symlink()         # only a parent component is the link
    for dirs in ([through], [synth.src, through], [tmp_path / 'linked_parent']):
        proc = _run('--manifest', synth.manifest, '--out', synth.out, '--from-dir', *dirs, '--json')
        assert proc.returncode == 2, proc.stderr
        assert 'symbolic link' in _report(proc)['error']
    assert not synth.out.exists()
    # The same folder by its real path is accepted.
    proc = _run('--manifest', synth.manifest, '--out', synth.out, '--from-dir', real_parent / 'weights')
    assert proc.returncode == 0, proc.stderr
    synth.assert_out_is_exact()
    # copy_from_dirs repeats the check itself, for callers that skip the argument check.
    entry = {'filename': synth.names[0], 'bytes': len(synth.data[synth.names[0]]),
             'sha256': hashlib.sha256(synth.data[synth.names[0]]).hexdigest()}
    with pytest.raises(FETCH_MOD.FetchError) as err:
        FETCH_MOD.copy_from_dirs([through], tmp_path / 'direct.pt', entry)
    assert err.value.status == 'refused_symlink' and not (tmp_path / 'direct.pt').exists()


# ================================================================ the five real checkpoints (offline)
def test_live_real_checkpoints_verify_against_the_manifest(tmp_path: Path):
    doc = _json(MANIFEST)
    present = [d for d in REAL_CKPT_DIRS if d.is_dir()]
    have = {c['filename'] for c in doc['checkpoints'] if any((d / c['filename']).is_file() for d in present)}
    if len(have) != len(doc['checkpoints']):
        pytest.skip('the external checkpoints are not present (clean clone); fetch them to run this test')
    out = tmp_path / 'verified'
    proc = _run('--from-dir', *REAL_CKPT_DIRS, '--out', out, '--json')
    assert proc.returncode == 0, proc.stderr
    report = _report(proc)
    assert Path(report['manifest']) == MANIFEST
    assert report['n_verified'] == report['n_expected'] == 5
    assert report['bytes_verified'] == report['bytes_expected'] == TOTAL_BYTES == doc['total_bytes']
    for row, c in zip(report['files'], doc['checkpoints']):
        assert row['status'] == 'copied_verified'
        assert (row['filename'], row['bytes'], row['sha256']) == (c['filename'], c['bytes'], c['sha256'])
        assert Path(row['source']) == REPO_ROOT / c['source_relpath']
        assert (out / c['filename']).stat().st_size == c['bytes']
    assert _listing(out) == [c['filename'] for c in doc['checkpoints']]      # strictly the five .pt files
    assert sum(p.stat().st_size for p in out.iterdir()) == TOTAL_BYTES

    check = _run('--out', out, '--verify-only', '--json')
    assert check.returncode == 0, check.stderr
    assert {f['status'] for f in _report(check)['files']} == {'verified'}

    # One flipped bit in a real checkpoint copy is caught by --verify-only.
    victim = out / doc['checkpoints'][2]['filename']
    with open(victim, 'r+b') as fh:
        fh.seek(4096)
        byte = fh.read(1)
        fh.seek(4096)
        fh.write(bytes([byte[0] ^ 0x01]))
    bad = _run('--out', out, '--verify-only', '--json')
    assert bad.returncode == 1
    assert {f['filename']: f['status'] for f in _report(bad)['files']}[victim.name] == 'sha256_mismatch'
