# Copyright (c) 2026 Okayama University
# SPDX-License-Identifier: MIT
"""Fetch and verify the external float32 checkpoints of the Challenge 1.19 v1.1.0 five-fold ensemble.

    python scripts/fetch_v11_weights.py --out DIR --from-dir DIR [DIR ...]
    python scripts/fetch_v11_weights.py --out DIR --base-url https://HOST/PATH
    python scripts/fetch_v11_weights.py --out DIR --verify-only
        [--manifest FILE] [--timeout SECONDS] [--allow-http-localhost] [--json]

Standard library only. The checkpoints are not in Git. ``weights_manifest_v11.json`` records the exact byte length and
SHA-256 of each file, and this script is the only supported way to put them into a folder:

* every file is streamed into a temporary ``.part`` file inside ``--out``; its byte length and SHA-256 are checked
  first, and only then is it moved to ``--out/<filename>`` in one atomic step;
* on any mismatch, read error, network error or missing source the ``.part`` file is deleted at once, so unverified
  bytes never appear under a checkpoint name and a file that already verifies is never overwritten;
* symbolic links are refused for ``--out`` and for every ``--from-dir`` folder (any component of the path as typed),
  for a destination file and for a ``--from-dir`` source file;
* without ``--manifest`` the shipped manifest is used, and it is authenticated: its SHA-256, the frozen-bundle
  SHA-256 it records and its five (file name, byte length, SHA-256) entries must equal the values pinned in this
  script. Every default location is inspected; a symbolic link, a non-regular file or two copies with different bytes
  refuse the run. ``--manifest FILE`` names another manifest explicitly; it is validated but not pinned;
* only ``https`` addresses are accepted, also after a redirect. Plain ``http`` is accepted solely for ``localhost`` or
  ``127.0.0.1`` together with ``--allow-http-localhost`` (meant for tests).

Exit status: 0 = every checkpoint is in ``--out`` and verified; 1 = a verification or fetch failure; 2 = bad
arguments, manifest or address.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path

MANIFEST_SCHEMA = 'tb_1_19_v11_weights_manifest_v1'
REPORT_SCHEMA = 'tb_1_19_v11_weights_fetch_report_v1'
MANIFEST_NAME = 'weights_manifest_v11.json'
MANIFEST_RELPATH = 'bench/results/2026-12-17-1-19-v11-export-kit/' + MANIFEST_NAME
MANIFEST_MAX_BYTES = 1_000_000
CHUNK_BYTES = 1 << 20
DEFAULT_TIMEOUT_S = 60.0
MAX_TIMEOUT_S = 3600.0
LOOPBACK_HOSTS = ('localhost', '127.0.0.1')
USER_AGENT = 'fetch-v11-weights/1.1.0'

# Pins of the shipped v1.1.0 manifest. The default (no ``--manifest``) lookup accepts nothing else.
TRUSTED_MANIFEST_SHA256 = '09bebf2581eb4a10033fd827aa04e04a91b8b5990f7d3f2f5b08056cdb33c720'
TRUSTED_FROZEN_BUNDLE_SHA256 = '373eae90d7f8721452eeec55b85497fe88f597b28b8d04872dde8a6daf8b5c87'
TRUSTED_CHECKPOINTS = frozenset({
    ('b1_fold_0.pt', 13247448, '97b3d34dac5c7877afc5f9c0ff2d2b2cff10128100f9901c9c07b572ffb51ab9'),
    ('b1_fold_1.pt', 13247448, 'b61266d2b660347ed5aa91e8802a029c224c2523ddd862c1d9f5f63282108626'),
    ('b1_fold_2.pt', 13247512, '8c75a3aa25937387408465906b5a379056e04f5c360b14bf715ef01d19190175'),
    ('b1_fold_3.pt', 13247512, '9e6cf8e2293a2bc8cc7f023789348dd825427d25d183ff7fec2822cd2853953e'),
    ('b1_fold_4.pt', 13247512, '9dbb0c761ab4bfbaabf500c5479300f4448936ab797e4ab485d43ff5af645ea1'),
})

EXIT_OK, EXIT_FAILED, EXIT_REFUSED = 0, 1, 2
PASS_STATUSES = ('verified', 'already_verified', 'copied_verified', 'downloaded_verified')

_SAFE_NAME = re.compile(r'[A-Za-z0-9_.-]+\.pt')
_SHA256 = re.compile(r'[0-9a-f]{64}')
_BAD_URL_CHARS = re.compile(r'[\x00-\x20\x7f\\]')


class Refused(Exception):
    """Bad arguments, manifest or address: nothing is fetched (exit 2)."""


class FetchError(Exception):
    """One checkpoint could not be obtained or did not verify (exit 1)."""

    def __init__(self, status: str, detail: str):
        super().__init__(detail)
        self.status = status
        self.detail = detail


# ================================================================ manifest
def _no_duplicate_keys(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f'duplicate key {key!r}')
        out[key] = value
    return out


def _symlink_on(path: Path):
    """The first component of ``path`` (as typed, not resolved) that is a symbolic link, else None."""
    for part in (path, *path.parents):
        if part.is_symlink():
            return part
    return None


def _default_candidates() -> list:
    """The default manifest locations, in order of preference and without duplicates. Paths are made absolute but
    never resolved, so a symbolic link stays visible to the caller."""
    here = Path(os.path.abspath(os.getcwd()))
    script_repo = Path(os.path.abspath(__file__)).parents[1]
    out, seen = [], set()
    for cand in (here / MANIFEST_RELPATH, script_repo / MANIFEST_RELPATH, here / MANIFEST_NAME,
                 script_repo / MANIFEST_NAME):
        key = os.path.abspath(cand)
        if key not in seen:
            seen.add(key)
            out.append(Path(key))
    return out


def _read_small(path: Path) -> bytes:
    """The bytes of a regular, non-link manifest file of at most ``MANIFEST_MAX_BYTES``; ``Refused`` otherwise."""
    try:
        with _open_binary(path) as fh:
            raw = fh.read(MANIFEST_MAX_BYTES + 1)
    except OSError as exc:
        raise Refused(f'manifest cannot be read: {path} ({type(exc).__name__})') from None
    if len(raw) > MANIFEST_MAX_BYTES:
        raise Refused(f'manifest is larger than {MANIFEST_MAX_BYTES} bytes: {path}')
    return raw


def find_manifest(explicit) -> Path:
    """``--manifest`` when given. Otherwise the shipped manifest: the committed location (below the working folder,
    then below the repository that holds this script), then ``weights_manifest_v11.json`` directly in either folder.

    Every default location is inspected before one is chosen. A location that exists must be a regular file reached
    through no symbolic link, and all copies that exist must hold the same bytes; otherwise the run is refused, so a
    second copy can never silently replace the committed one."""
    if explicit is not None:
        return Path(explicit)
    candidates = _default_candidates()
    found = []
    for cand in candidates:
        link = _symlink_on(cand)
        if link is not None and os.path.lexists(cand):
            raise Refused(f'default manifest location passes through a symbolic link ({link}); give the real path '
                          'or --manifest')
        if not os.path.lexists(cand):
            continue
        if not cand.is_file():
            raise Refused(f'default manifest location is not a regular file: {cand}')
        found.append((cand, hashlib.sha256(_read_small(cand)).hexdigest()))
    if not found:
        tried = ', '.join(str(c) for c in candidates)
        raise Refused(f'no weights manifest found; give --manifest (looked for: {tried})')
    if len({digest for _, digest in found}) > 1:
        listing = '; '.join(f'{cand} sha256 {digest}' for cand, digest in found)
        raise Refused(f'duplicate-manifest mismatch: the default manifest copies differ ({listing}); remove the copy '
                      'that is not the shipped manifest or give --manifest')
    return found[0][0]


def check_trusted_manifest(doc: dict, entries: list, manifest_sha256: str, path: Path) -> None:
    """Authenticate the default manifest against the pins of this script; raises ``Refused`` on any difference."""
    if manifest_sha256 != TRUSTED_MANIFEST_SHA256:
        raise Refused(f'default manifest {path} is not the shipped v1.1.0 manifest: SHA-256 {manifest_sha256}, '
                      f'expected {TRUSTED_MANIFEST_SHA256} (give --manifest to use another manifest on purpose)')
    if doc.get('frozen_bundle_sha256') != TRUSTED_FROZEN_BUNDLE_SHA256:
        raise Refused(f'default manifest {path} does not record the pinned frozen-bundle SHA-256')
    if len(entries) != len(TRUSTED_CHECKPOINTS) or \
            {(e['filename'], e['bytes'], e['sha256']) for e in entries} != TRUSTED_CHECKPOINTS:
        raise Refused(f'default manifest {path} does not list exactly the pinned checkpoints')


def validate_manifest(doc) -> list:
    """The checked checkpoint entries of a manifest document; raises ``Refused`` on anything unexpected."""
    if not isinstance(doc, dict):
        raise Refused('manifest is not a JSON object')
    if doc.get('schema') != MANIFEST_SCHEMA:
        raise Refused(f'manifest schema is not {MANIFEST_SCHEMA!r}')
    raw = doc.get('checkpoints')
    if not isinstance(raw, list) or not raw:
        raise Refused('manifest holds no checkpoints')
    base = doc.get('release_url_base')
    if base is not None and not isinstance(base, str):
        raise Refused('manifest release_url_base is neither null nor text')
    entries, seen = [], set()
    for idx, item in enumerate(raw):
        where = f'manifest checkpoint {idx}'
        if not isinstance(item, dict):
            raise Refused(f'{where} is not an object')
        name, size, digest, url = item.get('filename'), item.get('bytes'), item.get('sha256'), item.get('url')
        if not (isinstance(name, str) and _SAFE_NAME.fullmatch(name) and '..' not in name):
            raise Refused(f'{where} has an unsafe file name (need [A-Za-z0-9_.-]+.pt without "..")')
        if name.lower() in seen:
            raise Refused(f'{where} repeats the file name {name}')
        seen.add(name.lower())
        if type(size) is not int or size <= 0:
            raise Refused(f'{where} ({name}) needs "bytes" as a positive integer')
        if not (isinstance(digest, str) and _SHA256.fullmatch(digest)):
            raise Refused(f'{where} ({name}) needs "sha256" as 64 lowercase hexadecimal digits')
        if url is not None and not isinstance(url, str):
            raise Refused(f'{where} ({name}) has a "url" that is neither null nor text')
        entries.append({'filename': name, 'bytes': size, 'sha256': digest, 'url': url or None})
    total = doc.get('total_bytes')
    if total is not None:
        expected = sum(e['bytes'] for e in entries)
        if type(total) is not int or total != expected:
            raise Refused(f'manifest total_bytes ({total!r}) is not the sum of the checkpoint sizes ({expected})')
    return entries


def load_manifest(path: Path):
    """(document, checked entries, SHA-256 of the manifest file)."""
    try:
        if not path.is_file():
            raise Refused(f'manifest is not a file: {path}')
        if path.stat().st_size > MANIFEST_MAX_BYTES:
            raise Refused(f'manifest is larger than {MANIFEST_MAX_BYTES} bytes: {path}')
        raw = path.read_bytes()
    except OSError as exc:
        raise Refused(f'manifest cannot be read: {path} ({type(exc).__name__})') from None
    try:
        doc = json.loads(raw.decode('utf-8'), object_pairs_hook=_no_duplicate_keys)
    except ValueError as exc:
        raise Refused(f'manifest is not valid JSON: {path} ({exc})') from None
    return doc, validate_manifest(doc), hashlib.sha256(raw).hexdigest()


# ================================================================ addresses
def check_url(url, allow_http_localhost: bool) -> str:
    """``url`` when the address policy accepts it; raises ``Refused`` otherwise."""
    if not isinstance(url, str) or not url:
        raise Refused('address is empty')
    if _BAD_URL_CHARS.search(url):
        raise Refused(f'address holds white space, a control character or a backslash: {url!r}')
    try:
        parts = urllib.parse.urlsplit(url)
        host = parts.hostname
        _ = parts.port
    except ValueError:
        raise Refused(f'address cannot be parsed: {url!r}') from None
    scheme = parts.scheme.lower()
    if scheme not in ('https', 'http'):
        raise Refused(f'address scheme {scheme!r} is refused, only https is accepted: {url!r}')
    if not host:
        raise Refused(f'address has no host: {url!r}')
    if parts.username is not None or parts.password is not None:
        raise Refused('address with an embedded user name or password is refused')
    if scheme == 'https':
        return url
    if allow_http_localhost and host in LOOPBACK_HOSTS:
        return url
    raise Refused(f'plain http is refused, only https is accepted (http is allowed solely for localhost or '
                  f'127.0.0.1 together with --allow-http-localhost): {url!r}')


def plan_urls(doc: dict, entries: list, base_url, allow_http_localhost: bool) -> dict:
    """One checked address per checkpoint: ``--base-url`` first, else the checkpoint ``url`` of the manifest, else
    the manifest ``release_url_base``."""
    plan = {}
    for e in entries:
        if base_url is not None:
            root, origin = base_url, '--base-url'
        elif e['url']:
            plan[e['filename']] = check_url(e['url'], allow_http_localhost)
            continue
        else:
            root, origin = doc.get('release_url_base'), 'manifest release_url_base'
            if not root:
                raise Refused(f'no address for {e["filename"]}: give --from-dir or --base-url (the manifest records '
                              'no release address)')
        if '?' in root or '#' in root:
            raise Refused(f'{origin} must not hold a query or a fragment')
        check_url(root, allow_http_localhost)
        plan[e['filename']] = check_url(root.rstrip('/') + '/' + urllib.parse.quote(e['filename']),
                                        allow_http_localhost)
    return plan


class _CheckedRedirect(urllib.request.HTTPRedirectHandler):
    """Follow a redirect only when the new address passes the same policy as the first one."""

    def __init__(self, allow_http_localhost: bool):
        self._allow_http_localhost = allow_http_localhost

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        check_url(newurl, self._allow_http_localhost)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _opener(url: str, allow_http_localhost: bool):
    handlers = [_CheckedRedirect(allow_http_localhost)]
    if urllib.parse.urlsplit(url).hostname in LOOPBACK_HOSTS:
        handlers.append(urllib.request.ProxyHandler({}))        # a loopback address never goes through a proxy
    return urllib.request.build_opener(*handlers)


# ================================================================ verified reading and placing
def _open_binary(path: Path):
    """Open a regular file for reading without following a symbolic link in its last component."""
    flags = os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_BINARY', 0)
    return os.fdopen(os.open(str(path), flags), 'rb')


def _stream(src, dst, limit: int):
    """Read ``src`` to its end in chunks, hash it and optionally write it to ``dst``. Returns (bytes read, SHA-256).
    Reading stops as soon as more than ``limit`` bytes have arrived; the caller then sees a count above the limit."""
    digest, count = hashlib.sha256(), 0
    while True:
        block = src.read(CHUNK_BYTES)
        if not block:
            break
        count += len(block)
        if count > limit:
            break
        digest.update(block)
        if dst is not None:
            dst.write(block)
    return count, digest.hexdigest()


def _mismatch(count: int, digest: str, entry: dict):
    """(status, detail) when a stream differs from its manifest entry, else None."""
    if count > entry['bytes']:
        return 'size_mismatch', f'more than the expected {entry["bytes"]} bytes'
    if count != entry['bytes']:
        return 'size_mismatch', f'{count} bytes, expected {entry["bytes"]}'
    if digest != entry['sha256']:
        return 'sha256_mismatch', f'SHA-256 {digest}, expected {entry["sha256"]}'
    return None


def verify_file(path: Path, entry: dict):
    """('verified', '') when ``path`` is a regular non-link file with the exact byte length and SHA-256 of
    ``entry``; else (failure status, detail)."""
    if path.is_symlink():
        return 'refused_symlink', 'the file is a symbolic link'
    if not os.path.lexists(path):
        return 'missing', 'the file does not exist'
    if not path.is_file():
        return 'not_a_regular_file', 'the path is not a regular file'
    try:
        with _open_binary(path) as fh:
            on_disk = os.fstat(fh.fileno()).st_size
            if on_disk != entry['bytes']:
                return 'size_mismatch', f'{on_disk} bytes, expected {entry["bytes"]}'
            bad = _mismatch(*_stream(fh, None, entry['bytes']), entry)
    except OSError as exc:
        return 'read_error', f'{type(exc).__name__}: {exc}'
    return bad if bad else ('verified', '')


def _default_mode() -> int:
    mask = os.umask(0)
    os.umask(mask)
    return 0o666 & ~mask


def place(src, dest: Path, entry: dict) -> None:
    """Stream ``src`` into a ``.part`` file next to ``dest``, verify byte length and SHA-256, then move it onto
    ``dest`` atomically. The ``.part`` file is deleted on every failure, so ``dest`` only ever holds verified bytes."""
    fd, tmp = tempfile.mkstemp(prefix=f'.{dest.name}.', suffix='.part', dir=str(dest.parent))
    placed = False
    try:
        with os.fdopen(fd, 'wb') as out:
            bad = _mismatch(*_stream(src, out, entry['bytes']), entry)
            if bad:
                raise FetchError(*bad)
            out.flush()
            os.fsync(out.fileno())
        os.chmod(tmp, _default_mode())
        os.replace(tmp, str(dest))
        placed = True
    finally:
        if not placed:
            try:
                os.unlink(tmp)
            except OSError:
                pass


def copy_from_dirs(dirs: list, dest: Path, entry: dict) -> str:
    """Copy the checkpoint from the first ``--from-dir`` folder that holds its name; returns the source path."""
    src = next((d / entry['filename'] for d in dirs if os.path.lexists(d / entry['filename'])), None)
    if src is None:
        raise FetchError('missing_source', 'no --from-dir folder holds this file')
    link = _symlink_on(src)
    if src.is_symlink() or link is not None:
        raise FetchError('refused_symlink', f'the source is or passes through a symbolic link: {link or src}')
    if not src.is_file():
        raise FetchError('not_a_regular_file', f'the source is not a regular file: {src}')
    try:
        with _open_binary(src) as fh:
            place(fh, dest, entry)
    except OSError as exc:
        raise FetchError('copy_error', f'{type(exc).__name__}: {exc}') from None
    return str(src)


def download(url: str, dest: Path, entry: dict, timeout: float, allow_http_localhost: bool) -> str:
    """Download one checkpoint; returns the address. Every failure is a ``FetchError`` and leaves no file behind."""
    request = urllib.request.Request(url, headers={'User-Agent': USER_AGENT, 'Accept-Encoding': 'identity'})
    try:
        with _opener(url, allow_http_localhost).open(request, timeout=timeout) as resp:
            check_url(resp.geturl(), allow_http_localhost)
            status = getattr(resp, 'status', None)
            if status != 200:
                raise FetchError('fetch_error', f'HTTP status {status}')
            length = (resp.headers.get('Content-Length') or '').strip()
            if length.isdigit() and int(length) != entry['bytes']:
                raise FetchError('size_mismatch', f'the server announces {int(length)} bytes, expected '
                                                  f'{entry["bytes"]}')
            place(resp, dest, entry)
    except FetchError:
        raise
    except Refused as exc:
        raise FetchError('fetch_error', f'refused address: {exc}') from None
    except Exception as exc:  # noqa: BLE001  any network, protocol or disk failure refuses this file
        raise FetchError('fetch_error', f'{type(exc).__name__}: {exc}') from None
    return url


# ================================================================ run
def _file_row(entry: dict, status: str, detail: str = '', source=None) -> dict:
    return {'filename': entry['filename'], 'bytes': entry['bytes'], 'sha256': entry['sha256'], 'status': status,
            'ok': status in PASS_STATUSES, 'source': source, 'detail': detail}


def _check_out(out: Path) -> None:
    link = _symlink_on(out)
    if link is not None:
        raise Refused(f'--out passes through a symbolic link ({link}); give the real path')
    if os.path.lexists(out) and not out.is_dir():
        raise Refused(f'--out exists and is not a folder: {out}')


def _run(args, report: dict) -> int:
    modes = [name for name, on in (('--verify-only', args.verify_only), ('--from-dir', args.from_dir is not None),
                                   ('--base-url', args.base_url is not None)) if on]
    if len(modes) > 1:
        raise Refused(f'{" and ".join(modes)} cannot be combined')
    manifest_path = find_manifest(args.manifest)
    doc, entries, manifest_sha256 = load_manifest(manifest_path)
    if args.manifest is None:
        check_trusted_manifest(doc, entries, manifest_sha256, manifest_path)
    mode = 'verify-only' if args.verify_only else 'from-dir' if args.from_dir is not None else 'download'
    report.update(mode=mode, manifest=str(manifest_path), manifest_sha256=manifest_sha256,
                  n_expected=len(entries), bytes_expected=sum(e['bytes'] for e in entries))
    if not args.out:
        raise Refused('--out is empty')
    out = Path(args.out)
    _check_out(out)

    dirs, urls = [], {}
    if mode == 'from-dir':
        dirs = [Path(d) for d in args.from_dir]
        for d in dirs:
            link = _symlink_on(d)
            if link is not None:
                raise Refused(f'--from-dir passes through a symbolic link ({link}); give the real path: {d}')
            if not d.is_dir():
                raise Refused(f'--from-dir is not a real folder: {d}')
    elif mode == 'download':
        urls = plan_urls(doc, entries, args.base_url, args.allow_http_localhost)

    rows, created, stopped = [], False, False
    for entry in entries:
        dest = out / entry['filename']
        status, detail = verify_file(dest, entry)
        if mode == 'verify-only':
            rows.append(_file_row(entry, status, detail, str(dest)))
            continue
        if status == 'verified':
            rows.append(_file_row(entry, 'already_verified', 'kept the verified file that was already in --out',
                                  str(dest)))
            continue
        if status in ('refused_symlink', 'not_a_regular_file'):
            rows.append(_file_row(entry, status, f'destination: {detail}', str(dest)))
            continue
        if stopped:
            rows.append(_file_row(entry, 'not_attempted', 'skipped after an earlier download failure'))
            continue
        stale = '' if status == 'missing' else f'; the file already in --out does not verify ({detail})'
        try:
            if not out.is_dir():
                os.makedirs(out)
                created = True
            if mode == 'from-dir':
                source = copy_from_dirs(dirs, dest, entry)
                rows.append(_file_row(entry, 'copied_verified', 'replaced a file that did not verify' if stale else '',
                                      source))
            else:
                source = download(urls[entry['filename']], dest, entry, args.timeout, args.allow_http_localhost)
                rows.append(_file_row(entry, 'downloaded_verified',
                                      'replaced a file that did not verify' if stale else '', source))
        except FetchError as exc:
            rows.append(_file_row(entry, exc.status, exc.detail + stale,
                                  urls.get(entry['filename']) if mode == 'download' else None))
            stopped = mode == 'download'
        except OSError as exc:
            rows.append(_file_row(entry, 'write_error', f'{type(exc).__name__}: {exc}' + stale))
            stopped = mode == 'download'

    names = {e['filename'] for e in entries}
    extra = []
    if out.is_dir():
        extra = sorted(n for n in os.listdir(out) if n not in names)
        if created and not os.listdir(out):
            os.rmdir(out)                                   # nothing verified: do not leave an empty new folder
    good = [r for r in rows if r['ok']]
    report.update(files=rows, n_verified=len(good), bytes_verified=sum(r['bytes'] for r in good),
                  unexpected_entries=extra)
    return EXIT_OK if len(good) == len(entries) else EXIT_FAILED


def _emit(report: dict, as_json: bool) -> None:
    if as_json:
        print(json.dumps(report, indent=1, sort_keys=True))
    else:
        for row in report['files']:
            tail = '; '.join(t for t in (row['source'], row['detail']) if t)
            print(f'[{row["status"]}] {row["filename"]}  {row["bytes"]:,} B  sha256 {row["sha256"]}'
                  + (f'  ({tail})' if tail else ''))
    for name in report['unexpected_entries']:
        print(f'note: --out also holds an entry that is not in the manifest: {name}', file=sys.stderr)
    code = report['exit_code']
    summary = (f'{report["n_verified"]}/{report["n_expected"]} checkpoints verified in {report["out"]} '
               f'({report["bytes_verified"]:,} of {report["bytes_expected"]:,} B)')
    if code == EXIT_OK:
        line = f'PASS: {summary}; byte length and SHA-256 equal the manifest'
        print(line, file=sys.stderr if as_json else sys.stdout)
    elif code == EXIT_FAILED:
        print(f'FAIL: {summary}', file=sys.stderr)
    else:
        print(f'REFUSED: {report["error"]}', file=sys.stderr)


def _timeout(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError('needs a number of seconds') from None
    if not 0 < value <= MAX_TIMEOUT_S:
        raise argparse.ArgumentTypeError(f'needs a number of seconds above 0 and at most {MAX_TIMEOUT_S:g}')
    return value


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description='Fetch the external Challenge 1.19 v1.1.0 checkpoints and verify byte length and SHA-256 '
                    'against the weights manifest before a file is accepted.',
        epilog='Exit status: 0 all checkpoints verified; 1 verification or fetch failure; 2 bad arguments, '
               'manifest or address.')
    ap.add_argument('--manifest', default=None,
                    help=f'Weights manifest (default: the shipped {MANIFEST_RELPATH}, then ./{MANIFEST_NAME}; the '
                         'default is authenticated against the SHA-256 pinned in this script, an explicit FILE is '
                         'validated only).')
    ap.add_argument('--out', required=True,
                    help='Folder for the verified checkpoints, for example runs/1_19_v11/checkpoints/v11_ensemble. '
                         'No component of the path as typed may be a symbolic link.')
    ap.add_argument('--from-dir', nargs='+', default=None, metavar='DIR',
                    help='Copy the checkpoints from these local folders (the first folder that holds a name is used).')
    ap.add_argument('--base-url', default=None, metavar='URL',
                    help='Download <URL>/<filename> (https only). Without it, the "url" of each checkpoint or the '
                         '"release_url_base" of the manifest is used when set.')
    ap.add_argument('--verify-only', action='store_true',
                    help='Fetch nothing: check that the files already in --out have the exact byte length and '
                         'SHA-256.')
    ap.add_argument('--allow-http-localhost', action='store_true',
                    help='Test opt-in: also accept plain http, solely for the hosts localhost and 127.0.0.1.')
    ap.add_argument('--timeout', type=_timeout, default=DEFAULT_TIMEOUT_S,
                    help=f'Network timeout in seconds (default {DEFAULT_TIMEOUT_S:g}).')
    ap.add_argument('--json', action='store_true', help='Print the report as one JSON document on standard output.')
    args = ap.parse_args(argv)

    report = {
        'schema': REPORT_SCHEMA, 'ok': False, 'exit_code': EXIT_REFUSED, 'mode': None, 'manifest': None,
        'manifest_sha256': None, 'out': args.out, 'n_expected': 0, 'n_verified': 0, 'bytes_expected': 0,
        'bytes_verified': 0, 'files': [], 'unexpected_entries': [], 'error': None,
    }
    try:
        code = _run(args, report)
    except Refused as exc:
        report['error'], code = str(exc), EXIT_REFUSED
    report['exit_code'], report['ok'] = code, code == EXIT_OK
    _emit(report, args.json)
    return code


if __name__ == '__main__':
    raise SystemExit(main())
