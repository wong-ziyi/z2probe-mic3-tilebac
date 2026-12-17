# Copyright (c) 2026 Okayama University
# SPDX-License-Identifier: MIT
"""Process-wide file-system firewall for the four run modes, built on ``sys.addaudithook``.

Modes (most to least restrictive about protected SearchMaps):

``ARTIFACT_REPLAY_ONLY``
    denies the sealed partition, sealed and locked SearchMaps, and every raw tile or montage file (``.mrc``,
    ``raw/uldm_tiles``, ``raw/stitched_montage``): only committed JSON / CSV / artifact files can be read.
``TUNE_ONLY``
    denies the sealed partition, sealed SearchMaps and locked SearchMaps.
``LOCKED_DEV_ONCE``
    denies the sealed partition and sealed SearchMaps; locked SearchMaps are readable for the single locked read.
``SEALED_AUTHORIZED_ONCE``
    requires a G5 authorization record that ``validate_authorization`` verifies: bound to the frozen bundle and
    protocol files on disk (SHA-256 equal to the caller's expectations and the record), to the authorized scope, and
    carrying an HMAC keyed by an out-of-band human secret (``SECRET_ENV``); never used by development CLIs.

The first three are the *restricted* modes.

**What is checked.** A path is denied when its raw text, its lexically normalised POSIX form or its
``os.path.realpath`` contains ``sealed_test`` (any case; this also covers ``sealed_test_manifest.json``) or a protected
SearchMap ID. The lexical forms are checked first and a lexical match is denied at once; otherwise the path is always
resolved with ``realpath`` (there is no exemption for interpreter or system prefixes), so a symlink anywhere, including
under ``sys.prefix``, is followed. A relative path is resolved against the current working directory, so a relative
path used after ``os.chdir`` (or a process started inside a protected folder) is judged by where it really points.
``realpath`` results are kept in a bounded LRU cache keyed by ``(path, cwd)`` for relative paths and by the path alone
for absolute ones. The hook checks *paths*, never file contents: reading the split audit, which lists the IDs inside
it, is allowed.

**Enforced operations (CPython 3.12, verified empirically).**

* Audit events in ``PATH_EVENTS``: ``open`` (first argument only), ``os.listdir``, ``os.scandir``, ``os.walk``,
  ``os.fwalk``, ``os.chdir``, ``glob.glob``, ``shutil.*``, ``pathlib.Path.glob``/``rglob`` and the other ``os.*`` path
  events. ``os.listdir()`` / ``os.scandir()`` without an argument (event argument ``None``) are judged on the
  current working directory.
* ``os.stat`` and ``os.lstat`` raise **no** audit event; they are enforced by guarded wrappers installed on the ``os``
  module (``os.path.exists`` and ``pathlib.Path.stat``/``exists`` look these attributes up at call time).
  ``os.path.exists`` swallows the ``PermissionError`` and returns ``False``; ``pathlib.Path.exists`` re-raises it.
* Directory-descriptor access. ``os.open(path, flags, dir_fd=fd)`` emits ``open`` with ``(path, None, flags)``, so the
  descriptor is invisible to the hook; ``os.stat``/``os.lstat`` with ``dir_fd`` or an integer descriptor emit nothing.
  In the restricted modes the guarded ``os.open``, ``os.stat`` and ``os.lstat`` wrappers therefore refuse any non-None
  ``dir_fd`` (and ``os.stat``/``os.lstat`` refuse an integer descriptor as the path), and the hook refuses an integer
  descriptor in ``os.listdir``, ``os.scandir``, ``os.fwalk`` and ``os.chdir`` (``os.fchdir``) and a non-None
  ``dir_fd`` in ``os.fwalk``. Consequently ``os.fwalk`` and fd-based ``shutil.rmtree`` do not work in a restricted
  process.
* Trusted descriptor boundary. At install time the restricted modes record the ``(st_dev, st_ino)`` of every
  regular-file descriptor already open (above 2). ``open(int_fd)``, ``mmap`` and the wrapped ``os`` descriptor readers
  (``_FD_READERS``: ``os.read``, ``os.pread``, ``os.readv``, ``os.preadv``, ``os.sendfile``, ``os.copy_file_range``,
  ``os.splice``; the source descriptor is checked whether passed positionally or by keyword, e.g.
  ``os.sendfile(in_fd=...)``, ``os.splice(src=...)``) refuse a regular-file descriptor whose file was open before the
  hook (including ``os.dup`` copies), whose ``/proc/self/fd`` target cannot be read, or whose target is denied in the
  mode. The match is by inode, so it
  is deliberately conservative: a file that was open before the hook stays unreadable through descriptors even if it
  is reopened later. Pipes, sockets, terminals and character devices (standard streams, ``subprocess`` pipes) stay
  allowed.

* Recursive listing from an *allowed* root (``os.walk``, ``pathlib.Path.rglob``, ``glob.glob(recursive=True)``) still
  yields the *names* of denied entries in that root (for example ``sealed_test`` or a symlink to it), but the denied
  ``os.scandir`` of such an entry raises ``SealedAccessViolation`` (a ``PermissionError``), which these functions
  swallow, so nothing *inside* a denied folder is listed.

**Declared limitations (in-process CPython trust boundary; not guaranteed).** Python references captured *before*
the hook was installed (for example ``from os import stat``, ``posix.stat`` or a saved ``os.read``) bypass the
wrappers. Operations that raise no audit event and are not wrapped (for example ``os.access``, ``os.statvfs``,
``os.readlink``, ``os.fstat``, ``os.path.samefile`` through captured functions) are not checked. Reads of an already
open Python file object (its buffered reader does not go through ``os.read``), reads by C extensions that raise no
audit event, descriptors received over sockets after install, and ``dir_fd`` use by C code are not tracked. Without
``/proc`` a new descriptor's target cannot be verified and is refused. The ``realpath`` cache can be stale if a path
component is replaced by a symlink after it was first resolved in the same process. The G5 HMAC proves only that the
record's producer held the secret: a process that is given the secret can sign. In-process Python cannot be made
tamper-proof against code that deliberately patches the interpreter. The guarantee is therefore scoped to ordinary
Python file access through the audited events and the wrapped ``os`` functions in a dedicated process.

Audit hooks cannot be removed. The installed mode is captured in the hook's closure, so editing this module's
globals does not change it, and a second ``install_audit_hook`` with another mode raises. Install the hook only in a
dedicated process (a CLI or a test subprocess), never inside a shared test runner.
"""

from __future__ import annotations

import datetime as _dt
import functools
import hashlib
import hmac
import os
import re
import stat as _statmod
import sys
import threading

from .schema import LOCKED_IDS, SEALED_IDS, canonical_json_bytes, sha256_file, sha256_json

MODES = ("TUNE_ONLY", "LOCKED_DEV_ONCE", "ARTIFACT_REPLAY_ONLY", "SEALED_AUTHORIZED_ONCE")
RESTRICTED_MODES = frozenset({"TUNE_ONLY", "LOCKED_DEV_ONCE", "ARTIFACT_REPLAY_ONLY"})
PATH_EVENTS = frozenset({
    "open", "os.listdir", "os.scandir", "os.chdir", "os.chmod", "os.chown", "os.link", "os.mkdir", "os.remove",
    "os.rename", "os.rmdir", "os.symlink", "os.truncate", "os.utime", "os.getxattr", "os.listxattr",
    "os.removexattr", "os.setxattr", "glob.glob", "glob.glob/2", "shutil.copyfile", "shutil.copymode",
    "shutil.copystat", "shutil.copytree", "shutil.move", "shutil.rmtree", "shutil.make_archive",
    "shutil.unpack_archive", "pathlib.Path.glob", "pathlib.Path.rglob", "os.walk", "os.fwalk",
})
# Events whose integer argument is a directory descriptor (refused in the restricted modes).
FD_EVENTS = frozenset({"os.listdir", "os.scandir", "os.fwalk", "os.chdir"})
CWD_EVENTS = frozenset({"os.listdir", "os.scandir"})          # a None argument means the current directory
REALPATH_CACHE_SIZE = 8192
_SEALED_RE = re.compile(r"sealed_test", re.IGNORECASE)
_RAW_RE = re.compile(r"(^|/)raw/(uldm_tiles|stitched_montage)(/|$)|\.mrc$", re.IGNORECASE)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_NONCE_RE = re.compile(r"^[0-9a-f]{16,}$")
AUTH_KEYS = ("gate", "scope", "signed_by", "signed_at", "frozen_bundle_sha256", "protocol_sha256",
             "human_confirmed", "confirmation_source", "nonce")
_NOT_A_SIGNER = frozenset({"auto", "automatic", "automation", "agent", "model", "assistant", "bot", "system",
                           "ai", "llm", "orchestrator", "none", "null"})
SECRET_ENV = "MIC_1_19_G5_HUMAN_SECRET"       # set by the human out of band; never stored in the repository
MIN_SECRET_LEN = 16
G5_SCOPES = ("detection", "morphology_only")
CONFIRMATION_SOURCE = "in_session_human_u1"
PROTOCOL_REL = "knowledge/selection/pilot_protocol_1_19_v2.md"
_PROC_FD = "/proc/self/fd"
_FD_PROBE_LIMIT = 1024
# os functions that read through a descriptor: (name, positional index of the source descriptor, keyword names of
# the source descriptor). Keyword names are the CPython 3.12 parameter names (``inspect.signature``): read, pread,
# readv and preadv are positional-only; sendfile(out_fd, in_fd, offset, count), splice(src, dst, count, ...) and
# copy_file_range(src, dst, count, ...) accept keywords.
_FD_READERS = (("read", 0, ()), ("pread", 0, ()), ("readv", 0, ()), ("preadv", 0, ()), ("sendfile", 1, ("in_fd",)),
               ("copy_file_range", 0, ("src",)), ("splice", 0, ("src",)))


class SealedAccessViolation(PermissionError):
    """A protected path was touched, or the firewall mode was about to change."""


_STATE = {"mode": None, "locked": False, "repo_root": None, "pre_hook_regular_fds": frozenset()}
_INSTALL_LOCK = threading.Lock()
_GUARD = threading.local()
_ORIG_STAT, _ORIG_LSTAT, _ORIG_OPEN = os.stat, os.lstat, os.open
_ORIG_FSTAT, _ORIG_READLINK = os.fstat, os.readlink
_ORIG_FD_READERS = {name: getattr(os, name) for name, _, _ in _FD_READERS if hasattr(os, name)}


def _raw_text(item):
    """The decoded text of one path-like item, or ``None`` for file descriptors."""
    if isinstance(item, int) and not isinstance(item, bool):
        return None
    try:
        raw = os.fspath(item)
    except TypeError:
        raw = item if isinstance(item, (str, bytes)) else str(item)
    if isinstance(raw, bytes):
        raw = os.fsdecode(raw)
    return str(raw)


def _lexical_forms(raw: str) -> list:
    forms = [raw, raw.replace("\\", "/")]
    try:
        forms.append(os.path.normpath(raw).replace("\\", "/"))
    except (TypeError, ValueError):
        pass
    return list(dict.fromkeys(forms))


@functools.lru_cache(maxsize=REALPATH_CACHE_SIZE)
def _cached_realpath(raw: str, cwd):
    """``realpath`` of ``raw`` (relative paths against ``cwd``); ``None`` when it cannot be resolved."""
    previous = getattr(_GUARD, "busy", False)
    try:
        _GUARD.busy = True          # realpath calls os.lstat; stop the stat wrapper from recursing
        target = raw if cwd is None else os.path.join(cwd, raw)
        return os.path.realpath(target).replace("\\", "/")
    except (OSError, ValueError):
        return None
    finally:
        _GUARD.busy = previous


def _resolved(raw: str):
    if os.path.isabs(raw):
        return _cached_realpath(raw, None)
    try:
        cwd = os.getcwd()
    except OSError:
        return None
    return _cached_realpath(raw, cwd)


def _scan(item, check):
    """First reason ``check(text)`` gives over the lexical forms (denied at once), then over the resolved form."""
    if isinstance(item, (list, tuple)):
        for part in item:
            reason = _scan(part, check)
            if reason:
                return reason
        return None
    raw = _raw_text(item)
    if raw is None:
        return None
    for text in _lexical_forms(raw):
        reason = check(text)
        if reason:
            return reason
    resolved = _resolved(raw)
    if resolved is not None:
        return check(resolved)
    return None


def _texts(item) -> list:
    """Every textual form of a path-like argument: raw, normalised POSIX and resolved."""
    forms = []

    def collect(text):
        forms.append(text)
        return None

    _scan(item, collect)
    return sorted(set(forms))


def _mode_check(mode: str):
    def check(text):
        if mode != "SEALED_AUTHORIZED_ONCE":
            if _SEALED_RE.search(text):
                return "sealed_test partition"
            if any(name in text for name in SEALED_IDS):
                return "sealed SearchMap"
        if mode in ("TUNE_ONLY", "ARTIFACT_REPLAY_ONLY") and any(name in text for name in LOCKED_IDS):
            return "locked SearchMap"
        if mode == "ARTIFACT_REPLAY_ONLY" and _RAW_RE.search(text):
            return "raw MRC data in artifact-replay mode"
        return None
    return check


def _sealed_check(text):
    if _SEALED_RE.search(text) or any(name in text for name in SEALED_IDS):
        return "sealed partition"
    return None


def violation(item, mode: str):
    """Reason string when ``item`` is denied in ``mode``, else ``None``. Reads no file contents."""
    if mode not in MODES:
        raise ValueError(f"unknown firewall mode; expected one of {MODES}")
    return _scan(item, _mode_check(mode))


def fd_event_violation(event: str, args, mode: str):
    """Reason string when an audit event uses a directory descriptor in a restricted mode, else ``None``."""
    if mode not in RESTRICTED_MODES or event not in FD_EVENTS:
        return None
    if any(isinstance(a, int) and not isinstance(a, bool) for a in args):
        return "directory-descriptor access in a restricted mode"
    if event == "os.fwalk" and len(args) >= 5 and args[4] is not None:
        return "dir_fd in a restricted mode"
    return None


def assert_allowed_path(path, mode: str) -> None:
    reason = violation(path, mode)
    if reason:
        raise SealedAccessViolation(f"{mode}: access denied ({reason})")


def assert_not_sealed(*items) -> None:
    """Refuse any path or identifier that names the sealed partition or a sealed SearchMap (every mode)."""
    for item in items:
        if _scan(item, _sealed_check) or (_raw_text(item) is None and _sealed_check(str(item))):
            raise SealedAccessViolation("sealed partition is off limits")


def _iso_with_offset(value) -> bool:
    if not isinstance(value, str) or not value.strip():
        return False
    try:
        stamp = _dt.datetime.fromisoformat(value)
    except ValueError:
        return False
    return stamp.tzinfo is not None and stamp.utcoffset() is not None


def _sha256_or_none(value):
    return value if isinstance(value, str) and _SHA256_RE.match(value) else None


def _file_inside(repo_root: str, path, what: str) -> str:
    """The real path of ``path`` (relative paths against ``repo_root``) when it is a regular file inside
    ``repo_root``; otherwise refuse."""
    if path is None:
        raise SealedAccessViolation(f"the {what} path is required")
    try:
        raw = os.fspath(path)
    except TypeError:
        raise SealedAccessViolation(f"the {what} path is not a path") from None
    raw = os.fsdecode(raw)
    real = os.path.realpath(raw if os.path.isabs(raw) else os.path.join(repo_root, raw))
    if os.path.commonpath([real, repo_root]) != repo_root:
        raise SealedAccessViolation(f"the {what} must live inside the repository")
    try:
        st = _ORIG_STAT(real)
    except OSError:
        raise SealedAccessViolation(f"the {what} does not exist on disk") from None
    if not _statmod.S_ISREG(st.st_mode):
        raise SealedAccessViolation(f"the {what} is not a regular file")
    return real


def authorization_hmac(body: dict, secret: str) -> str:
    """HMAC-SHA256 (hex) over the canonical JSON of the ``AUTH_KEYS`` body, keyed by the human's secret."""
    return hmac.new(secret.encode("utf-8"), canonical_json_bytes({k: body[k] for k in AUTH_KEYS}),
                    hashlib.sha256).hexdigest()


def validate_authorization(record, *, repo_root=None, expected_bundle_sha256=None, expected_protocol_sha256=None,
                           expected_scope=None, bundle_path=None, protocol_path=None,
                           secret_env: str = SECRET_ENV) -> None:
    """A G5 sealed-pass authorization. Every requirement below is needed; any failure raises
    ``SealedAccessViolation``.

    1. *Disk binding.* ``repo_root`` is an existing folder. ``bundle_path`` (mandatory: the ``G3_FROZEN`` bundle,
       for example ``bench/results/<date>-1-19-rd-m3/frozen_bundle.json``) and ``protocol_path`` (default
       ``PROTOCOL_REL`` under ``repo_root``) are regular files *inside* ``repo_root`` (after resolving symlinks).
       Their actual SHA-256 equals the caller's ``expected_bundle_sha256`` / ``expected_protocol_sha256`` (mandatory,
       64 lowercase hex) *and* the record's ``frozen_bundle_sha256`` / ``protocol_sha256``. Dummy digests without
       the matching files on disk are refused.
    2. *Out-of-band human approval.* The secret in ``os.environ[secret_env]`` (default
       ``MIC_1_19_G5_HUMAN_SECRET``; at least 16 characters) is set by the human outside the repository and outside
       any agent context; it is never stored in the record, the bundle, the protocol or any repository file (a record
       or file that contains it is refused). ``record["human_hmac"]`` must equal
       ``HMAC-SHA256(secret, canonical_json(body))`` over the ``AUTH_KEYS`` body (compared with
       ``hmac.compare_digest``). Without the secret no caller can produce a valid ``human_hmac``, so a record whose
       signer, confirmation and checksum fields are all self-asserted is refused.
    3. *Record content.* ``gate == "G5"``; ``scope == expected_scope`` with ``expected_scope`` in
       ``("detection", "morphology_only")``; ``signed_by`` non-empty and not an automation placeholder (``auto``,
       ``agent``, ``model``, ``assistant``, ``bot``, ``system``, ...); ``signed_at`` ISO 8601 with a UTC offset;
       ``human_confirmed is True``; ``confirmation_source == "in_session_human_u1"``; ``nonce`` of at least 16 lowercase
       hex characters.
    4. *Integrity.* ``authorization_sha256`` equals SHA-256 over the canonical JSON of the body (detects edits; it
       proves nothing about who signed).

    Scope of the guarantee: the HMAC shows that whoever produced the record held the secret. It cannot stop a
    process that is itself given the secret, so the secret must be entered only by the human, in the shell that
    runs the sealed command, and never be passed to a model or written down in the repository. Single use of a
    nonce is recorded by the sealed run's own record, not enforced here.
    """
    if not isinstance(record, dict) or any(k not in record for k in AUTH_KEYS + ("authorization_sha256",
                                                                                  "human_hmac")):
        raise SealedAccessViolation("SEALED_AUTHORIZED_ONCE needs a complete signed G5 authorization record")
    # 1. Disk binding.
    if repo_root is None:
        raise SealedAccessViolation("repo_root is required to bind the authorization to the frozen files")
    root = os.path.realpath(os.fsdecode(os.fspath(repo_root)))
    try:
        root_st = _ORIG_STAT(root)
    except OSError:
        raise SealedAccessViolation("repo_root does not exist") from None
    if not _statmod.S_ISDIR(root_st.st_mode):
        raise SealedAccessViolation("repo_root is not a folder")
    bundle = _file_inside(root, bundle_path, "frozen bundle")
    protocol = _file_inside(root, PROTOCOL_REL if protocol_path is None else protocol_path, "protocol")
    for key, expected, real in (("frozen_bundle_sha256", expected_bundle_sha256, bundle),
                                ("protocol_sha256", expected_protocol_sha256, protocol)):
        if _sha256_or_none(record[key]) is None:
            raise SealedAccessViolation(f"authorization {key} must be 64 lowercase hex characters")
        if _sha256_or_none(expected) is None:
            raise SealedAccessViolation(f"the expected {key} (from the actual frozen files) is required")
        actual = sha256_file(real)
        if not (actual == expected == record[key]):
            raise SealedAccessViolation(f"authorization {key} does not match the file on disk and the expectation")
    # 3. Record content.
    if expected_scope not in G5_SCOPES:
        raise SealedAccessViolation(f"expected_scope must be one of {G5_SCOPES}")
    if record["gate"] != "G5" or record["scope"] != expected_scope:
        raise SealedAccessViolation("authorization record is not a G5 sealed-pass authorization for this scope")
    signer = record["signed_by"]
    if not isinstance(signer, str) or not signer.strip() or signer.strip().lower() in _NOT_A_SIGNER:
        raise SealedAccessViolation("authorization record has no human signer")
    if not _iso_with_offset(record["signed_at"]):
        raise SealedAccessViolation("authorization signed_at must be ISO 8601 with a UTC offset")
    if record["human_confirmed"] is not True:
        raise SealedAccessViolation("authorization is not human-confirmed")
    if record["confirmation_source"] != CONFIRMATION_SOURCE:
        raise SealedAccessViolation(f"authorization confirmation_source must be {CONFIRMATION_SOURCE!r}")
    if not (isinstance(record["nonce"], str) and _NONCE_RE.match(record["nonce"])):
        raise SealedAccessViolation("authorization nonce must be at least 16 lowercase hex characters")
    # 4. Integrity.
    body = {k: record[k] for k in AUTH_KEYS}
    if record["authorization_sha256"] != sha256_json(body):
        raise SealedAccessViolation("authorization record digest does not match")
    # 2. Out-of-band human approval.
    secret = os.environ.get(secret_env, "") if isinstance(secret_env, str) and secret_env else ""
    if len(secret) < MIN_SECRET_LEN:
        raise SealedAccessViolation(f"the human secret ({secret_env}) is not set in this process's environment")
    secret_bytes = secret.encode("utf-8")
    if secret_bytes in canonical_json_bytes(record):
        raise SealedAccessViolation("the human secret must never be stored in the authorization record")
    for real in (bundle, protocol):
        with open(real, "rb") as handle:
            if secret_bytes in handle.read():
                raise SealedAccessViolation("the human secret must never be stored in a repository file")
    given = record["human_hmac"]
    if not (isinstance(given, str) and _SHA256_RE.match(given)
            and hmac.compare_digest(given, authorization_hmac(body, secret))):
        raise SealedAccessViolation("authorization human_hmac does not verify against the human secret")


def _regular_identity(fd, fstat=None):
    """``(st_dev, st_ino)`` when ``fd`` is an open regular-file descriptor, else ``None``."""
    try:
        st = (fstat or _ORIG_FSTAT)(fd)
    except (OSError, ValueError, OverflowError, TypeError):
        return None
    return (st.st_dev, st.st_ino) if _statmod.S_ISREG(st.st_mode) else None


def scan_preexisting_regular_fds() -> dict:
    """``{fd: (st_dev, st_ino)}`` for every open regular-file descriptor above 2 in this process. Uses
    ``/proc/self/fd`` when available, else probes descriptors ``3..1023``. Pipes, sockets, terminals and directories
    are skipped."""
    try:
        candidates = sorted(int(n) for n in os.listdir(_PROC_FD) if n.isdigit())
    except OSError:
        candidates = range(3, _FD_PROBE_LIMIT)
    found = {}
    for fd in candidates:
        if fd <= 2:
            continue
        ident = _regular_identity(fd)
        if ident is not None:
            found[fd] = ident
    return found


def descriptor_violation(fd, mode: str, preexisting_inodes=frozenset(), fstat=None, readlink=None):
    """Reason string when reading descriptor ``fd`` is refused in ``mode``, else ``None``.

    Only restricted modes are checked. Non-regular descriptors (pipes, sockets, terminals, character devices) are
    allowed, and so is a descriptor that is not open (the call itself then fails). A regular-file descriptor is
    refused when it refers to a file that was already open before the firewall was installed (same
    ``(st_dev, st_ino)``, whatever the descriptor number, so ``os.dup`` copies are refused too), when its target
    cannot be read from ``/proc/self/fd`` or when that target path is denied in ``mode``.
    """
    if mode not in RESTRICTED_MODES or isinstance(fd, bool) or not isinstance(fd, int) or fd < 0:
        return None
    ident = _regular_identity(fd, fstat)
    if ident is None:
        return None
    if ident in preexisting_inodes:
        return "regular-file descriptor opened before the firewall (unverified origin)"
    try:
        target = (readlink or _ORIG_READLINK)(f"{_PROC_FD}/{fd}")
    except (OSError, ValueError, TypeError):
        return "regular-file descriptor whose target cannot be verified"
    reason = violation(target, mode)
    return f"descriptor target: {reason}" if reason else None


def current_mode():
    return _STATE["mode"]


def install_audit_hook(mode: str, repo_root=None, authorization=None, expected_bundle_sha256=None,
                       expected_protocol_sha256=None, expected_scope=None, bundle_path=None, protocol_path=None,
                       secret_env: str = SECRET_ENV) -> str:
    """Install the firewall once per process. The same mode again is a no-op; any other mode raises.

    ``SEALED_AUTHORIZED_ONCE`` first runs ``validate_authorization(authorization, repo_root=..., bundle_path=...,
    protocol_path=..., expected_bundle_sha256=..., expected_protocol_sha256=..., expected_scope=...,
    secret_env=...)`` and, once it verifies, removes the secret from this process's environment so child processes
    never inherit it. The restricted modes first record every regular-file descriptor already open (see
    ``descriptor_violation``)."""
    if mode not in MODES:
        raise ValueError(f"unknown firewall mode; expected one of {MODES}")
    with _INSTALL_LOCK:
        if _STATE["mode"] is not None:
            if _STATE["mode"] != mode:
                raise SealedAccessViolation("firewall mode is fixed for the life of this process")
            return mode
        if mode == "SEALED_AUTHORIZED_ONCE":
            validate_authorization(authorization, repo_root=repo_root, bundle_path=bundle_path,
                                   protocol_path=protocol_path, expected_bundle_sha256=expected_bundle_sha256,
                                   expected_protocol_sha256=expected_protocol_sha256, expected_scope=expected_scope,
                                   secret_env=secret_env)
            os.environ.pop(secret_env, None)
        frozen_mode = str(mode)
        restricted = frozen_mode in RESTRICTED_MODES
        busy = _GUARD
        # The trusted descriptor boundary: regular files open before the hook have an unverified origin.
        pre_fds = scan_preexisting_regular_fds() if restricted else {}
        pre_inodes = frozenset(pre_fds.values())
        _STATE["pre_hook_regular_fds"] = frozenset(pre_fds)

        def fd_reason(fd, _mode=frozen_mode, _pre=pre_inodes, _check=descriptor_violation, _fstat=_ORIG_FSTAT,
                      _readlink=_ORIG_READLINK):
            return _check(fd, _mode, _pre, _fstat, _readlink) if restricted else None

        def hook(event, args, _mode=frozen_mode, _violation=violation, _fd=fd_event_violation,
                 _pathlike=os.PathLike, _getcwd=os.getcwd, _fd_reason=fd_reason):
            # The hook never consults the stat-recursion guard, so no flag can switch it off.
            if event == "mmap.__new__":
                if args and isinstance(args[0], int) and not isinstance(args[0], bool) and args[0] >= 0:
                    reason = _fd_reason(args[0])
                    if reason:
                        raise SealedAccessViolation(f"{_mode}: mmap denied ({reason})")
                return
            if event not in PATH_EVENTS:
                return
            reason = _fd(event, args, _mode)
            if reason:
                raise SealedAccessViolation(f"{_mode}: {event} denied ({reason})")
            if event == "open" and args and isinstance(args[0], int) and not isinstance(args[0], bool):
                reason = _fd_reason(args[0])
                if reason:
                    raise SealedAccessViolation(f"{_mode}: open(fd) denied ({reason})")
                return
            items = args[:1] if event == "open" else args
            if event in CWD_EVENTS and args and args[0] is None:
                items = (_getcwd(),)
            for item in items:
                if isinstance(item, (str, bytes, _pathlike)):
                    reason = _violation(item, _mode)
                    if reason:
                        raise SealedAccessViolation(f"{_mode}: {event} denied ({reason})")

        def guarded_stat(original, name):
            def wrapper(path, *a, **k):
                if not getattr(busy, "busy", False):
                    if restricted and k.get("dir_fd") is not None:
                        raise SealedAccessViolation(f"{frozen_mode}: {name} with dir_fd denied")
                    if restricted and isinstance(path, int) and not isinstance(path, bool):
                        raise SealedAccessViolation(f"{frozen_mode}: {name} on a descriptor denied")
                    reason = violation(path, frozen_mode)
                    if reason:
                        raise SealedAccessViolation(f"{frozen_mode}: {name} denied ({reason})")
                return original(path, *a, **k)
            wrapper.__name__ = name
            return wrapper

        def guarded_open(path, flags, mode=0o777, *, dir_fd=None):
            if restricted and dir_fd is not None:
                raise SealedAccessViolation(f"{frozen_mode}: os.open with dir_fd denied")
            reason = violation(path, frozen_mode)
            if reason:
                raise SealedAccessViolation(f"{frozen_mode}: os.open denied ({reason})")
            return _ORIG_OPEN(path, flags, mode, dir_fd=dir_fd)

        def guarded_fd_read(original, name, position=0, kwarg_names=()):
            """Refuse a read through an unverified or protected regular-file descriptor, passed either positionally
            (argument ``position``) or by keyword (any of ``kwarg_names``)."""
            def wrapper(*a, **k):
                fds = [a[position]] if len(a) > position else []
                fds.extend(k[kw] for kw in kwarg_names if kw in k)
                for fd in fds:
                    reason = fd_reason(fd)
                    if reason:
                        raise SealedAccessViolation(f"{frozen_mode}: {name} denied ({reason})")
                return original(*a, **k)
            wrapper.__name__ = name
            return wrapper

        sys.addaudithook(hook)
        os.stat = guarded_stat(_ORIG_STAT, "os.stat")
        os.lstat = guarded_stat(_ORIG_LSTAT, "os.lstat")
        os.open = guarded_open
        if restricted:
            for name, position, kwarg_names in _FD_READERS:
                original = _ORIG_FD_READERS.get(name)
                if original is not None:
                    setattr(os, name, guarded_fd_read(original, f"os.{name}", position, kwarg_names))
        _STATE["mode"] = frozen_mode
        _STATE["repo_root"] = None if repo_root is None else os.fspath(repo_root)
        return frozen_mode


def lock_firewall_permanently() -> None:
    """After this, no install with any other mode is possible (the hook itself is never removable)."""
    with _INSTALL_LOCK:
        if _STATE["mode"] is None:
            raise SealedAccessViolation("install a firewall mode before locking it")
        _STATE["locked"] = True


def is_locked() -> bool:
    return bool(_STATE["locked"])
