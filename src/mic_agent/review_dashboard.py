"""Reviewer Dashboard: one offline, self-contained HTML page for judges and reviewers, for any twin.

    python scripts/build_review_dashboard.py <input...> -o review.html [--title T] [--resimulate] [--max-episodes N]

Inputs (one or more, mixed freely):

1. one episode log (``*.jsonl`` as written by ``mic_agent.episode``): any task, local twin or MCP / remote twin;
2. a folder of episode logs (searched recursively);
3. a replay packet folder (``replay.json`` + one sub-folder per episode, as ``submission/replay_packet.py`` writes);
4. a benchmark results folder or its ``results.json`` (as ``mic_agent.bench`` writes): the method-vs-simple-baseline
   table comes from its aggregates, and episode logs found inside the folder open in the player.

Images beside a log are embedded when present: ``<stem>_frames/step_NNNN.png`` (``run_episode(...,
save_step_frames=True)``), ``<stem>_images.png`` (initial / final), ``<stem>.png`` (metric plot) and, in a packet,
failure-atlas PNGs. ``resimulate=True`` re-runs the seeded local twins (``toy_autofocus``, ``stem_autofocus``,
``afm_feedback``) from the logged actions to recover every step's frame and the hidden truth after every step (the
evaluator's own scorer, applied after the fact) and reports ``max |replayed - logged metric|``; remote, MCP and
unknown twins are skipped with a note, never an error.

The page: a header with the source summary, the B-8 disclosure when STEM / AFM tasks appear and a "Reveal hidden
ground truth" switch (hidden truth is blurred until revealed); an Overview tab (KPI cards, method-vs-simple-baseline
table, filters, honest failures) and an Episode Player tab (step-by-step frames, action, stated justification,
visible metric, any twin's state and observation fields, hidden truth, a clickable metric chart).

Hygiene. Nothing is fetched at view time: no CDN, font or script from outside the file, and a Content-Security-Policy
that allows only the page's own script (by hash) and ``data:`` images. Every string from a log is data: the payload
sits in a ``<script type="application/json">`` block with ``<``, ``>``, ``&``, U+2028 and U+2029 escaped, and the
page builds its DOM with ``textContent`` only (no HTML parsing of log text). Absolute host paths (POSIX, Windows and
``file:`` URLs) are reduced to the part below the input root or to a basename. Files are read only inside each input
root (symlinks that leave it are refused); per-image (2 MiB) and total image (32 MiB) caps keep the page small, logs
are capped at 64 MiB each and 512 MiB per page, and everything skipped is listed in the page's build notes. Only the standard library, NumPy and, for re-simulated
frames, the headless ``matplotlib.image.imsave`` are used (never pyplot or a GUI toolkit).
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import os
import re
import statistics
import sys
import tempfile
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any, Iterable

import numpy as np

MAX_IMAGE_BYTES = 2 * 1024 * 1024
MAX_TOTAL_IMAGE_BYTES = 32 * 1024 * 1024
MAX_LOG_BYTES = 64 * 1024 * 1024
MAX_TOTAL_LOG_BYTES = 512 * 1024 * 1024     # all logs read for one page together
MAX_STRING = 4000
MAX_ITEMS = 400
MAX_SPOTLIGHT = 60
FRAME_MAX_PX = 256
STRICT_RATIO_MAX = 1.3        # B1 amendment 2: radius ratio AND r50 ratio <= 1.3 (mic_agent.bench B1_PASS_V2)
PNG_MAGIC = b'\x89PNG\r\n\x1a\n'
DISCLOSURE = ("STEM image model is our construction on DTMicroscope + pyTEMlib; AFM uses DTMicroscope's twin on one "
              "measured surface; treat small-n differences cautiously.")
DISCLOSED_TASKS = frozenset({'stem_autofocus', 'afm_feedback', 'sparse_scan', 'b1', 'b2', 'b3'})
SIMPLE_BASELINES = frozenset({'random', 'random_points', 'hillclimb', 'hill_climb', 'grid', 'default', 'fixed',
                              'fixed_p1', 'uniform', 'uniform_lattice', 'gain_ramp'})
LOCAL_TWINS = ('toy_autofocus', 'stem_autofocus', 'afm_feedback')
SKIP_REMOTE = 'skipped (not a local deterministic twin)'
SKIP_DEPS = 'skipped (optional twin dependencies not installed)'
_ABSTAIN = re.compile(r'cannot tell|unresolvable|abstain', re.I)
_STEP_PNG = re.compile(r'^step_(\d{1,7})\.png$')
_HIDDEN_PRIORITY = ('r50_ratio', 'radius_ratio', 'nrmse', 'abs_C10_nm', 'abs_C12_nm', 'unstable_scans', 'ringing',
                    'success')
_STEP_KEYS = ('step', 'action', 'params', 'justification', 'metric', 'error', 'state', 'observation', 'acquired')
_DROP_KEYS = {'kind', 't', 'run_id', 'policy'}


# ================================================================ path hygiene
_FILE_URL = re.compile(r'file:/+(?:[^\s"\'<>]*/)?([^\s"\'<>/]*)', re.I)
_WIN_PATH = re.compile(r'(?<![\w])[A-Za-z]:[\\/](?:[^\\/\s"\'<>|*?]+[\\/])*([^\\/\s"\'<>|*?:]*)')
_UNC_PATH = re.compile(r'(?<![\w\\])\\\\[^\\\s"\'<>|]+\\(?:[^\\\s"\'<>|]+\\)*([^\\\s"\'<>|]*)')
# A ':' before the path is allowed ("error:/srv/a/b"); a URL's "//host/..." never matches (empty first segment).
_POSIX_PATH = re.compile(r'(?<![\w./~\-\\])/(?:[^\s/"\'<>()\[\]{},;:=|\\]+/)+([^\s/"\'<>()\[\]{},;:=|\\]*)')


# The end of a bare host folder: a delimiter, a sentence-ending period or the end of the text (never a separator or
# another name character, so "/srv/tmp2" is not the temp folder "/srv/tmp").
_BARE_END = r'(?=[\s"\'<>()\[\]{},;:=|!?&]|\.(?=[\s"\'<>()\[\]{},;:=|]|$)|$)'
_HOST_BEFORE = r'(?<![\w.~\-/\\])'        # not inside a longer path or name


def _host_dirs() -> list[str]:
    """The machine's home, temp and working folders (as given and resolved), never shown in a page."""
    found = set()
    for get in (Path.home, lambda: Path(tempfile.gettempdir()), Path.cwd):
        try:
            p = get()
            found.update({str(p.absolute()), str(p.resolve())})
        except (OSError, RuntimeError, KeyError):
            pass
    return sorted((p for p in found if len(Path(p).parts) >= 3), key=len, reverse=True)


class _Scrub:
    """Removes absolute host paths from text: known roots become relative, any other absolute path its basename.

    Only the explicit input ``roots`` are made relative. The home, temp and working folders are host folders, not
    roots: a bare one becomes ``<host>`` and a path below one keeps its leading separator, so it is reduced to its
    basename like any other absolute path (a multi-segment ``TMPDIR`` or ``$HOME`` never turns an outside path into
    a relative one)."""

    def __init__(self, roots: Iterable[Path] = ()) -> None:
        prefixes = set()
        for root in roots:
            for p in (Path(root).absolute(), Path(root).resolve()):
                prefixes.add(str(p))
        self.prefixes = sorted((p for p in prefixes if len(Path(p).parts) >= 3), key=len, reverse=True)
        # Only at a path boundary: a root "/a/work" must not eat into "/a/work2/...".
        self._prefix_re = [re.compile(re.escape(p) + r'(?:(?P<sep>[\\/])|(?=[\s"\'<>,;:)\]}]|$))')
                           for p in self.prefixes]
        self.host_dirs = [h for h in _host_dirs() if h not in prefixes]
        self._host_re = []
        for h in self.host_dirs:
            # A path below a host folder: swap the folder for a space-free stand-in so a space in it (a user name
            # such as "Jane Doe") cannot split the path; the generic rules below then keep only the basename.
            stand_in = h[:2] + '\\host' if re.match(r'^[A-Za-z]:', h) else '/host'
            self._host_re.append((re.compile(_HOST_BEFORE + re.escape(h) + r'(?=[\\/])'), stand_in,
                                  re.compile(_HOST_BEFORE + re.escape(h) + _BARE_END)))

    def text(self, value: str) -> str:
        value = _FILE_URL.sub(lambda m: 'file:.../' + m.group(1), value)
        for p, rx in zip(self.prefixes, self._prefix_re):
            if p in value:
                value = rx.sub(lambda m: '' if m.group('sep') else '.', value)
        for h, (below, stand_in, bare) in zip(self.host_dirs, self._host_re):
            if h in value:
                value = bare.sub('<host>', below.sub(lambda m: stand_in, value))
        value = _UNC_PATH.sub(lambda m: '...\\' + m.group(1), value)
        value = _WIN_PATH.sub(lambda m: '...\\' + m.group(1), value)
        value = _POSIX_PATH.sub(lambda m: '.../' + m.group(1), value)
        if len(value) > MAX_STRING:
            value = value[:MAX_STRING] + f' ... [{len(value) - MAX_STRING} more characters]'
        return value

    def clean(self, value: Any, depth: int = 0) -> Any:
        """A JSON-safe, path-free copy: finite numbers only, bounded depth, length and item count."""
        if value is None or isinstance(value, bool):
            return value
        if isinstance(value, int):
            return value if abs(value) < 2 ** 63 else float(value)
        if isinstance(value, float):
            return value if math.isfinite(value) else None
        if isinstance(value, np.generic):
            return self.clean(value.item(), depth)
        if isinstance(value, str):
            return self.text(value)
        if depth > 12:
            return '...'
        if isinstance(value, dict):
            out = {}
            for i, (k, v) in enumerate(value.items()):
                if i >= MAX_ITEMS:
                    out['...'] = f'{len(value) - MAX_ITEMS} more keys'
                    break
                out[self.text(str(k))[:200]] = self.clean(v, depth + 1)
            return out
        if isinstance(value, (list, tuple)):
            items = [self.clean(v, depth + 1) for v in list(value)[:MAX_ITEMS]]
            if len(value) > MAX_ITEMS:
                items.append(f'... {len(value) - MAX_ITEMS} more items')
            return items
        return self.text(str(value))


# ================================================================ files inside a root
def _contained(path: Path, root: Path) -> Path | None:
    """The real path of ``path`` if it exists and resolves inside ``root`` (symlinks followed), else None."""
    try:
        real = Path(path).resolve(strict=True)
        base = Path(root).resolve(strict=True)
    except (OSError, RuntimeError):
        return None
    return real if real == base or real.is_relative_to(base) else None


def _rel(path: Path, root: Path) -> str:
    try:
        return Path(path).absolute().relative_to(Path(root).absolute()).as_posix()
    except ValueError:
        return Path(path).name


def _walk_jsonl(root: Path, refused: list) -> list[Path]:
    """Every ``*.jsonl`` under ``root`` (not following directory links); links leaving the root are refused."""
    found = []
    for d, dirs, files in os.walk(root, followlinks=False):
        here = Path(d)
        for name in list(dirs):
            if (here / name).is_symlink() and _contained(here / name, root) is None:
                refused.append(('outside', _rel(here / name, root)))
        for name in sorted(files):
            if name.endswith('.jsonl'):
                p = here / name
                if _contained(p, root) is None:
                    refused.append(('outside', _rel(p, root)))
                else:
                    found.append(p)
    return sorted(found, key=lambda p: _rel(p, root))


class _Budget:
    """Image bytes: a per-image cap and a total budget; identical images are stored once."""

    def __init__(self, per_image: int, total: int) -> None:
        self.per_image, self.total, self.used = int(per_image), int(total), 0
        self.images: list[str] = []
        self._index: dict[str, int] = {}

    def add(self, data: bytes, skipped: list, name: str) -> int | None:
        digest = hashlib.sha256(data).hexdigest()
        if digest in self._index:
            return self._index[digest]
        if len(data) > self.per_image:
            skipped.append(('per_image', name))
            return None
        if self.used + len(data) > self.total:
            skipped.append(('budget', name))
            return None
        self.used += len(data)
        self._index[digest] = len(self.images)
        self.images.append(base64.b64encode(data).decode('ascii'))
        return self._index[digest]


def _load_png(path: Path, root: Path, budget: _Budget, skipped: list) -> int | None:
    """Embed one PNG found inside ``root``; anything else (escape, oversize, not PNG, budget) is noted, not read."""
    name = _rel(path, root)
    if not (path.exists() or path.is_symlink()):
        return None
    real = _contained(path, root)
    if real is None:
        skipped.append(('outside', name))
        return None
    if not real.is_file():
        return None
    size = real.stat().st_size
    if size > budget.per_image:
        skipped.append(('per_image', name))
        return None
    with open(real, 'rb') as fh:
        data = fh.read(budget.per_image + 1)
    if not data.startswith(PNG_MAGIC):
        skipped.append(('not_png', name))
        return None
    return budget.add(data, skipped, name)


def _png_bytes(image: np.ndarray) -> bytes:
    """A display PNG of a frame, at most ~256 px (integer stride), via headless ``matplotlib.image.imsave``."""
    from matplotlib import image as mpimg
    image = np.asarray(image)
    stride = max(1, int(np.ceil(max(image.shape[:2]) / FRAME_MAX_PX)))
    small = image[::stride, ::stride]
    buf = BytesIO()
    if small.ndim == 2:
        mpimg.imsave(buf, small, cmap='gray', format='png')
    else:
        mpimg.imsave(buf, small, format='png')
    return buf.getvalue()


# ================================================================ reading logs
def _read_rows(path: Path, notes: list, name: str) -> list[dict] | None:
    size = path.stat().st_size
    if size > MAX_LOG_BYTES:
        notes.append(f'skipped {name}: {size / 2 ** 20:.1f} MiB is over the {MAX_LOG_BYTES // 2 ** 20} MiB log cap')
        return None
    rows, bad = [], 0
    with open(path, encoding='utf-8', errors='replace') as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError:
                bad += 1
                continue
            if isinstance(row, dict):
                rows.append(row)
            else:
                bad += 1
    if bad:
        notes.append(f'{name}: {bad} unreadable line(s) skipped')
    return rows


def _num(v: Any) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    return float(v) if math.isfinite(v) else None


def _median(values: Iterable[Any]) -> float | None:
    vals = [x for x in (_num(v) for v in values) if x is not None]
    return float(statistics.median(vals)) if vals else None


def _is_baseline(policy: str | None) -> bool:
    return str(policy or '').lower() in SIMPLE_BASELINES


def _hidden_brief(gt: Any) -> dict:
    """Up to four headline hidden numbers (ratios, NRMSE, residual aberrations, ...)."""
    if not isinstance(gt, dict):
        return {}
    keys = [k for k in _HIDDEN_PRIORITY if k in gt and k != 'success']
    keys += [k for k, v in gt.items() if k not in keys and k != 'success' and _num(v) is not None]
    return {k: gt[k] for k in keys[:4]}


def _strict(gt: dict, meta: dict) -> bool | None:
    if isinstance(meta.get('success_v2'), bool):
        return meta['success_v2']
    r, r50 = _num(gt.get('radius_ratio')), _num(gt.get('r50_ratio'))
    if r is None or r50 is None:
        return None
    return bool(r <= STRICT_RATIO_MAX and r50 <= STRICT_RATIO_MAX)


def _outcome(footer: dict | None, gt: dict, meta: dict) -> str:
    if footer is None and not meta:
        return 'interrupted'
    if (footer or {}).get('status') == 'error' or meta.get('status') == 'error' or 'error' in gt:
        return 'error'
    if footer is None:
        return 'interrupted'
    reason = ' '.join(str(x) for x in (footer.get('reason'), meta.get('verdict'), gt.get('verdict')) if x)
    if meta.get('verdict') == 'unresolvable' or _ABSTAIN.search(reason):
        return 'abstained'
    success = meta['success'] if isinstance(meta.get('success'), bool) else gt.get('success')
    if success is True:
        return 'pass'
    if success is False:
        return 'fail'
    return 'unscored'


def _episode(path: Path, root: Path, scrub: _Scrub, notes: list, ep_id: str, meta: dict | None = None,
             source: str = '') -> dict | None:
    name = _rel(path, root)
    rows = _read_rows(path, notes, name)
    if rows is None:
        return None
    header = next((r for r in rows if r.get('kind') == 'header'), None)
    steps = [r for r in rows if r.get('kind') == 'step']
    footers = [r for r in rows if r.get('kind') == 'footer']
    if header is None and not steps:
        notes.append(f'skipped {name}: no readable header or step rows')
        return None
    header = header or {}
    footer = footers[-1] if footers else None
    meta = dict(meta or {})
    gt = (footer or {}).get('ground_truth')
    gt = gt if isinstance(gt, dict) else {}
    clean_steps = []
    for k, r in enumerate(steps):
        s = {key: r.get(key) for key in _STEP_KEYS}
        if not isinstance(s['step'], int) or isinstance(s['step'], bool):
            s['step'] = k
        s['action'] = str(s['action']) if s['action'] is not None else '?'
        for key in ('params', 'state', 'observation'):
            if not isinstance(s[key], dict):
                s[key] = {} if s[key] is None else {'value': s[key]}
        extra = {key: v for key, v in r.items() if key not in _STEP_KEYS and key not in _DROP_KEYS}
        if extra:
            s['extra'] = extra
        clean_steps.append(s)
    warnings = []
    if footer is None:
        warnings.append('No footer: this episode did not finish (interrupted run), so there is no hidden score.')
    elif footer.get('status') == 'error':
        warnings.append(f"The episode ended with an error: {footer.get('error')}")
    if 'error' in gt:
        warnings.append(f"Scoring failed: {gt['error']}")
    ledger = (footer or {}).get('ledger') if isinstance((footer or {}).get('ledger'), dict) else meta.get('ledger')
    ledger = ledger if isinstance(ledger, dict) else {}
    if ledger.get('unlogged_acquisitions'):
        warnings.append(f"The evaluator's ledger counted {ledger['unlogged_acquisitions']} acquisition(s) that are "
                        'not in this log (unlogged_acquisitions).')
    acq = _num(ledger.get('acquisitions'))
    if acq is None:
        acq = float(sum(1 for s in clean_steps if s.get('acquired')))
    metrics = [_num(s.get('metric')) for s in clean_steps]
    final = _num((footer or {}).get('final_metric'))
    if final is None:
        final = next((m for m in reversed(metrics) if m is not None), None)
    outcome = _outcome(footer, gt, meta)
    success = meta['success'] if isinstance(meta.get('success'), bool) else gt.get('success')
    if not isinstance(success, bool):
        success = False if outcome in ('error', 'interrupted') else None
    group = meta.get('group') or [header.get('task'), meta.get('split') or '-',
                                  header.get('condition') or meta.get('condition') or 'nominal', header.get('policy')]
    ep = dict(id=ep_id, source=source, task=header.get('task') or meta.get('task'), policy=header.get('policy'),
              seed=header.get('seed'), condition=header.get('condition') or meta.get('condition') or 'nominal',
              split=meta.get('split'), instrument=header.get('instrument'),
              header={k: v for k, v in header.items() if k not in ('kind', 't')},
              footer=None if footer is None else {k: v for k, v in footer.items() if k not in ('kind', 't')},
              steps=[], warnings=warnings, outcome=outcome, success=success,
              strict_pass=_strict(gt, meta), acquisitions=acq, final_metric=final, hidden=_hidden_brief(gt),
              meta={k: v for k, v in meta.items() if k not in ('group', 'ledger', 'hidden', 'log', 'traceback')},
              group=group)
    ep = scrub.clean(ep)
    ep['steps'] = [scrub.clean(s) for s in clean_steps]      # one by one: the list itself is never truncated
    ep['_path'] = path
    ep['_root'] = root
    ep['_raw_steps'] = steps
    ep['_header'] = header
    ep['_footer'] = footer
    return ep


# ================================================================ re-simulation (local seeded twins only)
def _task_from_header(header: dict, footer: dict | None):
    from .tasks import AFMFeedbackTask, STEMAutofocusTask, ToyAutofocusTask
    c = header.get('config') or {}
    name = header.get('task')
    if name in ('toy_autofocus', 'stem_autofocus'):
        cls = ToyAutofocusTask if name == 'toy_autofocus' else STEMAutofocusTask
        return cls(tune_coma=bool(c.get('tune_coma', False)), max_steps=int(c.get('max_steps', 150)),
                   dose=float(c.get('dose_e_per_px', 200.)), read_noise=float(c.get('read_noise_e', 1.)),
                   drift_c10_nm_per_acq=float(c.get('drift_c10_nm_per_acq', 0.)),
                   specimen=str(c.get('specimen', 'MoS2')))
    gt = (footer or {}).get('ground_truth') or {}
    # The actuator gain is hidden (never in the header); the evaluator reports it in the footer after the episode.
    return AFMFeedbackTask(crop=str(c.get('crop', 'rough')), scan_rate=float(c.get('scan_rate_lines_per_s', 40.)),
                           height_noise_m=float(c.get('height_noise_m', .2e-9)), max_steps=int(c.get('max_steps', 40)),
                           scorer=str(c.get('scorer', 'v1')), actuator_gain=float(gt.get('actuator_gain', 1.) or 1.))


def _truth(task, instrument) -> dict:
    """The evaluator's own hidden score, as if the episode had ended at this step."""
    t = dict(task.ground_truth_score(instrument))
    if task.name == 'toy_autofocus':
        # The toy twin blurs with a Gaussian of width 1 + 0.002 * sum(aberration^2) pixels (ToyFocusInstrument.observe);
        # a Gaussian's RMS radius and 50 % encircled radius both scale with that width.
        eff = instrument.hidden_state()['effective']
        ratio = 1 + .002 * sum(float(v) ** 2 for v in eff.values())
        t.update(radius_ratio=ratio, r50_ratio=ratio,
                 truth_model='toy twin: Gaussian blur width / width at zero aberration')
    if 'final_unstable' in t:
        t['unstable'] = t['final_unstable']
    return t


def _resimulate(header: dict, steps: list[dict], footer: dict | None) -> dict:
    """Replay the logged actions on a fresh seeded twin through the evaluator's validation path; never raises."""
    name = header.get('task')
    out = dict(status=SKIP_REMOTE, max_metric_diff=None, frames={}, truths={}, mismatched_errors=0)
    if name not in LOCAL_TWINS:
        return out
    instrument = None
    try:
        from .evaluator import instrument_seed
        from .tools import ToolRegistry
        task = _task_from_header(header, footer)
        seed = int(header.get('seed') or 0)
        instrument = task.make_instrument(seed)
        registry = ToolRegistry(instrument)
        obs = instrument.reset(instrument_seed(seed))
        diffs = []
        for k, s in enumerate(steps):
            step = s.get('step') if isinstance(s.get('step'), int) else k
            action, err = s.get('action'), s.get('error')
            if k == 0 or action == 'reset':
                current = obs
            elif action == 'finish' or (err and 'step budget' in str(err)):
                current = None                       # never reached the twin
            else:
                params = s.get('params') if isinstance(s.get('params'), dict) else {}
                result = registry.call(str(action), {**params, 'justification': 'replay'})
                current = result.observation if result.ok else None
                if bool(err) != (not result.ok):
                    out['mismatched_errors'] += 1
            if current is not None:
                if current.image_key in current.arrays:
                    out['frames'][step] = _png_bytes(current.arrays[current.image_key])
                try:
                    replayed = float(task.metric(current))
                except (KeyError, TypeError, ValueError):
                    replayed = None
                logged = _num(s.get('metric'))
                if replayed is not None and logged is not None and math.isfinite(replayed):
                    diffs.append(abs(replayed - logged))
            out['truths'][step] = _truth(task, instrument)
        out['max_metric_diff'] = max(diffs) if diffs else None
        out['status'] = 'ok'
    except ImportError:
        out.update(status=SKIP_DEPS, frames={}, truths={})
    except Exception as exc:                          # a damaged or foreign log: report, keep building the page
        out['status'] = f'stopped ({type(exc).__name__}: {exc})'
    finally:
        if instrument is not None:
            try:
                instrument.close()
            except Exception:
                pass
    return out


# ================================================================ inputs
def _kind(path: Path) -> str:
    if path.is_file():
        if path.name == 'replay.json':
            return 'replay packet'
        if path.suffix == '.json':
            return 'benchmark results'
        return 'episode log'
    if (path / 'replay.json').is_file():
        return 'replay packet'
    if (path / 'results.json').is_file():
        return 'benchmark results'
    return 'log folder'


def _round_robin(groups: dict, limit: int) -> list:
    out, queues = [], [list(v) for _, v in sorted(groups.items(), key=lambda kv: str(kv[0]))]
    while len(out) < limit and any(queues):
        for q in queues:
            if q and len(out) < limit:
                out.append(q.pop(0))
    return out


def _stem_group(p: Path) -> str:
    parts = p.stem.split('_')
    return '_'.join(parts[:-2]) if len(parts) >= 3 else p.stem


def _load_json(path: Path, notes: list, name: str) -> Any:
    try:
        if path.stat().st_size > MAX_LOG_BYTES:
            notes.append(f'skipped {name}: over the {MAX_LOG_BYTES // 2 ** 20} MiB cap')
            return None
        return json.loads(path.read_text(encoding='utf-8', errors='replace'))
    except (OSError, ValueError) as exc:
        notes.append(f'skipped {name}: unreadable ({type(exc).__name__})')
        return None


class _Builder:
    def __init__(self, inputs: list[Path], max_episodes: int, budget: _Budget, resimulate: bool) -> None:
        self.inputs, self.max_episodes, self.budget, self.resimulate = inputs, max_episodes, budget, resimulate
        self.roots = [(p if p.is_dir() else p.parent) for p in inputs]
        self.scrub = _Scrub(self.roots)
        self.notes: list[str] = []
        self.skipped: list[tuple[str, str]] = []
        self.episodes: list[dict] = []
        self.sources: list[dict] = []
        self.records: list[dict] = []        # one per benchmark row or loaded non-benchmark episode (KPIs)
        self.aggregates: list[dict] = []
        self.bench_rows: list[dict] = []
        self.tasks: set[str] = set()
        self.bench_disclosures: dict = {}
        self.log_bytes = 0

    @property
    def room(self) -> int:
        return max(0, self.max_episodes - len(self.episodes))

    def add_episode(self, path: Path, root: Path, rel: str, prefix: str, meta: dict | None, source: str,
                    atlas: list[Path] = ()) -> dict | None:
        try:
            size = path.stat().st_size
        except OSError:
            return None
        if self.log_bytes + size > MAX_TOTAL_LOG_BYTES:
            self.notes.append(f'skipped {self.scrub.text(prefix + rel)}: the total log budget of '
                              f'{MAX_TOTAL_LOG_BYTES / 2 ** 20:.0f} MiB for one page was reached')
            return None
        self.log_bytes += size
        ep = _episode(path, root, self.scrub, self.notes, prefix + rel, meta, source)
        if ep is None:
            return None
        ep['index'] = len(self.episodes)
        ep['_atlas'] = list(atlas)
        self.episodes.append(ep)
        if ep.get('task'):
            self.tasks.add(str(ep['task']))
        return ep

    def run(self) -> None:
        multi = len(self.inputs) > 1
        for path in self.inputs:
            kind = _kind(path)
            root = path if path.is_dir() else path.parent
            label = root.name if path.is_dir() or kind != 'episode log' else path.name
            prefix = f'{root.name}/' if multi else ''
            src = dict(kind=kind, name=self.scrub.text(label), episodes=0)
            before = len(self.episodes)
            if kind == 'episode log':
                ep = self.add_episode(path, root, path.name, prefix, None, label)
                if ep is not None:
                    self.records.append(self._record_from_episode(ep))
            elif kind == 'log folder':
                self._folder(root, prefix, label)
            elif kind == 'replay packet':
                self._packet(root, path if path.is_file() else root / 'replay.json', prefix, label, src)
            else:
                self._bench(root, path if path.is_file() else root / 'results.json', prefix, label, src)
            src['episodes'] = len(self.episodes) - before
            self.sources.append(src)

    # -- modes
    def _folder(self, root: Path, prefix: str, label: str) -> None:
        logs = _walk_jsonl(root, self.skipped)
        groups: dict[str, list[Path]] = {}
        for p in logs:
            groups.setdefault(_stem_group(p), []).append(p)
        chosen = _round_robin(groups, self.room)
        if len(chosen) < len(logs):
            self.notes.append(f'{label}: {len(logs) - len(chosen)} of {len(logs)} episode logs not shown '
                              f'(max_episodes={self.max_episodes}); one log per policy/task group in turn')
        for p in sorted(chosen, key=lambda q: _rel(q, root)):
            ep = self.add_episode(p, root, _rel(p, root), prefix, None, label)
            if ep is not None:
                self.records.append(self._record_from_episode(ep))

    def _index(self, root: Path) -> dict[str, Path]:
        index: dict[str, Path] = {}
        for p in _walk_jsonl(root, self.skipped):
            index.setdefault(p.name, p)
        return index

    def _packet(self, root: Path, file: Path, prefix: str, label: str, src: dict) -> None:
        data = _load_json(file, self.notes, _rel(file, root))
        rows = data.get('episodes') if isinstance(data, dict) else None
        if not isinstance(rows, list):
            self.notes.append(f'{label}: replay.json has no episode list')
            return
        git = data.get('git') if isinstance(data.get('git'), dict) else {}
        src['commit'] = self.scrub.text(str(git.get('commit', '')))[:12] or None
        index = self._index(root)
        for row in rows[:max(self.room, 0)] if isinstance(rows, list) else []:
            if not isinstance(row, dict):
                continue
            log_name = Path(str(row.get('log') or '')).name
            ep_dir = root / str(row.get('id', ''))
            candidate = ep_dir / log_name if log_name else None
            path = candidate if candidate is not None and _contained(candidate, root) else index.get(log_name)
            atlas = []
            if row.get('atlas'):
                a = ep_dir / Path(str(row['atlas'])).name
                atlas.append(a)
            meta = {k: row.get(k) for k in ('role', 'story', 'quantity', 'verdict', 'success', 'success_v2',
                                            'split', 'status', 'condition', 'task', 'id', 'ledger', 'hidden')
                    if k in row}
            if path is None:
                self.notes.append(f"{label}: no log found for packet episode {row.get('id')}")
                self.records.append(self._record_from_row(row, None))
                continue
            ep = self.add_episode(path, root, _rel(path, root), prefix, meta, label, atlas)
            self.records.append(self._record_from_row(row, ep) if ep is not None else self._record_from_row(row, None))
        if len(rows) > self.max_episodes:
            self.notes.append(f'{label}: only the first {self.max_episodes} packet episodes are shown')

    def _bench(self, root: Path, file: Path, prefix: str, label: str, src: dict) -> None:
        data = _load_json(file, self.notes, _rel(file, root))
        if not isinstance(data, dict):
            self.notes.append(f'{label}: results file is not a JSON object')
            return
        meta = data.get('meta') if isinstance(data.get('meta'), dict) else {}
        git = meta.get('git') if isinstance(meta.get('git'), dict) else {}
        src.update(commit=self.scrub.text(str(git.get('commit', '')))[:12] or None,
                   command=self.scrub.text(str(meta.get('command', '')))[:400] or None,
                   date=self.scrub.text(str(meta.get('date', '')))[:40] or None,
                   frozen_criteria=self.scrub.clean(meta.get('frozen_criteria')))
        if isinstance(meta.get('disclosure'), dict):
            self.bench_disclosures.update(self.scrub.clean(meta['disclosure']))
        rows = [r for r in data.get('episodes') or [] if isinstance(r, dict)]
        aggs = [a for a in data.get('aggregates') or [] if isinstance(a, dict)]
        src['rows'] = len(rows)
        for r in rows:
            if r.get('task'):
                self.tasks.add(str(r['task']))
        index = self._index(root)
        found = [(r, index.get(Path(str(r.get('log') or '')).name)) for r in rows]
        with_log = [(r, p) for r, p in found if p is not None]

        def rank(item):
            r = item[0]
            return (0 if r.get('verdict') == 'unresolvable' else 1 if r.get('status') == 'error' else 2,
                    str(r.get('seed')))
        interesting = sorted([x for x in with_log if rank(x)[0] < 2], key=rank)[:max(1, self.room // 4)]
        rest = [x for x in with_log if x not in interesting]
        groups: dict = {}
        for r, p in sorted(rest, key=lambda x: (bool(x[0].get('success')) is False, str(x[0].get('seed')))):
            groups.setdefault((r.get('task'), r.get('split'), r.get('condition'), r.get('policy')), []).append((r, p))
        chosen = (interesting + _round_robin(groups, max(0, self.room - len(interesting))))[:self.room]
        loaded: dict[int, dict] = {}
        for r, p in chosen:
            m = {k: r.get(k) for k in ('verdict', 'success', 'success_v2', 'split', 'status', 'condition', 'task',
                                       'ledger', 'hidden')}
            m['group'] = [r.get('task'), r.get('split') or '-', r.get('condition') or 'nominal', r.get('policy')]
            ep = self.add_episode(p, root, _rel(p, root), prefix, m, label)
            if ep is not None:
                loaded[id(r)] = ep
        if len(with_log) > len(loaded):
            self.notes.append(f'{label}: {len(loaded)} of {len(with_log)} episodes with a log are in the player '
                              f'(max_episodes={self.max_episodes}); abstentions and errors first, then one per '
                              'task/split/condition/policy group in turn')
        if len(rows) > len(with_log):
            self.notes.append(f'{label}: {len(rows) - len(with_log)} result rows have no episode log inside the '
                              'results folder (summary rows only)')
        for r in rows:
            self.records.append(self._record_from_row(r, loaded.get(id(r))))
            self.bench_rows.append(self.records[-1])
        for a in aggs:
            self.aggregates.append(self.scrub.clean(a))

    # -- records (one per row or loaded episode, for KPIs, groups and the spotlight)
    def _record_from_episode(self, ep: dict) -> dict:
        return dict(task=ep['group'][0], split=ep['group'][1], condition=ep['group'][2], policy=ep['group'][3],
                    success=ep['success'], strict=ep['strict_pass'], abstained=ep['outcome'] == 'abstained',
                    error=ep['outcome'] in ('error', 'interrupted'), interrupted=ep['outcome'] == 'interrupted',
                    acq=ep['acquisitions'], visible=ep['final_metric'], hidden=ep['hidden'], episode=ep['index'],
                    seed=ep.get('seed'), reason=(ep.get('footer') or {}).get('reason'), outcome=ep['outcome'],
                    error_text=(ep.get('footer') or {}).get('error'))

    def _record_from_row(self, r: dict, ep: dict | None) -> dict:
        if ep is not None:
            rec = self._record_from_episode(ep)
            rec.update(task=r.get('task', rec['task']), split=r.get('split') or rec['split'],
                       condition=r.get('condition') or rec['condition'], policy=r.get('policy') or rec['policy'])
            return self.scrub.clean({k: v for k, v in rec.items()}) | {'episode': ep['index']}
        hidden = r.get('hidden') if isinstance(r.get('hidden'), dict) else {}
        ledger = r.get('ledger') if isinstance(r.get('ledger'), dict) else {}
        err = r.get('status') == 'error'
        abst = r.get('verdict') == 'unresolvable'
        success = r.get('success') if isinstance(r.get('success'), bool) else (False if err else None)
        return self.scrub.clean(dict(
            task=r.get('task'), split=r.get('split') or '-', condition=r.get('condition') or 'nominal',
            policy=r.get('policy'), success=success, strict=_strict(hidden, r) if not err else None, abstained=abst,
            error=err, interrupted=False, acq=_num(ledger.get('acquisitions')), visible=_num(r.get('final_metric')),
            hidden=_hidden_brief(hidden), episode=None, seed=r.get('seed'), reason=r.get('verdict'),
            outcome='error' if err else 'abstained' if abst else 'pass' if success else 'fail'
            if success is False else 'unscored', error_text=r.get('error')))

    # -- images
    def attach_assets(self) -> None:
        resim: dict[int, dict] = {}
        for ep in self.episodes:
            if self.resimulate:
                res = _resimulate(ep['_header'], ep['_raw_steps'], ep['_footer'])
                resim[ep['index']] = res
                ep['resimulation'] = dict(status=res['status'], max_metric_diff=res['max_metric_diff'],
                                          mismatched_errors=res['mismatched_errors'])
                diff = res['max_metric_diff']
                if res['status'] == 'ok' and ((diff is not None and diff > 1e-6) or res['mismatched_errors']):
                    ep['warnings'].append('Re-simulation does not reproduce the log (max |replayed - logged metric| '
                                          f'= {diff}, {res["mismatched_errors"]} step(s) with a different error); '
                                          'frames and per-step truth may differ from what the policy saw (for example '
                                          'a different MIC_BENCH_SALT).')
                for s in ep['steps']:
                    t = res['truths'].get(s['step'])
                    if t is not None:
                        s['truth'] = self.scrub.clean(t)
            else:
                ep['resimulation'] = dict(status='not requested (pass resimulate=True / --resimulate for local '
                                                 'seeded twins)', max_metric_diff=None, mismatched_errors=0)
        for ep in self.episodes:                     # pass 1: one overview image per episode first
            path, root = ep['_path'], ep['_root']
            ep['assets'] = dict(frames={}, images=None, plot=None, atlas=[])
            ep['assets']['images'] = _load_png(path.with_name(path.stem + '_images.png'), root, self.budget,
                                               self.skipped)
            ep['assets']['plot'] = _load_png(path.with_name(path.stem + '.png'), root, self.budget, self.skipped)
            for a in ep['_atlas']:
                idx = _load_png(a, root, self.budget, self.skipped)
                if idx is not None:
                    ep['assets']['atlas'].append(idx)
        for ep in self.episodes:                     # pass 2: step frames (on disk first, then re-simulated)
            path, root = ep['_path'], ep['_root']
            frames_dir = path.with_name(path.stem + '_frames')
            disk = {}
            if frames_dir.is_dir() or frames_dir.is_symlink():
                if _contained(frames_dir, root) is None:
                    self.skipped.append(('outside', _rel(frames_dir, root)))
                else:
                    for f in sorted(frames_dir.iterdir()):
                        m = _STEP_PNG.match(f.name)
                        if m:
                            disk[int(m.group(1))] = f
            for step, f in sorted(disk.items()):
                idx = _load_png(f, root, self.budget, self.skipped)
                if idx is not None:
                    ep['assets']['frames'][str(step)] = idx
            for step, data in sorted(resim.get(ep['index'], {}).get('frames', {}).items()):
                if str(step) not in ep['assets']['frames']:
                    idx = self.budget.add(data, self.skipped, f"{ep['id']} re-simulated step {step}")
                    if idx is not None:
                        ep['assets']['frames'][str(step)] = idx

    def skipped_notes(self) -> list[str]:
        out = []
        labels = {'outside': 'refused {n} file(s) outside the input root (symlink or path escape)',
                  'per_image': f'skipped {{n}} image(s) over the per-image cap of {self.budget.per_image / 2 ** 20:.2f} '
                               'MiB',
                  'budget': f'skipped {{n}} image(s): the total embedded image budget of '
                            f'{self.budget.total / 2 ** 20:.2f} MiB was reached',
                  'not_png': 'skipped {n} file(s) that are not PNG images'}
        for kind, text in labels.items():
            names = [n for k, n in self.skipped if k == kind]
            if names:
                shown = ', '.join(self.scrub.text(n) for n in names[:6]) + (' ...' if len(names) > 6 else '')
                out.append(text.format(n=len(names)) + f': {shown}')
        return out


# ================================================================ overview tables
def _groups(b: _Builder) -> list[dict]:
    by_key: dict[tuple, list[dict]] = {}
    for r in b.records:
        by_key.setdefault((r['task'], r['split'], r['condition'], r['policy']), []).append(r)
    agg_by_key = {(a.get('task'), a.get('split') or '-', a.get('condition') or 'nominal', a.get('policy')): a
                  for a in b.aggregates}
    out = []
    for key in sorted(set(by_key) | set(agg_by_key), key=lambda k: tuple(str(x) for x in k)):
        recs, a = by_key.get(key, []), agg_by_key.get(key)
        task, split, cond, pol = key
        scored = [r for r in recs if r['success'] is not None]
        strict = [r for r in recs if r['strict'] is not None]
        g = dict(task=task, split=split, condition=cond, policy=pol,
                 role='simple baseline' if _is_baseline(pol) else 'method',
                 n=len(recs), pass_=[sum(1 for r in scored if r['success']), len(scored)],
                 strict=[sum(1 for r in strict if r['strict'] and not r['abstained']), len(strict)] if strict else None,
                 abstained=sum(1 for r in recs if r['abstained']), errors=sum(1 for r in recs if r['error']),
                 median_acq=_median(r['acq'] for r in recs), visible=_median(r['visible'] for r in recs),
                 hidden={}, episodes=[r['episode'] for r in recs if r['episode'] is not None])
        hk = [k for k in _HIDDEN_PRIORITY if k != 'success' and any(k in (r['hidden'] or {}) for r in recs)][:2]
        g['hidden'] = {f'median_{k}': _median((r['hidden'] or {}).get(k) for r in recs) for k in hk}
        if a is not None:                             # the benchmark's own aggregate is authoritative
            n = int(a.get('n') or 0)
            g.update(n=n, pass_=[int(a.get('success') or 0), n], errors=int(a.get('errors') or 0),
                     abstained=int(a.get('abstained') or 0), median_acq=_num(a.get('median_acq')))
            if 'success_v2' in a:
                g['strict'] = [int(a.get('success_v2') or 0), n]
            hidden = {k: a[k] for k in ('median_r50_ratio', 'median_radius_ratio', 'median_nrmse', 'mean_nrmse',
                                        'max_nrmse', 'unstable_frames', 'episodes_with_unstable') if k in a}
            if hidden:
                g['hidden'] = hidden
            if a.get('ci95') is not None:
                g['ci95'] = a['ci95']
        g['pass'] = g.pop('pass_')
        out.append(g)
    for g in out:                                     # method minus the best simple baseline on the same cases
        peers = [p for p in out if (p['task'], p['split'], p['condition']) == (g['task'], g['split'], g['condition'])
                 and p['role'] == 'simple baseline' and p['pass'][1]]
        g['best_baseline'], g['delta_vs_baseline'] = None, None
        if g['role'] == 'method' and peers and g['pass'][1]:
            best = max(peers, key=lambda p: (p['pass'][0] / p['pass'][1], -(p['median_acq'] or math.inf)))
            g['best_baseline'] = best['policy']
            g['delta_vs_baseline'] = round(g['pass'][0] / g['pass'][1] - best['pass'][0] / best['pass'][1], 3)
    return out


def _kpis(b: _Builder) -> dict:
    recs = b.records
    scored = [r for r in recs if r['success'] is not None]
    strict = [r for r in recs if r['strict'] is not None]
    return dict(episodes=len(recs), loaded=len(b.episodes),
                frozen_pass=[sum(1 for r in scored if r['success']), len(scored)],
                strict_pass=[sum(1 for r in strict if r['strict'] and not r['abstained']), len(strict)]
                if strict else None,
                abstained=sum(1 for r in recs if r['abstained']),
                interrupted=sum(1 for r in recs if r['interrupted']),
                errors=sum(1 for r in recs if r['error'] and not r['interrupted']),
                median_acq=_median(r['acq'] for r in recs))


def _spotlight(b: _Builder, groups: list[dict]) -> list[dict]:
    items = []

    def add(kind, title, text, episode=None, rank=5):
        items.append(dict(kind=kind, title=title, text=b.scrub.text(str(text or ''))[:600], episode=episode,
                          rank=rank))

    for r in b.records:
        who = f"{r['policy']} on {r['task']} ({r['condition']}, {r['split']}), seed {r.get('seed')}"
        if r['abstained']:
            add('abstained', f'Honest abstention: {who}', r.get('reason') or 'the policy declared it cannot tell',
                r['episode'], 0)
        elif r['interrupted']:
            add('interrupted', f'Interrupted run: {who}', 'No footer: the episode did not finish, so there is no '
                                                           'hidden score.', r['episode'], 1)
        elif r['error']:
            add('error', f'Error: {who}', r.get('error_text') or 'the episode ended with an error', r['episode'], 1)
        elif r['success'] is False:
            hid = ', '.join(f'{k}={v:.3g}' if isinstance(v, float) else f'{k}={v}'
                            for k, v in (r['hidden'] or {}).items())
            add('fail', f"Hidden-score failure ({'simple baseline' if _is_baseline(r['policy']) else 'method'}): "
                        f'{who}', hid or 'frozen criterion not met', r['episode'], 3 if not _is_baseline(r['policy'])
                else 4)
    for ep in b.episodes:
        res = ep.get('resimulation') or {}
        if res.get('status') == 'ok' and ((res.get('max_metric_diff') or 0) > 1e-6 or res.get('mismatched_errors')):
            add('replay', f"Re-simulation mismatch: {ep['id']}", f"max |diff| = {res.get('max_metric_diff')}",
                ep['index'], 2)
        if any('unlogged' in w for w in ep['warnings']):
            add('ledger', f"Unlogged acquisitions: {ep['id']}", 'The evaluator charged acquisitions the log does '
                                                                 'not show.', ep['index'], 2)
    for g in groups:
        if g['delta_vs_baseline'] is not None and g['delta_vs_baseline'] < 0:
            add('baseline_wins', f"Simple baseline beats the method: {g['policy']} vs {g['best_baseline']}",
                f"{g['task']} / {g['condition']} / {g['split']}: pass rate {g['delta_vs_baseline']:+.2f} vs the best "
                'simple baseline', g['episodes'][0] if g['episodes'] else None, 2)
    items.sort(key=lambda x: (x['rank'], x['episode'] is None))
    if len(items) > MAX_SPOTLIGHT:
        b.notes.append(f'honest failures list shows the first {MAX_SPOTLIGHT} of {len(items)} items')
    return [{k: v for k, v in x.items() if k != 'rank'} for x in items[:MAX_SPOTLIGHT]]


# ================================================================ page
def _json_for_script(payload: dict) -> str:
    """JSON that cannot end its <script> element: <, >, & and the JS line separators are \\u-escaped."""
    text = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    for ch, esc in (('<', '\\u003c'), ('>', '\\u003e'), ('&', '\\u0026'), (' ', '\\u2028'),
                    (' ', '\\u2029')):
        text = text.replace(ch, esc)
    return text


def render_html(payload: dict) -> str:
    script = _JS
    digest = base64.b64encode(hashlib.sha256(script.encode('utf-8')).digest()).decode()
    csp = (f"default-src 'none'; img-src data:; style-src 'unsafe-inline'; script-src 'sha256-{digest}'; "
           "base-uri 'none'; form-action 'none'; connect-src 'none'; object-src 'none'")
    # The <title> stays static; the script sets document.title from the payload (log text never reaches markup).
    return (_PAGE.replace('__CSP__', csp)
            .replace('__DATA__', _json_for_script(payload)).replace('__SCRIPT__', script))


def build_dashboard(inputs: Iterable[str | Path] | str | Path, out_path: str | Path, *, title: str | None = None,
                    resimulate: bool = False, max_episodes: int = 200, max_image_bytes: int = MAX_IMAGE_BYTES,
                    max_total_image_bytes: int = MAX_TOTAL_IMAGE_BYTES) -> dict:
    """Build the page from one or more inputs (see the module docstring) and write it to ``out_path``.

    Returns the embedded payload (a JSON-safe dict). Raises ``FileNotFoundError`` for a missing input and
    ``ValueError`` for an unusable argument; problems inside inputs become build notes in the page.
    """
    if isinstance(inputs, (str, Path)):
        inputs = [inputs]
    paths = []
    for raw in inputs:
        p = Path(raw)
        if not p.exists():
            raise FileNotFoundError(f'input not found: {p.name}')
        paths.append(p.resolve())
    if not paths:
        raise ValueError('at least one input is needed')
    if isinstance(max_episodes, bool) or int(max_episodes) < 1:
        raise ValueError('max_episodes must be a positive integer')
    b = _Builder(paths, int(max_episodes), _Budget(max_image_bytes, max_total_image_bytes), bool(resimulate))
    b.run()
    b.attach_assets()
    groups = _groups(b)
    spotlight = _spotlight(b, groups)
    notes = b.notes + b.skipped_notes()
    disclosed = any(t in DISCLOSED_TASKS or t.startswith('afm_') for t in b.tasks)
    names = ', '.join(s['name'] for s in b.sources)
    episodes = []
    for ep in b.episodes:
        episodes.append({k: v for k, v in ep.items() if not k.startswith('_')})
    payload = dict(
        title=b.scrub.text(str(title))[:200] if title else f'Reviewer Dashboard: {names}'[:200],
        generated=datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC'),
        sources=b.sources, disclosure=DISCLOSURE if disclosed else None,
        bench_disclosure=b.bench_disclosures or None, notes=[b.scrub.text(n) for n in notes],
        kpis=_kpis(b), groups=groups, spotlight=spotlight, episodes=episodes, images=b.budget.images,
        stats=dict(episodes=len(episodes), images=len(b.budget.images), image_bytes=b.budget.used,
                   max_image_bytes=b.budget.per_image, max_total_image_bytes=b.budget.total,
                   resimulate=bool(resimulate)))
    payload = json.loads(json.dumps(payload, allow_nan=False))
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_html(payload), encoding='utf-8')
    return payload


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog='build_review_dashboard.py',
                                 description='Build the offline Reviewer Dashboard (one self-contained HTML file).')
    ap.add_argument('inputs', nargs='+', help='episode .jsonl, folder of logs, replay packet folder, or benchmark '
                                              'results folder / results.json')
    ap.add_argument('-o', '--out', default='review.html')
    ap.add_argument('--title', default=None)
    ap.add_argument('--resimulate', action='store_true', help='re-run local seeded twins for per-step frames and '
                                                              'hidden truth')
    ap.add_argument('--max-episodes', type=int, default=200)
    ap.add_argument('--max-image-mib', type=float, default=MAX_IMAGE_BYTES / 2 ** 20)
    ap.add_argument('--max-total-image-mib', type=float, default=MAX_TOTAL_IMAGE_BYTES / 2 ** 20)
    args = ap.parse_args(argv)
    for raw in args.inputs:
        if not Path(raw).exists():
            print(f'error: input not found: {Path(raw).name}', file=sys.stderr)
            return 2
    if args.max_episodes < 1 or args.max_image_mib <= 0 or args.max_total_image_mib <= 0:
        print('error: --max-episodes and the image caps must be positive', file=sys.stderr)
        return 2
    data = build_dashboard(args.inputs, args.out, title=args.title, resimulate=args.resimulate,
                           max_episodes=args.max_episodes, max_image_bytes=int(args.max_image_mib * 2 ** 20),
                           max_total_image_bytes=int(args.max_total_image_mib * 2 ** 20))
    size = Path(args.out).stat().st_size
    st = data['stats']
    print(f"wrote {Path(args.out).name}: {st['episodes']} episode(s) in the player, {data['kpis']['episodes']} "
          f"result row(s), {st['images']} image(s), {size / 2 ** 20:.2f} MiB; {len(data['notes'])} build note(s)")
    for n in data['notes'][:20]:
        print(f'  note: {n}')
    return 0


# ================================================================ HTML and script (no external assets)
_PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="__CSP__">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="referrer" content="no-referrer">
<title>Reviewer Dashboard</title>
<style>
:root{--bg:#f4f5f7;--card:#fff;--ink:#1b1f24;--muted:#5d6672;--line:#dde1e6;--accent:#1f5fbf;--warn:#b54708;
--bad:#b42318;--good:#067647;--hid:#9e4a00;--hidbg:#fff6ed}
*{box-sizing:border-box}
html,body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.4 system-ui,-apple-system,"Segoe UI",Roboto,
"Helvetica Neue",Arial,sans-serif}
header.top{display:flex;align-items:center;justify-content:space-between;gap:24px;padding:14px 28px;background:#12161c;
color:#f4f6f8}
header.top h1{font-size:22px;margin:0 0 2px}
header.top .sub{color:#aeb6c0;font-size:13px}
.reveal{display:flex;align-items:center;gap:10px;background:#2a313a;border-radius:8px;padding:10px 16px;font-weight:600;
cursor:pointer;white-space:nowrap}
.reveal input{width:20px;height:20px}
.disclosure{margin:0;padding:8px 28px;background:#fff8e1;border-bottom:1px solid #f0dca0;font-size:13.5px}
nav.tabs{display:flex;gap:4px;padding:10px 28px 0;border-bottom:1px solid var(--line);background:#fff}
nav.tabs button{border:0;background:none;padding:10px 18px;font-size:15px;font-weight:600;color:var(--muted);
border-bottom:3px solid transparent;cursor:pointer}
nav.tabs button.on{color:var(--accent);border-bottom-color:var(--accent)}
main{padding:18px 28px 28px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin-bottom:16px}
.kpi .v{font-size:26px;font-weight:700;white-space:nowrap}
.kpi .l{color:var(--muted);font-size:13px}
h2{font-size:18px;margin:18px 0 8px}
h3{font-size:15px;margin:0 0 8px}
h4{font-size:13px;margin:10px 0 4px;color:var(--muted);text-transform:uppercase;letter-spacing:.03em}
.filters{display:flex;flex-wrap:wrap;gap:12px;align-items:center;margin:8px 0}
.filters label{font-size:13px;color:var(--muted)}
select,button,input[type=range]{font:inherit}
select{padding:5px 8px;border:1px solid var(--line);border-radius:6px;background:#fff}
.tablewrap{overflow:auto;max-height:520px;border:1px solid var(--line);border-radius:10px;background:#fff}
table{border-collapse:collapse;width:100%;font-size:13.5px}
th,td{padding:6px 10px;border-bottom:1px solid #eef0f3;text-align:left;white-space:nowrap}
th{position:sticky;top:0;background:#f8f9fb;z-index:1}
tr.click{cursor:pointer}
tr.click:hover{background:#eef4ff}
tr.baseline td{background:#fafafa}
.badge{display:inline-block;padding:1px 8px;border-radius:999px;font-size:12px;font-weight:600;background:#eef0f3}
.b-pass{background:#dcfae6;color:var(--good)}.b-fail{background:#fee4e2;color:var(--bad)}
.b-abstained{background:#e0eaff;color:#3538cd}.b-error,.b-interrupted{background:#fef0c7;color:var(--warn)}
.b-baseline{background:#f2f4f7;color:#344054}.b-method{background:#e0eaff;color:#1f5fbf}
.spot{display:grid;grid-template-columns:repeat(auto-fill,minmax(360px,1fr));gap:10px}
.spot .card{cursor:pointer}
.spot .card.nolink{cursor:default}
.spot .empty{grid-column:1/-1}
.muted{color:var(--muted)}
.notes{font-size:13px;color:var(--muted)}
.hidden-truth{filter:blur(7px);user-select:none;transition:filter .2s}
body.revealed .hidden-truth{filter:none;user-select:text}
.truthbox{background:var(--hidbg);border:1px solid #f9dbaf;border-radius:8px;padding:10px;position:relative;
max-height:30vh;overflow:auto}
.truthbox .veil{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;text-align:center;
font-weight:600;color:var(--hid);padding:10px}
body.revealed .truthbox .veil{display:none}
.controls{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin-bottom:12px}
.controls button{padding:7px 14px;border:1px solid var(--line);border-radius:7px;background:#fff;cursor:pointer;
font-weight:600}
.controls button.primary{background:var(--accent);color:#fff;border-color:var(--accent)}
#ep-select{max-width:620px}
#scrub{flex:1;min-width:240px}
.player{display:grid;grid-template-columns:minmax(360px,min(600px,44vh)) 1fr;gap:16px}
.viewer .vtabs{display:flex;gap:6px;margin-bottom:8px}
.vtabs button{padding:5px 12px;border:1px solid var(--line);border-radius:6px;background:#fff;cursor:pointer}
.vtabs button.on{background:#12161c;color:#fff;border-color:#12161c}
.frame{width:100%;aspect-ratio:1/1;background:#0d1014;border-radius:8px;display:flex;align-items:center;
justify-content:center;overflow:hidden}
.frame img{width:100%;height:100%;object-fit:contain;image-rendering:pixelated}
.frame .empty{color:#aeb6c0;padding:20px;text-align:center}
.side{display:grid;gap:12px;align-content:start}
.action{font-size:18px;font-weight:700}
.err{color:var(--bad);font-weight:600}
.just{white-space:pre-wrap;background:#f6f7f9;border-radius:6px;padding:8px;max-height:150px;overflow:auto;
font-size:14px}
.pills{display:flex;flex-wrap:wrap;gap:6px}
.pill{background:#f2f4f7;border-radius:6px;padding:2px 8px;font-size:12.5px;font-family:ui-monospace,Menlo,Consolas,
monospace;max-width:100%;overflow:hidden;text-overflow:ellipsis}
.pill b{font-weight:600;color:#344054}
.big{font-size:26px;font-weight:700}
.warnbox{background:#fffaeb;border:1px solid #fedf89;color:#93370d;border-radius:6px;padding:6px 8px;margin-top:8px;
font-size:13px}
.chart{margin-top:10px}
.chart svg{width:100%;height:auto;aspect-ratio:520/200;display:block}
.eptitle{font-size:17px;font-weight:700;margin-bottom:4px}
[hidden]{display:none!important}
@media (max-width:1100px){.player{grid-template-columns:1fr}}
</style></head>
<body>
<header class="top"><div><h1 id="title"></h1><div class="sub" id="subtitle"></div></div>
<label class="reveal"><input type="checkbox" id="reveal"> Reveal hidden ground truth</label></header>
<p class="disclosure" id="disclosure" hidden></p>
<nav class="tabs"><button id="tab-overview" type="button">Overview</button>
<button id="tab-player" type="button">Episode Player</button></nav>
<main>
<section id="view-overview" hidden>
 <div class="kpis" id="kpis"></div>
 <div class="card"><h3>Sources</h3><div id="sources" class="notes"></div>
 <details id="notes-wrap"><summary class="notes" id="notes-sum">Build notes</summary><ul id="notes" class="notes"></ul>
 </details></div>
 <div class="filters" id="filters"></div>
 <h2>Method vs Simple Baseline</h2>
 <p class="muted">Frozen pass = the task's frozen criterion; strict = radius and r50 ratio &le; 1.3 (B1 amendment 2).
 &Delta; = pass rate minus the best simple baseline on the same task, split and condition. Click a row to open an
 episode.</p>
 <div class="tablewrap"><table id="groups"></table></div>
 <h2>Honest Failures &amp; Robustness Spotlight</h2>
 <div class="spot" id="spotlight"></div>
 <h2>Episodes in the player</h2>
 <div class="tablewrap"><table id="episodes"></table></div>
</section>
<section id="view-player" hidden>
 <div class="controls">
  <select id="ep-select" aria-label="Episode"></select>
  <button id="prev" type="button" title="ArrowLeft">&#8592; Prev</button>
  <button id="play" type="button" class="primary" title="Space">Play / Pause</button>
  <select id="speed" aria-label="Speed"><option value="1">1x</option><option value="3">3x</option>
  <option value="10">10x</option></select>
  <button id="next" type="button" title="ArrowRight">Next &#8594;</button>
  <input type="range" id="scrub" min="0" max="0" value="0" aria-label="Step">
  <span id="stepinfo" class="muted"></span>
 </div>
 <div class="card" style="margin-bottom:12px"><div class="eptitle" id="ep-title"></div><div id="ep-meta"
 class="notes"></div><div id="ep-warn"></div></div>
 <div class="player">
  <div class="viewer card"><div class="vtabs" id="vtabs">
   <button type="button" data-view="frame">Step Frame</button><button type="button" data-view="images">Initial/Final
   </button><button type="button" data-view="plot">Metric Plot</button><button type="button" data-view="atlas">Atlas
   </button></div>
   <div class="frame"><img id="frame-img" alt="frame" hidden><div class="empty" id="frame-empty"></div></div>
   <div class="notes" id="frame-cap"></div>
   <div class="chart"><h3>Metric trajectory</h3><div class="notes" id="chart-legend"></div>
   <svg id="chart" viewBox="0 0 520 200" preserveAspectRatio="none" role="img" aria-label="metric chart"></svg></div>
  </div>
  <div class="side">
   <div class="card"><h3>Action</h3><div class="action" id="action"></div><div id="params" class="pills"></div>
    <div id="error"></div><h4>Stated physics justification</h4><div class="just" id="just"></div></div>
   <div class="card"><h3>Visible metric</h3><div class="big" id="metric"></div><h4>State</h4>
    <div class="pills" id="state"></div><h4>Observation</h4><div class="pills" id="obs"></div></div>
   <div class="card"><h3>Hidden Ground Truth</h3><div class="truthbox"><div class="hidden-truth" id="truth"></div>
    <div class="veil">Hidden: evaluator-side only, never shown to the policy. Use "Reveal hidden ground truth".</div>
    </div><div id="truth-warn"></div></div>
  </div>
 </div>
</section>
</main>
<script type="application/json" id="review-data">__DATA__</script>
<script>__SCRIPT__</script>
</body></html>
"""

_JS = r"""
'use strict';
const D = JSON.parse(document.getElementById('review-data').textContent);
const $ = (id) => document.getElementById(id);
const SVGNS = 'http://www.w3.org/2000/svg';
const S = {tab: 'overview', ep: 0, step: 0, timer: null, view: 'frame', atlas: 0,
  f: {task: '', condition: '', policy: '', outcome: ''}};
function el(tag, attrs, ...kids) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === 'class') n.className = v; else if (k === 'text') n.textContent = v;
    else if (k.startsWith('on')) n.addEventListener(k.slice(2), v); else n.setAttribute(k, String(v));
  }
  for (const c of kids) if (c !== null && c !== undefined) n.append(c instanceof Node ? c : document.createTextNode(String(c)));
  return n;
}
function sv(tag, attrs, text) {
  const n = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (k.startsWith('on')) n.addEventListener(k.slice(2), v); else n.setAttribute(k, String(v));
  }
  if (text !== undefined) n.textContent = String(text);
  return n;
}
function clear(n) { while (n.firstChild) n.removeChild(n.firstChild); return n; }
function fmt(v) {
  if (v === null || v === undefined) return '-';
  if (typeof v === 'number') {
    if (!isFinite(v)) return String(v);
    if (Number.isInteger(v) && Math.abs(v) < 1e7) return String(v);
    const a = Math.abs(v);
    if (a !== 0 && (a >= 1e5 || a < 1e-3)) return v.toExponential(3);
    return String(Number(v.toPrecision(4)));
  }
  if (typeof v === 'boolean') return v ? 'true' : 'false';
  if (typeof v === 'string') return v;
  const s = JSON.stringify(v);
  return s.length > 160 ? s.slice(0, 157) + '...' : s;
}
function frac(p) { return p && p[1] ? p[0] + '/' + p[1] + ' (' + Math.round(100 * p[0] / p[1]) + '%)' : '-'; }
function badge(text, cls) { return el('span', {class: 'badge ' + (cls || ''), text: text}); }
function pills(target, obj) {
  clear(target);
  const keys = Object.keys(obj || {});
  if (!keys.length) { target.append(el('span', {class: 'muted', text: 'none'})); return; }
  for (const k of keys) target.append(el('span', {class: 'pill', title: k + ' = ' + fmt(obj[k])}, el('b', {text: k}), ' = ' + fmt(obj[k])));
}
function img(idx) { return (idx === null || idx === undefined || !D.images[idx]) ? null : 'data:image/png;base64,' + D.images[idx]; }

// ------------------------------------------------------------ header
function header() {
  $('title').textContent = D.title;
  document.title = D.title;
  const src = D.sources.map(s => s.kind + ': ' + s.name + (s.commit ? ' @' + s.commit : '')).join(' | ');
  $('subtitle').textContent = src + ' | built ' + D.generated + ' | ' + D.stats.episodes + ' episode(s) in the player';
  if (D.disclosure) {
    const p = $('disclosure');
    p.hidden = false;
    p.append(el('b', {text: 'Disclosure (B-8): '}), D.disclosure);
    if (D.bench_disclosure) for (const [k, v] of Object.entries(D.bench_disclosure)) p.append(el('br'), el('span', {class: 'muted', text: k + ': ' + fmt(v)}));
  }
  $('reveal').addEventListener('change', (e) => { document.body.classList.toggle('revealed', e.target.checked); if (S.tab === 'player') drawChart(); });
}

// ------------------------------------------------------------ overview
function kpis() {
  const k = D.kpis, box = clear($('kpis'));
  const card = (v, l) => box.append(el('div', {class: 'card kpi'}, el('div', {class: 'v', text: v}), el('div', {class: 'l', text: l})));
  card(String(k.episodes), 'episodes / result rows (' + k.loaded + ' in the player)');
  card(frac(k.frozen_pass), 'frozen pass');
  card(k.strict_pass ? frac(k.strict_pass) : 'n/a', 'strict r50 pass (radius & r50 <= 1.3)');
  card(String(k.abstained), "honest abstentions ('cannot tell')");
  card(fmt(k.median_acq), 'median acquisitions');
  card(String(k.errors + k.interrupted), 'errors + interrupted runs');
}
function sources() {
  const box = clear($('sources'));
  for (const s of D.sources) {
    const bits = [s.kind + ': ' + s.name, s.episodes + ' episode(s) loaded'];
    if (s.rows !== undefined) bits.push(s.rows + ' result rows');
    if (s.commit) bits.push('commit ' + s.commit);
    if (s.date) bits.push(s.date);
    box.append(el('div', {text: bits.join(' | ')}));
    if (s.command) box.append(el('div', {class: 'pill', text: s.command}));
  }
  $('notes-sum').textContent = 'Build notes (' + D.notes.length + ')';
  const ul = clear($('notes'));
  for (const n of D.notes) ul.append(el('li', {text: n}));
  $('notes-wrap').hidden = !D.notes.length;
}
function uniq(vals) { return Array.from(new Set(vals.filter(v => v !== null && v !== undefined).map(String))).sort(); }
function filters() {
  const box = clear($('filters'));
  const opts = {task: uniq(D.groups.map(g => g.task).concat(D.episodes.map(e => e.group[0]))),
    condition: uniq(D.groups.map(g => g.condition).concat(D.episodes.map(e => e.group[2]))),
    policy: uniq(D.groups.map(g => g.policy).concat(D.episodes.map(e => e.group[3]))),
    outcome: uniq(D.episodes.map(e => e.outcome))};
  for (const [k, vals] of Object.entries(opts)) {
    const sel = el('select', {'aria-label': k, onchange: (e) => { S.f[k] = e.target.value; groupsTable(); episodesTable(); }});
    sel.append(el('option', {value: '', text: 'all'}));
    for (const v of vals) sel.append(el('option', {value: v, text: v}));
    box.append(el('label', {}, k + ' ', sel));
  }
}
function keep(task, cond, pol, outcome) {
  const f = S.f;
  return (!f.task || String(task) === f.task) && (!f.condition || String(cond) === f.condition) &&
    (!f.policy || String(pol) === f.policy) && (!f.outcome || outcome === undefined || String(outcome) === f.outcome);
}
function groupsTable() {
  const t = clear($('groups'));
  const head = ['task', 'split', 'condition', 'policy', 'role', 'n', 'frozen pass', 'strict r50', 'abstained', 'errors',
    'median acq.', 'visible metric (median final)', 'hidden truth (median)', 'Δ pass vs best baseline'];
  t.append(el('thead', {}, el('tr', {}, ...head.map(h => el('th', {text: h})))));
  const body = el('tbody');
  for (const g of D.groups) {
    if (!keep(g.task, g.condition, g.policy)) continue;
    const hid = Object.entries(g.hidden || {}).map(([k, v]) => k.replace('median_', '') + '=' + fmt(v)).join(', ');
    const delta = g.delta_vs_baseline === null ? (g.role === 'method' ? 'no baseline' : '-') :
      (g.delta_vs_baseline > 0 ? '+' : '') + fmt(g.delta_vs_baseline) + ' vs ' + g.best_baseline;
    const tr = el('tr', {class: (g.episodes.length ? 'click ' : '') + (g.role === 'simple baseline' ? 'baseline' : ''),
      onclick: () => { if (g.episodes.length) openEpisode(g.episodes[0]); }});
    tr.append(el('td', {text: fmt(g.task)}), el('td', {text: fmt(g.split)}), el('td', {text: fmt(g.condition)}),
      el('td', {text: fmt(g.policy)}), el('td', {}, badge(g.role, g.role === 'method' ? 'b-method' : 'b-baseline')),
      el('td', {text: String(g.n)}), el('td', {text: frac(g.pass)}), el('td', {text: g.strict ? frac(g.strict) : '-'}),
      el('td', {text: String(g.abstained)}), el('td', {text: String(g.errors)}), el('td', {text: fmt(g.median_acq)}),
      el('td', {text: fmt(g.visible)}), el('td', {class: 'hidden-truth', text: hid || '-'}), el('td', {text: delta}));
    body.append(tr);
  }
  t.append(body);
}
function spotlight() {
  const box = clear($('spotlight'));
  if (!D.spotlight.length) box.append(el('div', {class: 'muted empty', text: 'No failures, abstentions or errors in these inputs.'}));
  for (const s of D.spotlight) {
    const linked = s.episode !== null && s.episode !== undefined;
    const c = el('div', {class: 'card' + (linked ? '' : ' nolink'), onclick: () => { if (linked) openEpisode(s.episode); }});
    c.append(el('div', {}, badge(s.kind, 'b-' + s.kind), ' ', el('b', {text: s.title})));
    c.append(el('div', {class: 'muted' + (s.kind === 'fail' ? ' hidden-truth' : ''), text: s.text}));
    if (!linked) c.append(el('div', {class: 'notes', text: '(summary row only: no log in the inputs)'}));
    box.append(c);
  }
}
function episodesTable() {
  const t = clear($('episodes'));
  const head = ['#', 'episode', 'task', 'policy', 'condition', 'seed', 'outcome', 'acquisitions', 'final visible metric'];
  t.append(el('thead', {}, el('tr', {}, ...head.map(h => el('th', {text: h})))));
  const body = el('tbody');
  D.episodes.forEach((e, i) => {
    if (!keep(e.group[0], e.group[2], e.group[3], e.outcome)) return;
    body.append(el('tr', {class: 'click', onclick: () => openEpisode(i)}, el('td', {text: String(i + 1)}),
      el('td', {text: e.id}), el('td', {text: fmt(e.task)}), el('td', {text: fmt(e.policy)}), el('td', {text: fmt(e.condition)}),
      el('td', {text: fmt(e.seed)}), el('td', {}, badge(e.outcome, 'b-' + e.outcome)), el('td', {text: fmt(e.acquisitions)}),
      el('td', {text: fmt(e.final_metric)})));
  });
  t.append(body);
}

// ------------------------------------------------------------ player
function setTab(tab) {
  S.tab = tab;
  $('view-overview').hidden = tab !== 'overview';
  $('view-player').hidden = tab !== 'player';
  $('tab-overview').classList.toggle('on', tab === 'overview');
  $('tab-player').classList.toggle('on', tab === 'player');
  if (tab === 'player') render();
}
function openEpisode(i) { stop(); S.ep = i; S.step = 0; S.atlas = 0; $('ep-select').value = String(i); setTab('player'); }
function ep() { return D.episodes[S.ep]; }
function stop() { if (S.timer) { clearInterval(S.timer); S.timer = null; } }
function play() {
  if (S.timer) { stop(); return; }
  if (!ep()) return;
  if (S.step >= ep().steps.length - 1) S.step = 0;
  S.timer = setInterval(() => { if (S.step >= ep().steps.length - 1) stop(); else go(S.step + 1); }, 700 / Number($('speed').value || 1));
}
function go(k) { const e = ep(); if (!e) return; S.step = Math.max(0, Math.min(e.steps.length - 1, k)); render(); }
function frameFor(e, k) {
  const f = e.assets.frames;
  for (let j = k; j >= 0; j--) { const st = e.steps[j]; if (st && f[String(st.step)] !== undefined) return [f[String(st.step)], st.step]; }
  return [null, null];
}
function renderFrame(e, s) {
  const im = $('frame-img'), empty = $('frame-empty'), cap = $('frame-cap');
  let src = null, text = '';
  for (const b of $('vtabs').querySelectorAll('button')) b.classList.toggle('on', b.dataset.view === S.view);
  if (S.view === 'frame') {
    const [idx, at] = frameFor(e, S.step);
    if (idx !== null) { src = img(idx); text = at === s.step ? 'frame at step ' + at : 'last frame before this step (step ' + at + ')'; }
    else if (img(e.assets.images)) { src = img(e.assets.images); text = 'no per-step frame: initial / final images'; }
    else if (img(e.assets.plot)) { src = img(e.assets.plot); text = 'no per-step frame: metric plot'; }
    else text = 'No per-step frames. Run with save_step_frames=True, or build with --resimulate for local seeded twins.';
  } else if (S.view === 'images') { src = img(e.assets.images); text = src ? 'initial and final images' : 'No initial/final image for this episode.'; }
  else if (S.view === 'plot') { src = img(e.assets.plot); text = src ? 'metric plot written by the runner' : 'No metric plot for this episode.'; }
  else {
    const a = e.assets.atlas;
    if (a.length) { S.atlas = S.atlas % a.length; src = img(a[S.atlas]); text = 'failure atlas panel ' + (S.atlas + 1) + '/' + a.length; }
    else text = 'No atlas panel for this episode.';
  }
  if (src) { im.src = src; im.hidden = false; empty.textContent = ''; } else { im.hidden = true; im.removeAttribute('src'); empty.textContent = text; }
  cap.textContent = src ? text : '';
}
function renderTruth(e, s) {
  const box = clear($('truth')), warn = clear($('truth-warn'));
  if (s.truth) { box.append(el('h4', {text: 'After this step (re-simulated, evaluator scorer)'})); const p = el('div', {class: 'pills'}); pills(p, s.truth); box.append(p); }
  const ft = e.footer;
  if (ft) {
    box.append(el('h4', {text: 'End of episode (evaluator footer)'}));
    const p = el('div', {class: 'pills'}); pills(p, ft.ground_truth || {}); box.append(p);
    box.append(el('h4', {text: 'Ledger'}));
    const l = el('div', {class: 'pills'}); pills(l, ft.ledger || {}); box.append(l);
    box.append(el('div', {class: 'notes', text: 'status: ' + fmt(ft.status) + (ft.reason ? ' | policy end reason: ' + ft.reason : '') + (ft.error ? ' | error: ' + ft.error : '')}));
  } else box.append(el('div', {class: 'err', text: 'No footer: this episode did not finish (interrupted run); no hidden score.'}));
  if (!s.truth && e.resimulation) box.append(el('div', {class: 'notes', text: 'per-step truth: ' + e.resimulation.status}));
  for (const w of e.warnings) warn.append(el('div', {class: 'warnbox', text: w}));
}
function render() {
  const e = ep();
  if (!e) { $('ep-title').textContent = 'No episodes in these inputs.'; return; }
  const s = e.steps[S.step] || {step: 0, action: '-', params: {}, state: {}, observation: {}};
  $('scrub').max = String(Math.max(0, e.steps.length - 1));
  $('scrub').value = String(S.step);
  $('stepinfo').textContent = 'step ' + s.step + ' (' + (S.step + 1) + '/' + e.steps.length + ')';
  $('ep-title').textContent = fmt(e.policy) + ' on ' + fmt(e.task) + ' (' + fmt(e.condition) + '), seed ' + fmt(e.seed) + ' | ' + e.outcome;
  const meta = clear($('ep-meta'));
  meta.append(el('div', {text: e.id + (e.source && e.source !== e.id ? ' | ' + e.source : '') + ' | instrument ' + fmt(e.instrument) + (e.split ? ' | split ' + e.split : '') +
    ' | re-simulation: ' + e.resimulation.status + (e.resimulation.max_metric_diff !== null ? ' (max |replayed - logged metric| = ' + fmt(e.resimulation.max_metric_diff) + ')' : '')}));
  for (const k of ['role', 'story', 'quantity']) if (e.meta && e.meta[k]) meta.append(el('div', {text: k + ': ' + e.meta[k]}));
  const w = clear($('ep-warn'));
  if (e.warnings.length) w.append(el('div', {class: 'warnbox', text: e.warnings.join(' ')}));
  $('action').textContent = s.action;
  pills($('params'), s.params);
  const er = clear($('error'));
  if (s.error) er.append(el('div', {class: 'err', text: 'error: ' + fmt(s.error)}));
  $('just').textContent = s.justification ? String(s.justification) : '(none stated)';
  $('metric').textContent = fmt(s.metric);
  pills($('state'), s.state);
  pills($('obs'), s.observation);
  renderFrame(e, s);
  renderTruth(e, s);
  drawChart();
}
function primaryTruthKey(e) {
  for (const k of ['r50_ratio', 'radius_ratio', 'nrmse', 'abs_C10_nm']) if (e.steps.some(s => s.truth && typeof s.truth[k] === 'number')) return k;
  return null;
}
function drawChart() {
  const svg = clear($('chart')), e = ep();
  if (!e) return;
  const W = 520, H = 200, L = 46, R = 46, T = 12, B = 26;
  const xs = e.steps.map(s => s.step), x0 = Math.min(...xs), x1 = Math.max(...xs);
  const X = v => L + (W - L - R) * (x1 > x0 ? (v - x0) / (x1 - x0) : 0.5);
  const vals = e.steps.map(s => typeof s.metric === 'number' ? s.metric : null);
  const ok = vals.filter(v => v !== null);
  const scale = (arr) => { const lo = Math.min(...arr), hi = Math.max(...arr), span = hi - lo || Math.abs(hi) || 1;
    return [v => H - B - (H - T - B) * (v - lo) / span, lo, hi]; };
  svg.append(sv('line', {x1: L, x2: W - R, y1: H - B, y2: H - B, stroke: '#c9ced6'}));
  svg.append(sv('line', {x1: L, x2: L, y1: T, y2: H - B, stroke: '#c9ced6'}));
  svg.append(sv('text', {x: L, y: H - 8, 'font-size': 12, fill: '#5d6672'}, 'step ' + x0));
  svg.append(sv('text', {x: W - R, y: H - 8, 'font-size': 12, fill: '#5d6672', 'text-anchor': 'end'}, 'step ' + x1));
  let legend = 'visible metric (blue; red = error step)';
  if (ok.length) {
    const [Y, lo, hi] = scale(ok);
    svg.append(sv('text', {x: L - 6, y: T + 10, 'font-size': 11, fill: '#1f5fbf', 'text-anchor': 'end'}, fmt(hi)));
    svg.append(sv('text', {x: L - 6, y: H - B, 'font-size': 11, fill: '#1f5fbf', 'text-anchor': 'end'}, fmt(lo)));
    const pts = e.steps.map((s, i) => vals[i] === null ? null : X(s.step) + ',' + Y(vals[i])).filter(Boolean).join(' ');
    svg.append(sv('polyline', {points: pts, fill: 'none', stroke: '#1f5fbf', 'stroke-width': 1.6}));
    e.steps.forEach((s, i) => { if (vals[i] !== null) svg.append(sv('circle', {cx: X(s.step), cy: Y(vals[i]), r: i === S.step ? 5 : 3,
      fill: s.error ? '#b42318' : (i === S.step ? '#12161c' : '#1f5fbf'), style: 'cursor:pointer', onclick: () => { stop(); go(i); }})); });
  }
  e.steps.forEach((s, i) => { if (s.error && vals[i] === null) svg.append(sv('text', {x: X(s.step), y: H - B - 4, 'font-size': 13,
    fill: '#b42318', 'text-anchor': 'middle', style: 'cursor:pointer', onclick: () => { stop(); go(i); }}, 'x')); });
  const key = primaryTruthKey(e);
  if (key && document.body.classList.contains('revealed')) {
    const tv = e.steps.map(s => s.truth && typeof s.truth[key] === 'number' ? s.truth[key] : null);
    const tok = tv.filter(v => v !== null);
    if (tok.length) {
      const [Y2, lo2, hi2] = scale(tok);
      const pts = e.steps.map((s, i) => tv[i] === null ? null : X(s.step) + ',' + Y2(tv[i])).filter(Boolean).join(' ');
      svg.append(sv('polyline', {points: pts, fill: 'none', stroke: '#e07b00', 'stroke-width': 1.4, 'stroke-dasharray': '5 4'}));
      svg.append(sv('text', {x: W - R + 6, y: T + 10, 'font-size': 11, fill: '#e07b00'}, fmt(hi2)));
      svg.append(sv('text', {x: W - R + 6, y: H - B, 'font-size': 11, fill: '#e07b00'}, fmt(lo2)));
      legend += '; hidden ' + key + ' after each step (orange, right axis)';
    }
  } else if (key) legend += '; reveal hidden truth to overlay ' + key;
  const cx = X(e.steps[S.step] ? e.steps[S.step].step : x0);
  svg.append(sv('line', {x1: cx, x2: cx, y1: T, y2: H - B, stroke: '#98a2b3', 'stroke-dasharray': '3 3'}));
  svg.append(sv('rect', {x: L, y: T, width: W - L - R, height: H - T - B, fill: 'transparent', style: 'cursor:crosshair',
    onclick: (ev) => { const r = svg.getBoundingClientRect(); const vx = (ev.clientX - r.left) * W / r.width;
      let best = 0, bd = Infinity; e.steps.forEach((s, i) => { const d = Math.abs(X(s.step) - vx); if (d < bd) { bd = d; best = i; } }); stop(); go(best); }}));
  svg.insertBefore(svg.lastChild, svg.firstChild);
  $('chart-legend').textContent = legend;
}
function player() {
  const sel = $('ep-select');
  D.episodes.forEach((e, i) => sel.append(el('option', {value: String(i), text: (i + 1) + '. ' + fmt(e.policy) + ' | ' + fmt(e.task) + ' | ' + fmt(e.condition) + ' | seed ' + fmt(e.seed) + ' | ' + e.outcome})));
  sel.addEventListener('change', () => openEpisode(Number(sel.value)));
  $('prev').addEventListener('click', () => { stop(); go(S.step - 1); });
  $('next').addEventListener('click', () => { stop(); go(S.step + 1); });
  $('play').addEventListener('click', play);
  $('speed').addEventListener('change', () => { if (S.timer) { stop(); play(); } });
  $('scrub').addEventListener('input', (ev) => { stop(); go(Number(ev.target.value)); });
  for (const b of $('vtabs').querySelectorAll('button')) b.addEventListener('click', () => {
    if (S.view === 'atlas' && b.dataset.view === 'atlas') S.atlas += 1; S.view = b.dataset.view; if (ep()) render(); });
  document.addEventListener('keydown', (ev) => {
    if (S.tab !== 'player') return;
    const tag = (ev.target && ev.target.tagName) || '';
    if (tag === 'INPUT' && ev.target.type !== 'checkbox' || tag === 'SELECT' || tag === 'TEXTAREA') return;
    if (ev.key === 'ArrowRight') { stop(); go(S.step + 1); ev.preventDefault(); }
    else if (ev.key === 'ArrowLeft') { stop(); go(S.step - 1); ev.preventDefault(); }
    else if (ev.key === ' ' || ev.code === 'Space') { play(); ev.preventDefault(); }
  });
}
header(); kpis(); sources(); filters(); groupsTable(); spotlight(); episodesTable(); player();
$('tab-overview').addEventListener('click', () => { stop(); setTab('overview'); });
$('tab-player').addEventListener('click', () => setTab('player'));
setTab(D.episodes.length > 1 || D.sources.some(s => s.kind === 'benchmark results') || !D.episodes.length ? 'overview' : 'player');
// Deep link for recordings: #tab=player&ep=3&step=10&view=frame&reveal=1 (numbers only; anything else is ignored).
(function fromHash() {
  const q = new URLSearchParams(location.hash.replace(/^#/, ''));
  if (!Array.from(q.keys()).length) return;
  if (q.get('reveal') === '1') { $('reveal').checked = true; document.body.classList.add('revealed'); }
  const e = Number(q.get('ep'));
  if (q.has('ep') && Number.isInteger(e) && e >= 0 && e < D.episodes.length) { S.ep = e; $('ep-select').value = String(e); }
  const st = Number(q.get('step'));
  if (q.has('step') && Number.isInteger(st) && st >= 0 && D.episodes[S.ep]) S.step = Math.min(st, D.episodes[S.ep].steps.length - 1);
  if (['frame', 'images', 'plot', 'atlas'].includes(q.get('view'))) S.view = q.get('view');
  if (q.get('tab') === 'player' || q.get('tab') === 'overview') setTab(q.get('tab'));
  else if (S.tab === 'player') render(); else groupsTable();
})();
"""
