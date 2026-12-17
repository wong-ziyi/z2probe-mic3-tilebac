"""Evaluator boundary: the instrument, its hidden truth and the scorer live in a separate process.

Why a process and not a wrapper object: inside one Python process nothing is private (``gc.get_objects``,
frame inspection, ``__closure__``), so "the policy only gets a proxy" is still protection by convention.
Here the instrument is created in a child process; the policy's process never holds it.

Channels (two pipes, both owned by the episode runner, neither handed to the policy):

* ``act``  : ``('call', name, args)`` -> ``ToolResult`` with a *public* observation (summary, arrays,
  image_key, and the agent-visible controllable state). Nothing else from the twin crosses.
* ``ctl``  : ``('close',)`` -> hidden score + the evaluator's own ledger. Closing is irreversible: the
  child computes the score, replies and exits, so any later ``call`` fails. Even a policy that went hunting
  through the runner's memory for this channel could only learn the truth *after* its episode had ended.

The ledger (acquisitions, dose, rejected calls) is kept by the evaluator, not by the policy or the runner's
log, so every acquisition is charged - repeats included, and including any the policy might take without
going through the logged path.

The evaluator also enforces the step budget and the terminal ``finish`` (later calls are refused and counted).

Threat model: this stops a policy from reaching the truth *through what it is handed* and keeps the live twin
out of the policy's heap. It is not a sandbox for hostile code. A GPT-6.2 adversarial review (2026-12-12) listed
what an in-process attacker could still do: patch the runner's own functions to forge the footer, send pickled
payloads down the pipe, open a second evaluator as an oracle, read earlier results/logs from disk, or rebuild the
B2 surface from the public dataset. Defending against that needs the policy in its own sandboxed process with
supervisor-only storage; we benchmark our own policies, so we document it instead. Also: a policy can still import the twin code and simulate its own
instrument. Without the seed it cannot reproduce the hidden state; set ``MIC_BENCH_SALT`` for official
held-out runs so the instrument seed cannot be derived from the published seed list either. The policy can
also read files the runner writes (episode logs), which contain no hidden truth until the footer.
"""
from __future__ import annotations

import hashlib
import multiprocessing as mp
import os
import traceback
from dataclasses import dataclass, field
from multiprocessing.connection import wait
from typing import Any

from .instrument import Observation
from .tools import ToolRegistry, ToolResult


class EpisodeClosed(RuntimeError):
    """The evaluator has closed the episode (scored it); no more actions are possible."""


def instrument_seed(seed: int) -> int:
    """Seed actually given to the twin. With ``MIC_BENCH_SALT`` set it is a keyed hash of the public seed."""
    salt = os.environ.get('MIC_BENCH_SALT')
    if not salt:
        return int(seed)
    digest = hashlib.sha256(f'{salt}:{int(seed)}'.encode()).digest()
    return int.from_bytes(digest[:4], 'little')


def is_acquisition(obs: Observation | None) -> bool:
    """An observation that measured something: an image, a positive dose (e.g. sampled points), or a result the
    instrument flags as an acquisition in ``info['acquired']`` (an MCP tool listed in ``acquisition_tools`` that
    writes its frame to a file and returns metadata only). ``_public`` never passes that flag to a policy."""
    return obs is not None and (obs.image_key is not None or float(obs.summary.get('step_dose', 0) or 0) > 0
                                or bool(obs.info.get('acquired')))


@dataclass
class Ledger:
    acquisitions: int = 0
    dose: float = 0.0
    calls: int = 0
    rejected_calls: int = 0
    by_action: dict[str, int] = field(default_factory=dict)

    def charge(self, action: str, obs: Observation | None) -> None:
        if is_acquisition(obs):
            self.acquisitions += 1
            self.by_action[action] = self.by_action.get(action, 0) + 1
            self.dose += float(obs.summary.get('step_dose', 0.0) or 0.0)

    def as_dict(self) -> dict[str, Any]:
        return dict(acquisitions=self.acquisitions, cumulative_dose=self.dose, calls=self.calls,
                    rejected_calls=self.rejected_calls, acquisitions_by_action=dict(self.by_action))


def _public(obs: Observation | None, instrument) -> Observation | None:
    """Strip an observation down to what a real operator could see; twin ``info`` never crosses."""
    if obs is None:
        return None
    return Observation(dict(obs.summary), dict(obs.arrays), obs.image_key, {'state': instrument.state()})


def _serve(task, seed: int, act_conn, ctl_conn, max_calls: int | None) -> None:  # runs in the child process
    instrument = None
    finished = False
    try:
        instrument = task.make_instrument(seed)
        registry = ToolRegistry(instrument)
        ledger = Ledger()
        first = instrument.reset(instrument_seed(seed))
        ledger.charge('reset', first)
        act_conn.send(('ready', instrument.name, registry.list_actions(), _public(first, instrument)))
    except Exception:
        act_conn.send(('error', traceback.format_exc()))
        return
    while True:
        for conn in wait([act_conn, ctl_conn]):
            try:
                msg = conn.recv()
            except EOFError:
                return
            try:
                if conn is ctl_conn and msg[0] == 'close':
                    try:
                        truth = task.ground_truth_score(instrument)
                    except Exception as exc:  # report, do not hang the runner
                        truth = {'error': f'{type(exc).__name__}: {exc}'}
                    ctl_conn.send(('closed', truth, ledger.as_dict()))
                    instrument.close()
                    return
                if conn is act_conn and msg[0] == 'call':
                    _, name, args = msg
                    if not (isinstance(name, str) and isinstance(args, dict)):
                        raise TypeError('call must be (str, dict)')
                    ledger.calls += 1
                    if finished or (max_calls is not None and ledger.calls > max_calls):
                        # The step budget and 'finish' are enforced here, not only by the runner's loop.
                        ledger.rejected_calls += 1
                        act_conn.send(('result', ToolResult(False, error='episode finished or step budget spent')))
                        continue
                    result = registry.call(name, args)
                    finished = finished or result.finished
                    if not result.ok:
                        ledger.rejected_calls += 1
                    ledger.charge(name, result.observation)
                    act_conn.send(('result', ToolResult(result.ok, _public(result.observation, instrument),
                                                        result.error, result.finished)))
                else:
                    conn.send(('error', f'unknown request {msg[0]!r}'))
            except Exception:
                conn.send(('error', traceback.format_exc()))


_PRELOAD = ['numpy', 'scipy.ndimage', 'jsonschema', 'mic_agent.tasks', 'mic_agent.twins.toy']
_CTX = None


def _context():
    """forkserver (not fork: the runner may be multi-threaded via BLAS/numba), preloading heavy imports once."""
    global _CTX
    if _CTX is None:
        if 'forkserver' in mp.get_all_start_methods():
            _CTX = mp.get_context('forkserver')
            _CTX.set_forkserver_preload(_PRELOAD + [m for m in ('DTMicroscope.base.stem', 'pyTEMlib.probe_tools',
                                                                 'mic_agent.twins.dtm_stem', 'ase.build')
                                                    if _importable(m)])
        else:
            _CTX = mp.get_context('spawn')
    return _CTX


def _importable(module: str) -> bool:
    import importlib.util
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


class EvaluatorSession:
    """Runner-side handle on one isolated episode. Never pass this object to a policy."""

    def __init__(self, task, seed: int, max_calls: int | None = None) -> None:
        ctx = _context()
        self._act, act_child = ctx.Pipe()
        self._ctl, ctl_child = ctx.Pipe()
        self._proc = ctx.Process(target=_serve, args=(task, seed, act_child, ctl_child, max_calls), daemon=True)
        self._proc.start()
        act_child.close(); ctl_child.close()
        msg = self._recv(self._act)
        if msg[0] != 'ready':
            self._proc.join(5)
            raise RuntimeError('evaluator failed to start:\n' + msg[1])
        _, self.instrument_name, self.actions, self.first_observation = msg
        self.closed = False

    @staticmethod
    def _recv(conn):
        try:
            return conn.recv()
        except EOFError as exc:
            raise EpisodeClosed('evaluator process has exited') from exc

    def call(self, name: str, args: dict) -> ToolResult:
        if self.closed:
            raise EpisodeClosed('episode already closed')
        try:
            self._act.send(('call', name, args))
        except (BrokenPipeError, OSError) as exc:
            raise EpisodeClosed('evaluator process has exited') from exc
        msg = self._recv(self._act)
        if msg[0] == 'error':
            raise RuntimeError('evaluator error:\n' + msg[1])
        return msg[1]

    def close(self) -> tuple[dict, dict]:
        """End the episode and return ``(hidden_score, ledger)``. Idempotent only in the sense of failing."""
        if self.closed:
            raise EpisodeClosed('episode already closed')
        self.closed = True
        self._ctl.send(('close',))
        msg = self._recv(self._ctl)
        self._proc.join(10)
        if msg[0] != 'closed':
            raise RuntimeError('evaluator error on close:\n' + msg[1])
        return msg[1], msg[2]

    def terminate(self) -> None:
        if self._proc.is_alive():
            self._proc.terminate()
            self._proc.join(5)
