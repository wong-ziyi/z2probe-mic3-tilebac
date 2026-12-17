"""Policy execution and post-episode reporting; hidden truth stays in the evaluator process."""
import warnings
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg   # Agg canvas, not pyplot: no GUI backend, thread-safe
from matplotlib.figure import Figure

from .instrument import Observation
from .log import ActionLogger, read_log
from .policies.base import Policy
from .tasks import Task
from .evaluator import EvaluatorSession, is_acquisition
from .tools import PolicyTools


@dataclass
class EpisodeResult:
    run_id: str
    steps: int
    metrics: list[float]
    final_metric: float | None
    ground_truth: dict
    log_path: Path
    plot_path: Path
    ledger: dict


def plot_episode(log_path: str | Path, out_png: str | Path) -> None:
    """Agent-visible metric vs. step, coloured by action, with the running best.

    Hidden ground truth is only in the footer; it is annotated after the run, never plotted per step
    (the policy never saw it).
    """
    rows = read_log(log_path)
    steps = [r for r in rows if r['kind'] == 'step' and r.get('metric') is not None]
    footer = next((r for r in rows if r['kind'] == 'footer'), {})
    x = [r['step'] for r in steps]
    y = [r['metric'] for r in steps]
    fig = Figure(figsize=(8, 4.2))
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    ax.plot(x, y, '-', color='0.75', lw=1, zorder=1)
    for action in dict.fromkeys(r['action'] for r in steps):
        pts = [(r['step'], r['metric']) for r in steps if r['action'] == action]
        ax.scatter(*zip(*pts), s=14, label=action, zorder=2)
    best = [max(y[:i + 1]) for i in range(len(y))]
    ax.plot(x, best, 'k--', lw=1, label='best so far')
    ax.set(xlabel='step (one exposure each)', ylabel='agent-visible metric',
           title=f"{rows[0].get('task')} / {rows[0].get('policy')} / seed {rows[0].get('seed')}")
    gt = footer.get('ground_truth') or {}
    if gt:
        import textwrap
        text = ', '.join(f'{k}={v:.3g}' if isinstance(v, float) else f'{k}={v}' for k, v in gt.items())
        fig.text(0.01, 0.01, textwrap.fill('Hidden ground truth at end (never shown to the policy): ' + text, 140),
                 fontsize=7, va='bottom')
    ax.legend(fontsize=7, loc='lower right')
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out_png, dpi=110)


FRAME_MAX_PX = 256


def _save_step_frame(frames_dir: Path, step: int, observation: Observation) -> None:
    """Write ``observation``'s image as ``frames_dir/step_{step:04d}.png``, at most ~256 px on its long side.

    Integer-stride downsampling (no interpolation: pixels are the twin's own). ``matplotlib.image.imsave`` is the
    headless PNG writer (no pyplot, no GUI backend). 2-D arrays are written with a grey colour map, 3-D RGB/RGBA
    arrays as they are.
    """
    from matplotlib import image as mpimg
    image = np.asarray(observation.arrays[observation.image_key])
    stride = max(1, int(np.ceil(max(image.shape[:2]) / FRAME_MAX_PX)))
    small = image[::stride, ::stride]
    frames_dir.mkdir(parents=True, exist_ok=True)
    path = frames_dir / f'step_{step:04d}.png'
    if small.ndim == 2:
        mpimg.imsave(path, small, cmap='gray')
    else:
        mpimg.imsave(path, small)


def run_episode(task: Task, policy: Policy, seed: int, out_dir: str | Path,
                max_steps: int | None = None, condition: str | None = None,
                save_step_frames: bool = False) -> EpisodeResult:
    """Run one episode with the instrument behind the evaluator boundary (``mic_agent.evaluator``).

    The policy receives a ``PublicTask`` (description, step budget, observation-only metric) and a
    ``PolicyTools`` (action declarations only). It returns decisions; this runner executes them through the
    evaluator and logs them. Hidden truth is requested only after the policy loop has ended, by closing the
    evaluator, which makes further actions impossible.

    ``save_step_frames=True`` (off by default) also writes every imaging step's frame, downsampled to at most
    256 px, to ``<log stem>_frames/step_NNNN.png`` beside the log: step 0 and every step whose observation carries
    its image. Logs still never hold raw images; this is for remote/MCP twins that cannot be re-simulated, so the
    Reviewer Dashboard (``mic_agent.review_dashboard``) can show what the policy saw. A frame that cannot be
    written is reported as a ``RuntimeWarning`` and does not end the episode.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    limit = task.max_steps if max_steps is None else max_steps
    if limit < 0:
        raise ValueError('max_steps must be nonnegative')
    run_id = uuid4().hex
    log_path = out / f'{task.name}_{policy.name}_{seed}_{run_id}.jsonl'
    plot_path = log_path.with_suffix('.png')
    frames_dir = log_path.with_name(log_path.stem + '_frames')
    session = EvaluatorSession(task, seed, max_calls=limit)
    obs = first = session.first_observation
    tools = PolicyTools(session.actions)
    public_task = task.public()
    metrics: list[float] = []
    history: list[dict] = []
    steps = 0
    ground_truth: dict = {}
    ledger: dict = {}
    with ActionLogger(log_path) as logger:
        logger.log_header(task.name, session.instrument_name, policy.name, seed,
                          {'max_steps': limit, **task.config()}, run_id=run_id, condition=condition)

        def record(step: int, action: str, params: dict, justification: str,
                   observation: Observation | None, error: str | None = None) -> None:
            # Not every observation carries the task metric (e.g. an AFM go_to); log None then.
            try:
                metric = public_task.metric(observation) if observation is not None else None
            except (KeyError, TypeError, ValueError):
                metric = None
            state = observation.info.get('state', {}) if observation is not None else (history[-1]['state'] if history else {})
            entry = dict(run_id=run_id, step=step, action=action, params=params,
                         justification=justification,
                         observation=observation.summary if observation else {},
                         metric=metric, state=state, error=error, policy=policy.name,
                         acquired=is_acquisition(observation))
            logger.log_step(**entry)
            history.append(entry)
            if save_step_frames and observation is not None and observation.image_key in observation.arrays:
                try:
                    _save_step_frame(frames_dir, step, observation)
                except Exception as exc:   # a display copy must never end the episode
                    warnings.warn(f'step {step} frame not saved: {type(exc).__name__}: {exc}', RuntimeWarning,
                                  stacklevel=2)
            if metric is not None:
                metrics.append(metric)

        status, failure = 'completed', None
        try:
            policy.reset(public_task, tools, Observation(dict(obs.summary), {k: v.copy() for k, v in obs.arrays.items()},
                                                         obs.image_key, dict(obs.info)))
            # Pattern searches reserve enough of the actual episode budget to restore
            # an unsuccessful paired trial, including when the CLI overrides the task.
            if hasattr(policy, 'budget'):
                policy.budget = limit
            record(0, 'reset', {}, 'Acquire the initial image.', obs)
            for step in range(1, limit+1):
                decision = policy.next_action(obs, [dict(h) for h in history])  # copies: the log stays ours
                if decision is None:
                    if getattr(policy, 'finish_reason', None):
                        record(step, 'finish', {}, policy.finish_reason, None)
                        steps = step
                    break
                name, args = decision
                result = session.call(name, args)
                steps = step
                record(step, name, {k:v for k,v in args.items() if k != 'justification'},
                       getattr(policy, 'last_justification', args.get('justification', '')),
                       result.observation, result.error)
                if hasattr(policy, 'on_tool_result'):
                    policy.on_tool_result(result)
                if result.finished:
                    break
                if result.observation is not None:
                    obs = result.observation
        except Exception as exc:  # keep the log complete; re-raise after the footer is written
            status, failure = 'error', f'{type(exc).__name__}: {exc}'
            raise
        finally:
            try:
                ground_truth, ledger = session.close()
            except Exception as exc:
                ground_truth = {'error': f'{type(exc).__name__}: {exc}'}
                session.terminate()
            logged = sum(1 for h in history if h['acquired'])
            if ledger and ledger.get('acquisitions') != logged:
                ledger['unlogged_acquisitions'] = ledger.get('acquisitions', 0) - logged
            logger.log_footer(metrics[-1] if metrics else None, ground_truth, steps, run_id=run_id,
                              status=status, error=failure, ledger=ledger,
                              reason=getattr(policy, 'finish_reason', None))
    plot_episode(log_path, plot_path)
    if first.image_key and obs.image_key:
        fig = Figure(figsize=(8, 4))
        FigureCanvasAgg(fig)
        axes = fig.subplots(1, 2)
        for ax, observation, title in zip(axes, [first, obs], ['Initial', 'Final']):
            ax.imshow(observation.arrays[observation.image_key], cmap='gray')
            ax.set_title(title)
            ax.axis('off')
        fig.tight_layout()
        fig.savefig(log_path.with_name(log_path.stem+'_images.png'))
    return EpisodeResult(run_id, steps, metrics, metrics[-1] if metrics else None, ground_truth, log_path, plot_path,
                         ledger)
