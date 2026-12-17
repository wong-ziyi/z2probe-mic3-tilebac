"""Black-box searches using only observable image diagnostics."""
from typing import Any
import numpy as np
from .base import Policy, Decision


class RandomPolicy(Policy):
    name = 'random'

    def __init__(self, seed: int = 0):
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def reset(self, task, tools, first_obs) -> None:
        self.rng = np.random.default_rng(self.seed)  # same seed -> same episode
        self.actions = [s for s in tools.list_actions() if s.mutates]

    def _sample(self, schema: dict) -> Any:
        if 'default' in schema:
            return schema['default']
        if 'enum' in schema:
            return schema['enum'][self.rng.integers(len(schema['enum']))]
        kind = schema.get('type')
        if kind in ('number', 'integer'):
            lo, hi = schema.get('minimum', -1), schema.get('maximum', 1)
            if kind == 'integer':
                return int(self.rng.integers(lo, hi+1))
            return float(self.rng.uniform(lo, hi))
        if kind == 'array':
            return [self._sample(schema['items']) for _ in range(schema.get('minItems', 1))]
        if kind == 'boolean':
            return bool(self.rng.integers(2))
        return ''

    def next_action(self, obs, history) -> Decision | None:
        if not self.actions:
            return None
        action = self.actions[self.rng.integers(len(self.actions))]
        args = {key:self._sample(value) for key,value in action.parameters['properties'].items()}
        args['justification'] = ('Sample a corrector setting to test whether a different '
                                 'probe shape preserves more spatial detail.')
        return action.name, args


class HillClimbPolicy(Policy):
    """Three-point line searches with parabolic peak estimates (no LLM, no hidden state).

    Directions start as the individual numeric parameters of every ``adjust_*`` action (the classic
    operator's focus series: measure at x, x+h, x-h, fit a parabola, move to its vertex clamped to
    +/-2h, keep the best point actually measured). After each cycle the net displacement of the
    cycle is searched as an extra direction (Powell / Hooke-Jeeves pattern move). That diagonal
    move matters physically: with two-fold astigmatism the image is sharp at the two *line foci*
    C10 = +/-|C12|, which are local maxima for single-axis searches; escaping needs defocus and
    stigmator to move together towards the round, aberration-free probe.

    Parameters are searched in units of their action range (``u = delta / half_range``), so one
    step size schedule serves nm-scale defocus and stigmator alike.
    """
    name = 'hillclimb'

    def __init__(self, initial_step: float = 0.3, shrink: float = 0.5, min_step: float = 0.02,
                 series_span: float = 0.72, series_points: int = 12, peak_tolerance: float = 0.6, max_restarts: int = 2):
        self.initial_step, self.shrink, self.min_step = initial_step, shrink, min_step
        self.series_span, self.series_points = series_span, series_points
        self.peak_tolerance, self.max_restarts = peak_tolerance, max_restarts

    def reset(self, task, tools, first_obs) -> None:
        self.coordinates = []  # (action, param, half-range of the delta)
        self.action_params = {}
        for action in tools.list_actions():
            if not action.name.startswith('adjust_'):
                continue
            props = action.parameters['properties']
            self.action_params[action.name] = list(props)
            for key, value in props.items():
                if value.get('type') == 'number' and {'minimum', 'maximum'} <= value.keys():
                    self.coordinates.append((action.name, key, min(-value['minimum'], value['maximum'])))
        self.metric = task.metric  # observation-only (PublicTask.metric)
        self.budget = task.max_steps  # run_episode overrides this with the episode's step limit
        self.n_actions = 0
        self.pos = np.zeros(len(self.coordinates))  # corrector offset from start, normalised units
        self.best = (self.metric(first_obs), self.pos.copy())
        self.generator = self._search(self.best[0])
        self.started = False
        self.returning = False

    def next_action(self, obs, history) -> Decision | None:
        if self.started:
            f = self.metric(obs)
            if f > self.best[0]:
                self.best = (f, self.pos.copy())
        # Never end the episode at an exploratory setting: when the remaining budget only just
        # covers the trip back, return to the best setting measured so far.
        if not self.returning and self.started and self.budget - self.n_actions <= self._exposures_for(self.best[1] - self.pos) \
                and np.linalg.norm(self.pos - self.best[1]) > 1e-9:
            self.returning = True
            self.generator = self._moves(self.best[1] - self.pos,
                                         f'Step budget nearly spent: returning the correctors to the best setting '
                                         f'measured (sharpness {self.best[0]:.3f}) rather than ending on a series point.')
            decision = next(self.generator, None)
        else:
            try:
                decision = next(self.generator) if not self.started else self.generator.send(self.metric(obs))
            except StopIteration:
                decision = None
        self.started = True
        if decision is not None:
            self.n_actions += 1
        return decision

    def _exposures_for(self, du: np.ndarray) -> int:
        """Number of actions ``_moves(du)`` will issue (moves beyond an action's bounds are split)."""
        n = 0
        for name in self.action_params:
            idx = [i for i, c in enumerate(self.coordinates) if c[0] == name]
            mag = max((abs(du[i]) for i in idx), default=0.0)  # normalised units; 1.0 = one full move
            if mag > 1e-12:
                n += int(np.ceil(mag - 1e-9))
        return max(n, 1)

    def _label(self, d: np.ndarray) -> str:
        return ' + '.join(f'{w * c[2]:+.3g} nm {c[1]}' for w, c in zip(d, self.coordinates) if abs(w) > 1e-9)

    def _moves(self, du: np.ndarray, reason: str, f_now: float | None = None):
        """Decisions that displace the correctors by ``du`` (normalised units). Returns the last metric.

        A multi-action displacement acquires an intermediate image per action; only the last one is
        the measurement (the others are logged with a justification saying so).
        """
        by_action: dict[str, dict[str, float]] = {}
        for w, (name, key, half) in zip(du, self.coordinates):
            if abs(w) > 1e-12:
                by_action.setdefault(name, {})[key] = float(w * half)
        names = list(by_action)
        f = f_now  # zero displacement: no exposure, the current measurement stands
        for j, name in enumerate(names):
            args = {k: by_action[name].get(k, 0.0) for k in self.action_params[name]}
            last = j == len(names) - 1
            args['justification'] = reason if last else reason + ' (intermediate exposure while the corrector is mid-move)'
            # Split moves that exceed the action's bounds into several exposures.
            half = min(c[2] for c in self.coordinates if c[0] == name)
            parts = max(1, int(np.ceil(max(abs(v) for v in by_action[name].values()) / half - 1e-9)))
            for p in range(parts):
                part = {k: (v / parts if k != 'justification' else v) for k, v in args.items()}
                for w_i, (cname, key, half_i) in enumerate(self.coordinates):
                    if cname == name:
                        self.pos[w_i] += part.get(key, 0.0) / half_i
                f = yield name, part
        return f

    def _line_search(self, f0: float, d: np.ndarray, h: float):
        """Three-point series along direction ``d`` with step ``h``; ends at the best estimate."""
        label = self._label(d * h)
        fp = yield from self._moves(d * h, f'Series point +1 along [{label}] from sharpness {f0:.3f}: if the probe is '
                                           f'under-corrected along this direction, lattice transfer should rise.')
        fm = yield from self._moves(-2 * d * h, f'Series point -1 along the same direction (sharpness was {fp:.3f} at +1, '
                                                f'{f0:.3f} at centre): brackets the transfer maximum.')
        curvature = fp - 2 * f0 + fm
        points = {-1.0: fm, 0.0: f0, 1.0: fp}
        if curvature < 0:
            t = float(np.clip((fm - fp) / (2 * curvature), -2, 2))
            why = (f'Parabola through sharpness ({fm:.3f}, {f0:.3f}, {fp:.3f}) is concave; vertex at t={t:+.2f} '
                   f'estimates the probe-size minimum along this direction.')
        else:
            t = max(points, key=points.get)
            why = (f'Series ({fm:.3f}, {f0:.3f}, {fp:.3f}) is not concave, so the maximum lies outside the bracket '
                   f'or noise dominates; moving to the best measured point t={t:+.0f}.')
        fv = yield from self._moves(d * h * (t + 1), why, f_now=fm)
        best = max(points, key=points.get)
        if fv < points[best] and best != t:
            fv = yield from self._moves(d * h * (best - t), f'Vertex gave sharpness {fv:.3f}, below the measured '
                                                            f'{points[best]:.3f}; returning to the measured best point.')
            t = best
        return fv, t

    def _search(self, f0: float):
        if not self.coordinates:
            return
        f0 = yield from self._descend(f0, self.initial_step)
        for _ in range(self.max_restarts):
            moved, f0 = yield from self._line_focus_check(f0)
            if not moved:
                return
            # At the circle of least confusion the probe is round but large; correcting the
            # stigmators first shrinks it without being pulled back onto a line focus.
            for i, c in enumerate(self.coordinates):
                if 'defocus' not in c[0]:
                    f0, _ = yield from self._line_search(f0, np.eye(len(self.coordinates))[i], self.initial_step / 2)
            f0 = yield from self._descend(f0, self.initial_step / 4)

    def _line_focus_check(self, f0: float):
        """Through-focus series looking for a second sharpness maximum (astigmatic line focus).

        With two-fold astigmatism |C12| the sharpness-vs-defocus curve has two maxima, at the two
        line foci, separated by 2|C12|; the round 'circle of least confusion' is midway. A local
        search converges onto one line focus. If the series finds a second peak of comparable
        height, move to the midpoint, where stigmator corrections act on a round probe.
        """
        focus = [i for i, c in enumerate(self.coordinates) if 'defocus' in c[0]]
        if not focus:
            return False, f0
        i = focus[0]
        half = self.coordinates[i][2]
        offsets = np.linspace(-self.series_span, self.series_span, 2 * self.series_points + 1)  # normalised
        e = np.eye(len(self.coordinates))[i]
        values, pos = {}, 0.0
        for k, u in enumerate(offsets):
            if abs(u) < 1e-12:
                values[0.0] = f0
                continue
            values[float(u)] = yield from self._moves(e * (u - pos), f'Through-focus series point {k + 1}/{len(offsets)} '
                                                                    f'at {u * half:+.3g} nm: two separated sharpness maxima would '
                                                                    f'reveal astigmatic line foci (separation = 2|C12|).')
            pos = float(u)
        us = np.array(sorted(values)); fs = np.array([values[u] for u in us])
        peaks = [j for j in range(1, len(us) - 1) if fs[j] >= fs[j - 1] and fs[j] >= fs[j + 1]]
        peaks += [j for j in (0, len(us) - 1) if j not in peaks and fs[j] >= fs[j + (1 if j == 0 else -1)]]
        j0 = int(np.argmin(np.abs(us)))
        others = [j for j in peaks if abs(us[j]) > 2 * (us[1] - us[0]) and fs[j] > values[0.0] - self.peak_tolerance]
        if not others:
            back = yield from self._moves(e * (0.0 - pos), f'Through-focus series shows a single maximum near the current '
                                                           f'setting (no second line focus within +/-{self.series_span * half:.3g} nm); '
                                                           f'astigmatism is small, returning to it.', f_now=None)
            return False, back if back is not None else f0
        j = max(others, key=lambda q: fs[q])
        mid = us[j] / 2
        f_mid = yield from self._moves(e * (mid - pos), f'Second sharpness maximum {fs[j]:.3f} at {us[j] * half:+.3g} nm vs '
                                                        f'{values[0.0]:.3f} at the current setting: these are the two astigmatic '
                                                        f'line foci, so |C12| ~ {abs(us[j]) * half / 2:.3g} nm. Moving to the midpoint '
                                                        f'(circle of least confusion) to re-stigmate a round probe.')
        return True, f_mid

    def _descend(self, f0: float, initial_step: float):
        n = len(self.coordinates)
        steps = np.full(n, initial_step)
        h_pattern = initial_step
        while max(steps.max(), h_pattern) >= self.min_step:
            start = np.zeros(n)
            for i in range(n):
                if steps[i] < self.min_step:
                    continue
                d = np.eye(n)[i]
                f0, t = yield from self._line_search(f0, d, steps[i])
                start += d * steps[i] * t
                steps[i] = max(steps[i] * self.shrink, abs(t) * steps[i] * 0.5)
            norm = float(np.linalg.norm(start))
            if n > 1 and norm > self.min_step:
                d = start / norm
                h_pattern = max(norm * 0.5, self.min_step)
                f0, t = yield from self._line_search(f0, d, h_pattern)
            else:
                h_pattern *= self.shrink
        return f0


class FixedPolicy(Policy):
    """Do nothing beyond the initial acquisition: the instrument's factory settings (e.g. default AFM gains)."""
    name = 'default'

    def reset(self, task, tools, first_obs) -> None:
        self.finish_reason = 'Factory settings kept; the initial frame is the result.'

    def next_action(self, obs, history) -> Decision | None:
        return None


class GridPolicy(Policy):
    """Exhaustive coarse grid over one action's parameters, then return to the best point by the visible metric.

    ``grid`` maps parameter name -> list of values for ``action``. Costs len(grid) + 1 acquisitions.
    """
    name = 'grid'

    def __init__(self, action: str, grid: dict[str, list[float]]):
        self.action, self.grid = action, grid

    def reset(self, task, tools, first_obs) -> None:
        import itertools
        keys = list(self.grid)
        self.points = [dict(zip(keys, values)) for values in itertools.product(*self.grid.values())]
        self.metric = task.metric
        self.scores: list[tuple[float, dict]] = []
        self.i = 0
        self.done = False
        self.finish_reason = None

    def next_action(self, obs, history) -> Decision | None:
        if self.i > 0 and self.i <= len(self.points):
            self.scores.append((self.metric(obs), self.points[self.i - 1]))
        if self.i < len(self.points):
            point = self.points[self.i]; self.i += 1
            return self.action, {**point, 'justification': f'Grid point {self.i}/{len(self.points)}: {point}; '
                                                            f'measure the visible metric at every coarse setting.'}
        if not self.done:
            self.done = True
            best_score, best = max(self.scores, key=lambda s: s[0])
            return self.action, {**best, 'justification': f'Return to the grid point with the best visible metric '
                                                           f'({best_score:.4g}): {best}.'}
        self.finish_reason = 'Grid exhausted; settings left at the best grid point.'
        return None


class GainRampPolicy(Policy):
    """AFM operator practice: raise the proportional gain step by step until the image stops improving or the
    loop starts to ring, then back off to the last good setting.

    Visible signals only: ``trace_retrace_rmse`` (tracking lag makes trace and retrace disagree) and
    ``fast_axis_ripple`` (sample-scale stripes in trace - retrace: ringing). Stops at the first P whose ripple
    exceeds ``ripple_factor`` x the ripple of the starting frame, or whose trace/retrace disagreement is not at
    least ``min_gain`` (fractionally) better than the best so far. The ripple reference is the *lowest* ripple
    seen so far (more gain first damps noise-driven ripple, then ringing raises it), so the stop triggers at the
    onset of ringing rather than once the loop is fully unstable. Tuned on the development crops only.
    """
    name = 'gain_ramp'

    def __init__(self, steps=(0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0), ripple_factor: float = 1.5,
                 min_gain: float = 0.05):
        self.steps, self.ripple_factor, self.min_gain = steps, ripple_factor, min_gain

    def reset(self, task, tools, first_obs) -> None:
        self.ripple0 = first_obs.summary['fast_axis_ripple']
        self.best = (first_obs.summary['trace_retrace_rmse'], first_obs.summary['P'])
        self.i = 0
        self.stopping = False
        self.finish_reason = None

    def next_action(self, obs, history) -> Decision | None:
        if self.stopping:
            self.finish_reason = f'Gain set to P={self.best[1]} (last setting before the image stopped improving or rang).'
            return None
        if self.i > 0:
            tr, ripple, p = obs.summary['trace_retrace_rmse'], obs.summary['fast_axis_ripple'], obs.summary['P']
            ringing = ripple > self.ripple_factor * self.ripple0
            self.ripple0 = min(self.ripple0, ripple)
            if ringing or tr > (1 - self.min_gain) * self.best[0]:
                self.stopping = True
                why = (f'ripple {ripple:.4f} > {self.ripple_factor} x lowest ripple so far: loop starts to ring: '
                       if ringing else
                       f'trace/retrace {tr:.4f} no longer improves on {self.best[0]:.4f}')
                if p == self.best[1]:
                    return self.next_action(obs, history)
                return 'scan', {'P': self.best[1], 'justification': f'At P={p}: {why}. Back off to P={self.best[1]}.'}
            self.best = (tr, p)
        if self.i >= len(self.steps):
            self.stopping = True
            return self.next_action(obs, history)
        p = self.steps[self.i]; self.i += 1
        return 'scan', {'P': p, 'justification': f'Raise P to {p}: more proportional gain should reduce tracking lag '
                                                 f'(trace/retrace disagreement {self.best[0]:.4f}) until the loop rings.'}
