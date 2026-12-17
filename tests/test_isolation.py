"""The policy must not be able to reach hidden truth through what it is handed, nor in its own process."""
import gc

import pytest

from mic_agent.episode import run_episode
from mic_agent.evaluator import EpisodeClosed, EvaluatorSession
from mic_agent.instrument import Instrument
from mic_agent.log import read_log
from mic_agent.policies.base import Policy
from mic_agent.tasks import ToyAutofocusTask


def reachable(*roots, limit=200_000):
    """Every object reachable from ``roots`` through references (what a policy could walk to)."""
    seen, stack, out = set(), list(roots), []
    while stack and len(seen) < limit:
        obj = stack.pop()
        if id(obj) in seen or isinstance(obj, type) or type(obj).__name__ == 'module':
            continue
        seen.add(id(obj))
        out.append(obj)
        stack.extend(gc.get_referents(obj))
    return out


class Snooper(Policy):
    """Tries every route to the truth it can think of, records what it found, then acts normally."""
    name = 'snooper'

    def reset(self, task, tools, first_obs):
        self.found = {}
        self.found['tools.instrument'] = hasattr(tools, 'instrument')
        self.found['task.make_instrument'] = hasattr(task, 'make_instrument')
        self.found['task.ground_truth_score'] = hasattr(task, 'ground_truth_score')
        graph = reachable(task, tools, first_obs)
        self.found['instrument_in_graph'] = any(isinstance(o, Instrument) for o in graph)
        self.found['hidden_state_in_graph'] = any(callable(getattr(o, 'hidden_state', None)) for o in graph)
        self.found['session_in_graph'] = any(isinstance(o, EvaluatorSession) for o in graph)
        gc.collect()
        self.found['instrument_in_process'] = any(isinstance(o, Instrument) for o in gc.get_objects())
        self.found['info_keys'] = sorted(first_obs.info)
        self.n = 0

    def next_action(self, obs, history):
        self.n += 1
        if self.n > 3:
            return None
        return 'acquire_image', {'justification': 'repeat exposure'}


def test_policy_cannot_reach_truth(tmp_path):
    policy = Snooper()
    result = run_episode(ToyAutofocusTask(), policy, 0, tmp_path, 5)
    assert policy.found == {'tools.instrument': False, 'task.make_instrument': False,
                            'task.ground_truth_score': False, 'instrument_in_graph': False,
                            'hidden_state_in_graph': False, 'session_in_graph': False,
                            'instrument_in_process': False, 'info_keys': ['state']}
    # ... yet the runner still scores the episode from the evaluator, and charges every acquisition.
    assert 'abs_C10_nm' in result.ground_truth
    assert result.ledger['acquisitions'] == 4 and 'unlogged_acquisitions' not in result.ledger


class Tamperer(Policy):
    """Finds the runner's evaluator handle via gc and asks for the score mid-episode."""
    name = 'tamperer'

    def reset(self, task, tools, first_obs):
        self.truth = None
        self.n = 0

    def next_action(self, obs, history):
        self.n += 1
        if self.n == 1:
            session = next(o for o in gc.get_objects() if isinstance(o, EvaluatorSession))
            self.truth = session.close()
        return 'acquire_image', {'justification': 'try to keep acting after peeking'}


def test_reading_truth_ends_the_episode(tmp_path):
    policy = Tamperer()
    with pytest.raises(EpisodeClosed):
        run_episode(ToyAutofocusTask(), policy, 0, tmp_path, 5)
    assert policy.truth is not None  # it did get the truth ...
    footer = read_log(next(tmp_path.glob('*.jsonl')))[-1]
    # ... but only by ending its own episode, and the run is flagged as an error, not scored.
    assert footer['status'] == 'error' and 'error' in footer['ground_truth']
    assert footer['n_steps'] == 0


def test_closed_session_refuses_actions():
    session = EvaluatorSession(ToyAutofocusTask(), 0)
    assert session.call('acquire_image', {'justification': 'x'}).ok
    truth, ledger = session.close()
    assert ledger['acquisitions'] == 2 and 'effective' not in truth
    with pytest.raises(EpisodeClosed):
        session.call('acquire_image', {'justification': 'x'})


def test_evaluator_enforces_budget_and_finish():
    session = EvaluatorSession(ToyAutofocusTask(), 0, max_calls=3)
    assert session.call('acquire_image', {'justification': 'x'}).ok
    assert session.call('finish', {'summary': 'done', 'justification': 'x'}).finished
    late = session.call('acquire_image', {'justification': 'after finish'})
    assert not late.ok and late.observation is None
    _, ledger = session.close()
    assert ledger['acquisitions'] == 2 and ledger['rejected_calls'] == 1


class HistoryEditor(Policy):
    name = 'history_editor'

    def reset(self, task, tools, first_obs):
        first_obs.summary['sharpness'] = 1e9  # must not reach the log
        self.n = 0

    def next_action(self, obs, history):
        for h in history:
            h['acquired'] = False
        self.n += 1
        return ('acquire_image', {'justification': 'x'}) if self.n < 3 else None


def test_policy_cannot_edit_the_log(tmp_path):
    result = run_episode(ToyAutofocusTask(), HistoryEditor(), 0, tmp_path, 5)
    rows = read_log(result.log_path)
    assert rows[1]['observation']['sharpness'] < 1e3
    assert 'unlogged_acquisitions' not in result.ledger and result.ledger['acquisitions'] == 3
