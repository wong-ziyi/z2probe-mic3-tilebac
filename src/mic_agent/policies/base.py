"""Policies propose one observable, physically justified action at a time.

A policy sees observations and the action vocabulary only. It never holds the instrument: the episode
runner executes its decisions through the evaluator process (``mic_agent.evaluator``).
"""
from abc import ABC, abstractmethod
from typing import TypeAlias, TYPE_CHECKING
from ..instrument import Observation
if TYPE_CHECKING:
    from ..tasks import PublicTask
    from ..tools import PolicyTools
Decision: TypeAlias = tuple[str, dict]


class Policy(ABC):
    name: str
    @abstractmethod
    def reset(self, task: "PublicTask", tools: "PolicyTools", first_obs: Observation) -> None:
        """``task`` and ``tools`` are the public views: no instrument, no hidden state, no way to act."""
    @abstractmethod
    def next_action(self, obs: Observation, history: list[dict]) -> Decision | None: ...
