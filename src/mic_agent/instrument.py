"""Twin-agnostic instrument interface.

Every digital twin (or real microscope) is wrapped as an ``Instrument`` with four verbs:
``reset`` -> ``observe`` -> ``list_actions`` -> ``act``. Actions are declared with JSON
schemas so the same declaration drives LLM tool definitions, MCP tools, input
validation and the action log.
"""
from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ActionSpec:
    """One instrument action, described for both humans and LLMs.

    ``parameters`` is a JSON-Schema object (``{"type": "object", "properties": ..., "required": ...}``).
    ``physics`` is a short note on what the action does physically; it is appended to the tool
    description so an agent can reason about it.
    """

    name: str
    description: str
    parameters: dict[str, Any]
    physics: str = ""
    # False for actions that only read (e.g. acquire); True for actions that change instrument state.
    mutates: bool = True


@dataclass
class Observation:
    """What the instrument returns after an action.

    ``arrays`` carries raw data (images, spectra) and is never written to the log.
    ``summary`` is a small JSON-serialisable dict (scalars, short lists) that *is* logged and
    shown to the agent. ``image_key`` optionally names the entry in ``arrays`` to render for a
    vision-capable agent.
    """

    summary: dict[str, Any]
    arrays: dict[str, np.ndarray] = field(default_factory=dict)
    image_key: str | None = None
    info: dict[str, Any] = field(default_factory=dict)


class ActionError(ValueError):
    """Raised when an action name or its parameters are invalid."""


class Instrument(abc.ABC):
    """Abstract instrument. Subclasses implement the four verbs."""

    name: str = "instrument"

    @abc.abstractmethod
    def reset(self, seed: int | None = None) -> Observation:
        """Put the instrument into a (seeded) initial state and return the first observation."""

    @abc.abstractmethod
    def observe(self) -> Observation:
        """Acquire/return the current observation without changing controllable state."""

    @abc.abstractmethod
    def list_actions(self) -> list[ActionSpec]:
        """Return the actions this instrument supports."""

    @abc.abstractmethod
    def act(self, action: str, **params: Any) -> Observation:
        """Apply ``action`` with ``params`` and return the resulting observation."""

    # -- optional hooks -------------------------------------------------------------------
    def state(self) -> dict[str, Any]:
        """Controllable state visible to the agent (e.g. current lens settings). JSON-serialisable."""
        return {}

    def hidden_state(self) -> dict[str, Any]:
        """Ground truth the agent must NOT see (e.g. true aberrations); used only for scoring."""
        return {}

    def submit(self, answer: dict[str, Any]) -> dict[str, Any]:
        """Hand a final answer to the twin's challenge server (e.g. Virtual SEM ``/submit``).

        Optional: twins without a scoring server keep this default.
        """
        raise NotImplementedError(f"{self.name} has no submission endpoint")

    def close(self) -> None:
        """Release remote sessions / servers. Optional."""

    def action_spec(self, action: str) -> ActionSpec:
        for spec in self.list_actions():
            if spec.name == action:
                return spec
        raise ActionError(f"unknown action {action!r}; known: {[s.name for s in self.list_actions()]}")
