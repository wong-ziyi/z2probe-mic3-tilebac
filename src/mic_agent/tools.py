"""One validated tool vocabulary for direct, Anthropic and future MCP use.

Two classes share the vocabulary:

* ``PolicyTools`` is what a policy is handed. It holds only the action declarations (plain data); it has no
  instrument, no connection to the evaluator and no way to act. Policies return decisions; the episode runner
  executes them (see ``mic_agent.evaluator``).
* ``ToolRegistry`` adds validation and dispatch against a real ``Instrument``. It is used inside the evaluator
  process and in unit tests, never handed to a policy by ``run_episode``.
"""
from copy import deepcopy
from dataclasses import dataclass
import json
import math
from jsonschema import validate, ValidationError
from .instrument import ActionError, ActionSpec, Observation, Instrument
from .log import json_default

FINISH = ActionSpec('finish', 'End this episode.', {'type': 'object', 'properties': {'summary': {'type': 'string'}},
                                                    'required': ['summary']}, mutates=False)


@dataclass
class ToolResult:
    ok: bool
    observation: Observation | None = None
    error: str | None = None
    finished: bool = False


def _tool_schema(spec: ActionSpec) -> dict:
    schema = deepcopy(spec.parameters)
    schema.setdefault('properties', {})['justification'] = {
        'type': 'string',
        'description': 'Physical reasoning for this step: what you expect to change in the observation and why'}
    schema['required'] = list(dict.fromkeys(schema.get('required', []) + ['justification']))
    schema['additionalProperties'] = False
    return dict(name=spec.name, description=spec.description + '\nPhysics: ' + spec.physics, input_schema=schema)


def _finite(value) -> bool:
    if isinstance(value, dict):
        return all(_finite(v) for v in value.values())
    if isinstance(value, list):
        return all(_finite(v) for v in value)
    return not isinstance(value, float) or math.isfinite(value)


class PolicyTools:
    """Read-only action vocabulary for a policy: declarations and rendering, nothing that acts."""

    def __init__(self, actions: list[ActionSpec], extra_tools: list[ActionSpec] | None = None) -> None:
        self._actions = tuple(actions)
        self.specs = list(actions) + list(extra_tools or []) + [FINISH]

    def list_actions(self) -> list[ActionSpec]:
        """Instrument actions (without ``finish``), as ``Instrument.list_actions`` would return them."""
        return list(self._actions)

    def anthropic_tools(self) -> list[dict]:
        return [_tool_schema(s) for s in self.specs]

    def mcp_tools(self) -> list[dict]:
        return [dict(name=t['name'], description=t['description'], inputSchema=t['input_schema'])
                for t in self.anthropic_tools()]

    def validate_call(self, name: str, arguments: dict) -> dict:
        """Validate a tool call and return the instrument parameters (justification removed)."""
        tool = next((t for t in self.anthropic_tools() if t['name'] == name), None)
        if tool is None:
            raise ActionError(f'unknown action {name!r}')
        validate(arguments, tool['input_schema'])
        if not _finite(arguments):
            raise ActionError('numeric arguments must be finite')
        params = dict(arguments)
        params.pop('justification')
        return params

    def render_observation_text(self, obs: Observation) -> str:
        """Summary plus the agent-visible controllable state the evaluator attached to the observation."""
        return json.dumps({'summary': obs.summary, 'state': obs.info.get('state', {})},
                          default=json_default, separators=(',', ':'))


class ToolRegistry(PolicyTools):
    """Validation + dispatch against an instrument (evaluator side and unit tests only)."""

    def __init__(self, instrument: Instrument, logger=None, extra_tools: list[ActionSpec] | None = None) -> None:
        super().__init__(instrument.list_actions(), extra_tools)
        self.instrument = instrument

    def call(self, name: str, arguments: dict) -> ToolResult:
        try:
            params = self.validate_call(name, arguments)
            if name == 'finish':
                return ToolResult(True, finished=True)
            return ToolResult(True, self.instrument.act(name, **params))
        except (ActionError, ValidationError, TypeError, ValueError) as exc:
            return ToolResult(False, error=str(exc))

    def render_observation_text(self, obs: Observation) -> str:
        return json.dumps({'summary': obs.summary, 'state': self.instrument.state()}, default=json_default,
                          separators=(',', ':'))
