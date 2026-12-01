"""A complete, reusable environment; no mandatory business World or Scene stack.

Generated modules are loaded only inside an experiment sandbox.
This interface is a consistency boundary, not a Python security sandbox.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
import re
import sys
import threading

import jsonschema

from .core import Result, Say, Done, call_record
from .scoring import Score, as_score
from .rubric import Rubric, PLANNED
from .outcome_rubric import PROTOCOL as OUTCOME, validate_plan, validate_contract
from .lifecycle import END_DIALOGUE, END_TOOL, EXPLICIT, USER_PROTOCOLS, end_tool
from .final_verifier import PROTOCOL as BINARY, FinalJudge, validate_plan as validate_final_plan, verdict

_IMPORT_LOCK = threading.RLock()


def fingerprint(value) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


class EnvironmentDefect(RuntimeError):
    """Implementation/verification error; never reinterpret as student reward 0."""


def scripted_reply(value):
    """Text and lifecycle are distinct; support legacy str/None without markers."""
    if isinstance(value, Done):
        if not isinstance(value.text, str) or (value.text and not value.text.strip()):
            raise EnvironmentDefect('Done final message must be text; omit it only when no report is needed')
        return None
    if value is None:
        return None
    text = value.text if isinstance(value, Say) else value
    if not isinstance(text, str) or not text.strip():
        raise EnvironmentDefect('next_user must return Say/text to continue or Done/None to end')
    return text


def checked_user_context(episode, messages):
    """Use the same user interface contract at construction and during rollout."""
    context = episode.user_context(messages)
    if context is not None and (not isinstance(context, dict) or not isinstance(context.get("instructions"), str)):
        raise EnvironmentDefect("Model-backed user_context needs instructions (text) and optional facts (JSON data); for scripted next_user replies, leave user=None")
    if context is not None and set(context) - {"instructions", "facts"}:
        unexpected = sorted(map(str, set(context) - {"instructions", "facts"}))
        raise EnvironmentDefect(f"Unsupported user_context fields: {unexpected}; only instructions and facts are delivered to the model user. Put private information in facts rather than an unconsumed field.")
    if context is not None:
        try:
            json.dumps(context, allow_nan=False)
        except (TypeError, ValueError) as error:
            raise EnvironmentDefect('user_context must contain finite JSON data') from error
    return context


def user_prompt(context, request, protocol='legacy'):
    """The same user-visible input for real episodes and CPU contract checks."""
    if protocol not in USER_PROTOCOLS:
        raise ValueError('Unknown user lifecycle protocol')
    return (context['instructions'] + '\nYour opening request: ' + request +
            '\nPrivate facts: ' + json.dumps(context.get('facts', {}), ensure_ascii=False, allow_nan=False) +
            '\nThe assistant cannot see your tool calls/results. Report actual observations in your own words. ' +
            (f'Use {END_DIALOGUE} with a final public message to end, including any requested observation/report in that message. Ordinary text continues. Do not end when giving consent, missing information or a new request. You may end when done, declining, or genuinely unable to continue; do not repeat an unchanged request indefinitely. Do not invent tool effects or perform unsolicited repairs.'
             if protocol == EXPLICIT else
             f'Use {END_DIALOGUE} to end; ordinary text always continues. Do not end when giving consent, missing information or a new request. Use only your own offered tools and report their actual observations; do not invent effects or perform unsolicited repairs.'
             if protocol == 'tool_v1' else
             'When the conversation is complete, emit exactly <done>. Do not invent tool effects.'))


def user_tools(episode, protocol='legacy'):
    tools = episode.tools('user')
    if protocol in ('tool_v1', EXPLICIT):
        if any(t['function']['name'] == END_DIALOGUE for t in tools):
            raise EnvironmentDefect('Environment shadows the framework lifecycle tool')
        tools = tools + [end_tool() if protocol == EXPLICIT else deepcopy(END_TOOL)]
    elif protocol != 'legacy':
        raise ValueError('Unknown user lifecycle protocol')
    return tools


def agent_tools(episode, protocol='legacy'):
    if protocol not in USER_PROTOCOLS:
        raise ValueError('Unknown episode lifecycle protocol')
    tools = episode.tools('agent')
    if protocol == EXPLICIT:
        if any(t['function']['name'] == END_DIALOGUE for t in tools):
            raise EnvironmentDefect('Environment shadows the framework lifecycle tool')
        tools = tools + [end_tool()]
    return tools


def agent_prompt(episode, protocol='legacy'):
    if protocol == EXPLICIT:
        return (episode.instructions + f'\nTo end the entire episode, call {END_DIALOGUE} alone with your '
                'final public message. You may finish or state that you cannot continue; stopping does not '
                'establish success. Ordinary text is a question or continuation, not an episode stop. '
                'Complete intended follow-ups before finishing. Do not repeat completion claims indefinitely.')
    return episode.instructions


def initial_signature(episode, task) -> str:
    before = fingerprint(episode.snapshot())
    messages = [{"role": "system", "content": episode.instructions}, {"role": "user", "content": task.request}]
    value = {"state": episode.snapshot(), "instructions": episode.instructions,
             "agent_tools": episode.tools("agent"), "user_tools": episode.tools("user"),
             "user_context": checked_user_context(episode, messages)}
    if before != fingerprint(episode.snapshot()):
        raise EnvironmentDefect("Observing initial capabilities or user context mutated state")
    return fingerprint(value)


def tool(description: str, parameters: dict, *, actor: str = "agent"):
    """Declare schema and executable method together; argument names must agree."""
    if actor not in ("agent", "user"):
        raise ValueError("Tool actor must be agent or user")
    schema = {**deepcopy(parameters), "type": "object", "additionalProperties": False}
    jsonschema.Draft202012Validator.check_schema(schema)

    def decorate(function):
        signature = inspect.signature(function)
        params = {name: p for name, p in signature.parameters.items() if name != "self"}
        if any(p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD, p.POSITIONAL_ONLY) for p in params.values()):
            raise ValueError("Tools need explicit named arguments")
        if set(params) != set(schema.get("properties", {})):
            raise ValueError(f"{function.__name__}: tool schema and implementation arguments differ")
        required = {name for name, p in params.items() if p.default is p.empty}
        if required != set(schema.get("required", [])):
            raise ValueError(f"{function.__name__}: required arguments disagree with implementation")
        function._envopt_tool = {"actor": actor, "schema": {"type": "function", "function": {
            "name": function.__name__, "description": description, "parameters": schema}}}
        return function
    return decorate


@dataclass(frozen=True)
class Task:
    id: str
    environment: dict
    request: str
    payload: dict
    initial_state_hash: str
    sampling: dict = field(default_factory=dict)

    def written(self) -> dict:
        return {"format": "envopt.task.v3", "id": self.id, "environment": deepcopy(self.environment),
                "request": self.request, "payload": deepcopy(self.payload),
                "initial_state_hash": self.initial_state_hash, "sampling": deepcopy(self.sampling)}

    @classmethod
    def read(cls, value: dict):
        if value.get("format") != "envopt.task.v3":
            raise ValueError("Not a complete-environment Task")
        for key in ("id", "request", "initial_state_hash"):
            if not isinstance(value.get(key), str) or not value[key]:
                raise ValueError(f"Task needs {key}")
        reference = value.get("environment")
        if not isinstance(reference, dict) or not re.fullmatch(r"[a-zA-Z0-9_-]+", reference.get("id", "")):
            raise ValueError("Environment must name a run-local bank entry")
        if not re.fullmatch(r"[0-9a-f]{64}", reference.get("sha256", "")):
            raise ValueError("Environment reference needs its frozen bank digest")
        if not isinstance(value.get("payload"), dict) or not re.fullmatch(r"[0-9a-f]{64}", value["initial_state_hash"]):
            raise ValueError("Task needs JSON payload and initial state fingerprint")
        if value.get('sampling', {}).get('scoring_mode') in (PLANNED, OUTCOME):
            validate_plan(value['sampling'].get('rubric'), value['sampling']['scoring_mode'])
        if value.get('sampling', {}).get('scoring_mode') == BINARY:
            validate_final_plan(value['sampling'].get('verification'))
            if 'rubric' in value['sampling']:
                raise ValueError('Final binary Tasks have no rubric/components/weights/dependencies')
        fingerprint(value)  # require portable finite JSON
        return cls(value["id"], deepcopy(reference), value["request"],
                   deepcopy(value["payload"]), value["initial_state_hash"], deepcopy(value.get("sampling", {})))


class Episode:
    """Independent mutable state for one rollout; tool/user calls share this state.

    Override availability for dynamic tools, next_user for scripted multi-turn
    instructions, or user_context for a model-backed user's private instructions.
    All model calls and evidence recording belong to the external message loop.
    """
    def __init__(self, state: dict, *, instructions: str = "", user: dict | None = None):
        self.state = deepcopy(state)
        self.instructions = instructions
        self.user = deepcopy(user)
        self.calls = []

    def available(self, name: str, actor: str) -> bool:
        return True

    def tools(self, actor="agent") -> list[dict]:
        declared = {}
        for klass in reversed(type(self).__mro__):
            for name, function in vars(klass).items():
                declared.pop(name, None)
                meta = getattr(function, "_envopt_tool", None)
                if meta and meta["actor"] == actor and self.available(name, actor):
                    declared[name] = deepcopy(meta["schema"])
        return list(declared.values())

    def execute(self, actor: str, name: str, arguments: dict) -> Result:
        if actor not in ("agent", "user"):
            raise EnvironmentDefect("Unknown tool actor")
        offered = {entry["function"]["name"]: entry["function"] for entry in self.tools(actor)}
        if name not in offered:
            result = Result(False, error=f"Tool {name!r} is not available to {actor}")
        else:
            try:
                jsonschema.validate(arguments, offered[name]["parameters"])
            except jsonschema.ValidationError as error:
                result = Result(False, error=f"Invalid tool arguments: {error.message}")
            else:
                before = deepcopy(self.state)
                try:
                    value = getattr(self, name)(**deepcopy(arguments))
                    result = value if isinstance(value, Result) else Result(True, value=value)
                    if type(result.ok) is not bool:
                        raise ValueError("Tool outcome ok must be boolean")
                    fingerprint(self.state)
                    fingerprint(result.value)
                    if not result.ok:
                        self.state = before
                except Exception as error:
                    self.state = before
                    raise EnvironmentDefect(f"{name}: {type(error).__name__}: {error}") from error
        self.calls.append(call_record(name, arguments, result.ok, result.error, actor, result=deepcopy(result.value)))
        return result

    def next_user(self, messages: list[dict]) -> str | None | Say | Done:
        """Return Say(text) for information/consent, Done() for actual ending.

        Legacy strings/None have the same semantics. End markers inside text
        are never lifecycle control. A confirmation is not completion.
        """
        return None

    def user_context(self, messages: list[dict]) -> dict | None:
        """Return {instructions: text, facts: JSON data}, or None for scripted replies.

        Only these two fields are consumed by the model-user runtime. Private
        customer knowledge belongs in facts, not in additional context fields.
        """
        return deepcopy(self.user)

    def snapshot(self) -> dict:
        return deepcopy(self.state)

    def close(self) -> None:
        pass


class Environment:
    """An author implements task sampling, episode construction and verification."""
    def make_task(self, seed: int, parameters: dict) -> dict:
        """Return {request, payload}; no model calls during subsequent reset."""
        raise NotImplementedError

    def start(self, task: Task) -> Episode:
        raise NotImplementedError

    def check(self, task: Task, state: dict, trace: dict) -> bool | Score | Rubric | FinalJudge:
        raise NotImplementedError

    def validate(self, reference: dict) -> None:
        """Paired tool/state assertions, once per environment version, not a solver.

        Exercise changed behavior and expected rejection through Episode.execute.
        Do not implement a teacher trajectory or call any model here.
        """
        raise NotImplementedError("Provide executable checks of this environment's tool behavior")

    def validate_interaction(self, probe) -> None:
        """Exercise a public-information completion and counterexample on this Task.

        Use only probe.observe/call/say/expect/fresh. No task payload, state edits
        or model calls. Required only by the target-distribution protocol.
        """
        raise NotImplementedError('Provide focused interaction checks through the supplied probe')

    def sample(self, identity: str, reference: dict, seed: int, parameters: dict) -> Task:
        value = self.make_task(seed, deepcopy(parameters))
        if not isinstance(value, dict) or not isinstance(value.get("request"), str) or not value["request"].strip() or not isinstance(value.get("payload"), dict):
            raise EnvironmentDefect("make_task must return a nonempty request and JSON payload")
        if fingerprint(value) != fingerprint(self.make_task(seed, deepcopy(parameters))):
            raise EnvironmentDefect("Task sampling is not deterministic for its seed and parameters")
        provisional = Task(identity, deepcopy(reference), value["request"], deepcopy(value["payload"]), "",
                           {"seed": seed, "parameters": deepcopy(parameters)})
        episode = self.start(deepcopy(provisional))
        try:
            state_hash = initial_signature(episode, provisional)
        finally:
            episode.close()
        return Task.read({**provisional.written(), "initial_state_hash": state_hash})

    def reset(self, task: Task) -> Episode:
        episode = self.start(deepcopy(task))
        if initial_signature(episode, task) != task.initial_state_hash:
            episode.close()
            raise EnvironmentDefect("Task reconstruction changed its initial state")
        return episode

    def assess(self, task: Task, episode: Episode, trace: dict) -> Score | Rubric | FinalJudge:
        state, evidence = episode.snapshot(), deepcopy(trace)
        task_copy = deepcopy(task)
        try:
            value = self.check(task_copy, state, evidence)
            if task.sampling.get('scoring_mode') == BINARY:
                contract = validate_final_plan(task.sampling['verification'])
                if contract['method'] == 'programmatic':
                    result = verdict(value)
                else:
                    if type(value) is not FinalJudge:
                        raise TypeError('LLM final verification requires FinalJudge(facts=...), never Score/Rubric or regex replacement')
                    result = value.bind(task, state, evidence)
            else:
                result = value if isinstance(value, Rubric) else as_score(value)
        except Exception as error:
            raise EnvironmentDefect(f"Verifier: {type(error).__name__}: {error}") from error
        grading = evidence.pop("grading", [])
        original_trace = deepcopy(trace)
        original_trace.pop("grading", None)
        if fingerprint([state, task_copy.written()]) != fingerprint([episode.snapshot(), task.written()]) or evidence != original_trace:
            raise EnvironmentDefect("Verifier mutated state, task or execution evidence")
        trace["grading"] = grading
        validate_contract(task, result)
        return result

    def score(self, task: Task, episode: Episode, trace: dict, *, judge=None) -> Score:
        result = self.assess(task, episode, trace)
        if task.sampling.get("scoring_mode") == "programmatic" and isinstance(result, Rubric):
            raise EnvironmentDefect("Programmatic-only Task returned a semantic Rubric; no judge was called")
        return result.resolve(judge, trace) if isinstance(result, (Rubric, FinalJudge)) else result


def bank_hash(directory: Path) -> str:
    records = []
    for path in sorted(Path(directory).rglob("*")):
        if path.is_symlink():
            raise ValueError("Environment banks cannot contain symlinks")
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc":
            records.append([path.relative_to(directory).as_posix(), hashlib.sha256(path.read_bytes()).hexdigest()])
    return fingerprint(records)


def load(directory: Path, reference: dict) -> Environment:
    """Execute only in the sandbox, never on the controller host."""
    directory = Path(directory).resolve()
    name = reference.get("id", "")
    digest = reference.get('sha256', '')
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", name) or not re.fullmatch(r'[0-9a-f]{64}', digest):
        raise ValueError("Unknown or changed environment bank")
    if bank_hash(directory) != digest:
        versions = directory.parent / 'versions'
        frozen = versions / digest
        if (directory.name != 'bank' or versions.is_symlink() or frozen.is_symlink()
                or not frozen.is_dir() or not frozen.resolve().is_relative_to(directory.parent)
                or bank_hash(frozen) != digest):
            raise ValueError('Unknown or changed environment bank')
        directory = frozen.resolve()
    path = directory / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"envopt_generated_{reference['sha256']}_{name}", path)
    if spec is None or spec.loader is None:
        raise ValueError("Environment module is unavailable")
    with _IMPORT_LOCK:
        module = sys.modules.get(spec.name)
        if module is not None and Path(module.__file__).resolve() != path:
            raise ValueError("Environment module is already loaded from another bank")
        if module is None:
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = module
            try:
                spec.loader.exec_module(module)
            except BaseException:
                sys.modules.pop(spec.name, None)
                raise
    environment = module.build()
    if not isinstance(environment, Environment):
        raise ValueError("Module build() must return Environment")
    return environment
