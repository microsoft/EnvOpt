"""BFCL v4 adapter and native-artifact normalization."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

from ..base import BenchmarkAdapter, EvalCase, EvalResult

_DEFAULT_CATEGORIES = [
    "non_live", "multi_turn", "format_sensitivity", "memory",
]


class BfclAdapter(BenchmarkAdapter):
    name = "bfcl"

    def run_eval(self, server, checkpoint: Path, eval_dir: Path,
                 log_dir: Path, cfg: dict,
                 task_ids: Optional[dict] = None) -> EvalResult:
        from .runner import run_bfcl

        categories = sorted(task_ids) if task_ids is not None else (
            cfg.get("test_categories") or _DEFAULT_CATEGORIES)
        benchmark_cfg = dict(cfg)
        benchmark_cfg.setdefault("tokenizer_path", str(checkpoint))
        summary = run_bfcl(
            server=server,
            output_dir=eval_dir / "bfcl",
            log_dir=log_dir,
            cfg=benchmark_cfg,
            categories=categories,
            case_ids=task_ids,
        )
        return EvalResult(
            metrics=summary.get("metrics", {}),
            totals=summary.get("totals", {}),
            cases=[_to_eval_case(case) for case in summary.get("cases", [])],
            raw=summary,
        )

    def load_or_create_split(self, splits_dir: Path, cfg: dict,
                             seed: int) -> tuple[dict, dict]:
        from .split import (
            expand_categories,
            make_split,
            split_fingerprint,
        )

        root = Path(splits_dir)
        eval_path = root / "bfcl_eval_split.json"
        test_path = root / "bfcl_test_split.json"
        meta_path = root / "bfcl_split_meta.json"
        categories = cfg.get("test_categories") or _DEFAULT_CATEGORIES
        data_root = Path(cfg["data_root"]) if cfg.get("data_root") else None
        identity = {
            "schema_version": 1,
            "seed": int(seed),
            "categories": expand_categories(categories),
            "data_root": str(data_root.resolve()) if data_root else "vendored",
            "dataset_sha256": split_fingerprint(categories, data_root),
        }
        if eval_path.is_file() and test_path.is_file():
            if not meta_path.exists():
                return json.loads(eval_path.read_text()), json.loads(test_path.read_text())
            cached_identity = json.loads(meta_path.read_text())
            if cached_identity == identity:
                return json.loads(eval_path.read_text()), json.loads(test_path.read_text())

        eval_split, test_split = make_split(
            categories, seed=seed, data_root=data_root)
        root.mkdir(parents=True, exist_ok=True)
        eval_path.write_text(json.dumps(eval_split, indent=2))
        test_path.write_text(json.dumps(test_split, indent=2))
        meta_path.write_text(json.dumps(identity, indent=2))
        return eval_split, test_split

    def private_paths(self, cfg: dict) -> list[Path]:
        return [Path(cfg.get("data_root") or (
            Path(os.environ.get("BFCL_HOME", "")) / "bfcl_eval" / "data"))]

    def with_private_paths(self, cfg: dict, paths: list[Path]) -> dict:
        if len(paths) != 1:
            raise ValueError("bfcl requires exactly one staged data directory")
        bound = dict(cfg)
        bound["data_root"] = str(paths[0])
        return bound


def _tools_at(step: list) -> list | None:
    """The tools this step was given, if it recorded them."""
    for message in step or []:
        if isinstance(message, dict) and message.get("role") == "inference_input":
            tools = (message.get("content") or {}).get("tools")
            if isinstance(tools, list):
                return tools
    return None


def _tools_over_time(inference_log) -> list[dict]:
    """The tool list as it stood at each step, recorded where it changed.

    `functions` is the union. One category withholds a function until
    mid-conversation, and a union says it was there all along.
    """
    out: list[dict] = []
    shown: list | None = None
    index = 0
    for turn in inference_log if isinstance(inference_log, list) else []:
        if not isinstance(turn, dict):
            continue
        for key in sorted((k for k in turn if k.startswith("step_")),
                          key=lambda k: int(k.split("_")[1])
                          if k.split("_")[1].isdigit() else 0):
            index += 1
            tools = _tools_at(turn.get(key) or [])
            if tools is not None and tools != shown:
                out.append({"after_messages": index, "tools": tools})
                shown = tools
    return out


def _tool_calls(content) -> list[dict]:
    """BFCL writes an assistant's calls as [{name: "json-args"}, ...]."""
    out = []
    for item in content if isinstance(content, list) else []:
        if isinstance(item, dict):
            out += [{"name": str(k), "arguments": v} for k, v in item.items()]
    return out


def _normalize_messages(inference_log) -> list[dict]:
    """BFCL's native log as the common message shape.

    `state_info` snapshots and the harness's own `inference_input` /
    `handler_log` are not messages and are dropped; what remains is the
    conversation: the turn's query, the assistant's calls, the results.

    The tools are not messages: the chat template takes them beside the
    conversation, so they are recorded beside it too.
    """
    out: list[dict] = []
    for turn in inference_log if isinstance(inference_log, list) else []:
        if not isinstance(turn, dict):
            continue
        steps = sorted((k for k in turn if k.startswith("step_")),
                       key=lambda k: int(k.split("_")[1])
                       if k.split("_")[1].isdigit() else 0)
        for key in ("begin_of_turn_query", *steps):
            for message in (turn.get(key) or []):
                if not isinstance(message, dict):
                    continue
                role = message.get("role")
                if role == "user":
                    out.append({"role": "user", "content": message.get("content")})
                elif role == "assistant":
                    calls = _tool_calls(message.get("content"))
                    out.append({"role": "assistant",
                                "content": "" if calls else message.get("content"),
                                **({"tool_calls": calls} if calls else {})})
                elif role == "tool":
                    out.append({"role": "tool", "content": message.get("content")})
    return out


def _to_eval_case(case: dict) -> EvalCase:
    case_id = str(case.get("id", ""))
    passed = bool(case.get("passed"))
    inference_log = case.get("inference_log") or []
    request = (_render_request(case.get("question") or case.get("expected"))
               or _request_from_inference_log(inference_log))
    functions = case.get("functions") or _functions_from_inference_log(inference_log)
    messages = _normalize_messages(inference_log)
    recording = case.get("agent_recording") or {}
    if recording.get("recording_error"):
        raise ValueError("BFCL agent recording incomplete: " + recording["recording_error"])
    if recording.get("request_count"):
        messages = recording["messages"]
    over_time = _tools_over_time(inference_log)
    tools = None
    if over_time:
        tools, seen = [], set()
        for event in over_time:
            for tool in event["tools"]:
                key = json.dumps(tool, sort_keys=True, ensure_ascii=False)
                if key not in seen:
                    seen.add(key)
                    tools.append(tool)
    if recording.get("request_count"):
        tools = recording["tools"]
    bench_specific = {
        "error": case.get("error"),
        "error_type": case.get("error_type"),
    }
    if recording.get("tool_visibility"):
        bench_specific["tool_visibility"] = recording["tool_visibility"]
    if isinstance(functions, list):
        bench_specific["task_tool_candidates"] = sorted({
            name for function in functions
            if (name := _function_name(function))
        })
    bench_specific["tools_used"] = sorted({
        name for message in messages
        for call in message.get("tool_calls") or []
        if (name := _function_name(call))
    })
    if len(over_time) > 1:
        bench_specific["tools_over_time"] = over_time
    score = case.get("native_score")
    if isinstance(score, dict):
        bench_specific["native_score"] = {
            k: v for k, v in score.items() if k in ("valid", "error")}

    return EvalCase(
        case_id=f"{case.get('category', 'bfcl')}:{case_id}",
        benchmark="bfcl",
        category=str(case.get("category", "")),
        reward=1.0 if passed else 0.0,
        termination=("passed" if passed else
                     str(case.get("error_type", "") or "wrong_output")),
        trajectory=_render_trajectory(case, request=request, functions=functions),
        n_messages=len(messages),
        user_request=request,
        bench_specific=bench_specific,
        passed=passed,
        messages=messages,
        tools=tools,
        stats=case.get("stats") or {},
    )


def _render_request(expected) -> str:
    if isinstance(expected, list):
        turns = []
        for conversation in expected:
            sequence = conversation if isinstance(conversation, list) else [conversation]
            for message in sequence:
                if isinstance(message, dict) and message.get("content"):
                    turns.append(
                        f"{message.get('role', 'user')}: {message['content']}")
        if turns:
            return " | ".join(turns)[:600]
    if isinstance(expected, dict):
        question = expected.get("question") or expected.get("content") or expected
        return _render_request(question) if question is not expected else str(question)[:500]
    return str(expected)[:500] if expected else ""


def _request_from_inference_log(inference_log) -> str:
    if not isinstance(inference_log, list):
        return ""
    turns = []
    for turn in inference_log:
        if not isinstance(turn, dict):
            continue
        query = turn.get("begin_of_turn_query")
        messages = query if isinstance(query, list) else [query] if query else []
        for message in messages:
            if isinstance(message, dict) and message.get("content"):
                turns.append(
                    f"{message.get('role', 'user')}: {message['content']}")
    return " | ".join(turns)[:600]


def _functions_from_inference_log(inference_log) -> list:
    """Collect every tool snapshot/call without assuming a synthetic log role."""
    found: list[dict] = []
    seen: set[str] = set()

    def add(function) -> None:
        if not isinstance(function, dict):
            return
        key = _function_name(function) or json.dumps(
            function, sort_keys=True, ensure_ascii=False, default=str)
        if key not in seen:
            seen.add(key)
            found.append(function)

    def visit(value) -> None:
        if isinstance(value, dict):
            tools = value.get("tools")
            if isinstance(tools, list):
                for function in tools:
                    add(function)
            if value.get("role") == "assistant" and isinstance(value.get("content"), list):
                for call_group in value["content"]:
                    if isinstance(call_group, dict):
                        for name in call_group:
                            add({"name": str(name)})
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    visit(inference_log)
    return found


def _function_name(function) -> str:
    if not isinstance(function, dict):
        return ""
    if function.get("name"):
        return str(function["name"])
    nested = function.get("function")
    return str(nested.get("name", "")) if isinstance(nested, dict) else ""


def _fmt_functions(functions) -> str:
    if not isinstance(functions, list):
        return ""
    return ", ".join(name for function in functions
                     if (name := _function_name(function)))


def _render_trajectory(case: dict, *, request: str = "",
                       functions=None) -> str:
    parts = []
    if request:
        parts.append(f"[request] {request}")
    function_names = _fmt_functions(functions)
    if function_names:
        parts.append(f"[available_tools] {function_names}")
    actual = case.get("actual")
    if actual:
        parts.append(f"[model_output] {str(actual)[:800]}")
    gold = case.get("gold")
    if gold is not None:
        parts.append(f"[gold_answer] {str(gold)[:800]}")
    error = case.get("error")
    if error:
        parts.append(f"[error] {str(error)[:400]}")
    return "\n".join(parts)
