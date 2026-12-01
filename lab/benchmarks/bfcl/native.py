"""Observe actual BFCL chat requests without changing prompts or scoring."""
from __future__ import annotations

from copy import deepcopy
from functools import wraps
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys
import threading


def _plain(value):
    if hasattr(value, "model_dump"):
        return _plain(value.model_dump(exclude_none=True))
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return deepcopy(value)


def main():
    from dataclasses import replace
    from bfcl_eval.constants.model_config import MODEL_CONFIG_MAPPING
    template = MODEL_CONFIG_MAPPING['qwen3-4b-local-sft-think-FC']
    MODEL_CONFIG_MAPPING['qwen3-8b-thinking-FC'] = replace(template,
        model_name='qwen3-8b-thinking-FC', display_name='Qwen3-8B Thinking (FC)',
        url='https://huggingface.co/Qwen/Qwen3-8B')
    MODEL_CONFIG_MAPPING['qwen3-8b-nothinking-FC'] = replace(template,
        model_name='qwen3-8b-nothinking-FC', display_name='Qwen3-8B Non-thinking (FC)',
        url='https://huggingface.co/Qwen/Qwen3-8B')
    policy_request = json.loads(os.environ.get('ENVOPT_BFCL_POLICY_REQUEST', '{}'))
    from bfcl_eval.model_handler.base_handler import BaseHandler
    from openai.resources.chat.completions import Completions
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from trajectory import from_requests
    context = threading.local()
    original_inference = BaseHandler.inference
    original_create = Completions.create

    @wraps(original_create)
    def create(self, *args, **kwargs):
        if policy_request:
            kwargs.update(deepcopy(policy_request))
        record = getattr(context, "record", None)
        event = None
        if record is not None and "messages" in kwargs:
            event = {"messages": _plain(kwargs["messages"]), "tools": _plain(kwargs.get("tools", []))}
            if policy_request:
                raw_event = {'input_message_count': len(event['messages']),
                             'parameters': {k: _plain(v) for k, v in kwargs.items()
                                            if k in ('model', 'temperature', 'top_p', 'max_tokens', 'extra_body', 'tool_choice')},
                             'input_sha256': hashlib.sha256(json.dumps(event, sort_keys=True).encode()).hexdigest()}
                record.setdefault('private_requests', []).append(raw_event)
            try:
                record["messages"] = from_requests([{"messages": record["messages"]}, event])
                positions = []
                for schema in event["tools"]:
                    if schema not in record["tools"]:
                        record["tools"].append(schema)
                    positions.append(record["tools"].index(schema))
                if not record["tool_visibility"] or record["tool_visibility"][-1]["tool_indices"] != positions:
                    record["tool_visibility"].append({"before_message": len(event["messages"]), "tool_indices": positions})
                record["request_count"] += 1
            except (ValueError, TypeError, KeyError) as error:
                record["recording_error"] = f"{type(error).__name__}: {error}"
        response = original_create(self, *args, **kwargs)
        if event is not None and hasattr(response, "choices") and response.choices:
            try:
                event["response"] = _plain(response.choices[0].message)
                if policy_request:
                    raw_event['response'] = event['response']
                    raw_event['usage'] = _plain(getattr(response, 'usage', None))
                record["messages"] = from_requests([{"messages": record["messages"]}, event])
            except (ValueError, TypeError, KeyError) as error:
                record["recording_error"] = f"{type(error).__name__}: {error}"
        return response

    @wraps(original_inference)
    def inference(self, test_entry, *args, **kwargs):
        context.record = {"messages": [], "tools": [], "tool_visibility": [], "request_count": 0,
                          **({'policy_request': policy_request} if policy_request else {})}
        try:
            return original_inference(self, test_entry, *args, **kwargs)
        finally:
            root = Path(os.environ["BFCL_PROJECT_ROOT"]) / "agent_inputs"
            root.mkdir(parents=True, exist_ok=True)
            identity = str(test_entry["id"])
            path = root / (hashlib.sha256(identity.encode()).hexdigest() + ".json")
            path.write_text(json.dumps({"id": identity, **context.record}, ensure_ascii=False))
            del context.record

    BaseHandler.inference = inference
    Completions.create = create
    runpy.run_module("bfcl_eval", run_name="__main__")


if __name__ == "__main__":
    main()
