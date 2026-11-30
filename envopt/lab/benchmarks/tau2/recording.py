"""Capture the initialized agent's actual public instructions and tool schemas."""
from __future__ import annotations

import json
from functools import wraps
from pathlib import Path
import threading
import uuid


def install(root: Path):
    from tau2.agent.llm_agent import LLMAgent
    original = LLMAgent.get_init_state
    lock = threading.Lock()

    @wraps(original)
    def observed(self, *args, **kwargs):
        state = original(self, *args, **kwargs)
        records = {"tool_schemas.json": [tool.openai_schema for tool in self.tools],
                   "agent_system_messages.json": [{"role": m.role, "content": m.content} for m in state.system_messages]}
        with lock:
            for name, value in records.items():
                path = root / name
                if path.exists() and json.loads(path.read_text()) != value:
                    raise ValueError("Agent public setup differs within one domain; needs per-task recording")
                if not path.exists():
                    temporary = path.with_name("." + name + "." + uuid.uuid4().hex)
                    temporary.write_text(json.dumps(value, ensure_ascii=False))
                    temporary.replace(path)
        return state

    LLMAgent.get_init_state = observed
