"""Versioned unknown-tool replay repair; no change to task success criteria."""
import hashlib
import inspect
from pathlib import Path
import textwrap

PROTOCOL = "tau2_unknown_tool_replay_v1"
ORIGINAL_SHA256 = "19d835161cf22745068e5b1787f4cda632858215603b590ce02b5320303bf647"


def install_replay_fix():
    from tau2.environment.environment import Environment

    original = Environment.set_state
    source = inspect.getsource(original)
    if hashlib.sha256(source.encode()).hexdigest() != ORIGINAL_SHA256:
        raise RuntimeError("Unexpected tau2 replay source; revalidate before running")
    before = '''            if not self._has_tool(tool_call.name):
                raise ValueError(
                    f"Unknown tool '{tool_call.name}' encountered during replay. "
                    "The tool does not exist in the current environment."
                )
'''
    after = '''            if not self._has_tool(tool_call.name):
                # Upstream treats an unknown call as the live environment's
                # no-op. Also require its recorded error to match exactly.
                response = self.get_response(tool_call)
                if not (response.error and expected_response.error
                        and response.content == expected_response.content
                        and response.requestor == expected_response.requestor):
                    raise ValueError("Unknown-tool replay lacks a matching error response")
                continue
'''
    if source.count(before) != 1:
        raise RuntimeError("Expected exactly one unknown-tool replay guard")
    namespace = dict(original.__globals__)
    exec(compile(textwrap.dedent(source.replace(before, after)),
                 str(Path(__file__).resolve()), "exec"), namespace)
    Environment.set_state = namespace["set_state"]
    return original
