"""Keep an empty policy reply as an official agent error, not an infra retry."""
import hashlib
import inspect
from pathlib import Path
import textwrap

PROTOCOL = 'tau2_empty_policy_error_v1'
ORIGINAL_SHA256 = 'c5ea5676a3b9ff69495cec8002046254d26a5fa5e3ebf417641f960bf7df67bb'


def install_empty_policy_fix():
    from tau2.orchestrator.orchestrator import Orchestrator

    original = Orchestrator.step
    source = inspect.getsource(original)
    if hashlib.sha256(source.encode()).hexdigest() != ORIGINAL_SHA256:
        raise RuntimeError('Unexpected tau2 step source; revalidate empty-policy handling')
    before = '            agent_msg.validate()\n'
    after = '''            # Preserve the real empty reply (including private raw reasoning).
            # Upstream's preliminary validate() raises ValueError before its
            # communication handler can classify this as AGENT_ERROR, causing
            # a whole-task infrastructure retry. Use its existing terminal
            # reason; the unmodified official evaluator determines the reward.
            if not agent_msg.has_content() and not agent_msg.is_tool_call():
                self.trajectory.append(agent_msg)
                self.message = agent_msg
                self.from_role, self.to_role = Role.AGENT, Role.USER
                self.done = True
                self.termination_reason = TerminationReason.AGENT_ERROR
                self.step_count += 1
                self.environment.sync_tools()
                return
            agent_msg.validate()
'''
    if source.count(before) != 1:
        raise RuntimeError('Expected exactly one tau2 agent-message validation')
    namespace = dict(original.__globals__)
    exec(compile(textwrap.dedent(source.replace(before, after)), str(Path(__file__).resolve()), 'exec'), namespace)
    Orchestrator.step = namespace['step']
    return original
