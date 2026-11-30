"""Slime custom-generate function for online EnvOpt rollouts.

Configure Slime with::

    --prompt-data /path/to/tasks.jsonl
    --input-key id
    --metadata-key spec
    --custom-generate-function-path lab.rl.generate.generate

The OpenAI adapter supplied by Slime captures each policy turn directly from
SGLang.  EnvOpt continues to own the interaction loop, tools, user simulator,
and verifier.  The resulting mask trains only policy-generated tokens; later
user/tool observations enter the next prompt and therefore carry mask 0.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import secrets
import threading
import traceback
from pathlib import Path

from .tasks import TaskSpecError, load_task, run_module
from .messages import assistant_message
from .execution import EpisodePool, EpisodeCleanupError
from evolution import api

log = logging.getLogger(__name__)
_STATE = None
_STATE_LOCK = threading.Lock()


def _install_iterative_message_leaves(node_type) -> bool:
    """Avoid Slime's recursive trajectory export on long routing trees.

    Install only against the known implementation, keeping its left-to-right,
    lazy traversal and live child iterators. Unknown dependency code must be
    reviewed rather than silently replaced. Keep this in the staged plugin so
    an existing controller also ships the fix on its next training job.
    """
    import ast
    import inspect
    import textwrap

    original = node_type.leaves
    if getattr(original, '_envopt_iterative_leaves_v1', False):
        return False
    expected = ast.parse('''def leaves(self):
    if not self.children:
        yield self
        return
    for c in self.children:
        yield from c.leaves()
''').body[0]
    try:
        actual = ast.parse(textwrap.dedent(inspect.getsource(original))).body[0]
        compatible = (isinstance(actual, ast.FunctionDef)
                      and actual.name == expected.name
                      and ast.dump(actual.args) == ast.dump(expected.args)
                      and not actual.decorator_list
                      and [ast.dump(node) for node in actual.body]
                      == [ast.dump(node) for node in expected.body])
    except (OSError, TypeError, SyntaxError, IndexError) as error:
        raise RuntimeError('Cannot verify Slime MessageNode.leaves compatibility') from error
    if not compatible:
        raise RuntimeError('Unrecognized Slime MessageNode.leaves implementation')

    def leaves(self):
        stack = [iter((self,))]
        while stack:
            try:
                node = next(stack[-1])
            except StopIteration:
                stack.pop()
                continue
            if not node.children:
                yield node
            else:
                stack.append(iter(node.children))

    leaves._envopt_iterative_leaves_v1 = True
    node_type.leaves = leaves
    log.info('Installed guarded iterative Slime MessageNode.leaves traversal')
    return True


class _AdapterState:
    def __init__(self, args) -> None:
        from slime.agent.adapters import OpenAIAdapter
        from slime.agent.aiohttp_threaded import run_app_in_thread
        from slime.agent.trajectory import MessageNode
        from slime.utils.processing_utils import load_tokenizer

        _install_iterative_message_leaves(MessageNode)
        tokenizer = load_tokenizer(args.hf_checkpoint, trust_remote_code=True)
        thinking = os.environ.get('ENVOPT_RL_ENABLE_THINKING')
        if thinking is not None:
            from functools import partial
            if thinking not in ('0', '1'):
                raise ValueError('Explicit policy thinking switch must be 0 or 1')
            tokenizer.apply_chat_template = partial(tokenizer.apply_chat_template, enable_thinking=thinking == '1')
        sglang_url = f"http://{args.sglang_router_ip}:{args.sglang_router_port}"
        self.turns = {}
        self.reasoning_parser = getattr(args, 'sglang_reasoning_parser', None)
        history_mode = os.environ.get('ENVOPT_RL_REASONING_HISTORY', 'preserve')
        if history_mode not in ('omit', 'preserve'):
            raise ValueError('Unsupported policy reasoning-history mode')

        class EpisodeAdapter(OpenAIAdapter):
            def _build_reply(self, parsed, raw_finish, translated, tools_schema):
                from slime.agent.adapters.common import Reply, manager_finish_reason
                message = assistant_message(parsed, eos_token=self.tokenizer.eos_token)
                if history_mode == 'omit':
                    message.pop('reasoning_content', None)
                echoed, _ = self._translate({"messages": [message]})
                budget_end = (raw_finish == 'length' and
                              os.environ.get('ENVOPT_RL_OUTPUT_BUDGET_PROTOCOL') in ('unfinished_zero_v1', 'cutoff_zero_v1'))
                finish = 'length' if budget_end else "tool_calls" if parsed.tool_uses else "length" if raw_finish == "length" else "stop"
                return Reply(manager_message=echoed[0],
                             finish_reason=manager_finish_reason(parsed.tool_uses, raw_finish),
                             wire=(message, finish))

        self.adapter = EpisodeAdapter(
            tokenizer=tokenizer,
            sglang_url=sglang_url,
            tool_parser=getattr(args, "sglang_tool_call_parser", None) or None,
            reasoning_parser=getattr(args, "sglang_reasoning_parser", None) or None,
            max_turns_per_sid=int(os.environ.get("ENVOPT_RL_MAX_POLICY_TURNS", "0")) or None,
            fork_threshold_tokens=0,
            debug_callback=self._capture,
        )
        self.max_context = int(getattr(args, "rollout_max_context_len", 0) or 0)
        self.pool = EpisodePool(int(os.environ.get('ENVOPT_RL_EPISODE_CONCURRENCY', '64')))
        self.app = run_app_in_thread(
            self.adapter.app,
            host="127.0.0.1",
            port=int(os.environ.get("ENVOPT_RL_ADAPTER_PORT", "0")),
            thread_name="envopt-slime-openai-adapter",
            runner_kwargs={"handler_cancellation": True},
        )
        self.url = f"http://127.0.0.1:{self.app.port}/v1"

    def _capture(self, sid, messages, tools, reply, turn):
        reasoning_present = False
        if self.reasoning_parser:
            from slime.agent.parsing import parse_model_output
            parsed = parse_model_output(self.adapter.tokenizer.decode(turn.output_ids),
                tools_schema=None, tool_parser_name=None, reasoning_parser_name=self.reasoning_parser)
            reasoning_present = bool(parsed.reasoning)
        self.turns.setdefault(sid, []).append({
            "tokens": list(turn.output_ids), "log_probs": list(turn.output_log_probs),
            "tool_calls": len((reply or {}).get("tool_calls") or []),
            "message": reply,
            "reasoning_present": reasoning_present,
        })


def verify_capture(turns: list[dict], samples: list) -> dict:
    """For EnvOpt's serial episode, every actual policy token trains exactly once."""
    expected_tokens = [token for turn in turns for token in turn["tokens"]]
    expected_probs = [prob for turn in turns for prob in turn["log_probs"]]
    tokens, probs = [], []
    for sample in samples:
        response = sample.tokens[len(sample.tokens) - sample.response_length:]
        for token, prob, mask in zip(response, sample.rollout_log_probs, sample.loss_mask, strict=True):
            if mask:
                tokens.append(token)
                probs.append(prob)
    return {"protocol": "lossless_policy_turns_v1", "turns": len(turns),
            "reasoning_turns": sum(bool(turn.get('reasoning_present') or (turn.get('message') or {}).get('reasoning_content')) for turn in turns),
            "tool_calls": sum(turn["tool_calls"] for turn in turns),
            "captured_tokens": len(expected_tokens), "trained_tokens": len(tokens),
            "exact_match": bool(turns) and tokens == expected_tokens and probs == expected_probs}


def _state(args) -> _AdapterState:
    global _STATE
    if _STATE is None:
        with _STATE_LOCK:
            if _STATE is None:
                _STATE = _AdapterState(args)
    return _STATE


def _abort(sample, reason: str):
    """Remove infrastructure/environment failures from the policy objective."""
    from slime.utils.types import Sample

    sample.tokens = [0, 0]
    sample.response = ""
    sample.response_length = 1
    sample.loss_mask = [0]
    sample.rollout_log_probs = [0.0]
    sample.reward = 0.0
    if sample.rollout_id is None:
        sample.rollout_id = sample.index
    sample.remove_sample = True
    sample.status = Sample.Status.ABORTED
    sample.metadata = {**(sample.metadata or {}), "abort_reason": reason}
    return [sample]


def _run_episode(run_root: Path, spec: dict, adapter_url: str, sid: str,
                 sampling_params: dict, request_scope=None):
    """Synchronous EnvOpt episode, run in a worker thread."""
    loaded_without_voice = load_task(spec, run_root=run_root)
    Config = run_module(run_root, "config").Config
    LLM = run_module(run_root, "llm").LLM
    if loaded_without_voice.environment is not None:
        cfg_path = run_root / "out" / "config.json"
        cfg = Config.load(cfg_path if cfg_path.is_file() else None)
        if sampling_params.get("temperature") is not None:
            cfg = cfg.merge(temperature=float(sampling_params["temperature"]))
        agent = LLM("slime-policy", cfg.merge(timeout=float(os.environ.get("ENVOPT_RL_EPISODE_TIMEOUT_SEC", "3600")), tries=1), adapter_url, sid,
                    request_options=json.loads(os.environ.get('ENVOPT_RL_POLICY_REQUEST_OPTIONS', '{}')),
                    request_scope=request_scope)
        user_url = os.environ.get("ENVOPT_RL_USER_BASE_URL", "")
        user = judge = None
        if user_url:
            user = api.API(None, api.APIConfig(
                model=os.environ.get("ENVOPT_RL_USER_MODEL", cfg.user_model),
                reasoning=os.environ.get("ENVOPT_RL_USER_REASONING_EFFORT", cfg.user_reasoning),
                temperature=float(os.environ.get("ENVOPT_RL_USER_TEMPERATURE", str(cfg.user_temperature))),
                base_url=user_url), api_key=os.environ.get("ENVOPT_RL_USER_API_KEY", ""), request_scope=request_scope)
            judge = api.API(None, api.APIConfig(model=cfg.judge_model,
                reasoning=cfg.judge_reasoning, temperature=cfg.judge_temperature,
                base_url=user_url), api_key=os.environ.get("ENVOPT_RL_USER_API_KEY", ""),
                request_scope=request_scope.grading if getattr(request_scope, 'budgeted', False) else request_scope)
        return run_module(run_root, "episode").rollout(
            loaded_without_voice.environment, loaded_without_voice.task, agent, cfg, user=user, judge=judge,
            **({'interaction_scope': request_scope} if getattr(request_scope, 'budgeted', False) else {}))
    rollout = run_module(run_root, "rollout").rollout
    if getattr(request_scope, 'budgeted', False):
        raise TaskSpecError('Completed-turn budget requires a v3 environment episode')
    scene_module = run_module(run_root, "scene")
    build, load_bank = scene_module.build, scene_module.load_bank

    cfg_path = run_root / "out" / "config.json"
    cfg = Config.load(cfg_path if cfg_path.is_file() else None)
    user_model = os.environ.get("ENVOPT_RL_USER_MODEL", cfg.user_model or cfg.model)
    user_url = os.environ.get("ENVOPT_RL_USER_BASE_URL", "")
    user_key = os.environ.get("ENVOPT_RL_USER_API_KEY", "")
    if loaded_without_voice.scene.has_user and not user_url:
        raise TaskSpecError(
            "interactive RL scene requires ENVOPT_RL_USER_BASE_URL reachable "
            "from the Ray worker")
    voice = None
    if loaded_without_voice.scene.has_user:
        if not hasattr(LLM, "user_simulator"):
            raise TaskSpecError("Interactive RL needs a new run with explicit user-simulator settings")
        user_cfg = cfg.merge(
            user_model=user_model,
            user_temperature=float(os.environ.get("ENVOPT_RL_USER_TEMPERATURE", "0")),
            user_reasoning=os.environ.get("ENVOPT_RL_USER_REASONING_EFFORT", "none"))
        voice = LLM.user_simulator(user_cfg, user_url, user_key)
        voice.request_scope = request_scope

    bank = load_bank(run_root / "env" / "bank", loaded_without_voice.world.name)
    scene = build(loaded_without_voice.world, str(spec["scene"]), bank, voice)
    if sampling_params.get("temperature") is not None:
        cfg = cfg.merge(temperature=float(sampling_params["temperature"]))
    policy_cfg = cfg.merge(timeout=float(os.environ.get("ENVOPT_RL_EPISODE_TIMEOUT_SEC", "3600")), tries=1)
    agent = LLM("slime-policy", policy_cfg, adapter_url, sid,
                request_options=json.loads(os.environ.get('ENVOPT_RL_POLICY_REQUEST_OPTIONS', '{}')),
                request_scope=request_scope)
    return rollout(scene, loaded_without_voice.task, agent, cfg)


async def generate(args, base_sample, sampling_params: dict, evaluation: bool = False):
    """Execute one real EnvOpt episode and return token-correct Slime samples."""
    del evaluation  # The task verifier is identical in rollout and eval mode.
    run_raw = os.environ.get("ENVOPT_RL_RUN_ROOT", "")
    if not run_raw:
        return _abort(base_sample, "ENVOPT_RL_RUN_ROOT is unset")
    spec = base_sample.metadata or {}
    state = _state(args)
    sid = base_sample.session_id = (
        f"envopt-{base_sample.index}-{base_sample.group_index}-{secrets.token_hex(5)}")
    state.adapter.open_session(
        sid, sampling_defaults=sampling_params, max_context_tokens=state.max_context)
    trace, samples, token_capture = None, [], None
    timing, session_dropped = {}, False
    budgeted = os.environ.get('ENVOPT_RL_EPISODE_BUDGET_PROTOCOL', 'legacy_abort') == 'completed_turns_v1'
    async def stop_interaction():
        await state.adapter.shutdown_session(sid, wait_timeout=10)
    async def cancel_session():
        nonlocal session_dropped
        await state.adapter.drop_session(sid, wait_timeout=30)
        session_dropped = True
    try:
        timeout = float(os.environ.get("ENVOPT_RL_EPISODE_TIMEOUT_SEC", "3600"))
        trace = await state.pool.run(
            lambda scope: _run_episode(Path(run_raw), spec, state.url, sid, sampling_params, scope),
            timeout=timeout, on_cancel=cancel_session, timing=timing,
            on_timeout=stop_interaction if budgeted else None)
        if trace.error:
            return _abort(base_sample, f"episode_error:{trace.error}")
        reward = getattr(trace, "reward", None)
        reward = float(trace.passed) if reward is None else float(reward)
        if not 0 <= reward <= 1:
            raise ValueError("Task verifier returned a non-finite/out-of-range reward")
        if spec.get('sampling', {}).get('scoring_mode') == 'final_binary_v1' and (
                reward not in (0.0, 1.0) or reward != float(trace.passed)):
            raise ValueError('Final binary verifier reward must equal its completion verdict')
        samples = await state.adapter.finish_session(
            sid,
            base_sample=base_sample,
            reward=reward,
            extra_metadata={
                "envopt_task_id": trace.task_id,
                "world": trace.world,
                "scene": trace.scene,
                "passed": trace.passed,
                "scoring": trace.meta.get("scoring", {}),
                "calls": trace.calls,
                "termination": trace.meta.get('termination'),
            },
            wait_timeout=30,
        )
        if not samples:
            return _abort(base_sample, "time_budget_no_completed_turn" if trace.meta.get('termination') == 'time_budget'
                          else "adapter_session_empty")
        if trace.meta.get('termination') == 'time_budget':
            from slime.utils.types import Sample
            for sample in samples:
                sample.status = Sample.Status.TRUNCATED
                sample.metadata = {**(sample.metadata or {}), 'truncated': True, 'termination': 'time_budget'}
        token_capture = verify_capture(state.turns.get(sid, []), samples)
        echoed, _ = state.adapter._translate({"messages": [
            message for message in trace.messages if message.get("role") == "assistant"]})
        token_capture["message_match"] = echoed == [turn["message"] for turn in state.turns.get(sid, [])]
        if not token_capture["message_match"]:
            return _abort(base_sample, "policy_message_capture_mismatch")
        if not token_capture["exact_match"]:
            for sample in samples:
                sample.remove_sample = True
            return _abort(base_sample, "policy_token_capture_mismatch")
        return samples
    except EpisodeCleanupError:
        raise  # Do not continue updates with a live, unaccounted episode worker.
    except asyncio.CancelledError:
        _abort(base_sample, 'episode_cancelled')
        raise
    except (TaskSpecError, asyncio.TimeoutError) as exc:
        return _abort(base_sample, f"{type(exc).__name__}:{exc}")
    except Exception as exc:
        log.warning("EnvOpt RL rollout failed: %s\n%s", exc, traceback.format_exc())
        return _abort(base_sample, f"exception:{type(exc).__name__}:{exc}")
    finally:
        directory = os.environ.get("ENVOPT_RL_TRAJECTORY_DIR")
        if directory:
            root = Path(directory)
            root.mkdir(parents=True, exist_ok=True)
            record = {
                "session_id": sid,
                "sample_index": base_sample.index,
                "group_index": base_sample.group_index,
                "task_id": spec.get("id") or spec.get("task", {}).get("id"),
                "environment": spec.get("environment"),
                "scene": spec.get("environment", {}).get("id") or spec.get("scene"),
                "world": spec.get("world"),
                "parameters": spec.get("sampling", {}).get("parameters", {}) if spec.get("format") == "envopt.task.v3" else spec.get("task", {}).get("parameters", {}),
                "sampling_seed": spec.get("sampling", {}).get("seed"),
                **({'scoring_mode': 'final_binary_v1'}
                   if spec.get('sampling', {}).get('scoring_mode') == 'final_binary_v1' else {}),
                "sampling_model": str(getattr(args, "hf_checkpoint", "")),
                "policy_thinking": os.environ.get('ENVOPT_RL_ENABLE_THINKING') == '1',
                "reasoning_history": os.environ.get('ENVOPT_RL_REASONING_HISTORY', 'preserve'),
                "sampling_group": base_sample.group_index,
                "samples_per_prompt": getattr(args, "n_samples_per_prompt", None),
                "passed": trace.passed if trace else False,
                "reward": getattr(trace, "reward", None) if trace else None,
                "scoring": trace.meta.get("scoring", {}) if trace else {},
                "error": trace.error if trace else (base_sample.metadata or {}).get("abort_reason"),
                "abort_reason": (base_sample.metadata or {}).get("abort_reason"),
                "messages": trace.messages if trace else [],
                "calls": trace.calls if trace else [],
                "events": trace.meta.get("events", []) if trace else [],
                "termination": trace.meta.get("termination") if trace else None,
                **({'user_end_protocol': trace.meta['user_end_protocol']}
                   if trace and 'user_end_protocol' in trace.meta else {}),
                "final_state": trace.meta.get("final_state") if trace else None,
                "tools": trace.tools if trace else [],
                "fired": trace.fired if trace else {},
                "grading": trace.meta.get("grading", []) if trace else [],
                "user_messages": trace.meta.get("user_messages", []) if trace else [],
                "user_ended_after_tool": trace.meta.get("user_ended_after_tool", False) if trace else False,
                "token_capture": token_capture,
                "execution_timing": timing,
                "interrupted_policy_turns": state.turns.get(sid, []) if trace is None else [],
                "samples": [{key: getattr(sample, key, None) for key in (
                    "reward", "response_length", "tokens", "loss_mask", "rollout_log_probs",
                    "remove_sample", "status")} for sample in (samples or [base_sample])],
            }
            (root / f"{sid}.json").write_text(json.dumps(record, ensure_ascii=False, default=str))
        if not session_dropped:
            await state.adapter.drop_session(sid, wait_timeout=30)
        state.turns.pop(sid, None)


generate.abort_mode = "request"
