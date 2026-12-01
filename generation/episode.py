"""One standard message loop for complete environments, with private user tools."""
from __future__ import annotations

from copy import deepcopy
from contextlib import nullcontext

from .core import Trace, Done, Result, call_record
from .environment import (Environment, EnvironmentDefect, Task, checked_user_context,
                          scripted_reply, END_DIALOGUE, user_prompt, user_tools, agent_prompt, agent_tools)
from .lifecycle import (EXPLICIT, CUTOFF_ZERO, USER_PROTOCOLS, OUTPUT_PROTOCOLS,
                        end_message, public_trace, finalize_score)


class UserSimulatorError(RuntimeError):
    """An unusable simulator reply, not evidence of an environment code defect."""


def rollout(environment: Environment, task: Task, policy, cfg, *, user=None, judge=None,
            interaction_scope=None) -> Trace:
    output_protocol = getattr(cfg, 'output_budget_protocol', 'legacy')
    user_protocol = getattr(cfg, 'user_end_protocol', 'legacy')
    if output_protocol not in OUTPUT_PROTOCOLS or user_protocol not in USER_PROTOCOLS:
        raise ValueError('Unknown episode output/lifecycle protocol')
    episode = environment.reset(task)
    messages = [{"role": "system", "content": agent_prompt(episode, user_protocol)},
                {"role": "user", "content": task.request}]
    events = [{"kind": "message", "actor": "user", "message": deepcopy(messages[-1])}]
    user_history, seen = [], {}
    passed, reward, scoring, error, termination = False, None, {}, None, "turn_limit"
    grading = []

    def append_message(actor, message, *, public=True):
        events.append({"kind": "message", "actor": actor, "visible_to_agent": public,
                       "message": deepcopy(message)})
        if public:
            messages.append(deepcopy(message))

    def execute(actor, call, history):
        if interaction_scope:
            interaction_scope.check()
        result = episode.execute(actor, call["name"], call["args"])
        events.append({"kind": "tool", **deepcopy(episode.calls[-1])})
        observation = {"role": "tool", "tool_call_id": call["id"], "name": call["name"],
                       "content": result.render()}
        history.append(observation)

    def interact():
        nonlocal termination
        for _ in range(cfg.max_turns):
            if interaction_scope:
                interaction_scope.check()
            tools = agent_tools(episode, user_protocol)
            for entry in tools:
                seen.setdefault(entry["function"]["name"], entry)
            reply = policy.chat(deepcopy(messages), tools=tools)
            append_message("agent", reply.raw)
            if ((getattr(cfg, 'stop_on_output_limit', False) or output_protocol == CUTOFF_ZERO)
                    and getattr(reply, 'finish_reason', None) == 'length'
                    and (not reply.tool_calls or output_protocol in ('unfinished_zero_v1', CUTOFF_ZERO))):
                termination = 'output_limit'
                break
            if user_protocol == EXPLICIT and any(c['name'] == END_DIALOGUE for c in reply.tool_calls):
                try:
                    final = end_message(reply.tool_calls)
                except ValueError as exc:
                    for call in reply.tool_calls:
                        record = call_record(call['name'], call['args'], False, str(exc), 'agent')
                        episode.calls.append(record)
                        events.append({'kind': 'tool', **deepcopy(record)})
                        messages.append({'role': 'tool', 'tool_call_id': call['id'], 'name': call['name'],
                                         'content': Result(False, error=str(exc)).render()})
                    continue
                events.append({'kind': 'dialogue_end', 'actor': 'agent', 'message_text': final})
                termination = 'agent_done'
                break
            if reply.tool_calls:
                for call in reply.tool_calls:
                    execute("agent", call, messages)
                continue
            context = checked_user_context(episode, deepcopy(messages))
            if context is None:
                followup = episode.next_user(deepcopy(messages))
                text = scripted_reply(followup)
                if text is None:
                    if user_protocol == EXPLICIT:
                        if isinstance(followup, Done) and followup.text:
                            append_message('user', {'role': 'user', 'content': followup.text})
                        events.append({'kind': 'dialogue_end', 'actor': 'user', 'source': 'script'})
                    termination = "user_done" if user_protocol == EXPLICIT else "agent_done"
                    break
                if not isinstance(text, str) or not text.strip():
                    raise EnvironmentDefect("next_user must return text or None")
                append_message("user", {"role": "user", "content": text})
                continue
            if user is None:
                raise EnvironmentDefect("Interactive task has no configured user simulator")
            prompt = user_prompt(context, task.request, user_protocol)
            if not user_history:
                user_history.append({"role": "system", "content": prompt})
            else:
                user_history[0] = {"role": "system", "content": prompt}
            user_history.append({"role": "user", "content": str(reply.content)})
            for _ in range(int(getattr(cfg, "max_user_tool_turns", 8))):
                tools = user_tools(episode, user_protocol)
                for attempt in range(max(1, int(getattr(cfg, "tries", 3)))):
                    response = user.chat(deepcopy(user_history), tools=deepcopy(tools))
                    append_message("user", response.raw, public=False)
                    if response.tool_calls or str(response.content or "").strip():
                        break
                    events.append({"kind": "user_simulator_error", "error": "empty_turn",
                                   "attempt": attempt + 1})
                    if (response.raw or {}).get("refusal"):
                        raise UserSimulatorError("User simulator refused without a usable turn")
                else:
                    raise UserSimulatorError("User simulator returned empty turns after bounded retries")
                user_history.append(deepcopy(response.raw))
                if response.tool_calls:
                    if user_protocol == EXPLICIT and any(c['name'] == END_DIALOGUE for c in response.tool_calls):
                        try:
                            final = end_message(response.tool_calls)
                        except ValueError as exc:
                            raise UserSimulatorError(str(exc)) from exc
                        append_message('user', {'role': 'user', 'content': final})
                        events.append({'kind': 'dialogue_end', 'actor': 'user', 'message_text': final})
                        termination = 'user_done'
                        break
                    for call in response.tool_calls:
                        if user_protocol == 'tool_v1' and call['name'] == END_DIALOGUE:
                            if call['args'] or len(response.tool_calls) != 1:
                                raise UserSimulatorError('End dialogue must be a standalone argument-free control call')
                            termination = 'user_done'
                            events.append({'kind': 'dialogue_end', 'actor': 'user'})
                            break
                        execute("user", call, user_history)
                    if termination == 'user_done':
                        break
                    continue
                text = str(response.content or "").strip()
                if text == "<done>" and user_protocol == 'legacy':
                    termination = "user_done"
                elif text:
                    append_message("user", {"role": "user", "content": text})
                break
            else:
                raise EnvironmentDefect("User tool interaction budget exhausted")
            if termination == "user_done":
                break
    try:
        with interaction_scope.interaction() if interaction_scope else nullcontext():
            interact()
        if interaction_scope and interaction_scope.exhausted:
            termination = "time_budget"
        trace = {"messages": deepcopy(messages), "calls": deepcopy(episode.calls), "events": deepcopy(events),
                 "answer": next((m.get("content") or "" for m in reversed(messages)
                                  if m["role"] == "assistant" and not m.get("tool_calls")), "")}
        trace = public_trace(trace, user_protocol)
        score = environment.score(task, episode, trace, judge=judge)
        scoring = finalize_score(score.written(), termination, output_protocol)
        passed, reward, grading = scoring['passed'], scoring['reward'], trace.get('grading', [])
    except UserSimulatorError as exc:
        error = "provider_error: " + str(exc)
    except EnvironmentDefect as exc:
        error = "environment_defect: " + str(exc)
    except Exception as exc:
        error = f"episode_error: {type(exc).__name__}: {exc}"
    finally:
        final_state = episode.snapshot()
        recorded_calls = deepcopy(episode.calls)
        episode.close()
    return Trace(messages=messages, calls=recorded_calls, passed=passed, reward=reward,
        error=error, tools=list(seen.values()), task_id=task.id,
        world="", scene=task.environment["id"], meta={"environment": deepcopy(task.environment),
            "scoring": scoring, "grading": grading, "events": events, "termination": termination,
            "user_end_protocol": user_protocol,
            "user_messages": user_history, "user_ended_after_tool": termination == "user_done" and any(
                call["by"] == "user" for call in recorded_calls), "final_state": final_state})
