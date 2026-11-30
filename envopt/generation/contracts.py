"""Local Scene/reward contrasts, separate from real agent/user policy probes.

Fixtures may know task data or construct counterfactual states. They test code
and scoring behavior, not whether an agent can discover a solution. No teacher,
scripted conversational solver, or independent whole-episode judge is required.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Callable

from generation.core import Ctx, call_record
from generation.propose import state_fingerprint


@dataclass(frozen=True)
class Case:
    name: str
    expected: bool | float
    exercise: Callable


class Episode:
    """White-box functional fixture; never exported as training data.

    call() uses the final Scene's actor/schema dispatch. say() authors an
    explicit dialogue fixture, not an observed LLM response. Direct state
    edits are counterfactual checker inputs, not evidence of reachability.
    """
    def __init__(self, scene, task):
        self.scene, self.task = scene, task
        self.state = scene.world.reset()
        self.ctx = Ctx.for_task(task)
        self.ctx.notes["_environment"] = scene
        try:
            scene.setup(self.state, self.ctx)
            if state_fingerprint(scene.world, self.state) != task.initial_state_hash:
                raise ValueError("Functional fixture reset differs from constructed Task")
            self.messages = [
                {"role": "system", "content": scene.world.framed(scene.told(task, hint=False))},
                {"role": "user", "content": scene.opening(task, self.ctx)}]
            self.ctx.notes["_messages"] = self.messages
            self.calls = []
            self.initial = self.state.snapshot()
        except Exception:
            self.state.close()
            raise

    def call(self, tool, args, *, actor="agent"):
        if actor not in ("agent", "user"):
            raise ValueError("Unknown actor")
        result = self.scene.execute(self.state, tool, deepcopy(args), self.ctx, actor=actor)
        self.calls.append(call_record(tool, args, result.ok, result.error, actor, result=result.value))
        observation = self.scene.observe(tool, result, self.ctx, actor=actor)
        if actor == "agent":
            identity = f"fixture-{len(self.calls)}"
            self.messages.extend([
                {"role": "assistant", "content": None, "tool_calls": [{"id": identity,
                 "type": "function", "function": {"name": tool, "arguments": json.dumps(args)}}]},
                {"role": "tool", "tool_call_id": identity, "name": tool, "content": observation}])
        else:
            from generation.user import record_action
            record_action(self.ctx, self.messages, tool, args, observation)
        return result

    def say(self, actor, text):
        if actor not in ("agent", "user") or not isinstance(text, str):
            raise ValueError("Dialogue fixtures need agent/user and text")
        self.messages.append({"role": "assistant" if actor == "agent" else "user", "content": text})

    def evaluate(self):
        return self.scene.evaluate(self.task, self.state, self.calls, self.ctx)


def validate(scene, task, cfg, directory: Path) -> dict:
    """Persist every local contrast; failures do not assert task impossibility."""
    directory.mkdir(parents=True, exist_ok=False)
    report = {"verified": False, "validation": "scene_contrasts_v2", "task_id": task.id,
              "scope": "Local environment/reward checks only; agent information and real interaction require fresh policy probes.",
              "cases": []}
    try:
        cases = list(scene.validation_cases(task))
        if not cases or any(not isinstance(c, Case) or not isinstance(c.name, str) or not c.name.strip()
                            or not callable(c.exercise) or type(c.expected) not in (bool, int, float)
                            or not math.isfinite(c.expected) or not 0 <= c.expected <= 1 for c in cases):
            raise ValueError("Provide named Case(name, expected, exercise) local checks")
        if len({c.name for c in cases}) != len(cases) or not any(c.expected == 1 for c in cases) or not any(c.expected < 1 for c in cases):
            raise ValueError("Need unique names, a complete outcome and a meaningful incomplete/violating outcome")
        for index, case in enumerate(cases):
            episode = Episode(scene, task)
            evidence = {"name": case.name, "expected": case.expected, "fixture": True}
            try:
                case.exercise(episode)
                score = episode.evaluate()
                actual = score.passed if type(case.expected) is bool else score.reward
                matched = (actual == case.expected if type(case.expected) is bool
                           else math.isclose(actual, case.expected, abs_tol=1e-8, rel_tol=0))
                evidence.update(actual=actual, matched=matched, scoring=score.written())
            except Exception as error:
                evidence.update(matched=False, error=f"{type(error).__name__}: {error}")
            finally:
                evidence.update(messages=episode.messages, calls=episode.calls, initial_state=episode.initial,
                                final_state=episode.state.snapshot(), grading=episode.ctx.notes.get("_grading", []))
                episode.state.close()
                (directory / f"{index:02d}.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2))
            report["cases"].append({key: evidence[key] for key in ("name", "expected", "actual", "matched", "error") if key in evidence})
            report["cases"][-1]["evidence"] = f"{index:02d}.json"
        failed = [case for case in report["cases"] if not case["matched"]]
        if failed:
            provider = any("LLM call failed" in case.get("error", "") for case in failed)
            report.update(validity="execution_error" if provider else "defect",
                          error="Local Scene/reward contrast failed; inspect fixture, environment and verifier separately",
                          conflicts=failed)
        else:
            report.update(verified=True, validity="valid")
    except Exception as error:
        report.update(validity="execution_error" if "LLM call failed" in str(error) else "defect",
                      error=f"{type(error).__name__}: {error}")
    finally:
        (directory / "result.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    return report
