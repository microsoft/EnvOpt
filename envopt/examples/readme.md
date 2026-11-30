# Neutral Scene examples

These few-shots share the tiny `demo.py` World. They are references, never automatically included in benchmark training.

| Example | Scene capability | Local contrast |
| --- | --- | --- |
| `staged_update.py` | Wrap a write and add commit semantics | Committed vs staged-only; equivalent extra read |
| `private_choice.py` | User-private facts grounded in the constructed task | Matching vs opposite destination |
| `actor_handoff.py` | Reassign an existing tool to the user | Agent execution denied; actual user effect vs wrong value |
| `deferred_followup.py` | Later request, state guard and semantic rubric | Complete, partial and equivalently worded answers |

`make_task` creates goal data from the final initialized Scene; the request, user facts and `check` share those values. `check` returns bool or `Score(components, guards=..., weights=...)`. Prefer actual state/structured evidence checks, including for multi-part tasks. The first three examples need no LLM judge. `deferred_followup` deliberately illustrates the optional semantic-answer case, not a default requirement for every Scene. When necessary, `rubric_score` uses the configured judge model.

Weights default to equal. Supply one positive weight per component to change their relative importance; the total need not equal 1 because Score normalizes it. For example, these already-computed state checks give reward 0.75 but not strict completion:

```python
Score(
    {"value_updated": True, "location_updated": False},
    weights={"value_updated": 3, "location_updated": 1},
    guards={"other_records_unchanged": True},
)
```

All required components must pass for `passed=True`; a failed guard forces reward 0. Fix weights before rollout; do not tune them to hide observed failures. Weights and individual results are retained in the trajectory.

`Case(name, expected, exercise)` receives a white-box `Episode` fixture. Execute real tools with `ep.call`, assert state changes, or author an explicitly labelled dialogue with `ep.say`. A bool expected value checks strict completion; a number checks fractional reward. These are local implementation/scoring contrasts, not agent trajectories, teacher witnesses or proof of information-complete solvability. The separate fresh student/user probe measures actual interaction. Never train on fixtures or reuse probe rollouts.

Existing stopped runs keep their frozen older examples and validation protocol. They are not silently migrated by editing these files.
