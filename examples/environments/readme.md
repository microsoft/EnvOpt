# General environment examples

These small runnable modules demonstrate interfaces and mechanisms. They are not benchmark seeds, a fixed curriculum or automatically registered training data. Select only examples relevant to an intervention.

`record_outcome.py` is the minimal outcome_rubric_v1 example: use its CRITERIA and REQUIRES, with empty semantic guards. Actual state earns primary credit; an explanation depends on that effect and cannot erase it. Includes a result-free claim, lawful recovery and a wrong auxiliary explanation. No model solver or new review stage is required.

`record_semantic.py` demonstrates planned_rubric_v1 only: exact state checks plus ordinary-language explanation criteria and a semantic hard guard. Its Planner rubric uses the module's CRITERIA and SEMANTIC_GUARDS unchanged. CPU interaction checks leave semantics pending for independent review; runtime judging is separate from user simulation. Do not select it for legacy programmatic-only assignments.

| Mechanism | Module | Key setting |
|---|---|---|
| Stateful workflows | `record_workflow.py` | `dependency_length`: stateful prerequisites and independent records |
| Partial information | `partial_information.py` | Discover IDs and distinguish similar records using public attributes |
| Recoverable tool disruption | `tool_disruptions.py` | `initially_connected`: explicit recovery without hidden retry counters |
| User dialogue | `user_dialogue.py` | `llm_user`: model-backed preference clarification or scripted followup |
| User-owned tool handoff | `record_workflow.py` | `user_approval: true`: only the user can approve; agent/user tools share state |
| Structured report delivery | `record_report.py` | State update plus publicly specified report fields, verified without an LLM |

Each module implements `build()` and executable `validate(reference)` checks. Validation runs in an isolated container, without a teacher or student solver and without invoking user/judge APIs. A checked example is not proof that arbitrary generated environments are correct.
