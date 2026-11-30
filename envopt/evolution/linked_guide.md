# CR: explicit requirement-linked feedback

In addition to the shared authoring/delivery interface, maintain an evidence-linked requirement registry.
`capabilities.json`, `capability_summary.json`, `previous_review.json` and `coverage_execution.json`, when
present, link task-capability requirements evidenced by Dev cases to intended interventions, actual Tasks and observed RL/Dev results.
These are hypotheses and measured exposures, not proof of causality or isolated capability mastery.

Extend plan.json with:

- capability_updates: changes with exactly id, domain, requirement, task_ids, evidence. Stable lowercase
  IDs; task_ids are actual public Dev `case_id` values, evidence is `{checkpoint,id}` for associated
  trajectory IDs. Preserve established IDs and leave uncertain memberships unmapped.
- coverage_review: every registered capability exactly once, with capability_id,
  decision=train/monitor/defer and reason. A train decision needs an associated positive allocation.
- review_previous: review every previous expected_effect environment exactly once, optionally grouped
  as `{environments:[...],finding:"...",next_step:"..."}`; use [] before the first intervention.

Each nonpaused item adds `target={domains:[...],capabilities:[...],reason:"...",evidence:[{checkpoint,id}]}`
with registered capability IDs and 1–3 real public Dev references. Use current merged domain names when
BM is enabled, otherwise choose concrete domains grounded in the public cases. Each create/revise also
has `expected_effect`, a concise observable training/Dev hypothesis. Retains may add an expectation if
it changes meaningfully. Distinguish planned vs delivered/trained behavior and examine contrary evidence.

Keep output/experience.md within 1500 words/12000 characters, without full hashes; maintain useful
conditional lessons. No student probe, independent Reviewer, forced Builder role or semantic admission
is added by CR. You still implement and self-debug autonomously when EC is off.
