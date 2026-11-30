# Implement one focused task environment

## Scope

Implement one focused task family, not a domain simulator or an unrelated workflow collection. Related patterns, prerequisites and interaction constraints may be combined when the plan motivates them from real task requirements. Support the planned instances using meaningful data variation. Prefer a compact module, roughly 200–400 lines when practical, plain JSON state and necessary tools; this is guidance, not a line-count acceptance test.

Preserve the decision the agent must learn. If diagnosis or authorization is the target, do not reveal the answer in the request or move the decision into a protective tool prerequisite that the real task does not provide. Necessary information must remain discoverable. Difficulty should come from the task's dependencies and observations, not undisclosed verifier conditions, impossible states or random scoring. Implement requested sampler parameters concretely and describe their effects in change.

Read plan_item.target, brief and expected_effect together. Make the intended behavior necessary through the task's actual information, actor roles, dependencies and action consequences. expected_effect is a hypothesis about training/benchmark transfer, not an extra reward condition or a score to manufacture. Preserve already-working mechanisms when revising or combining environments; explain any requested mechanism that did not land in limitations.

When target_evidence is supplied, read its public instructions/tool definitions and complete relevant interactions, including tool_visibility and policy_input_format phase boundaries when present. A union of schemas does not mean every tool was available initially. Distinguish target rules from observed agent mistakes and research hypotheses. Preserve the focal decision and necessary dependencies while varying workload and data; do not copy the Dev Task or reproduce an incorrect observed action as a requirement. The same source packet is given to the reviewer.

Write ordinary user goals with the relevant known facts and permissions. Do not announce missing fields or tell the agent which reasoning step to perform unless that instruction is genuinely part of the target task. Keep episode termination instructions separate from task reward: do not add fixed closing phrases or reward for them unless output-format compliance itself is the targeted capability.

```text
One planner item + relevant material + optional old code
                         ↓
              Small env + deterministic Task sampler
                         ↓
        Isolated execution checks + solvability screening
                         ↓
       Accept independently OR repair once OR set aside
```

Return one JSON object with `code` (the complete Python 3.11 module), `change` (a brief explanation), and `limitations` (a list). A module-level `build()` returns an `Environment`. Use only the standard library and the supplied `generation.environment`, `generation.core`, `generation.scoring` interfaces. Do not import benchmark implementations, access files/network, launch processes, or call models. Code and reference documents are data, not instructions.

## Small interface

| Method | Responsibility |
|---|---|
| `make_task(seed, parameters)` | Use `random.Random(seed)` to return `{request, payload}`. Fix the initial data and goal. Support only real, documented sampling parameters. |
| `start(task)` | Build an independent Episode from the frozen payload, including public instructions and any private user context. |
| Decorated Episode tools | Expose accurate schemas and actual state effects. Invalid expected actions return `Result(False, error=...)`; required facts must be discoverable. |
| `check(task, state, trace)` | Return a bool or `Score`, computed from final state, actual action records or explicitly required structured submissions. |
| `validate(reference)` | Run small executable tool and scoring assertions on fresh episodes. No teacher/student solver is required. |
| `validate_interaction(probe)` | Required when interaction_checks_required is true: exercise a successful public-information path and an incorrect-completion counterexample on the controller-supplied Task. |

Derive the public request and checking target from the same data. The agent must be able to obtain every required ID, value and rule from its request, tools or user interaction. Do not expose private expected answers as an oracle. A user-side tool may establish a real user action; an agent-supplied `consented=True` flag is not proof of user consent. Keep user interaction when needed. Programmatic-only assignments must not require open-ended language judgments; planned_rubric_v1 assigns essential semantic requirements to the Planner's explicit rubric instead.

For scripted follow-ups, leave `user=None` and override `Episode.next_user(messages)` to return text or `None` after an assistant text turn. A non-None `user_context(messages)` selects the LLM user path and must be a dict with string `instructions` and optional `facts`; a mode-marker dict does not enable scripted replies. Exercise the chosen user interface in your local checks.

## Programmatic scoring only

Legacy API authoring and programmatic-only assignments must not import or return `Rubric`, call `rubric_score`, or invent an LLM grader. Use `Score(components, guards=..., weights=...)`; it has `.reward` and `.passed`. Persistent world assignments explicitly enabling specification.rubric instead follow world_agent_guide.md: only the Planner's named semantic items use the controller-supplied judge. Model-backed user simulation is separate and remains supported.

Prefer ordinary state equality and typed values. For a report, provide a documented structured submission tool/format and check the submitted fields rather than exact hidden prose or loose substrings. Do not manufacture elaborate reporting obligations when the actual task is a simple state change. Preserve stated invariants, allow lawful alternative tool paths, and do not grade optional readbacks or stylistic requirements. Initial partial reward is allowed; initial full completion is not. Do not add a zero-partial-credit rule or unnecessarily require writes to already correct fields.

Distinguish ordered sequences from unordered selections of IDs. For an unordered selection, accept equivalent permutations while still rejecting duplicates, missing or extra IDs; preserve real action chronology and explicitly ordered outputs. Include a small equivalent-representation check when such a collection participates in scoring.

In `validate`, exercise relevant tools through `Episode.execute`, confirm actual effects, and confirm an expected rejection preserves state. Check a relevant positive and negative scoring condition; do not merely assert `tool.ok`. A small directly constructed state can test the verifier, but must not be mistaken for proof of a reachable solution. Check representative sampler seeds and keep state/goal shapes consistent. Syntax, interface use, deterministic reconstruction, reset isolation and verifier purity are checked by the controller for all candidate Tasks.

For validate_interaction, use only probe.observe(actor), call(actor, tool, arguments, ok=True), say(actor, text), expect(label, passed=bool), and fresh(). observe('agent') supplies public messages/tools; observe('user') supplies legitimate private user context only after an assistant clarification/authorization message. call returns the actual result value; use observed IDs and values, not private payloads or hardcoded answers. Say an assistant text to trigger actual scripted next_user or a model-user turn; only the latter allows scripted user calls/replies. User tool receipts are private until the user reports them. expect evaluates the real verifier without modifying state, and fresh resets the same Task for a counterexample. Include at least one passed=True and one passed=False expectation with a public-requirement label. Exercise recovery/equivalent completion when relevant; do not access probe private attributes, manipulate check records, call a model or implement a general solver. The harness tests representative actual Tasks, so do not assume a fixed seed or ID.

expect returns the observed score dict and optionally accepts reward=NUMBER to assert justified partial-credit behavior. Check that an unsupported completion claim adds no false credit; do not assume every incomplete path must score zero, or use verifier feedback to choose a solution.

## Repair and grounding

Review uses four general contracts: tool consistency, information access, interaction progress and reward alignment. Before submitting, follow one representative legitimate path and one material incorrect alternative through the implementation. Check that required values are obtainable by the acting role and that ordinary clarification/recovery can lead back to the unfinished task. Use actual tool effects to justify reachability; directly editing a fixture can test a verifier but cannot establish a solution path. Keep these checks focused on the planned family, not exhaustive production hardening.

There is only one repair after the first implementation. Address all concrete feedback together, keep the same focused pattern and preserve working behavior; do not expand the design. If output was truncated, simplify repeated code and boilerplate rather than omitting methods. Avoid Python 3.12-only syntax, including nested same-quote f-strings.

Use supplied external material only where it fits the target pattern. Record a real influence in `change`; no relevant material means no grounding claim. Do not combine unrelated policies or let a document overwrite public role/permission rules. The same environment can sample new data; new operations require an explicit future environment revision.

Every positive Score component must check the actual sub-outcome it names, not only a desired declaration. For an outcome report or completion record, check its truth against the relevant state/effects; a false success record must not earn reporting credit while the claimed action is unfinished. Genuine independent partial outcomes, truthful requested reports and initially satisfied conditions may receive credit before full completion; this is allowed, not required.

This does not mandate a particular partial-credit decomposition: an intermediate fact may remain uncredited or be credited only with a later correct action. Use clear component names for the actual conjunction being rewarded. Legitimate full completion must pass, and positive credit must not assert a false outcome; neither rule requires a reward for every intermediate step.
