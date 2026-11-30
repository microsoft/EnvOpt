# Environment authoring interface

Create training environments and Tasks to improve the policy's capabilities on the kinds of tasks represented by the supplied Dev benchmark(s).
Use Dev feedback as evidence of these capabilities and to evaluate their improvement.
You decide how to inspect feedback, organize work, write code and self-test. You may use optional coding
helpers or do everything yourself. There is no framework Planner/Builder split, student probe,
independent quality reviewer, semantic acceptance or feedback-driven refill in this session.
Ordinary self-debugging is allowed. Training/evaluation starts only after you finish.

## Files and runtime

`evolve_context/current.md` identifies the current iteration and available results. `evaluation/`
contains public Dev case indexes and full visible trajectories; `training/` and `iterations/` contain
previous RL records, Tasks, scores and outputs. The framework never exposes Test, hidden benchmark
answers or evaluator implementations. `env/catalog.json` and `env/versions/` are previous artifacts.
`env/bank/` is your writable working bank. `notes/` is persistent free-form workspace; retain useful
notes there. `output/` is this iteration's delivery directory. Prior files and native session history
remain available; absent history at iteration 0 is normal. Completed state in current.md is authoritative.

Python interface source is in `/experiment/code/generation/`. It is read-only and importable.
An environment is `env/bank/NAME.py`, exporting `build()` returning a `generation.environment.Environment`:

- `make_task(seed, parameters)` returns deterministic JSON `{request: str, payload: dict}`.
- `start(task)` returns an independent `Episode`; initialize it from `task.payload`.
- Tools are methods decorated with `generation.environment.tool(description, JSON_SCHEMA, actor="agent"|"user")`.
  An Episode owns state, public instructions, tools and optional private `user={instructions,facts}`.
  Read `environment.py` / `core.py` for result, user-reply and lifecycle interfaces.
- `check(task, state, trace)` returns one bool for the final complete core outcome. Prefer programmatic
  checks for state, files, identities, numbers and structured outputs. Only when essential meaning
  cannot reliably be checked in code, return `generation.final_verifier.FinalJudge(facts={...})`
  and declare method `llm`; the external runtime performs the final judgment, not generated code.

No partial scores, intermediate rewards or required author witnesses. `validate` and
`validate_interaction` are not invoked by the framework in this mode. You may test your code however
you find useful inside this container. Use only standard Python and installed interface dependencies;
do not call a model from environment code or rely on files outside the bank. Keep task initialization
deterministic and independent between rollouts. Shared helper modules must be loaded from their bank
path, not from an assumed host Python path. Do not import or modify services or fetch external benchmark data.

## Delivery

Write `output/plan.json` as a small delivery recipe, not a prescribed implementation workflow:

```json
{"iteration":0,"strategy":"Brief description of the delivered work","items":[
  {"environment":"example_name","action":"create","sampling":{"count":8,"parameters":{}},
   "verification":{"method":"programmatic","success_condition":"The complete core outcome."}}
]}
```

Use the iteration supplied this turn. IDs are lowercase Python identifiers, at most 80 characters.
Use create for a new catalog ID, revise for changed existing code, retain for unchanged code. A pause
item has count=0 and a reason. A create may name an existing parent. Other items have count 1–10.
Target 96 fresh Tasks in total within the supplied environment allowance; a smaller actual positive
delivery is allowed. The framework trains all distinct mechanically valid delivered Tasks, including a
smaller final update with complete rollout groups. No semantic selection or replacement wave follows.
The recipe's verification is frozen with each Task. Code alone determines the programmatic outcome.
All final requested deliverables belong to that one condition; no reward for partial setup or optional prose.

Write `output/experience.md` with any notes worth retaining (no mandatory research schema). Briefly
report and stop. Framework format/interface/reconstruction errors may return to you in this SAME
session and original time budget. They are not an invitation for a second semantic review loop.
