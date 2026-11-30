# EnvOpt evolution guide

Read this guide completely. Evolve executable environments and Tasks to improve the model's capabilities on the kinds of tasks represented by the supplied Dev benchmark(s). Use public Dev trajectories and training feedback as evidence of these capabilities and their improvement. Paths refer to this isolated run. Prefer a coherent small implementation over more abstractions, documents or speculative features.

## 1. World, Scene and Task

```text
World: resettable state + tools + actor ownership + public business rules
  └─ Scene: final adapter for state, tools, observations and interaction
       ├─ setup → one concrete initial environment
       ├─ make_task → one goal-data instance → request + legitimate user intent
       ├─ check(goal data, final state, trace) → bool or named Score
       └─ validation_cases → local environment/reward contrasts

agent / user ↔ final Scene ↔ World
                  ↓
            actual observations → dialogue; actual effects → reward
```

The same Scene program constructs many concrete Tasks. Construct the environment first, then select a feasible goal from its actual entities and capabilities. Define goal values once in `data`; derive the request, legitimate user preferences and verifier criteria from those values. Do not independently invent three descriptions of the same task. There is no global goal DSL, task-family layer or per-task Python checker. The provided generation client may select/synthesize substantive goals; it is not limited to paraphrasing.

Keep foundation Worlds stable unless missing behavior or a demonstrated defect requires changes. Scene can adapt state, add/wrap/hide tools, change ownership, introduce later requests, and customize interaction. Calls enter final `scene.execute`, not the underlying World. Changing capabilities or interaction must preserve the existing goal's meaning and information access, or require revalidation of the new semantics.

The environment owns facts and effects. The user LLM chooses dialogue/actions, not imaginary tool results. Use `user_rules` for behavior and `user_facts(state, ctx)` for explicitly selected facts the user genuinely knows. Hidden diagnostics stay behind actual user tools. Never expose all state or all task data by default. Native user-side tool calls execute as `Do`; their real receipts remain private to the user until reported. Do not parse free-form instructions with tool-name substring rules or fill action arguments from expected answers.

Agent-side completeness means necessary facts are supplied, discoverable, elicitable or derivable, not that the answer is handed to the agent. Public rules must explain unusual operating/interaction requirements without revealing hidden answers. A white-box successful tool sequence does not establish that an agent can discover it.

## 2. Overall workflow

```text
Cold start: identify task capabilities from Dev evidence → Scene bank → local checks → exit
Controller: construct fresh tasks → replay/actor checks + local reward contrasts
  → fresh student/user probe on every selected Scene
     ├─ concrete environment defect → repair
     ├─ disputed reward / uncertain evidence → investigate, not automatic relabeling
     ├─ normal failure or constant reward → explainable difficulty adjustment
     └─ valid evidence + within-task reward variation
          → fresh production tasks → same local checks → RL or SFT → fixed dev eval
          → publish feedback → next iteration
```

There is no teacher witness and no required scripted conversational solver. Local contrasts test transitions and reward behavior; real policy probes test actual interaction and learning signal. Neither proves arbitrary generated code correct. Fixtures, probe trajectories and previous generated corpora are never reused as training rollouts. SFT keeps genuinely successful student traces; RL samples fresh online episodes, including partial credit where the Task defines it.

The controller owns providers, admission, budgets and services. All coding agents exit before queueing, generation, probing, training and evaluation. You may run isolated offline checks, but not hosted graders or GPU services. An operator continuation may bring an existing bank after a framework repair: validate it rather than rebuilding only because the new run has zero updates. Invalid-protocol checkpoints are not valid starting models.

## 3. Work within one session

### 3.1 Read history and analyze actual cases

Read `evolve_context/current.json`, `coverage.json`, `lessons.json`, `next_steps.json` and relevant entries of `iterations/`, `benchmark_feedback.json`, `rl_feedback.json`, `inner_history.json`. Follow evidence links to trajectories and Git revisions. Distinguish measurements, author hypotheses and fallible audit findings. Reuse prior analysis after interruptions instead of surveying everything again without new evidence.

During building, inspect representative dev tasks, public rules, tool schemas/results and user turns across every domain/category. Infer task patterns and the environment they require. During optimization, start with fixed-dev failures/regressions and compare the same case IDs against baseline and the last round. Inspect the failed decision and information available then; distinguish request syntax, business decisions, missing information, premature stopping and cross-tool composition. Connect these to actual successful/failed RL groups. A synthetic mixed group matters only if it trains a relevant decision.

Read domain metrics: τ² airline/retail/telecom; BFCL base/long-context/missing-function/missing-parameter; Automation partial-credit and strict completion across six domains. Training reward changes with the generated distribution and verifier, so it is not a comparable learning curve across iterations. Inspect rewarded successes for loopholes as well as failures. Do not copy benchmark tasks, hidden answers or old corpora into training data.

### 3.2 Plan and delegate

Write a concise `plan.md` in the handoff directory named by the prompt. Include an evidence table: dev case/failed decision → Scene or coverage gap → current RL reward distribution → proposed change → expected transfer and preserved invariants. Say whether the change repairs correctness, supports a task capability evidenced by Dev or calibrates difficulty. Reweighting saturated Scenes cannot replace missing capabilities. Include realistic combinations when dev failures concern composed operations.

Delegate independent Scene work when useful; parameter-only changes may use no workers. Workers read this GUIDE and relevant examples/context. Use the exact main/worker model and effort specified by the controller prompt, through `http://127.0.0.1:8812/v1`. Do not override the provider, inherit development credentials or silently substitute models. When supported, spawn with `fork_turns="none"` and bounded assignments/evidence paths rather than copying a large coordinator history. No nested delegation, extra skills, experiment AGENTS or host configuration changes. Respect the prompt's worker limit.

The coordinator owns shared World/config changes; workers own disjoint Scene files. Finish shared prerequisites first, or stop affected workers before changing them. Close a failed worker before replacing it, record real predecessor/successor IDs, and never fabricate completed work. If a provider prevents initialization, preserve the error and end with an honest incomplete handoff; do not endlessly respawn.

### 3.3 Implement and verify locally

| Responsibility | Implement once | Verify |
| --- | --- | --- |
| Situation | `setup(state, ctx)`; episode-local `ctx.mine(self)` | Deterministic reset and interleaved isolation |
| Task meaning | `make_task` selects goal data from the final situation | Request, user intent and checker use the same targets/constraints |
| Interaction | Public guide + selected user facts + real tool execution | Information can be obtained; actor boundaries and observed effects agree |
| Reward | Reusable `check(data, rows, trace)` | Correct, incomplete/wrong and relevant equivalent outcomes |

Construct state only in `setup`; `make_task` must not mutate it. The framework records the initial-state fingerprint, including Scene-created tables, and verifies the same reset later. Setup cannot depend on task-only fields absent during construction. Runtime interaction may read `ctx.notes['task_data']` but must explicitly select what either actor is allowed to know. Public candidates must not reveal a private preference through unique rows, ordering or IDs.

Implement `validation_cases(task)` as `Case(name, expected, exercise)` from `generation.contracts`. An exercise receives an `Episode` fixture with `state`, `ctx`, `task`, `scene`, `messages`, `calls`, `call(tool, args, actor=...)`, `say(actor, text)` and `evaluate()`. Assert important transition pre/postconditions directly. `call` enforces final Scene actor ownership and argument schemas. A fixture can know task data; it is explicitly a white-box code check, not an agent solver. `say` creates a labelled dialogue fixture, not evidence that a real user/model said it. Direct state edits are counterfactual checker inputs, never claimed as reachable policy executions.

Include a complete outcome, a meaningful wrong/incomplete outcome, and equivalent routes where relevant. Examples: staged but uncommitted value, wrong target/amount, missing required answer, or a real unauthorized effect. Broken JSON alone is not a meaningful negative. A boolean `expected` checks strict completion; numeric `expected` checks reward. Include intermediate scores for a partial-credit Task. Do not obtain expected labels by calling the verifier or duplicate tool logic to compute its expected effect. Local contrast failure may be a fixture bug, environment bug or verifier bug; inspect evidence before attributing it.

Check minimal sufficient outputs as well as equivalent wording/routes. Each artifact has its own required facts: something required in an email is not automatically required in a tracker note. Lookup advice is not a mandatory call sequence. Preserve actual business rules and explicit permissions/process constraints, but do not add unrequested summaries, bookkeeping equality, repeated IDs or error-free execution requirements. Recovery from a failed exploratory call can be valid. Never loosen a real requirement merely to improve acceptance.

State-first scoring is the default: compare the actual database/environment state and structured execution evidence with the concrete goal. Multiple state checks do not require an LLM. Use a semantic rubric only when a genuine requirement cannot be reliably checked programmatically, such as free-form explanation or natural-language consent; do not add one routinely to every Task. Official benchmark graders remain unchanged.

`check` returns a bool or `Score(components, guards=..., weights=...)`. Components are named outcomes in [0, 1]. Weights default to equal; when supplied, give every component a finite positive weight. Reward is `sum(weight * component) / sum(weight)`, so full credit is always 1. Fix weights by the goal's importance before sampling; do not change them based on observed successes, remove obligations with zero weights, or inflate credit by duplicating easy checks. Guards are mandatory booleans: a failed guard forces reward 0 and never adds free credit. `passed` still requires every component equal 1 and all guards true, regardless of weights. Keep unchanged-state/safety invariants in guards instead of padding the reward with pre-satisfied conditions. Component values and weights are retained in scoring records.

Only when necessary, `rubric_score(trace, {name: criterion})` batches explicit semantic criteria through GPT-5.4, temperature 0, reasoning none. It returns named binary judgments; combine them with state components in a single Score, with optional weights, without another judge pass. `answer_matches` is the one-criterion bool shorthand. Judge failure remains an error, not reward 0.

Keep state checks and semantic evidence honest. A claim is not proof of an effect. Only score the declared semantic criteria; do not use a generic whole-dialogue truthfulness rubric unless that is actually a task requirement. Do not fabricate a final answer or insert stored artifacts into `trace['answer']`: use actual receipts for stored-content criteria. An explicitly requested answer must be communicated. Necessary temporal/consent conditions must use chronological evidence, not final-state equality alone.

Use `/tmp` for offline diagnostics, not test directories or per-task checker files. Stubbed local interactions do not replace the controller's real simulator/probe. No hosted API calls inside coding sessions. Native history preserves commands; the controller stores contrast artifacts, so do not duplicate transcripts in Markdown.

### 3.4 Interpret feedback and adjust difficulty

Local contrasts run on each fresh Task in cold start and production; inspect `candidates/<id>/contract/<task_id>/` when they fail. They no longer run a complete conversational policy plus GPT-5.5 audit. The fresh student probe separately retains an independent episode diagnostic reviewer; this is fallible evidence, not the Task reward. A disputed verdict blocks admission for investigation but does not prove an environment defect. Concrete runtime defects and unavailable required evidence also block training. Ordinary policy failure is not evidence of impossibility.

Probe and RL records retain strict completion, numeric reward and named components. Seek variation between rollouts of the same task: a group constantly scoring 0.5 has no GRPO variation, while 0.25/0.75 can have signal even when strict completion is always false. Do not manufacture variation through grading noise, hidden hints or irrelevant difficulty. Analyze which required components fail, then change an explainable task/environment parameter. For all-wrong groups, inspect correctness first; for saturated groups, add relevant workload instead of cosmetic variations.

Preserve coverage of the relevant task capabilities while changing workload: fewer unresolved records, shorter dependencies, fewer distractors or legitimately available information can reduce difficulty without changing the essential decision. Check `task_diversity` in `rounds/<round>/data/quality.json`: changing nonces/names without state/goal changes is not diversity. Counts of distinct state/goal pairs do not prove semantic coverage.

Automation preserves API discovery and HTTP construction (`api_search`, `api_fetch`, `base64_encode`) across sales, marketing, operations, support, finance and HR. Its official rubric is predominantly programmatic state assertions, not automatically an LLM judge. BFCL categories are interaction subsets, not database domains; retain files, numerical/device operations and authenticated business workflows. τ² keeps actor separation, genuine business conditions and actual service effects. Training rubric choices do not modify any official benchmark grader.

Terminal user moves end the episode, including after user tools; do not require an impossible subsequent agent action. Required reports must be available before further dependent decisions. Maintain `config/coverage.json` and `config/plan.json`; there is no Scene-count cap, but the total task quota must match the operator budget. State gaps honestly rather than silently dropping a domain or unsupported mechanism.

### 3.5 Handoff and exit

Update `notes/lessons.md` and `notes/next_steps.md` briefly. The handoff consists of `plan.md`, `assignments.json` and one short report per worker under `submissions/`: changes, checks, limits and evidence links. Do not add redundant integration/quality reports. The coordinator reviews retained workers and final composition, waits for completion, closes workers where supported, and writes real native IDs or canonical handles:

```json
{"workers":[{"agent_id":"actual native ID","files":["env/bank/world/scene.py"],"report":"submissions/scene.md"}]}
```

List each spawned worker once; a retired predecessor may carry `superseded_by` with the replacement's actual ID. With no workers, use an empty list. The controller verifies native parentage/completion and archives the handoff under `evolve_context/iterations/`. Native main/worker histories live under `logs/coding_agent_state/sessions/`. Exit before controller stages; leave no workers active.

## 4. File and interface reference

| Location / interface | Purpose |
| --- | --- |
| `env/bank/<world>/<name>.py` | Scene subclass with dev-evidence GROUNDING, constructor, checker and contrasts |
| `make_task(state, ctx, client)` | `{"goal":"concrete request","data":{...},"settles":"optional private intent"}`; JSON only |
| `check(data, rows, trace)` | Read-only bool or Score; trace contains messages/calls/answer/grading |
| `catalog`, `tools`, `user_tools`, `available` | Effective capabilities and current actor visibility |
| `execute` / `call` | Actor/schema enforcement / Scene tool implementation or wrapping |
| `observe(tool, result, ctx, actor=...)` | Faithful actor-visible observation; hidden information stays hidden |
| `opening`, `user_rules`, `user_facts`, `user_turn` | Public opening, behavioral instructions, legitimate facts, actual interaction |
| `config/coverage.json` | `{"patterns":[{"pattern":"mechanism","domains":["category"],"evidence":["case_id"],"scenes":["world/interactive+scene"]}]}` |
| `config/plan.json` | `{"orders":{"world":{"interactive+scene":12}}}`; sum equals the task budget |
| `config/default.yaml` | Scene parameters; provider/user-model/resource settings are fixed |
| `env/`, `config/`, `notes/` | Editable, confined to this independent run |
| `code/`, `examples/`, `evolve_context/`, history/results/logs, `.git/` | Read-only during coding; controller owns revisions |
| External services, credentials, sealed data, other runs | Not accessible; never change host Codex/CCP state |

Read the neutral examples as needed: `staged_update.py`, `private_choice.py`, `actor_handoff.py`, `deferred_followup.py`. They do not enter formal production automatically. Keep prose paragraphs on one source line and new note filenames lowercase snake_case. Count completed train/eval updates, not attempts; wall time includes all stages and pauses.
