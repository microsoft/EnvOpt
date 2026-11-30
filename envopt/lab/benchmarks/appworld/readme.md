# AppWorld

Function-calling adapter for AppWorld (source revision `42b5bcf3cd334fee33f0c37c02070a9f5807add5`). The policy first selects up to 20 APIs, then solves the task with native tool calls against the official world; official state tests produce task goal completion (TGC) and scenario goal completion (SGC).

Evaluation profile: temperature 0, top_p 1, seed 100, 50 steps, 100k generated-token task budget, 8192 tokens per request.

Splits: dev is official train minus the three API-selector demonstration scenarios (81 tasks); test is official test_normal (168 tasks). Regenerate splits with:

```sh
python -m lab.benchmarks.appworld.split --upstream $APPWORLD_HOME --out lab/benchmarks/appworld
```

Setup: install AppWorld with `constraints.txt`, run `appworld install --repo` and `appworld download data`, then set `APPWORLD_HOME` and `APPWORLD_PYTHON`.
