# Benchmark packages

Each package provides an adapter returning normalized \`EvalCase\`s, a native runner, a frozen evaluation config and deterministic splits. Official benchmark checkouts are external inputs.

| package | metric | dev split | repeats | requirement |
|---|---|---:|---:|---|
| \`tau2\` | official pass rate | airline 25, retail 57, telecom 57 | 3 | Tau2 checkout + user simulator |
| \`bfcl\` | official accuracy | 4 categories x 100 | 3 | BFCL checkout + Python env |
| \`appworld\` | task goal completion | see \`split.json\` | 1 | AppWorld checkout + data |

\`split.json\` is the development half used during evolution; \`test_split.json\` is the held-out half where provided.

To add a benchmark, implement \`base.Benchmark\` and register it in \`registry.py\`.
