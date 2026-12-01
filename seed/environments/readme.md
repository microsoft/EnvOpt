# Complete-environment starter banks

These are reusable executable assets, not saved training tasks or rollout trajectories. Each experiment copies a bank and evolves its own independent versions. The original World/Scene seeds remain available to the legacy controller; the direct-API controller selects these banks explicitly.

The initial BFCL bank contains six API-authored environments: current-directory file workflows, exact-byte measurements with cross-turn carryover, delayed tool recovery/message delivery, sent-message history, trading/watchlist operations, and lookup failure/recovery boundaries. It is an integration seed inferred from four dev cases plus external code grounding, not a claim of complete BFCL distribution reconstruction. Full dev analysis is needed to expand it.

Construction checks passed for 16 sampled Tasks without any student or teacher episodes. Natural-language deliverables use explicit deferred Rubric criteria; state/artifact goals remain programmatic. These checks do not prove all task semantics, user interactions or future parameter combinations correct. See bfcl.json for provenance and hashes.
