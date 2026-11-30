"""Small controller-owned evidence index; agent hypotheses remain in notes/."""
from __future__ import annotations

import json
from pathlib import Path

from .workspace import now, write_json


def correctness_findings(run) -> list[dict]:
    """Index existing evidence, not a second mutable issue tracker or judge."""
    findings = {}
    for pattern in ("out/bootstrap/*/quality.json", "out/inner/*/*/quality.json",
                    "out/inner/*/*/result.json", "rounds/*/data/quality.json"):
        for path in sorted(run.root.glob(pattern)):
            data = json.loads(path.read_text())
            for issue in data.get("issues", []) + data.get("findings", []):
                if issue.get("status") not in ("defect", "uncertain", "disagreement", "behavior", "review_error"):
                    continue
                key = (issue["group"], issue["reason"])
                findings[key] = {**issue, "record": str(path.relative_to(run.root))}
    return list(findings.values())


def iteration_history(run) -> None:
    """Index main/worker handoffs and external acceptance without copying large artifacts."""
    root = run.root
    (root / "evolve_context/iterations").mkdir(parents=True, exist_ok=True)
    indexed = {}
    for path in sorted((root / "evolve_context/sessions").glob("*.json")):
        session = json.loads(path.read_text())
        if not session.get("archive"):
            continue
        archive = root / session["archive"]
        iteration = session["iteration"]
        acceptance = {"state": "awaiting_validation", "authority": "external controller"}
        if session.get("handoff") != "complete":
            acceptance["state"] = "session_running" if "exit_code" not in session else "handoff_incomplete"
        else:
            source = (root / "out/bootstrap/feedback.json" if iteration == "bootstrap" else
                      root / "out/inner" / f"{session['search_index']:03d}" / "feedback.json")
            index = session.get("construction_attempt") if iteration == "bootstrap" else session.get("attempt")
            if source.is_file() and index is not None:
                feedback = json.loads(source.read_text())
                attempt = next((row for row in feedback.get("attempts", []) if row.get("attempt") == index), None)
                if attempt:
                    acceptance.update({key: attempt[key] for key in
                        ("state", "decision", "revision", "admitted", "reason", "issues", "evidence") if key in attempt})
                    acceptance["source"] = str(source.relative_to(root))
        write_json(archive / "acceptance.json", acceptance)
        indexed.setdefault(iteration, []).append({"session": str(path.relative_to(root)),
            "archive": session["archive"], "handoff": session.get("handoff"), "acceptance": acceptance["state"]})
    outcomes = [json.loads(path.read_text()) for path in root.glob("rounds/*/analysis/outcome.json")]
    for outcome in outcomes:
        if type(outcome.get("update")) is int:
            indexed.setdefault(f"{outcome['update']:03d}", [])
    for iteration, attempts in indexed.items():
        update = None if iteration == "bootstrap" else int(iteration)
        write_json(root / "evolve_context/iterations" / iteration / "summary.json", {
            "target_update": update, "attempts": attempts,
            "outcomes": [row for row in outcomes if update is not None and row.get("update") == update],
            "rule": "Worker self-checks and the coordinator's handoff are not external training admission."})


def refresh(run) -> None:
    root = run.root
    context = root / "evolve_context"
    state = run.meta.get("evolution", {})
    iteration_history(run)
    saved_config = root / ".service/experiment_config.json"
    profile = json.loads(saved_config.read_text()) if saved_config.is_file() else {}
    rl = profile.get("rl", {})
    from .coverage import inspect
    coverage = inspect(run)
    coverage["bootstrap_validation"] = state.get("bootstrap")
    coverage["bootstrap_feedback"] = "out/bootstrap/feedback.json"
    write_json(context / "coverage.json", coverage)

    def read(relative):
        path = root / relative
        return json.loads(path.read_text()) if path.is_file() else None

    def entries(pattern):
        return [{"path": str(path.relative_to(root)), "summary": json.loads(path.read_text())}
                for path in sorted(root.glob(pattern))]

    write_json(context / "current.json", {
        "updated": now(), "authority": "controller facts", "setting": state.get("setting"),
        "completed_updates": state.get("completed", 0), "checkpoint": state.get("last_job") or "baseline",
        "target_updates": state.get("target_updates", state.get("search_limits", {}).get("target_updates")),
        "evolution_stage": state.get("evolution_stage", "building"),
        "workflow_protocol": state.get("workflow_protocol"), "coverage": "evolve_context/coverage.json",
        "search_index": state.get("search_index", 0), "budget_limits": state.get("search_limits"),
        "protocol_migrations": state.get("protocol_migrations", []),
        "edit_objective": state.get("edit_objective", "Construct the initial Scene bank from dev task-distribution evidence; follow GUIDE."),
        "edit_budget": state.get("edit_budget"), "last_search": state.get("last_search"),
        "plan": read("config/plan.json"), "rl_samples_per_task": rl.get("n_samples_per_prompt", 8),
        "generation_concurrency": profile.get("generation", {}),
        "evolver": profile.get("evolver", {}), "iteration_history": "evolve_context/iterations"})
    timing = root / ".service/timing.jsonl"
    if timing.is_file():
        write_json(context / "timing.json", {"stages": [json.loads(line) for line in timing.read_text().splitlines()]})
    outcomes = entries("rounds/*/analysis/outcome.json")
    write_json(context / "benchmark_feedback.json", {
        "baseline": "rounds/baseline/eval", "rounds": outcomes,
        "boundary": "dev only; follow paths to actual agent-facing trajectories"})
    write_json(context / "rl_feedback.json", {
        "rounds": [{"path": entry["path"], "round": entry["summary"].get("round"),
                    "job_id": entry["summary"].get("job_id"), "training": entry["summary"].get("training")}
                   for entry in outcomes if entry["summary"].get("training")],
        "interpretation": "Online measurements belong to their sampling step/model, not the final checkpoint. Never reuse samples."})
    write_json(context / "inner_history.json", {
        "bootstrap": read("out/bootstrap/feedback.json"), "searches": entries("out/inner/*/feedback.json"),
        "correctness_findings": correctness_findings(run),
        "interpretation": "Historical diagnostic leads, not automatic proof of a current defect or its repair. Read the actual evidence; never erase a counterexample with a different successful sample."})
    from . import versioning
    history = versioning.git(root, "log", "--format=%H%x09%cI%x09%s", "--",
                             "notes/lessons.md", "notes/next_steps.md").stdout.splitlines()
    write_json(context / "lessons.json", {
        "agent_hypotheses": "notes/lessons.md", "operator_observations": "notes/operator_observations.md",
        "candidate_notes": [str(path.relative_to(root)) for path in sorted((root / "notes").glob("*.md"))],
        "note_history": [dict(zip(("revision", "date", "summary"), line.split("\t", 2))) for line in history],
        "history_access": "git show <revision>:notes/lessons.md (or notes/next_steps.md)",
        "rule": "Agent-written conclusions are hypotheses unless linked to controller evidence."})
    write_json(context / "next_steps.json", {
        "latest_decision": state.get("last_search"), "agent_proposal": "notes/next_steps.md",
        "objective": state.get("edit_objective"), "unverified_is_not_impossible": True})
