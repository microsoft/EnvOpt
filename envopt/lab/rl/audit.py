"""Summarize actual RL episodes and gradients, without equating launch with learning."""
from __future__ import annotations

from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
import statistics
import tarfile


def reward_audit(directory: Path, expected: dict, samples_per_prompt: int) -> dict:
    """Recompute the episode-level normalization from independent rollout records."""
    observed, problems = {}, []
    for path in sorted(directory.glob("reward-groups-node-*.jsonl")):
        for line in path.read_text().splitlines():
            record = json.loads(line)
            if record.get("protocol") != "task_episode_grpo_v1":
                problems.append("unknown_reward_protocol")
            for group in record["groups"]:
                key = group["group_index"]
                if key in observed:
                    problems.append(f"duplicate_group:{key}")
                observed[key] = group
    for key, episodes in expected.items():
        group = observed.get(key)
        if group is None:
            problems.append(f"missing_group:{key}")
            continue
        if set(group["rewards"]) != set(episodes) or len(episodes) != samples_per_prompt:
            problems.append(f"episode_membership:{key}")
            continue
        values = [row["reward"] for row in episodes.values() if row["valid"]]
        mean = statistics.mean(values) if values else 0.0
        std = statistics.stdev(values) if len(values) > 1 else 0.0
        for episode, row in episodes.items():
            wanted = (row["reward"] - mean) / (std + 1e-6) if row["valid"] else 0.0
            actual = group["normalized_rewards"].get(episode)
            if (group["rewards"].get(episode) != row["reward"]
                    or group["valid"].get(episode) != row["valid"]
                    or actual is None or not math.isfinite(actual) or abs(actual - wanted) > 1e-6):
                problems.append(f"episode_normalization:{key}:{episode}")
    if set(observed) - set(expected):
        problems.append("unknown_task_groups")
    return {"protocol": "task_episode_grpo_v1", "groups": len(observed),
            "complete": bool(expected) and not problems, "problems": problems}


def training_steps(path: Path) -> list[dict]:
    return training_steps_from_text(path.read_text(errors="replace")) if path.is_file() else []


def training_steps_from_text(text: str) -> list[dict]:
    steps = []
    pattern = re.compile(r"['\"]train/(loss|pg_loss|grad_norm|step|kl_loss|ppo_kl|entropy_loss|pg_clipfrac|global_batch_size|lr-pg_[01])['\"]:\s*"
                         r"([+-]?(?:nan|inf|\d+(?:\.\d*)?(?:e[+-]?\d+)?))", re.I)
    for line in text.splitlines():
        row = {key: float(value) for key, value in pattern.findall(line)}
        if "grad_norm" in row:
            steps.append(row)
    return steps


def write_audit(directory: Path) -> dict:
    budget_path = directory / "training_budget.json"
    budget = json.loads(budget_path.read_text()) if budget_path.is_file() else {}
    expected = int(budget.get("samples_per_prompt") or 0)
    episodes = segments = removed = policy_tokens = observation_tokens = 0
    tasks, sessions = set(), set()
    nodes, rewards, scenes = Counter(), Counter(), defaultdict(Counter)
    groups, problems = defaultdict(list), []
    group_scenes, group_provenance, group_attempts = {}, {}, Counter()
    normalization_inputs = defaultdict(dict)
    capture_required = budget.get("trajectory_protocol") == "lossless_policy_turns_v1"
    message_required = budget.get("interaction_protocol") == "full_assistant_message_v1"
    capture_problems, captured_tokens, captured_turns = [], 0, 0
    execution, execution_problems = [], []
    terminations, budget_samples = Counter(), Counter()
    output_budget_problems = []
    for path in sorted(directory.glob("rollouts-node-*.tar.gz")):
        with tarfile.open(path) as archive:
            for member in archive:
                if not member.isfile() or not member.name.endswith(".json"):
                    continue
                with archive.extractfile(member) as stream:
                    row = json.load(stream)
                sid = row["session_id"]
                if sid in sessions:
                    problems.append(f"duplicate_session:{sid}")
                    continue
                sessions.add(sid)
                tasks.add(row["task_id"])
                episodes += 1
                nodes[path.name] += 1
                scene = row.get("scene", "")
                group = (row.get("group_index"), row["task_id"])
                group_attempts[group] += 1
                groups[group]  # Keep wholly aborted groups visible as well.
                group_scenes[group] = scene
                group_provenance[group] = {"world": row.get("world"), "parameters": row.get("parameters", {}),
                                          "model_initialization": budget.get("load_checkpoint") or row.get("sampling_model"),
                                          "sampling_group": row.get("sampling_group", row.get("group_index"))}
                scenes[scene]["episodes"] += 1
                calls = row.get("calls") or []
                failed_calls = sum(call.get("ok") is False for call in calls)
                scenes[scene]["tool_calls"] += len(calls)
                scenes[scene]["failed_tool_calls"] += failed_calls
                interacted = sum(m.get("role") == "user" for m in row.get("messages", [])) > 1
                scenes[scene]["episodes_with_user_reply"] += int(interacted)
                samples = row.get("samples") or []
                aborted = bool(row.get("error") or row.get("abort_reason"))
                aborted |= any(sample.get("remove_sample") for sample in samples)
                termination = row.get('termination') or 'unknown'
                terminations[termination] += 1
                if (budget.get('output_budget_protocol') == 'unfinished_zero_v1'
                        and termination == 'output_limit' and not aborted
                        and not row.get('passed') and row.get('reward') != 0):
                    output_budget_problems.append(sid)
                if (budget.get('output_budget_protocol') == 'cutoff_zero_v1'
                        and termination in ('output_limit', 'turn_limit', 'time_budget', 'context_limit')
                        and not aborted and (row.get('passed') or row.get('reward') != 0)):
                    output_budget_problems.append(sid)
                if termination == 'time_budget':
                    budget_samples['excluded' if aborted else 'trained'] += 1
                    if not aborted:
                        budget_samples['policy_tokens'] += sum(sum(s.get('loss_mask') or []) for s in samples)
                timing = row.get('execution_timing') or {}
                if timing.get('worker_finished'):
                    fields = ('queue_seconds', 'started_epoch', 'execution_seconds', 'concurrency')
                    if all(type(timing.get(k)) in (int, float) and math.isfinite(timing[k]) and timing[k] >= 0 for k in fields):
                        execution.append({'node':path.name, **timing})
                    else:
                        execution_problems.append(f'invalid_execution_timing:{sid}')
                elif not aborted and budget.get('episode_execution_protocol') == 'bounded_admission_v1':
                    execution_problems.append(f'missing_completed_worker:{sid}')
                capture = row.get("token_capture")
                if capture and capture.get("exact_match") is not True:
                    capture_problems.append(f"capture_mismatch:{sid}")
                if capture and message_required and capture.get("message_match") is not True:
                    capture_problems.append(f"message_mismatch:{sid}")
                if not aborted:
                    if capture_required and not capture:
                        capture_problems.append(f"missing_capture:{sid}")
                    elif capture:
                        actual_tokens = sum(sum(sample.get("loss_mask") or []) for sample in samples)
                        if (capture.get("captured_tokens") != actual_tokens
                                or capture.get("trained_tokens") != actual_tokens):
                            capture_problems.append(f"capture_token_count:{sid}")
                        captured_tokens += int(capture.get("captured_tokens", 0))
                        captured_turns += int(capture.get("turns", 0))
                normalization_inputs[row["group_index"]][str(row["sample_index"])] = {
                    "reward": float(samples[0]["reward"]) if samples else 0.0, "valid": not aborted}
                if aborted:
                    removed += 1
                    scenes[scene]["aborted"] += 1
                elif samples:
                    reward = float(samples[0]["reward"])
                    if not math.isfinite(reward) or not 0 <= reward <= 1:
                        problems.append(f"invalid_task_reward:{sid}")
                    if row.get('scoring_mode') == 'final_binary_v1' and (
                            reward not in (0.0, 1.0) or type(row.get('passed')) is not bool
                            or reward != float(row['passed'])):
                        problems.append(f"invalid_binary_verdict:{sid}")
                    if row.get("reward") is not None and any(float(s["reward"]) != row["reward"] for s in samples):
                        problems.append(f"verifier_sample_reward_mismatch:{sid}")
                    rewards[str(reward)] += 1
                    groups[(row.get("group_index"), row["task_id"])].append(reward)
                    group_scenes[(row.get("group_index"), row["task_id"])] = scene
                    scenes[scene]["successes"] += int(reward == 1.0)
                    scenes[scene]["successful_episodes_with_user_reply"] += int(reward == 1.0 and interacted)
                    scenes[scene]["successful_episodes_with_tool_errors"] += int(reward == 1.0 and failed_calls > 0)
                for sample in samples:
                    segments += 1
                    mask = sample.get("loss_mask") or []
                    probs = sample.get("rollout_log_probs") or []
                    length = sample.get("response_length", 0)
                    if (length != len(mask) or length != len(probs)
                            or len(sample.get("tokens") or []) < length
                            or any(value not in (0, 1) for value in mask)
                            or not all(math.isfinite(float(value)) for value in probs)):
                        problems.append(f"invalid_token_mask:{sid}")
                    if not aborted:
                        policy_tokens += sum(mask)
                        observation_tokens += len(mask) - sum(mask)
    steps = training_steps(directory / "slime.log")
    for key, values in groups.items():
        scene = scenes[group_scenes[key]]
        scene["groups"] += 1
        if expected and len(values) != expected:
            scene["incomplete_groups"] += 1
            continue
        scene["mixed_groups"] += int(len(set(values)) > 1)
        scene["all_failed_groups"] += int(all(value == 0 for value in values))
        scene["all_success_groups"] += int(all(value == 1 for value in values))
    recent = defaultdict(Counter)
    recent_keys = sorted(groups, key=lambda key: int(key[0]) if key[0] is not None else -1)[-16:]
    for key in recent_keys:
        values = groups[key]
        row = recent[group_scenes[key]]
        row["groups"] += 1
        row["episodes"] += len(values)
        row["successes"] += sum(value == 1.0 for value in values)
        row["mixed_groups"] += int(len(set(values)) > 1)
    finite = bool(steps) and all(math.isfinite(v) for step in steps for v in step.values())
    peaks = {}
    for node in {row['node'] for row in execution}:
        events = []
        for row in execution:
            if row['node'] == node:
                events += [(row['started_epoch'], 1), (row['started_epoch']+row['execution_seconds'], -1)]
        active = peak = 0
        for _, delta in sorted(events):
            active += delta
            peak = max(peak, active)
        peaks[node] = peak
    summary = {
        "recorded_episodes": episodes, "recorded_segments": segments,
        "expected_samples_per_prompt": expected, "training_budget": budget,
        "task_groups": [{"task_id": key[1], "group_index": key[0], "scene": group_scenes[key],
                         "successes": sum(v == 1 for v in values), "samples": group_attempts[key],
                         "valid_rewards": len(values), "aborted": group_attempts[key] - len(values),
                         "complete": not expected or len(values) == expected,
                         **group_provenance[key]} for key, values in groups.items()],
        "unique_tasks": len(tasks), "aborted_episodes": removed,
        "reward_counts": dict(rewards), "scenes": dict(scenes),
        "recent_group_window": len(recent_keys), "recent_scenes": dict(recent),
        "episode_execution": {"protocol":budget.get('episode_execution_protocol'), "recorded":len(execution),
            "peak_by_node":peaks, "queue_seconds_mean":statistics.mean(r['queue_seconds'] for r in execution) if execution else None,
            "queue_seconds_max":max((r['queue_seconds'] for r in execution), default=None),
            "cancelled":sum(bool(r.get('cancelled')) for r in execution), "problems":execution_problems},
        "episode_budget": {'protocol': budget.get('episode_budget_protocol', 'legacy_abort'),
            'output_protocol': budget.get('output_budget_protocol', 'legacy'),
            'max_output_tokens': budget.get('max_output_tokens'),
            'output_budget_problems': output_budget_problems,
            'seconds': budget.get('episode_execution_timeout_sec'), 'terminations': dict(terminations),
            'truncated_samples': dict(budget_samples),
            'interaction_seconds_max': max((r['interaction_seconds'] for r in execution
                                           if r.get('interaction_seconds') is not None), default=None)},
        "recency_note": "Recent online outcomes are feedback, not a fixed-checkpoint estimate or proof of learning progress.",
        "tool_error_note": "Ordinary tool errors/recovery describe behavior; they do not change reward or count as infrastructure aborts.",
        "rollout_record_locations": dict(nodes),
        "groups_with_reward_variation": sum(len(set(values)) > 1 and (not expected or len(values) == expected) for values in groups.values()),
        "policy_tokens": policy_tokens, "observation_tokens_in_response_region": observation_tokens,
        "token_mask_problems": problems, "training_steps": steps,
        "token_capture": {"protocol": budget.get("trajectory_protocol"), "required": capture_required,
                          "interaction_protocol": budget.get("interaction_protocol"),
                          "complete": capture_required and episodes > removed and not capture_problems,
                          "captured_policy_tokens": captured_tokens, "captured_turns": captured_turns,
                          "problems": capture_problems},
        "finite_training_metrics": finite,
        "nonzero_gradient_observed": finite and any(step["grad_norm"] > 0 for step in steps),
        "note": "Recorded rollout locations do not prove engine placement. Weight changes and optimizer resume require separate evidence.",
    }
    comparison = directory / "parameter_update.json"
    if comparison.is_file():
        evidence = json.loads(comparison.read_text())
        summary["weights_changed"] = evidence["weights_changed"]
        summary["compared_tensors"] = len(evidence["tensors"])
        summary["maximum_parameter_difference"] = max(r["max_abs_diff"] for r in evidence["tensors"])
    if budget.get("reward_protocol") == "task_episode_grpo_v1":
        summary["reward_normalization"] = reward_audit(directory, normalization_inputs, expected)
    if budget.get("dataset_batch_protocol") == "finite_tail_v1":
        counts = budget['tasks_per_update']
        batch_problems = []
        actual_groups = []
        for path in sorted(directory.glob('reward-groups-node-*.jsonl')):
            for line in path.read_text().splitlines():
                batch = json.loads(line)['groups']
                actual_groups.append((min(g['group_index'] for g in batch), len(batch)))
        if [size for _, size in sorted(actual_groups)] != counts:
            batch_problems.append('sampled_task_batches_differ')
        if episodes != budget['requested_episodes'] or len(tasks) != sum(counts) or len(groups) != sum(counts):
            batch_problems.append('missing_or_repeated_tasks_or_episodes')
        if any(attempts != expected for attempts in group_attempts.values()):
            batch_problems.append('incomplete_task_rollout_group')
        if [step.get('global_batch_size') for step in steps] != budget['episodes_per_update']:
            batch_problems.append('training_batch_sizes_differ')
        summary['batching'] = {'protocol': 'finite_tail_v1', 'complete': not batch_problems,
                              'tasks_per_update': counts, 'episodes_per_update': budget['episodes_per_update'],
                              'problems': batch_problems}
    (directory / "rollout_audit.json").write_text(json.dumps(summary, indent=2))
    return summary
