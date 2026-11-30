"""Normalize task rewards over episodes, never over their training segments."""
from __future__ import annotations

from collections import defaultdict
import json
import math
import os
from pathlib import Path
import statistics


def post_process(args, samples):
    """Slime hook after flattening; preserve original task/episode identities."""
    raw = [float(sample.get_reward_value(args)) for sample in samples]
    if not all(math.isfinite(value) for value in raw):
        raise ValueError("Non-finite episode reward")
    grouped = defaultdict(lambda: defaultdict(list))
    owners = {}
    for index, sample in enumerate(samples):
        group = sample.group_index
        episode = sample.rollout_id if sample.rollout_id is not None else sample.index
        if group is None or episode is None:
            raise ValueError("RL samples require original task and episode identities")
        if episode in owners and owners[episode] != group:
            raise ValueError("An episode was assigned to multiple task groups")
        owners[episode] = group
        grouped[group][episode].append(index)

    normalize = (args.rewards_normalization and args.advantage_estimator in
                 ("grpo", "gspo", "cispo", "reinforce_plus_plus_baseline"))
    scale = (normalize and args.grpo_std_normalization and
             args.advantage_estimator in ("grpo", "gspo", "cispo"))
    output = [0.0] * len(samples)
    evidence = []
    for group, episodes in grouped.items():
        if len(episodes) != args.n_samples_per_prompt:
            raise ValueError(f"Task group {group} has {len(episodes)} episodes, expected {args.n_samples_per_prompt}")
        rewards, valid = {}, {}
        for episode, indices in episodes.items():
            values = {raw[index] for index in indices}
            if len(values) != 1:
                raise ValueError("Segments of one episode have different terminal rewards")
            rewards[episode] = values.pop()
            valid[episode] = not any(samples[index].remove_sample for index in indices)
        observed = [rewards[episode] for episode in episodes if valid[episode]]
        mean = statistics.mean(observed) if observed else 0.0
        std = statistics.stdev(observed) if len(observed) > 1 else 0.0
        normalized = {}
        for episode, indices in episodes.items():
            value = rewards[episode] - mean if normalize else rewards[episode]
            if scale:
                value /= std + 1e-6
            normalized[episode] = value if valid[episode] else 0.0
            for index in indices:
                output[index] = normalized[episode]
        evidence.append({"group_index": group, "episodes": len(episodes),
                         "segments": sum(map(len, episodes.values())), "mean": mean, "std": std,
                         "rewards": rewards, "valid": valid, "normalized_rewards": normalized})
    directory = os.environ.get("ENVOPT_RL_TRAJECTORY_DIR")
    if directory:
        path = Path(directory).with_name("reward_groups.jsonl")
        with path.open("a") as stream:
            stream.write(json.dumps({"protocol": "task_episode_grpo_v1", "groups": evidence}) + "\n")
    return raw, output
