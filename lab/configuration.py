"""Run-owned service settings. Defaults initialize a run; they never resume it."""
from __future__ import annotations

import json
from pathlib import Path

import yaml


def construction_limits(profile, journal):
    """One quantity/budget contract for construction, controller and Lab admission."""
    limits = dict(profile['evolver']['construction_budget'])
    granted = journal.get('operator_limits')
    if granted is not None:
        if (not isinstance(granted, dict)
                or set(granted) - {'minimum_tasks'} != {'max_candidates', 'max_refills'}
                or any(type(granted[k]) is not int or granted[k] < limits[k]
                       for k in ('max_candidates', 'max_refills'))):
            raise ValueError('Invalid construction limits')
        limits.update(granted)
    minimum = limits.get('minimum_tasks', 96)
    if type(minimum) is not int or not 1 <= minimum <= 96:
        raise ValueError('Invalid minimum accepted Task count')
    if journal.get('minimum_tasks', 96) != minimum:
        raise ValueError('Saved construction minimum changed')
    fallback = journal.get('budget_fallback')
    if fallback is not None:
        if (limits.get('allow_underfilled_on_budget_exhaustion') is not True
                or not isinstance(fallback, dict)
                or fallback.get('reason') not in ('time_budget', 'candidate_budget', 'refill_budget', 'planning_blocked', 'planner_budget')
                or fallback.get('requested_minimum_tasks') != minimum
                or fallback.get('target') != journal.get('target')
                or type(fallback.get('accepted_at_exhaustion')) is not int
                or not 1 <= fallback['accepted_at_exhaustion'] <= 96):
            raise ValueError('Invalid budget-exhaustion acceptance receipt')
        limits['minimum_tasks'] = 1
    return limits


def experiment_config(root: Path, *, initialize: bool = False) -> dict:
    root = Path(root)
    meta = json.loads((root / "run.json").read_text())
    evolution = meta.get("evolution") or {}
    setting = evolution.get("setting") or {}
    path = root / ".service/experiment_config.json"
    if not path.is_file():
        if not initialize or evolution.get("completed") or evolution.get("last_job"):
            raise ValueError("Missing saved experiment configuration; do not resume from current defaults. Recover the recorded configuration explicitly first.")
        from . import service
        from control.workspace import write_json
        benchmark, trainer = setting["benchmark"], setting["trainer"]
        from . import models
        model_profile = setting.get('model_profile', models.DEFAULT)
        from . import eval_suite
        if setting.get('targets'):
            evaluation = eval_suite.compose({name: service._eval_config(name, model_profile=model_profile)
                                             for name in setting['targets']})
            target_serving = {name: yaml.safe_load(Path(child['serving_config']).read_text())
                              for name, child in evaluation['targets'].items()}
            filename = 'qwen3_4b_instruct_sampling.yaml' if model_profile == models.DEFAULT else model_profile + '.yaml'
            serving_config = yaml.safe_load((service.HERE / 'serving' / filename).read_text())
        else:
            evaluation = service._eval_config(benchmark, model_profile=model_profile)
            serving_config = yaml.safe_load(Path(evaluation['serving_config']).read_text())
        config = {"benchmark": benchmark, "trainer": trainer,
                  "model_profile": model_profile,
                  trainer: (models.training(service._expand(yaml.safe_load(service.RL_CONFIG.read_text())), model_profile) if trainer == "rl"
                            else service._sft_config(benchmark, None)),
                  "eval": evaluation, "generation": dict(service.SERVICE["generation"]),
                  "evolver": dict(service.SERVICE["evolver"]),
                  "serving": serving_config}
        if setting.get('targets'):
            config['target_serving'] = target_serving
            config['evolver']['analysis_merge'] = {'scope': 'per_benchmark'}
        write_json(path, config)
    else:
        config = json.loads(path.read_text())
    if (config["benchmark"] != setting.get("benchmark")
            or config["trainer"] != setting.get("trainer")):
        raise ValueError("Saved service configuration belongs to a different experiment setting")
    if config.get('model_profile', 'qwen3_4b_instruct') != setting.get('model_profile', 'qwen3_4b_instruct'):
        raise ValueError('Saved policy model profile differs; resume cannot change model families')
    from . import eval_suite
    if setting.get('targets'):
        if (not eval_suite.is_suite(config['eval']) or list(config['eval']['targets']) != setting['targets']
                or eval_suite.compose(config['eval']['targets']) != config['eval']):
            raise ValueError('Joint evaluation targets changed from the frozen setting')
    for key in (config["trainer"], "eval", "serving", "generation", "evolver"):
        if not isinstance(config.get(key), dict) or not config[key]:
            raise ValueError(f"Incomplete saved experiment configuration: {key}")
    if any(type(config["generation"].get(key)) is not int or config["generation"][key] < 1
           for key in ("task_concurrency", "policy_concurrency")):
        raise ValueError("Saved generation concurrency must be positive integers")
    if config["evolver"].get("mode") in ("direct_api", "persistent_planner"):
        from evolution.api import APIConfig
        evolver = config["evolver"]
        if 'analysis_merge' in evolver:
            from evolution.trajectory_analysis import MergeConfig
            policy = evolver['analysis_merge']
            if not isinstance(policy, dict) or set(policy) - set(MergeConfig.__dataclass_fields__):
                raise ValueError('Unknown analysis merge policy fields')
            MergeConfig(**policy)
        from evolution.components import from_profile
        if setting.get('components') is not None and setting.get('components') != from_profile(config):
            raise ValueError('Frozen method differs from the run setting')
        APIConfig(model=evolver["model"], reasoning=evolver["reasoning_effort"],
                  concurrency=evolver["concurrency"], max_tokens=evolver["max_tokens"],
                  stream_json=evolver.get("stream_json", False))
        for key in ("trajectory_concurrency", "merge_concurrency"):
            value = evolver.get(key, evolver["concurrency"])
            if type(value) is not int or value < 1:
                raise ValueError(f"Saved {key} must be a positive integer")
        if type(evolver.get("environment_budget", 10)) is not int or evolver.get("environment_budget", 10) < 1:
            raise ValueError("environment_budget must be a positive integer")
        if evolver.get('feedback_contract') not in (None, 'decision_brief_v1'):
            raise ValueError('Unknown saved planning feedback contract')
        if evolver.get('distribution_contract') not in (None, 'target_distribution_v1'):
            raise ValueError('Unknown saved training-distribution contract')
        if evolver.get('world_agent') is not None:
            from control.world_spec import validate_config
            validate_config(evolver['world_agent'])
            if evolver.get('distribution_contract') != 'target_distribution_v1':
                raise ValueError('Persistent world authors require the target-distribution coordinator')
        if evolver.get('distribution_contract'):
            bounds = evolver.get('construction_budget', {})
            if (set(bounds) - {'minimum_tasks', 'allow_underfilled_on_budget_exhaustion'} != {'max_refills', 'max_candidates', 'timeout_seconds'}
                    or type(bounds['max_refills']) is not int or bounds['max_refills'] < 0
                    or any(type(bounds[k]) is not int or bounds[k] < 1 for k in ('max_candidates', 'timeout_seconds'))
                    or setting.get('budget') != 96):
                raise ValueError('Target-distribution runs need a 96-Task target and explicit shared construction budgets')
            minimum = bounds.get('minimum_tasks', 96)
            if type(minimum) is not int or not 1 <= minimum <= 96:
                raise ValueError('minimum_tasks must be an integer between 1 and the 96-Task target')
            if type(bounds.get('allow_underfilled_on_budget_exhaustion', False)) is not bool:
                raise ValueError('Budget-exhaustion acceptance policy must be Boolean')
            if config['rl'].get('num_rollout') is not None:
                raise ValueError('Formal target-distribution runs train one complete pass over all accepted Tasks; no update-count override')
        if type(evolver.get('experience_max_words', 1500)) is not int or evolver.get('experience_max_words', 1500) < 1:
            raise ValueError('Experience summary budget must be a positive integer')
        if evolver["model"] not in ("gpt-6.1-terra", "gpt-5.5") or evolver["reasoning_effort"] != "high":
            raise ValueError("The evolver requires gpt-6.1-terra/high")
        if evolver.get("mode") == "persistent_planner" and (evolver.get("planner_model") not in ("gpt-6.2-astra", "gpt-6-astra")
                or evolver.get("planner_reasoning_effort") != "high"
                or type(evolver.get("session_timeout_seconds")) is not int or evolver["session_timeout_seconds"] < 1):
            raise ValueError("Persistent planning requires an explicitly supported Astra/high model and a positive session deadline")
    else:
        _validate_coding_profile(config["evolver"])
    eval_suite.resolve_serving(root, config, create=True)
    return config


def _validate_coding_profile(evolver):
    """Legacy profile validation remains at the protocol boundary only."""
    if type(evolver.get("max_workers")) is not int or evolver["max_workers"] < 1:
        raise ValueError("Saved evolver worker limit must be a positive integer")
    if type(evolver.get("allow_model_fallback", True)) is not bool:
        raise ValueError("allow_model_fallback must be a boolean")
    if (type(evolver.get("session_timeout_seconds")) is not int
            or evolver["session_timeout_seconds"] < 1):
        raise ValueError("Saved evolver session deadline must be a positive integer")
    from control.agent import models_for
    if (evolver.get("worker_model") not in models_for(evolver.get("main_model"))
            or evolver.get("reasoning_effort") != "high"):
        raise ValueError("Saved coding roles require supported models and high effort")
