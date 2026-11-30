"""Explicit policy profiles; authoring, user simulators and graders are separate."""
from __future__ import annotations

import os
from copy import deepcopy
from pathlib import Path

DEFAULT = 'qwen3_4b_instruct'
EIGHT_B_PROFILES = ('qwen3_8b_thinking', 'qwen3_8b_nothinking')
PROFILES = (DEFAULT, *EIGHT_B_PROFILES)
YARN = {'rope_type': 'yarn', 'rope_theta': 1000000.0, 'factor': 4.0, 'original_max_position_embeddings': 32768}
THINKING_OUTPUT_TOKENS = 12288


def profile(name: str | None = None) -> dict:
    name = name or DEFAULT
    if name not in PROFILES:
        raise ValueError(f'Unknown policy model profile: {name}')
    thinking = name == 'qwen3_8b_thinking'
    eight_b = name in EIGHT_B_PROFILES
    model = 'Qwen3-8B' if eight_b else 'Qwen3-4B-Instruct-2507'
    models_root = os.environ.get('ENVOPT_MODELS_ROOT', 'models')
    return {'id': name, 'model_dir': os.environ.get('ENVOPT_MODEL_DIR') or f'{models_root}/{model}', 'thinking': thinking, 'reasoning_history': 'omit',
            'model_script': 'qwen3-8B.sh' if eight_b else 'qwen3-4B-Instruct-2507.sh',
            'reference_checkpoint': os.environ.get('ENVOPT_REFERENCE_CHECKPOINT') or os.path.abspath(
                os.path.join(os.environ.get('ENVOPT_WORK_ROOT', models_root), 'reference', f'{model}_torch_dist')),
            'architecture': {'model_type': 'qwen3', 'num_hidden_layers': 36,
                             'hidden_size': 4096 if eight_b else 2560,
                             'intermediate_size': 12288 if eight_b else 9728,
                             'num_attention_heads': 32, 'num_key_value_heads': 8,
                             'head_dim': 128, 'vocab_size': 151936,
                             'tie_word_embeddings': not eight_b},
            'rope_scaling': deepcopy(YARN) if eight_b else None}


def evaluation(config: dict, benchmark: str, name: str | None = None) -> dict:
    """Keep existing profiles unchanged; each 8B mode needs its own baseline."""
    selected = profile(name)
    result = deepcopy(config)
    if selected['id'] == DEFAULT:
        return result
    if benchmark not in {'tau2', 'bfcl', 'appworld'}:
        raise ValueError(f'No configured Qwen3-8B transport for {benchmark}')
    serving = selected['id'] + ('_bfcl.yaml' if benchmark == 'bfcl' else '.yaml')
    result['serving_config'] = str(Path(__file__).parent / 'serving' / serving)
    result['policy_model_profile'] = selected['id']
    extra = {'chat_template_kwargs': {'enable_thinking': selected['thinking']}, 'top_k': 20}
    if benchmark == 'tau2':
        result['tau2_bench']['message_protocol'] = 'tau2_empty_policy_error_v1'
        args = result['tau2_bench'].setdefault('llm_args_agent', {})
        args.update(temperature=0.6, top_p=0.95, top_k=20, max_tokens=THINKING_OUTPUT_TOKENS,
                    extra_body=extra, timeout=600)
    elif benchmark == 'bfcl':
        result['bfcl'].update(temperature=0.6, max_output_tokens=THINKING_OUTPUT_TOKENS,
                              policy_request={'top_p': 0.95, 'extra_body': extra})
    else:
        result['appworld'].update(temperature=0.6, top_p=0.95, max_tokens=THINKING_OUTPUT_TOKENS,
                                 request_timeout=600, policy_request={'extra_body': extra},
                                 message_transport='public_messages_v2')
    return result


def training(config: dict, name: str | None = None) -> dict:
    result = deepcopy(config)
    selected = profile(name)
    result.update(model_profile=selected['id'], model_dir=selected['model_dir'], base_model_dir=selected['model_dir'],
                  model_script=selected['model_script'], reference_checkpoint=selected['reference_checkpoint'],
                  enable_thinking=selected['thinking'], reasoning_parser='qwen3' if selected['thinking'] else None,
                  reasoning_history=selected['reasoning_history'],
                  rope_scaling=selected['rope_scaling'])
    if selected['id'] in EIGHT_B_PROFILES:
        result['rollout_max_response_len'] = THINKING_OUTPUT_TOKENS
        result['max_policy_turns'] = 32
        result['episode_timeout_sec'] = 600
        result['episode_budget_protocol'] = 'completed_turns_v1'
        result['tensor_model_parallel_size'] = 4
        result['rollout_gpus_per_engine'] = 2
    if selected['id'] == 'qwen3_8b_nothinking':
        result['stop_on_output_limit'] = True
    if selected['id'] == 'qwen3_8b_thinking':
        result.update(episode_timeout_sec=450,
                      output_budget_protocol='cutoff_zero_v1', user_end_protocol='dialogue_v2')
    return result


def validate_architecture(config: dict, name: str) -> None:
    expected = profile(name)['architecture']
    wrong = {key: {'expected': value, 'actual': config.get(key)}
             for key, value in expected.items() if config.get(key) != value}
    if wrong:
        raise ValueError(f'Checkpoint architecture does not match {name}: {wrong}')
