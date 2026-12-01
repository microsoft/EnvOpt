"""Run-local YaRN configuration over the installed Megatron GPT implementation."""
from __future__ import annotations

from copy import copy
import json
import os


def yarn_config(config, scaling):
    if scaling.get('rope_type') != 'yarn' or float(scaling['factor']) < 1:
        raise ValueError('Only explicit YaRN scaling is supported by this provider')
    config.position_embedding_type = 'yarn'
    config.yarn_rotary_scaling_factor = float(scaling['factor'])
    config.yarn_original_max_position_embeddings = int(scaling['original_max_position_embeddings'])
    config.yarn_beta_fast = float(scaling.get('beta_fast', 32))
    config.yarn_beta_slow = float(scaling.get('beta_slow', 1))
    config.yarn_mscale = 1.0
    config.yarn_mscale_all_dim = 0.0
    config.yarn_correction_range_round_to_int = True
    config.apply_rope_fusion = False
    return config


def provide_model(pre_process=True, post_process=True, vp_stage=None):
    """Change only positional encoding; stock layer specs/weights remain intact."""
    from megatron.training import get_args
    from megatron.core.models.common.embeddings.yarn_rotary_pos_embedding import YarnRotaryEmbedding
    from slime.backends.megatron_utils.model_provider import _get_model_provider_func
    args = copy(get_args())
    args.custom_model_provider_path = None
    model = _get_model_provider_func(args)(pre_process=pre_process, post_process=post_process, vp_stage=vp_stage)
    scaling = json.loads(os.environ['ENVOPT_RL_ROPE_SCALING'])
    if float(scaling.get('rope_theta', args.rotary_base)) != float(args.rotary_base):
        raise ValueError('Training rotary base differs from the served model profile')
    cfg = yarn_config(model.config, scaling)
    for module in model.modules():
        other = getattr(module, 'config', None)
        if isinstance(other, type(cfg)) and other is not cfg:
            yarn_config(other, scaling)
    model.position_embedding_type = 'yarn'
    model.rotary_pos_emb = YarnRotaryEmbedding(
        kv_channels=cfg.kv_channels, rotary_percent=args.rotary_percent,
        rotary_interleaved=cfg.rotary_interleaved, rotary_base=args.rotary_base,
        scaling_factor=cfg.yarn_rotary_scaling_factor,
        original_max_position_embeddings=cfg.yarn_original_max_position_embeddings,
        beta_fast=cfg.yarn_beta_fast, beta_slow=cfg.yarn_beta_slow,
        mscale=cfg.yarn_mscale, mscale_all_dim=cfg.yarn_mscale_all_dim,
        correction_range_round_to_int=cfg.yarn_correction_range_round_to_int,
        use_cpu_initialization=cfg.use_cpu_initialization)
    return model
