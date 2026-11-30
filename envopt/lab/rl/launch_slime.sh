#!/usr/bin/env bash
# Executed on the Ray head after the controller has staged source and data.
set -euo pipefail

: "${SLIME_ENV_PREFIX:?}"
: "${SLIME_SOURCE:?}"
: "${MEGATRON_SOURCE:?}"
: "${ENVOPT_CONTROLLER_ROOT:?}"
: "${ENVOPT_RL_RUN_ROOT:?}"
: "${ENVOPT_RL_TASKS:?}"
: "${HF_CHECKPOINT:?}"
: "${REF_CHECKPOINT:?}"
: "${SLIME_LOAD_ROOT:?}"
: "${SLIME_SAVE_ROOT:?}"
: "${SLIME_HF_ROOT:?}"
: "${ACTOR_NUM_NODES:?}"
: "${GPUS_PER_NODE:?}"

source "${SLIME_SOURCE}/scripts/models/${MODEL_SCRIPT:-qwen3-4B-Instruct-2507.sh}"
total_gpus=$((ACTOR_NUM_NODES * GPUS_PER_NODE))
global_batch_size=$((ROLLOUT_BATCH_SIZE * N_SAMPLES_PER_PROMPT))

# Ray workers do not inherit the interactive shell used to build the conda
# prefix. SGLang/FlashInfer JITs during CUDA-graph capture, so all actors need
# the prefix's toolkit and compiler explicitly rather than falling back to the
# absent /usr/local/cuda.
export CUDA_HOME="${SLIME_ENV_PREFIX}"
export PATH="${SLIME_ENV_PREFIX}/bin:${PATH}"
export CC="${SLIME_ENV_PREFIX}/bin/x86_64-conda-linux-gnu-cc"
export CXX="${SLIME_ENV_PREFIX}/bin/x86_64-conda-linux-gnu-c++"
export TRITON_PTXAS_PATH="${SLIME_ENV_PREFIX}/bin/ptxas"
export NVCC_PREPEND_FLAGS="-ccbin=${CXX}"
export LIBRARY_PATH="${SLIME_ENV_PREFIX}/targets/x86_64-linux/lib/stubs:${LIBRARY_PATH:-}"
export LD_LIBRARY_PATH="${SLIME_ENV_PREFIX}/lib64:${SLIME_ENV_PREFIX}/lib:${LD_LIBRARY_PATH:-}"

runtime_env="$(${SLIME_ENV_PREFIX}/bin/python - <<'PY'
import json, os
keys = [
    "PYTHONPATH", "CUDA_DEVICE_MAX_CONNECTIONS", "ENVOPT_RL_RUN_ROOT",
    "ENVOPT_RL_USER_MODEL", "ENVOPT_RL_USER_BASE_URL", "ENVOPT_RL_USER_API_KEY",
    "ENVOPT_RL_USER_TEMPERATURE", "ENVOPT_RL_USER_REASONING_EFFORT",
    "ENVOPT_RL_TRAJECTORY_DIR",
    "ENVOPT_RL_JOB_TAG",
    "ENVOPT_RL_EPISODE_TIMEOUT_SEC", "ENVOPT_RL_MAX_POLICY_TURNS",
    "ENVOPT_RL_EPISODE_BUDGET_PROTOCOL",
    "ENVOPT_RL_OUTPUT_BUDGET_PROTOCOL",
    "ENVOPT_RL_EPISODE_CONCURRENCY",
    "ENVOPT_RL_ENABLE_THINKING", "ENVOPT_RL_POLICY_REQUEST_OPTIONS", "ENVOPT_RL_ROPE_SCALING",
    "ENVOPT_RL_REASONING_HISTORY",
    "CUDA_HOME", "PATH", "CC", "CXX", "TRITON_PTXAS_PATH",
    "NVCC_PREPEND_FLAGS", "LIBRARY_PATH", "LD_LIBRARY_PATH",
]
print(json.dumps({"env_vars": {key: os.environ[key] for key in keys if os.environ.get(key)}}))
PY
)"

args=(
  --actor-num-nodes "${ACTOR_NUM_NODES}"
  --actor-num-gpus-per-node "${GPUS_PER_NODE}"
  --num-gpus-per-node "${GPUS_PER_NODE}"
  --rollout-num-gpus "${total_gpus}"
  --colocate
  "${MODEL_ARGS[@]}"
  --hf-checkpoint "${HF_CHECKPOINT}"
  --ref-load "${REF_CHECKPOINT}"
  --load "${SLIME_LOAD_ROOT}"
  --save "${SLIME_SAVE_ROOT}"
  --save-hf "${SLIME_HF_ROOT}/rollout_{rollout_id}"
  --save-interval "${SAVE_INTERVAL}"
  --prompt-data "${ENVOPT_RL_TASKS}"
  --input-key id
  --metadata-key spec
  --data-source-path lab.rl.data_source.TaskDataSource
  --rollout-function-path lab.rl.data_source.generate_rollout
  --rollout-shuffle
  --num-rollout "${NUM_ROLLOUT}"
  --rollout-batch-size "${ROLLOUT_BATCH_SIZE}"
  --n-samples-per-prompt "${N_SAMPLES_PER_PROMPT}"
  --rollout-max-context-len "${ROLLOUT_MAX_CONTEXT_LEN}"
  --rollout-max-response-len "${ROLLOUT_MAX_RESPONSE_LEN}"
  --rollout-temperature "${ROLLOUT_TEMPERATURE}"
  --global-batch-size "${global_batch_size}"
  --balance-data
  --tensor-model-parallel-size "${TENSOR_MODEL_PARALLEL_SIZE}"
  --pipeline-model-parallel-size 1
  --context-parallel-size 1
  --expert-model-parallel-size 1
  --expert-tensor-parallel-size 1
  --recompute-granularity full
  --recompute-method uniform
  --recompute-num-layers 1
  --use-dynamic-batch-size
  --max-tokens-per-gpu "${MAX_TOKENS_PER_GPU}"
  --advantage-estimator grpo
  --use-kl-loss
  --kl-loss-coef "${KL_LOSS_COEF:?}"
  --kl-loss-type low_var_kl
  --entropy-coef 0.0
  --eps-clip 0.2
  --eps-clip-high 0.28
  --optimizer adam
  --lr "${LEARNING_RATE}"
  --lr-decay-style constant
  --weight-decay 0.1
  --adam-beta1 0.9
  --adam-beta2 0.98
  --attention-dropout 0.0
  --hidden-dropout 0.0
  --accumulate-allreduce-grads-in-fp32
  --attention-softmax-in-fp32
  --attention-backend flash
  --rollout-num-gpus-per-engine "${ROLLOUT_GPUS_PER_ENGINE}"
  --sglang-mem-fraction-static 0.7
  --sglang-tool-call-parser hermes
  --custom-generate-function-path lab.rl.generate.generate
  --custom-reward-post-process-path lab.rl.rewards.post_process
  --log-probs-chunk-size "${LOG_PROBS_CHUNK_SIZE}"
  --seed "${RL_SEED}"
)

if [[ -n "${ENVOPT_RL_ROPE_SCALING:-}" ]]; then
  args+=(--custom-model-provider-path lab.rl.model_provider.provide_model)
  args+=(--sglang-json-model-override-args "{\"rope_scaling\":${ENVOPT_RL_ROPE_SCALING},\"max_position_embeddings\":${ENVOPT_RL_EXTENDED_CONTEXT}}")
  args+=(--sglang-context-length "${ROLLOUT_MAX_CONTEXT_LEN}")
fi
if [[ -n "${SGLANG_REASONING_PARSER:-}" ]]; then
  args+=(--sglang-reasoning-parser "${SGLANG_REASONING_PARSER}")
fi

if [[ "${SAVE_OPTIMIZER:-1}" != "1" ]]; then
  args+=(--no-save-optim)
fi
if [[ "${RESUME_TRAINING:-0}" == "1" ]]; then
  # The new job extends the total number of iterations. Keep loaded Adam state
  # and its num_steps, but let this job supply the longer constant-LR schedule.
  args+=(--override-opt-param-scheduler)
fi

if [[ "${DEBUG_ROLLOUT_ONLY:-0}" == "1" ]]; then
  args+=(--debug-rollout-only --dump-details "${SLIME_SAVE_ROOT}/rollout_debug")
fi

exec "${SLIME_ENV_PREFIX}/bin/ray" job submit \
  --address=http://127.0.0.1:8265 \
  --submission-id "${ENVOPT_RL_SUBMISSION_ID:?}" --no-wait \
  --runtime-env-json="${runtime_env}" \
  -- "${SLIME_ENV_PREFIX}/bin/python" -u "${SLIME_SOURCE}/train.py" "${args[@]}"
