<div align="center">

# EnvOpt

**Improving agent policies by building the training environments they need**

[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

</div>

## ✨ Overview

EnvOpt improves a policy model by building training environments for it. Each iteration:

1. analyzes the policy's dev trajectories into a **behavior map**;
2. plans environments that target the weaknesses in that map;
3. builds, reviews and probes the environments with coding agents;
4. trains the policy with RL on the accepted tasks;
5. evaluates the new checkpoint on the dev split and feeds the result into the next iteration.

## 🚀 Quick Start

### Requirements

- One Linux machine with NVIDIA GPUs
- Docker and the `codex` CLI
- Python environments for vLLM, slime/Megatron and the benchmarks you use
- An OpenAI-compatible API endpoint

### Setup

```bash
export ENVOPT_API_URL=https://your-endpoint/v1
export ENVOPT_API_KEY=...
export ENVOPT_MODEL_DIR=/path/to/Qwen3-4B
export ENVOPT_REFERENCE_CHECKPOINT=/path/to/Qwen3-4B_torch_dist
export ENVOPT_WORK_ROOT=/path/to/scratch
export ENVOPT_CONDA_ENVS_DIR=/path/to/conda/envs
```

### Run

```bash
python -m lab.runtime.api_proxy &
python -m lab.baseline --benchmarks tau2 --splits dev --out runs/baseline-tau2
python -m control.evolve --benchmark tau2 --baseline runs/baseline-tau2/dev/tau2 \
    --method envopt --iterations 10
```

`control.evolve` starts the local lab service for training and evaluation. Jobs run one at a time on all local GPUs. Continue an interrupted run with:

```bash
python -m control.evolve --resume --run runs/<run-id>
```

To train one model against several benchmarks, pass `--targets targets.yaml`:

```yaml
targets:
  tau2: {baseline: runs/baseline-tau2/dev/tau2}
  bfcl: {baseline: runs/baseline-bfcl/dev/bfcl}
```

## 🧩 Pipeline

| Stage | Module | Output |
|---|---|---|
| Analyze | `evolution/trajectory_analysis.py` | Behavior map of the current policy |
| Plan | `control/planner.py` | Environment plan with target behaviors |
| Build / Review / Probe | `control/world_agent.py`, `control/distribution.py` | Accepted environments and tasks |
| Train | `lab/rl/` | New policy checkpoint |
| Evaluate | `lab/evaluation.py`, `lab/benchmarks/` | Dev results for the next iteration |

## 📚 Benchmarks

| Benchmark | Key | Source directory variable |
|---|---|---|
| τ²-bench | `tau2` | `TAU2_UPSTREAM_ROOT` |
| BFCL | `bfcl` | `BFCL_HOME` |
| AppWorld | `appworld` | `APPWORLD_HOME` |

Benchmark sources default to `../../benchmark-sources/<name>` relative to the repository.

## ⚙️ Configuration

| Variable | Meaning |
|---|---|
| `ENVOPT_API_URL` | OpenAI-compatible API base URL |
| `ENVOPT_API_KEY` | API key for that URL |
| `ENVOPT_PROXY_PORT` | Local API forwarding port (default `8812`) |
| `ENVOPT_MODEL_DIR` | Hugging Face directory of the initial policy |
| `ENVOPT_REFERENCE_CHECKPOINT` | Megatron `torch_dist` checkpoint of the same model |
| `ENVOPT_WORK_ROOT` | Scratch directory for RL staging and checkpoints |
| `ENVOPT_SLIME_ENV`, `ENVOPT_SLIME_SOURCE`, `ENVOPT_MEGATRON_SOURCE` | slime environment and sources |
| `ENVOPT_CONDA_ENVS_DIR` | Directory with the vLLM and benchmark environments |
| `ENVOPT_RUNS_ROOT` | Output directory for runs (default `runs/`) |

All model requests go through the local forwarder on `127.0.0.1:$ENVOPT_PROXY_PORT`. The API key stays in that process and is never mounted into agent containers. Lab, RL and serving defaults are in `lab/config.yaml`, `lab/rl/config.yaml` and `lab/serving/`.

### Layout

```
README.md      this file
control/       iteration loop, planner, builder/reviewer sessions, behavior probe
evolution/     API client, behavior map, agent guides and prompts
generation/    environment runtime, task episodes and verification
lab/           lab service, RL training, evaluation, benchmark adapters, serving
seed/          seed environments and worlds
configs/       example run configurations
examples/      example inputs
```

## 📄 Citation

```bibtex
@misc{huang2026envopt,
  title  = {EnvOpt: Closed-Loop Environment Optimization for Agent Post-Training},
  author = {Huang, Zisu and Zhang, Zicong and Xu, Jingwen and Wang, Rui and Yang, Yifan and Tian, Muzhao and Gao, Xuemei and Dai, Qi and Liu, Bei and Qiu, Kai and Chen, Dongdong and Zheng, Xiaoqing and Luo, Chong},
  year   = {2026}
}
```

## 🤝 Contributing

This project welcomes contributions and suggestions. Most contributions require you to agree to a Contributor License Agreement (CLA) declaring that you have the right to, and actually do, grant us the rights to use your contribution. For details, visit [https://cla.opensource.microsoft.com](https://cla.opensource.microsoft.com).

This project has adopted the [Microsoft Open Source Code of Conduct](https://opensource.microsoft.com/codeofconduct/). For more information see the [Code of Conduct FAQ](https://opensource.microsoft.com/codeofconduct/faq/) or contact [opencode@microsoft.com](mailto:opencode@microsoft.com) with any additional questions or comments.

## 📜 License

This project is released under the [MIT License](LICENSE).

## ™️ Trademarks

This project may contain trademarks or logos for projects, products, or services. Authorized use of Microsoft trademarks or logos is subject to and must follow [Microsoft's Trademark & Brand Guidelines](https://www.microsoft.com/en-us/legal/intellectualproperty/trademarks/usage/general). Use of Microsoft trademarks or logos in modified versions of this project must not cause confusion or imply Microsoft sponsorship. Any use of third-party trademarks or logos are subject to those third-party's policies.
