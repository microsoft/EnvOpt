<div align="center">

# EnvOpt

**Improving agent policies by building the training environments they need**

[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/) [![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE) [![Project Page](https://img.shields.io/badge/Project-Page-1f6feb)](https://microsoft.github.io/EnvOpt/) [![arXiv](https://img.shields.io/badge/arXiv-2611.41901-b31b1b)](https://arxiv.org/abs/2611.41901) [![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Checkpoints%20%26%20Logs-ffd21e?logo=huggingface)](https://huggingface.co/collections/zisuh/envopt-4b-6b2e42d96ccbdabf315033ab)

</div>

<!-- agentopt-series-line:start -->
> 🧭 **EnvOpt is part of the AgentOpt series**, which covers each part of an agent system: [SkillLens](https://microsoft.github.io/SkillLens/) · [SkillOpt](https://microsoft.github.io/SkillOpt/) · [Resource2Skill](https://microsoft.github.io/Resource2Skill/) · **EnvOpt** · [EvalOpt](https://microsoft.github.io/EvalOpt/) · [Freehand](https://microsoft.github.io/FreeHand/). See the [AgentOpt series page](https://microsoft.github.io/SkillOpt/agentopt/).
<!-- agentopt-series-line:end -->

<!-- envopt-readme-overlay v2 -->
## 📰 News

- **[2026-12]** 🤗 Checkpoints and experiment logs released on [Hugging Face](https://huggingface.co/collections/zisuh/envopt-4b-6b2e42d96ccbdabf315033ab): Qwen3-4B trained with EnvOpt on [τ²-bench](https://huggingface.co/zisuh/EnvOpt-Qwen3-4B-Tau2), [BFCL](https://huggingface.co/zisuh/EnvOpt-Qwen3-4B-BFCL) and [AppWorld](https://huggingface.co/zisuh/EnvOpt-Qwen3-4B-AppWorld). Each repository includes the final and intermediate checkpoints and the complete experiment log of the run.
- **[2026-12]** Paper on [arXiv](https://arxiv.org/abs/2611.41901); code and [project page](https://microsoft.github.io/EnvOpt/) released.

## ✨ Overview

EnvOpt improves a policy model by building training environments for it. Each iteration:

1. analyzes the policy's dev trajectories into a **behavior map**;
2. plans environments that target the weaknesses in that map;
3. builds, reviews and probes the environments with coding agents;
4. trains the policy with RL on the accepted tasks;
5. evaluates the new checkpoint on the dev split and feeds the result into the next iteration.

<p align="center">
  <img src="docs/assets/framework.png" alt="EnvOpt framework: an outer loop of research context, planning, data generation (with an inner build-review loop) and RL training & evaluation" width="100%">
</p>
<p align="center"><em>The EnvOpt loop. A data agent turns the policy's behavior into a traceable behavioral map, plans environments for the training targets, builds and reviews them in an inner loop, trains the policy with online RL, and feeds the results into the next round.</em></p>

## 📊 Results

**Independent evolution.** Starting from the same policy, EnvOpt keeps improving over 10 rounds on τ²-Bench, BFCL-v4 (multi-turn) and AppWorld for Qwen3-4B, Qwen3-8B and Qwen3-30B-A3B, while a vanilla Codex data agent stalls or regresses.

<p align="center">
  <img src="docs/assets/evolution.png" alt="Evolution curves of EnvOpt vs. Codex-Vanilla across rounds" width="85%">
</p>

**Joint optimization.** One policy trained on environments built for all three benchmarks at once improves on every in-domain benchmark (a) and transfers to unseen tool-use benchmarks, ACEBench and API-Bank (b).

<p align="center">
  <img src="docs/assets/joint_optimization.png" alt="Joint optimization: in-domain results and OOD generalization" width="100%">
</p>

See the [paper (arXiv)](https://arxiv.org/abs/2611.41901) for the full setup and numbers.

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

<!-- agentopt-series:start -->
## 🧭 AgentOpt Series

EnvOpt is part of the **AgentOpt** series from Microsoft Research. Each project tackles one part of an agent system: its skills, its training environments, the evaluator that judges it, or the harness it runs in. Projects are listed by release date.

| Project | What it does | Paper | Code | Project page |
|---|---|---|---|---|
| SkillLens | Studies what makes model-generated skills useful, from experience to extraction to use | [arXiv](https://arxiv.org/abs/2605.23899) | [Code](https://github.com/microsoft/SkillLens) | [Project page](https://microsoft.github.io/SkillLens/) |
| SkillOpt | Trains reusable natural-language skills for frozen agents | [arXiv](https://arxiv.org/abs/2605.23904) | [Code](https://github.com/microsoft/SkillOpt) | [Project page](https://microsoft.github.io/SkillOpt/) |
| Resource2Skill | Distills human tutorials and resources into executable agent skills | [arXiv](https://arxiv.org/abs/2606.29538) | [Code](https://github.com/microsoft/Resource2Skill) | [Project page](https://microsoft.github.io/Resource2Skill/) |
| **EnvOpt** (this repo) | Builds the training environments an agent needs | [arXiv](https://arxiv.org/abs/2611.41901) | [Code](https://github.com/microsoft/EnvOpt) | [Project page](https://microsoft.github.io/EnvOpt/) |
| EvalOpt | Evolves evaluators for open-ended tasks from human feedback | [arXiv](https://arxiv.org/abs/2612.02431) | [Code](https://github.com/microsoft/EvalOpt) | [Project page](https://microsoft.github.io/EvalOpt/) |
| Freehand | An agent harness that leaves the decisions to the model | [arXiv](https://arxiv.org/abs/2612.02442) | [Code](https://github.com/microsoft/FreeHand) | [Project page](https://microsoft.github.io/FreeHand/) |

More AgentOpt projects are on the way. Overview: [AgentOpt series page](https://microsoft.github.io/SkillOpt/agentopt/).
<!-- agentopt-series:end -->

## 📄 Citation

```bibtex
@article{huang2026envopt,
  title  = {EnvOpt: Closed-Loop Environment Optimization for Agent Post-Training},
  author = {Huang, Zisu and Zhang, Zicong and Xu, Jingwen and Wang, Rui and Yang, Yifan and Tian, Muzhao and Gao, Xuemei and Dai, Qi and Liu, Bei and Qiu, Kai and Chen, Dongdong and Zheng, Xiaoqing and Luo, Chong},
  journal = {arXiv preprint arXiv:2611.41901},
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
