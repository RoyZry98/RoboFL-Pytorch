# RoboFL: Federated Expert Assembly for World Action Models

[![arXiv](https://img.shields.io/badge/arXiv-2609.34968-b31b1b.svg)](https://arxiv.org/abs/2609.34968)
![Python 3.10](https://img.shields.io/badge/Python-3.10-blue)
![PyTorch 2.7.1](https://img.shields.io/badge/PyTorch-2.7.1-EE4C2C)
[![RoboTwin 2.0](https://img.shields.io/badge/RoboTwin-2.0-27856A)](https://robotwin-platform.github.io/)

PyTorch implementation of **RoboFL** for federated training and simulation
evaluation on **RoboTwin 2.0**, built on InternVLA-A1-3B. This repository covers
the RoboTwin pipeline; it does not include the paper's RLBench or real-robot pipelines.

## Overview

RoboFL trains LoRA adapters on task-partitioned client data and assembles them
into a routed expert pool on the server. **Foresight-to-Action Routing
Distillation (FARD)** transfers routing signals from the understanding and
generation branches to the action branch. **Path-Consensus Expert Aggregation
(PCEA)** uses routing evidence across all three branches to weight complete
LoRA updates rather than averaging their factors separately.

```mermaid
flowchart LR
    C[Client LoRA training] -->|Client adapters| S[Server expert assembly and FARD]
    S -->|Routing evidence| A[Complete-update aggregation with PCEA]
    A --> R[Personalized client updates]
    R --> C
```

| Component | Code |
| --- | --- |
| Federated training and redistribution | [`lerobot_fl_robotwin.py`](src/lerobot/scripts/lerobot_fl_robotwin.py) |
| FARD and action routing | [`modeling_internvla_a1.py`](src/lerobot/policies/InternVLA_A1_3B/modeling_internvla_a1.py) |
| PCEA and complete-update aggregation | [`robofl_utils.py`](src/lerobot/utils/robofl_utils.py), [`robofl_weight_mapping.py`](src/lerobot/utils/robofl_weight_mapping.py) |
| RoboTwin evaluation | [`evaluation/RoboTwin/`](evaluation/RoboTwin/) |

## Installation

Use a dedicated Linux environment with Python 3.10 and a GPU compatible with
CUDA 12.8. Run the remaining commands from the repository root.

```bash
git clone https://github.com/RoyZry98/RoboFL-Pytorch.git
cd RoboFL-Pytorch
conda create -n robofl python=3.10
conda activate robofl
python -m pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e '.[test]'
```

The launchers select the bundled PEFT implementation. The policy imports its
adapted Qwen3-VL model directly; no files in the installed Transformers package
need to be changed. Model files are downloaded on demand using the standard
Hugging Face cache. Set `HF_HOME` to use a different cache.

### RoboTwin simulation

Evaluation also requires the RoboTwin simulator dependencies and assets. With
the environment activated, make sure `git`, `unzip`, `ninja`, and a CUDA toolkit
compatible with the installed PyTorch are available:

```bash
bash third_party/RoboTwin/script/_install.sh
bash third_party/RoboTwin/script/_download_assets.sh
```

The asset script downloads robot embodiments, objects, and textures from the
[RoboTwin dataset](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0) into
`third_party/RoboTwin/assets/`. Task, camera, and embodiment YAML files are already
included. The installer does not patch SAPIEN or MPLib.

## Dataset and model preparation

- **Training data:** RoboTwin 2.0 trajectories converted to LeRobot format.
  Place each dataset under `DATASET_ROOT` with `meta`, `data`, and `videos`
  subdirectories. Provide normalization statistics computed for delta actions.
- **Backbone:** [InternVLA-A1-3B](https://huggingface.co/InternRobotics/InternVLA-A1-3B).
  Set `PRETRAINED_PATH` or `BASE_MODEL_PATH` to use local weights for training
  or evaluation, respectively. The repository does not distribute model weights,
  datasets, simulator assets, or evaluation outputs.

## Training

```bash
DATASET_ROOT=./data/lerobot \
STATS_PATH=./data/lerobot/stats/aloha/delta/stats.json \
OUTPUT_DIR=./outputs/train \
NUM_GPUS=8 bash launch/train_robofl_robotwin.sh
```

If `DATASET_REPO_ID` is unset, the launcher discovers `robotwin/**/meta/info.json`
under `DATASET_ROOT` and keeps datasets with a `videos` directory. Otherwise,
pass a space-separated list of dataset IDs relative to `DATASET_ROOT`.
`FL_PARTITION=by_category` is the default; `FL_PARTITION=robofl_category` selects
the fixed 43-client-task / 7-server-task split. WandB is off by default.

| Variant | `ENABLE_FARD` | `ENABLE_PCEA` |
| --- | --- | --- |
| RoboFL (default) | `true` | `true` |
| FARD only | `true` | `false` |
| PCEA only | `false` | `true` |
| Both disabled | `false` | `false` |

Disabling PCEA uses uniform aggregation in the same complete-update space.
The state projection is averaged separately. Each training run records its
effective settings in `robofl_run_config.json`.

Training supports one node. Use `NUM_GPUS=1` to train clients sequentially on
one GPU. Server checkpoints are stored in `moe_model/` before the current round's
aggregation and redistribution. Full federated training resume is not supported.

## Evaluation

Point `ROBOFL_CKPT` to a server checkpoint containing the configuration,
weights, and `stats.json`. Replace `STEP` with the checkpoint directory name:

```bash
ROBOFL_CKPT=./outputs/train/checkpoints/STEP/moe_model \
CUDA_VISIBLE_DEVICES=0 TASK_IDX=0 TEST_NUM=100 \
bash evaluation/RoboTwin/eval_robofl.sh
```

- Without `TASK_IDX`, the launcher evaluates all 50 tasks. Set `TASK_INDICES=0,3,10`
  for a subset, or `TASK_CONFIG=demo_clean` for the clean setting. The default is
  `demo_randomized`.
- The evaluator applies RoboTwin's scripted-expert seed filter before running the
  policy. The success rate counts only policy rollouts on eligible episodes.
- Each invocation creates a new `outputs/evaluation/run-*` directory. It writes
  `eval_results.json`, `results.md`, and task-specific videos. `OUTPUT_DIR`
  selects a different parent directory. Pass `--args.no-save-videos` to skip videos.
- Optional MoE activation counts (`--args.action-moe-activation-path ./outputs/moe`)
  also go to a new run directory. Neither reports nor counts resume from previous
  files. Check `requested_task_count` against `num_tasks` for a complete run.

## Tests

```bash
PYTHONPATH="$PWD/third_party/peft:$PWD/src${PYTHONPATH:+:$PYTHONPATH}" \
  python -m pytest tests -q
```

## Citation

```bibtex
@article{zhang2026robofl,
  title   = {RoboFL: Federated Expert Assembly for World Action Models},
  author  = {Zhang, Rongyu and Fan, Ruizhi and Lou, Yunfan and Fang, Hengyu
             and Zheng, Shenli and Wu, Chenrui and Jin, Yili and Du, Li
             and Wang, Dan and Du, Yuan and Zhang, Shanghang},
  journal = {arXiv preprint arXiv:2609.34968},
  year    = {2026}
}
```

## License

See [NOTICE](NOTICE) for upstream sources and component licenses. The
[InternVLA-A1 license](LICENSE), [Apache 2.0 license](LICENSES/Apache-2.0.txt),
and [RoboTwin license](third_party/RoboTwin/LICENSE) are included with their
respective components. Downloaded models, datasets, and assets have their own terms.
