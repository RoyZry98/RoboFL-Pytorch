#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${ROOT}/third_party/peft:${ROOT}/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export HF_HOME="${HF_HOME:-${XDG_CACHE_HOME:-${HOME}/.cache}/huggingface}"
export WANDB_MODE="${WANDB_MODE:-offline}"
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}" MASTER_PORT="${MASTER_PORT:-29502}"
export NUM_GPUS="${NUM_GPUS:-8}"
export FL_NUM_CLIENTS="${FL_NUM_CLIENTS:-8}" FL_CLIENT_GPUS="${FL_CLIENT_GPUS:-1}"
export FL_SEQUENTIAL_CLIENTS="${FL_SEQUENTIAL_CLIENTS:-false}"
export FL_LOCAL_STEPS="${FL_LOCAL_STEPS:-500}" FL_LOCAL_EPOCHS="${FL_LOCAL_EPOCHS:-1}"
export FL_NUM_ROUNDS="${FL_NUM_ROUNDS:-100}" FL_AGGREGATION="${FL_AGGREGATION:-fedavg}"
export FL_FEDPROX_MU="${FL_FEDPROX_MU:-0.01}"
# Select robofl_category for the fixed 43-client-task / 7-server-task split.
export FL_PARTITION="${FL_PARTITION:-by_category}"
export FL_DIRICHLET_ALPHA="${FL_DIRICHLET_ALPHA:-0.5}" FL_HELD_OUT_TASKS="${FL_HELD_OUT_TASKS:-5}"
export FL_SAVE_FREQ="${FL_SAVE_FREQ:-10}" FL_LOG_FREQ="${FL_LOG_FREQ:-200}" FL_SEED="${FL_SEED:-42}"
export ROBOFL_STEPS="${ROBOFL_STEPS:-500}" ROBOFL_BATCH_SIZE="${ROBOFL_BATCH_SIZE:-8}"
export ROBOFL_NUM_EXPERTS="${ROBOFL_NUM_EXPERTS:-8}" ROBOFL_ROUTER_TOP_K="${ROBOFL_ROUTER_TOP_K:-4}"
export ROBOFL_SAVE_FREQ="${ROBOFL_SAVE_FREQ:-5}"
export ENABLE_FARD="${ENABLE_FARD:-true}" ENABLE_PCEA="${ENABLE_PCEA:-true}"
export LAMBDA_FARD="${LAMBDA_FARD:-0.01}" FARD_WARMUP_ROUNDS="${FARD_WARMUP_ROUNDS:-10}"
DATASET_ROOT="${DATASET_ROOT:-${HF_LEROBOT_HOME:-${HF_HOME}/lerobot}}"
PRETRAINED_PATH="${PRETRAINED_PATH:-InternRobotics/InternVLA-A1-3B}"
STATS_PATH="${STATS_PATH:-${DATASET_ROOT}/stats/aloha/delta/stats.json}"
JOB_NAME="${JOB_NAME:-$(date +%Y_%m_%d_%H_%M_%S)-robofl-robotwin}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT}/outputs/${JOB_NAME}}"
PYTHON="${PYTHON:-python}"
if [[ -z "${DATASET_REPO_ID:-}" ]]; then
    DATASET_REPO_ID="$("${PYTHON}" - "${DATASET_ROOT}" <<'PY'
import sys
from pathlib import Path
root = Path(sys.argv[1])
print(' '.join(sorted(str(p.parent.parent.relative_to(root)) for p in (root/'robotwin').glob('**/meta/info.json') if (p.parent.parent/'videos').is_dir())))
PY
    )"
fi
[[ -n "${DATASET_REPO_ID}" ]] || { printf 'No RoboTwin datasets found under %s/robotwin\n' "${DATASET_ROOT}" >&2; exit 1; }
[[ "${NODE_COUNT:-1}" == 1 ]] || { printf 'This trainer currently supports single-node execution.\n' >&2; exit 1; }
ARGS=(--num_processes="${NUM_GPUS}" --num_machines=1 --machine_rank=0
    --main_process_ip="${MASTER_ADDR}" --main_process_port="${MASTER_PORT}")
if (( NUM_GPUS > 1 )); then ARGS+=(--multi_gpu); fi
ARGS+=("${ROOT}/src/lerobot/scripts/lerobot_fl_robotwin.py"
    --output_dir="${OUTPUT_DIR}" --job_name="${JOB_NAME}" --num_workers="${NUM_WORKERS:-12}"
    --policy.type=qwena1 --policy.repo_id=lerobot_lab/qwena1
    --policy.pretrained_path="${PRETRAINED_PATH}" --policy.push_to_hub=false
    --policy.gradient_checkpointing="${GRADIENT_CHECKPOINTING:-false}" --policy.dtype="${DTYPE:-bfloat16}"
    --policy.optimizer_lr="${LEARNING_RATE:-1.0e-4}" --policy.scheduler_warmup_steps=2500
    --policy.scheduler_decay_steps=50000 --policy.scheduler_decay_lr=1.0e-5
    --policy.freeze_vision_encoder=false --policy.train_expert_only=false --policy.train_vlm_only=false
    --policy.qwen3_vl_variant=qwen3_vl_28l --policy.action_expert_variant=qwen3_28l
    --policy.use_robofl=true --policy.use_lora=false
    --policy.robofl_num_experts="${ROBOFL_NUM_EXPERTS}" --policy.robofl_router_top_k="${ROBOFL_ROUTER_TOP_K}"
    --policy.lora_rank="${LORA_RANK:-16}" --policy.lora_alpha="${LORA_ALPHA:-32}" --policy.lora_dropout="${LORA_DROPOUT:-0.05}"
    --policy.lambda_aux="${LAMBDA_AUX:-0.001}"
    --policy.enable_fard="${ENABLE_FARD}" --policy.lambda_fard="${LAMBDA_FARD}"
    --policy.fard_warmup_rounds="${FARD_WARMUP_ROUNDS}" --policy.enable_pcea="${ENABLE_PCEA}"
    --dataset.type=qwena1 --dataset.repo_id="${DATASET_REPO_ID}" --dataset.root="${DATASET_ROOT}"
    --dataset.action_mode=delta --dataset.use_external_stats=true --dataset.external_stats_path="${STATS_PATH}"
    --seed="${FL_SEED}" --batch_size="${BATCH_SIZE:-32}"
    --steps="$((FL_NUM_ROUNDS * FL_LOCAL_STEPS * FL_LOCAL_EPOCHS))" --save_freq=10000 --resume=false
    --wandb.enable="${WANDB_ENABLE:-false}" --wandb.project=robofl_robotwin --wandb.mode="${WANDB_MODE}")
if [[ "${1:-}" == --dry-run ]]; then printf '%q ' "${PYTHON}" -m accelerate.commands.launch "${ARGS[@]}"; printf '\n'; exit 0; fi
exec "${PYTHON}" -m accelerate.commands.launch "${ARGS[@]}" "$@"
