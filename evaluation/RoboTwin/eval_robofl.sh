#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="${ROOT}/third_party/peft:${ROOT}/src:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
: "${ROBOFL_CKPT:?Set ROBOFL_CKPT to a checkpoint directory containing config.json and stats.json}"
ARGS=("${ROOT}/evaluation/RoboTwin/inference.py"
    --args.ckpt-path="${ROBOFL_CKPT}" --args.base-model-path="${BASE_MODEL_PATH:-InternRobotics/InternVLA-A1-3B}"
    --args.task-config="${TASK_CONFIG:-demo_randomized}" --args.test-num="${TEST_NUM:-100}"
    --args.dtype="${DTYPE:-bfloat16}" --args.log-level="${LOG_LEVEL:-WARNING}"
    --args.output-dir="${OUTPUT_DIR:-${ROOT}/outputs/evaluation}")
if [[ -n "${TASK_IDX:-}" ]]; then ARGS+=(--args.task-idx="${TASK_IDX}");
else ARGS+=(--args.task-indices="${TASK_INDICES:-0-49}"); fi
if [[ "${COMPILE_INFERENCE:-false}" == false ]]; then ARGS+=(--args.no-compile-inference); fi
if [[ -n "${ROBOFL_NUM_EXPERTS:-}" ]]; then ARGS+=(--args.robofl-num-experts="${ROBOFL_NUM_EXPERTS}"); fi
if [[ -n "${ROBOFL_ROUTER_TOP_K:-}" ]]; then ARGS+=(--args.robofl-router-top-k="${ROBOFL_ROUTER_TOP_K}"); fi
if [[ "${1:-}" == --dry-run ]]; then printf '%q ' "${PYTHON:-python}" "${ARGS[@]}"; printf '\n'; exit 0; fi
exec "${PYTHON:-python}" "${ARGS[@]}" "$@"
