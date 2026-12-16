#!/usr/bin/env bash
# Turn-PPO with value gradients updating the shared actor backbone and value head.
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
METHOD=turn_ppo_shared_grad
DATASET=${DATASET:-alfworld}
PROJECT_NAME=${PROJECT_NAME:-}
MODEL_SIZE=${MODEL_SIZE:-1.5b}
RUN_ID=${RUN_ID:-}
TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-250}
SAVE_FREQ=${SAVE_FREQ:-10}
TEST_FREQ=${TEST_FREQ:-10}
CKPTS_DIR=${CKPTS_DIR:-}
TENSORBOARD_DIR=${TENSORBOARD_DIR:-}
OUTPUT_DIR=${OUTPUT_DIR:-}
MODEL_HOME=${MODEL_HOME:-"/nfs/dataset-ofs-prediction/rl_lab/liushiqi/llm/huggingface/models"}
export MODEL_HOME
export STUDENT_MODEL=${STUDENT_MODEL:-"${MODEL_HOME}/Qwen/Qwen2___5-1.5B-Instruct"}
export EXP_NAME=${EXP_NAME:-turn_ppo_shared_grad_qwen25_1.5b}
ENABLE_THINKING=${ENABLE_THINKING:-false}
METHOD_OVERRIDES=("algorithm.gamma=${TURN_GAMMA:-0.95}" "algorithm.lam=${TURN_LAM:-0.95}")
source "${SCRIPT_DIR}/../base.sh"

# Re-running this launcher continues the existing experiment from its latest
# complete checkpoint. Shared actor/value weights and optimizer state live in
# the actor checkpoint; no separate critic directory is written.
if [[ ( "${MODE}" == train || "${MODE}" == config ) && -z "${RESUME:-}" ]]; then
  if [[ -f "${CKPTS_DIR}/latest_checkpointed_iteration.txt" &&
        -d "${CKPTS_DIR}/latest/actor" && -f "${CKPTS_DIR}/latest/data.pt" ]]; then
    RESUME="${CKPTS_DIR}/latest"
    export RESUME
    echo "[INFO] Resuming shared-gradient Turn-PPO from ${RESUME} (step $(<"${CKPTS_DIR}/latest_checkpointed_iteration.txt")); target=${TOTAL_TRAINING_STEPS}" >&2
  fi
fi

run_training --set "data.apply_chat_template_kwargs.enable_thinking=${ENABLE_THINKING}" "$@"
