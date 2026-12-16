#!/usr/bin/env bash
# Turn-PPO with a dual-controlled per-turn interaction cost.
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
METHOD=turn_ppo_cost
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
export EXP_NAME=${EXP_NAME:-turn_ppo_cost_qwen25_1.5b}
ENABLE_THINKING=${ENABLE_THINKING:-false}
TURN_GAMMA=${TURN_GAMMA:-0.95}
TURN_LAM=${TURN_LAM:-0.95}
TURN_BUDGET=${TURN_BUDGET:-15.0}
TURN_COST_DUAL_LR=${TURN_COST_DUAL_LR:-0.05}
TURN_COST_INITIAL_COEF=${TURN_COST_INITIAL_COEF:-0.0}
TURN_COST_MAX_COEF=${TURN_COST_MAX_COEF:-2.0}
METHOD_OVERRIDES=(
  "algorithm.gamma=${TURN_GAMMA}"
  "algorithm.lam=${TURN_LAM}"
  "algorithm.turn_cost.target_turns=${TURN_BUDGET}"
  "algorithm.turn_cost.dual_lr=${TURN_COST_DUAL_LR}"
  "algorithm.turn_cost.initial_coef=${TURN_COST_INITIAL_COEF}"
  "algorithm.turn_cost.max_coef=${TURN_COST_MAX_COEF}"
)
source "${SCRIPT_DIR}/../base.sh"
if [[ ( "${MODE}" == train || "${MODE}" == config ) && -z "${RESUME:-}" && -d "${CKPTS_DIR}" ]]; then
  if [[ "${MODE}" == train && -d "${CKPTS_DIR}/.latest_previous" && ! -e "${CKPTS_DIR}/latest" ]]; then
    RESUME="${CKPTS_DIR}/latest"
    export RESUME
    echo "[INFO] Recovering interrupted checkpoint swap before resuming ${RESUME}" >&2
  elif [[ -f "${CKPTS_DIR}/latest_checkpointed_iteration.txt" &&
        -d "${CKPTS_DIR}/latest/actor" &&
        -d "${CKPTS_DIR}/latest/critic" &&
        -f "${CKPTS_DIR}/latest/data.pt" &&
        -f "${CKPTS_DIR}/latest/turn_cost_controller.json" ]]; then
    RESUME="${CKPTS_DIR}/latest"
    export RESUME
    echo "[INFO] Resuming Turn-PPO cost from ${RESUME} (step $(<"${CKPTS_DIR}/latest_checkpointed_iteration.txt"))" >&2
  fi
fi
run_training --set "data.apply_chat_template_kwargs.enable_thinking=${ENABLE_THINKING}" "$@"
