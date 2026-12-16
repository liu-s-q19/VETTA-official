#!/usr/bin/env bash
# Token-PPO with value gradients updating the shared actor backbone and value head.
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
METHOD=token_ppo_shared_grad
DATASET=${DATASET:-alfworld}
MODEL_SIZE=${MODEL_SIZE:-1.5b}
TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-250}
SAVE_FREQ=${SAVE_FREQ:-10}
TEST_FREQ=${TEST_FREQ:-10}
MODEL_HOME=${MODEL_HOME:-"/nfs/dataset-ofs-prediction/rl_lab/liushiqi/llm/huggingface/models"}
export MODEL_HOME
export STUDENT_MODEL=${STUDENT_MODEL:-"${MODEL_HOME}/Qwen/Qwen2___5-1.5B-Instruct"}
export EXP_NAME=${EXP_NAME:-token_ppo_shared_grad_qwen25_1.5b}
ENABLE_THINKING=${ENABLE_THINKING:-false}
METHOD_OVERRIDES=("algorithm.gamma=${GAMMA:-1.0}" "algorithm.lam=${LAM:-1.0}")
source "${SCRIPT_DIR}/resume_latest.sh"
resume_latest_if_complete 0
source "${SCRIPT_DIR}/../base.sh"
run_training --set "data.apply_chat_template_kwargs.enable_thinking=${ENABLE_THINKING}" "$@"
