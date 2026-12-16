#!/usr/bin/env bash
# Matched Turn-PPO run using the same Qwen2.5 setup as the PPO/token-PPO controls.
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
MODEL_HOME=${MODEL_HOME:-"/nfs/dataset-ofs-prediction/rl_lab/liushiqi/llm/huggingface/models"}
export MODEL_HOME
export STUDENT_MODEL=${STUDENT_MODEL:-"${MODEL_HOME}/Qwen/Qwen2___5-1.5B-Instruct"}
export MODEL_SIZE=${MODEL_SIZE:-1.5b}
export EXP_NAME=${EXP_NAME:-turn_ppo_qwen25_1.5b}
TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-250}
ENABLE_THINKING=${ENABLE_THINKING:-false}

export TOTAL_TRAINING_STEPS
source "${SCRIPT_DIR}/resume_latest.sh"
resume_latest_if_complete 1

exec "${SCRIPT_DIR}/../turn_ppo.sh" \
    --set "data.apply_chat_template_kwargs.enable_thinking=${ENABLE_THINKING}" \
    "$@"
