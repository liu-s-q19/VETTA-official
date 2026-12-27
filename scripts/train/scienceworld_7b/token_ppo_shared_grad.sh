#!/usr/bin/env bash
# ScienceWorld uses the common Qwen2.5 experiment recipe.
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export DATASET=scienceworld
export SAVE_FREQ=${SAVE_FREQ:-2}
MODEL_HOME=${MODEL_HOME:-"/nfs/dataset-ofs-nmgvoyagermodel-prediction/rl_lab/liushiqi/llm/huggingface/models"}
export STUDENT_MODEL=${STUDENT_MODEL:-"${MODEL_HOME}/ScienceWorld/early-experience-qwen2.5-7b/il"}
export MODEL_SIZE=${MODEL_SIZE:-7b}
export EXP_NAME=${EXP_NAME:-token_ppo_shared_grad_il7b}
exec "${SCRIPT_DIR}/../qwen25_1_5b/token_ppo_shared_grad.sh" --set "env.max_steps=100" "$@"
