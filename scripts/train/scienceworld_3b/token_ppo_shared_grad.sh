#!/usr/bin/env bash
# ScienceWorld uses the common Qwen2.5 experiment recipe.
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export DATASET=scienceworld
MODEL_HOME=${MODEL_HOME:-"/nfs/dataset-ofs-prediction/rl_lab/liushiqi/llm/huggingface/models"}
export STUDENT_MODEL=${STUDENT_MODEL:-"${MODEL_HOME}/Qwen/Qwen2___5-3B-Instruct"}
export MODEL_SIZE=${MODEL_SIZE:-3b}
export EXP_NAME=${EXP_NAME:-token_ppo_shared_grad_qwen25_3b}
exec "${SCRIPT_DIR}/../qwen25_1_5b/token_ppo_shared_grad.sh" "$@"
