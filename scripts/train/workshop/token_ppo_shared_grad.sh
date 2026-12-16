#!/usr/bin/env bash
# WebShop token_ppo_shared_grad training with the existing Qwen2.5-1.5B method recipe.
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
MODEL_HOME=${MODEL_HOME:-"/nfs/dataset-ofs-prediction/rl_lab/liushiqi/llm/huggingface/models"}
export MODEL_HOME
export STUDENT_MODEL=${STUDENT_MODEL:-"${MODEL_HOME}/Qwen/Qwen2___5-1.5B-Instruct"}
export MODEL_SIZE=${MODEL_SIZE:-1.5b}
export DATASET=webshop
export EXP_NAME=${EXP_NAME:-token_ppo_shared_grad_qwen25_1.5b}
export TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-375}
export SAVE_FREQ=${SAVE_FREQ:-10}
export TEST_FREQ=${TEST_FREQ:-10}

# The method launcher supplies its algorithm settings, checkpoint resume,
# WebShop manifest paths, Ray setup, and output directories via base.sh.
exec "${SCRIPT_DIR}/../qwen25_1_5b/token_ppo_shared_grad.sh" "$@"
