#!/usr/bin/env bash
METHOD=vetta
# Shared run settings: set a value here or override it in the launch environment.
DATASET=${DATASET:-alfworld}
PROJECT_NAME=${PROJECT_NAME:-}
MODEL_SIZE=${MODEL_SIZE:-}
EXP_NAME=${EXP_NAME:-} # e.g. EXP_NAME=vetta1n
RUN_ID=${RUN_ID:-}
TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-}
SAVE_FREQ=${SAVE_FREQ:-10}
TEST_FREQ=${TEST_FREQ:-10}
CKPTS_DIR=${CKPTS_DIR:-}
TENSORBOARD_DIR=${TENSORBOARD_DIR:-}
OUTPUT_DIR=${OUTPUT_DIR:-}
METHOD_OVERRIDES=("critic.model.override_config.num_hidden_layers=${CRITIC_LAYERS:-2}")
[[ -z "${TOKEN_RESIDUAL_SCALE:-}" ]] || METHOD_OVERRIDES+=("algorithm.hybrid_advantage.token_residual_scale=${TOKEN_RESIDUAL_SCALE}")
source "$(dirname -- "${BASH_SOURCE[0]}")/base.sh"
run_training "$@"
