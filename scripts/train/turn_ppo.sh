#!/usr/bin/env bash
METHOD=turn_ppo
# Shared run settings: set a value here or override it in the launch environment.
DATASET=${DATASET:-alfworld}
PROJECT_NAME=${PROJECT_NAME:-}
MODEL_SIZE=${MODEL_SIZE:-}
EXP_NAME=${EXP_NAME:-} # e.g. EXP_NAME=turn_ppo1n
RUN_ID=${RUN_ID:-}
TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-}
SAVE_FREQ=${SAVE_FREQ:-10}
TEST_FREQ=${TEST_FREQ:-10}
CKPTS_DIR=${CKPTS_DIR:-}
TENSORBOARD_DIR=${TENSORBOARD_DIR:-}
OUTPUT_DIR=${OUTPUT_DIR:-}
METHOD_OVERRIDES=("algorithm.gamma=${TURN_GAMMA:-0.95}" "algorithm.lam=${TURN_LAM:-0.95}")
source "$(dirname -- "${BASH_SOURCE[0]}")/base.sh"
run_training "$@"
