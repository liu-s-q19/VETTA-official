#!/usr/bin/env bash
METHOD=gigpo
# Shared run settings: set a value here or override it in the launch environment.
DATASET=${DATASET:-alfworld}
PROJECT_NAME=${PROJECT_NAME:-}
MODEL_SIZE=${MODEL_SIZE:-}
EXP_NAME=${EXP_NAME:-} # e.g. EXP_NAME=gigpo1n
RUN_ID=${RUN_ID:-}
TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-}
SAVE_FREQ=${SAVE_FREQ:-10}
TEST_FREQ=${TEST_FREQ:-10}
CKPTS_DIR=${CKPTS_DIR:-}
TENSORBOARD_DIR=${TENSORBOARD_DIR:-}
OUTPUT_DIR=${OUTPUT_DIR:-}
METHOD_OVERRIDES=("algorithm.gigpo.mode=${GIGPO_MODE:-mean_std_norm}")
source "$(dirname -- "${BASH_SOURCE[0]}")/base.sh"
run_training "$@"
