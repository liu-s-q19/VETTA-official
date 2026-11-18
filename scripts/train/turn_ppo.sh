#!/usr/bin/env bash
METHOD=turn_ppo
METHOD_OVERRIDES=("algorithm.gamma=${TURN_GAMMA:-0.95}" "algorithm.lam=${TURN_LAM:-0.95}")
source "$(dirname -- "${BASH_SOURCE[0]}")/base.sh"
run_training "$@"
