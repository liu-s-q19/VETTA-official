#!/usr/bin/env bash
METHOD=ppo
METHOD_OVERRIDES=("algorithm.gamma=${GAMMA:-1.0}" "algorithm.lam=${LAM:-1.0}")
source "$(dirname -- "${BASH_SOURCE[0]}")/base.sh"
run_training "$@"
