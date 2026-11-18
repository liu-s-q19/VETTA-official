#!/usr/bin/env bash
METHOD=gigpo
METHOD_OVERRIDES=("algorithm.gigpo.mode=${GIGPO_MODE:-mean_std_norm}")
source "$(dirname -- "${BASH_SOURCE[0]}")/base.sh"
run_training "$@"
