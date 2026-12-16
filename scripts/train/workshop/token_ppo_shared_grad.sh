#!/usr/bin/env bash
# WebShop Qwen2.5-1.5B training; inherits the matching method recipe.
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export DATASET=webshop
export TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-375}
exec "${SCRIPT_DIR}/../qwen25_1_5b/token_ppo_shared_grad.sh" "$@"
