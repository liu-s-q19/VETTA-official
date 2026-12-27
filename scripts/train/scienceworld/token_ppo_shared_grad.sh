#!/usr/bin/env bash
# ScienceWorld uses the common Qwen2.5 experiment recipe.
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export DATASET=scienceworld
exec "${SCRIPT_DIR}/../qwen25_1_5b/token_ppo_shared_grad.sh" "$@"
