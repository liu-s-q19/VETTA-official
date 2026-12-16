#!/usr/bin/env bash
# PPO launcher with Qwen3 thinking enabled for ALFWorld's <think> action format.
# Defaults to a regular training run; MODE=config or MODE=smoke can be selected explicitly.
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export EXP_NAME=${EXP_NAME:-ppo1n_think}

exec "${SCRIPT_DIR}/ppo.sh" --set data.apply_chat_template_kwargs.enable_thinking=true "$@"
