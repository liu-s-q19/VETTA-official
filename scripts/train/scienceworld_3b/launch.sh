#!/usr/bin/env bash
# Main ScienceWorld launcher. Defaults to Turn-PPO; choose another registered
# comparison method with METHOD=ppo, METHOD=grpo, and so on.
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
METHOD=${METHOD:-turn_ppo}

case "${METHOD}" in
  ppo|token_ppo|token_ppo_shared|token_ppo_shared_grad|turn_ppo|turn_ppo_shared|turn_ppo_shared_grad|grpo|gigpo|vetta)
    exec "${SCRIPT_DIR}/${METHOD}.sh" "$@"
    ;;
  *)
    echo "Unsupported ScienceWorld method: ${METHOD}" >&2
    echo "Choose ppo, token_ppo, token_ppo_shared, token_ppo_shared_grad, turn_ppo, turn_ppo_shared, turn_ppo_shared_grad, grpo, gigpo, or vetta." >&2
    exit 2
    ;;
esac
