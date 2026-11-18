#!/usr/bin/env bash
METHOD=vetta
METHOD_OVERRIDES=("critic.model.override_config.num_hidden_layers=${CRITIC_LAYERS:-2}")
[[ -z "${TOKEN_RESIDUAL_SCALE:-}" ]] || METHOD_OVERRIDES+=("algorithm.hybrid_advantage.token_residual_scale=${TOKEN_RESIDUAL_SCALE}")
source "$(dirname -- "${BASH_SOURCE[0]}")/base.sh"
run_training "$@"
