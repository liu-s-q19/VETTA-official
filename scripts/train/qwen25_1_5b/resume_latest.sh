#!/usr/bin/env bash
# Source from a Qwen2.5 training launcher after setting EXP_NAME.
resume_latest_if_complete() {
    local needs_critic=${1:-0}
    [[ "${MODE:-train}" == train && -z "${RESUME:-}" ]] || return 0
    local repo_root=${REPO_ROOT:-$(cd -- "${SCRIPT_DIR}/../../.." && pwd)}
    local ckpts_root=${CKPTS_ROOT:-"${repo_root}/ckpts"}
    local ckpts_dir=${CKPTS_DIR:-"${ckpts_root}/${PROJECT_NAME:-${DATASET:-alfworld}}/${EXP_NAME}"}
    local tracker="${ckpts_dir}/latest_checkpointed_iteration.txt"
    if [[ ! -f "${tracker}" ]]; then
        if [[ -d "${ckpts_dir}" && -n "$(ls -A -- "${ckpts_dir}")" ]]; then
            echo "[ERROR] Existing checkpoint directory has no latest tracker: ${ckpts_dir}" >&2
            return 1
        fi
        return 0
    fi
    local step
    step=$(<"${tracker}")
    if [[ ! "${step}" =~ ^[0-9]+$ || ! -d "${ckpts_dir}/latest/actor" ||
          ! -f "${ckpts_dir}/latest/data.pt" ||
          ( "${needs_critic}" == 1 && ! -d "${ckpts_dir}/latest/critic" ) ]]; then
        echo "[ERROR] Incomplete latest checkpoint; refusing to restart from step 0: ${ckpts_dir}" >&2
        return 1
    fi
    if [[ "${TOTAL_TRAINING_STEPS:-}" =~ ^[0-9]+$ ]] && (( step >= TOTAL_TRAINING_STEPS )); then
        echo "[ERROR] Checkpoint step ${step} already reaches target ${TOTAL_TRAINING_STEPS}: ${ckpts_dir}" >&2
        return 1
    fi
    export RESUME="${ckpts_dir}/latest"
    echo "[INFO] Resuming ${EXP_NAME} from ${RESUME} (step ${step}; target=${TOTAL_TRAINING_STEPS})" >&2
}
