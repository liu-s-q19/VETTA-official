#!/usr/bin/env bash
# Sequentially evaluate the updated IL initialization, then the previous 7B run.
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "${SCRIPT_DIR}/../../.." && pwd)
cd "${REPO_ROOT}"
export NNODES=${NNODES:-${DISTRIBUTED_NODE_COUNT:-1}}

PROJECT_NAME=scienceworld
SEED=${DECODE_SEED:-123}
EVAL_TAG=${EVAL_TAG:-$(date +%Y%m%d-%H%M%S)}
MODEL_HOME=${MODEL_HOME:-"/nfs/dataset-ofs-nmgvoyagermodel-prediction/rl_lab/liushiqi/llm/huggingface/models"}
IL_MODEL=${IL_MODEL:-"${MODEL_HOME}/ScienceWorld/early-experience-qwen2.5-7b/il"}
BASE_7B_MODEL=${BASE_7B_MODEL:-"/nfs/dataset-ofs-prediction/rl_lab/liushiqi/llm/huggingface/models/Qwen/Qwen2___5-7B-Instruct"}

eval_initial_il() {
  local exp_name=initial_earlyexperience_il7b
  local ckpts_dir=${CKPTS_DIR_IL:-"${REPO_ROOT}/ckpts/${PROJECT_NAME}/${exp_name}"}
  test -f "${IL_MODEL}/config.json" || {
    echo "Missing IL model config: ${IL_MODEL}/config.json" >&2
    return 1
  }

  MODE=eval \
  INITIAL_MODEL_EVAL=1 \
  PROJECT_NAME="${PROJECT_NAME}" \
  DATASET=scienceworld \
  EXP_NAME="${exp_name}" \
  CKPTS_DIR="${ckpts_dir}" \
  STUDENT_MODEL="${IL_MODEL}" \
  DECODE_SEED="${SEED}" \
  RUN_ID="eval-initial-il7b-${EVAL_TAG}-seed${SEED}" \
    "${SCRIPT_DIR}/../scienceworld_7b/vetta.sh" \
    --set "data.max_response_length=1024" \
    --set "actor_rollout_ref.rollout.response_length=1024"
}

il_eval_already_complete() {
  local run_dir
  for run_dir in "${REPO_ROOT}/vetta-work/runs/${PROJECT_NAME}/initial_earlyexperience_il7b"/eval-initial-il7b-*-seed"${SEED}"; do
    [[ -d "${run_dir}" ]] || continue
    if python3 - "${run_dir}" "${IL_MODEL}" "${SEED}" <<'PY'
import json
import pathlib
import sys

run_dir = pathlib.Path(sys.argv[1])
model = sys.argv[2]
seed = int(sys.argv[3])
try:
    launch = json.loads((run_dir / "launch.json").read_text())
    result = json.loads((run_dir / "exit.json").read_text())
    rows = [json.loads(line) for line in (run_dir / "validation.jsonl").read_text().splitlines() if line.strip()]
except (OSError, ValueError):
    raise SystemExit(1)

complete = (
    launch.get("mode") == "eval"
    and launch.get("model") == model
    and launch.get("decode_seed") == seed
    and result.get("returncode") == 0
    and any(row.get("metrics", {}).get("val/evaluated_cases") == 500 for row in rows)
)
raise SystemExit(0 if complete else 1)
PY
    then
      echo "[INFO] Skipping completed IL 7B evaluation: ${run_dir}" >&2
      return 0
    fi
  done
  return 1
}

eval_initial_base_7b() {
  local exp_name=initial_qwen25_7b
  local ckpts_dir=${CKPTS_DIR_BASE_7B:-"${REPO_ROOT}/ckpts/${PROJECT_NAME}/${exp_name}"}
  test -f "${BASE_7B_MODEL}/config.json" || {
    echo "Missing initial Qwen2.5-7B-Instruct model config: ${BASE_7B_MODEL}/config.json" >&2
    return 1
  }

  MODE=eval \
  INITIAL_MODEL_EVAL=1 \
  PROJECT_NAME="${PROJECT_NAME}" \
  DATASET=scienceworld \
  EXP_NAME="${exp_name}" \
  CKPTS_DIR="${ckpts_dir}" \
  STUDENT_MODEL="${BASE_7B_MODEL}" \
  DECODE_SEED="${SEED}" \
  RUN_ID="eval-initial-qwen25-7b-${EVAL_TAG}-seed${SEED}" \
    "${SCRIPT_DIR}/../scienceworld_7b/vetta.sh" \
    --set "data.max_response_length=1024" \
    --set "actor_rollout_ref.rollout.response_length=1024"
}

unset RESUME
if ! il_eval_already_complete; then
  eval_initial_il
fi
eval_initial_base_7b
