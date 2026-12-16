#!/usr/bin/env bash
# Evaluate the untrained Qwen2.5-1.5B-Instruct model on ALFWorld Seen140.
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "${SCRIPT_DIR}/../../.." && pwd)
cd "${REPO_ROOT}"
export NNODES=${NNODES:-${DISTRIBUTED_NODE_COUNT:-1}}

PROJECT_NAME=alfworld
EXP_NAME=${EXP_NAME:-initial_qwen25_1.5b}
MODEL_HOME=${MODEL_HOME:-"/nfs/dataset-ofs-prediction/rl_lab/liushiqi/llm/huggingface/models"}
STUDENT_MODEL=${STUDENT_MODEL:-"${MODEL_HOME}/Qwen/Qwen2___5-1.5B-Instruct"}
CKPTS_DIR=${CKPTS_DIR:-"${REPO_ROOT}/ckpts/${PROJECT_NAME}/${EXP_NAME}"}
EVAL_TAG=${EVAL_TAG:-$(date +%Y%m%d-%H%M%S)}
EVAL_ROOT="${REPO_ROOT}/vetta-work/runs/${PROJECT_NAME}/${EXP_NAME}"

test -f "${STUDENT_MODEL}/config.json" || {
  echo "Missing model config: ${STUDENT_MODEL}/config.json" >&2
  exit 1
}
unset RESUME

for seed in 123 456 789; do
  MODE=eval \
  INITIAL_MODEL_EVAL=1 \
  PROJECT_NAME="${PROJECT_NAME}" \
  DATASET=alfworld \
  EXP_NAME="${EXP_NAME}" \
  CKPTS_DIR="${CKPTS_DIR}" \
  STUDENT_MODEL="${STUDENT_MODEL}" \
  DECODE_SEED="${seed}" \
  RUN_ID="eval-initial-${EVAL_TAG}-seed${seed}" \
    "${SCRIPT_DIR}/../qwen25_1_5b/vetta.sh"
done

python "${REPO_ROOT}/scripts/summarize_eval.py" \
  "${EVAL_ROOT}/eval-initial-${EVAL_TAG}-seed123" \
  "${EVAL_ROOT}/eval-initial-${EVAL_TAG}-seed456" \
  "${EVAL_ROOT}/eval-initial-${EVAL_TAG}-seed789"
