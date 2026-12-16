#!/usr/bin/env bash
# Evaluate the best ALFWorld monitor checkpoint for the completed VETTA run.
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "${SCRIPT_DIR}/../../.." && pwd)
cd "${REPO_ROOT}"
export NNODES=${NNODES:-${DISTRIBUTED_NODE_COUNT:-1}}

PROJECT_NAME=alfworld
EXP_NAME=${EXP_NAME:-vetta_qwen25_1.5b}
TRAIN_RUN_ID=${TRAIN_RUN_ID:-20261128-131337}
TRAIN_RUN_DIR="${REPO_ROOT}/vetta-work/runs/${PROJECT_NAME}/${EXP_NAME}/${TRAIN_RUN_ID}"
CKPTS_DIR=${CKPTS_DIR:-"${REPO_ROOT}/ckpts/${PROJECT_NAME}/${EXP_NAME}"}
MODEL_HOME=${MODEL_HOME:-"/nfs/dataset-ofs-prediction/rl_lab/liushiqi/llm/huggingface/models"}
STUDENT_MODEL=${STUDENT_MODEL:-"${MODEL_HOME}/Qwen/Qwen2___5-1.5B-Instruct"}
EVAL_TAG=${EVAL_TAG:-$(date +%Y%m%d-%H%M%S)}
EVAL_ROOT="${REPO_ROOT}/vetta-work/runs/${PROJECT_NAME}/${EXP_NAME}"

test -f "${TRAIN_RUN_DIR}/exit.json" || {
  echo "Training run has no exit.json: ${TRAIN_RUN_DIR}" >&2
  exit 1
}
python - "${TRAIN_RUN_DIR}" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
status = json.loads((p / "exit.json").read_text())
if status.get("returncode") != 0:
    raise SystemExit(f"Training did not finish successfully: {status}")
PY

# The trainer's configured best metric is val/success_rate.
BEST_STEP=$(python - "${TRAIN_RUN_DIR}/validation.jsonl" <<'PY'
import json, sys
rows = [json.loads(line) for line in open(sys.argv[1]) if line.strip()]
best = max(rows, key=lambda row: row["metrics"]["val/success_rate"])
print(best["step"])
print(f"Best val/success_rate={best['metrics']['val/success_rate']:.6f}", file=sys.stderr)
PY
)
LATEST_STEP=$(cat "${CKPTS_DIR}/latest_checkpointed_iteration.txt")
BEST_TRACKED_STEP=$(cat "${CKPTS_DIR}/best_checkpointed_iteration.txt" 2>/dev/null || true)
if [[ -d "${CKPTS_DIR}/best" && "${BEST_TRACKED_STEP}" == "${BEST_STEP}" ]]; then
  RESUME_PATH="${CKPTS_DIR}/best"
elif [[ -d "${CKPTS_DIR}/global_step_${BEST_STEP}" ]]; then
  RESUME_PATH="${CKPTS_DIR}/global_step_${BEST_STEP}"
elif [[ "${LATEST_STEP}" == "${BEST_STEP}" && -d "${CKPTS_DIR}/latest" ]]; then
  RESUME_PATH="${CKPTS_DIR}/latest"
else
  cat >&2 <<EOF
Best validation step is ${BEST_STEP}, but its weights are not retained.
Only latest checkpoint step ${LATEST_STEP} is available under ${CKPTS_DIR}.
This run used latest-only checkpoint retention, so this script will not relabel latest as best.
EOF
  exit 2
fi

for seed in 123 456 789; do
  MODE=eval \
  PROJECT_NAME="${PROJECT_NAME}" \
  DATASET=alfworld \
  EXP_NAME="${EXP_NAME}" \
  CKPTS_DIR="${CKPTS_DIR}" \
  STUDENT_MODEL="${STUDENT_MODEL}" \
  RESUME="${RESUME_PATH}" \
  INITIAL_MODEL_EVAL=0 \
  DECODE_SEED="${seed}" \
  RUN_ID="eval-vetta-best-${EVAL_TAG}-seed${seed}" \
    "${SCRIPT_DIR}/../qwen25_1_5b/vetta.sh"
done

python "${REPO_ROOT}/scripts/summarize_eval.py" --allow-nonterminal \
  "${EVAL_ROOT}/eval-vetta-best-${EVAL_TAG}-seed123" \
  "${EVAL_ROOT}/eval-vetta-best-${EVAL_TAG}-seed456" \
  "${EVAL_ROOT}/eval-vetta-best-${EVAL_TAG}-seed789"
