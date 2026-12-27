#!/usr/bin/env bash
# Source this file from a method script, then call run_training "$@".
set -euo pipefail

TRAIN_SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=${REPO_ROOT:-$(cd -- "${TRAIN_SCRIPT_DIR}/../.." && pwd)}
METHOD=${METHOD:-vetta}
DATASET=${DATASET:-alfworld}
MODE=${MODE:-train}
MODEL_HOME=${MODEL_HOME:-"/nfs/dataset-ofs-prediction/rl_lab/liushiqi/llm/huggingface/models"}
STUDENT_MODEL=${STUDENT_MODEL:-"${MODEL_HOME}/Qwen/Qwen3-1___7B"}
DATA_ROOT=${DATA_ROOT:-"/nfs/dataset-ofs-nmgvoyagermodel-prediction/rl_lab/liushiqi/llm/dataset/vetta"}
DATA=${DATA:-"${DATA_ROOT}/manifests/${DATASET}"}
export ALFWORLD_DATA=${ALFWORLD_DATA:-"${DATA_ROOT}/alfworld"}
export MODEL_HOME STUDENT_MODEL
if [[ "${DATASET}" == scienceworld ]]; then
    export SCIENCEWORLD_PYTHON_PATH=${SCIENCEWORLD_PYTHON_PATH:-"${DATA_ROOT}/runtime/scienceworld-1.2.3"}
fi

# Keep the WebShop JDK outside the shared verl Python environment. The local
# runtime is provisioned under DATA_ROOT and passed through Ray to env workers.
if [[ -z "${JAVA_HOME:-}" && -x "${DATA_ROOT}/runtime/java11/bin/javac" ]]; then
    export JAVA_HOME="${DATA_ROOT}/runtime/java11"
fi
if [[ -n "${JAVA_HOME:-}" ]]; then
    export JAVA_LD_LIBRARY_PATH=${JAVA_LD_LIBRARY_PATH:-"${JAVA_HOME}/lib/server"}
    export PATH="${JAVA_HOME}/bin:${PATH}"
fi

PROJECT_NAME=${PROJECT_NAME:-${DATASET}}
_model_size=${MODEL_SIZE:-$(basename -- "${STUDENT_MODEL}")}
_model_size=${_model_size##*-}
_model_size=${_model_size,,}
MODEL_SIZE=${_model_size//___/.}
EXP_NAME=${EXP_NAME:-"${METHOD}_${MODEL_SIZE}"}
RUN_ID=${RUN_ID:-$(date +%Y%m%d-%H%M%S)}
WORK_ROOT=${WORK_ROOT:-"${REPO_ROOT}/vetta-work"}
OUTPUT_DIR=${OUTPUT_DIR:-"${WORK_ROOT}/runs/${PROJECT_NAME}/${EXP_NAME}/${RUN_ID}"}
CKPTS_ROOT=${CKPTS_ROOT:-"${REPO_ROOT}/ckpts"}
TB_ROOT=${TB_ROOT:-"${REPO_ROOT}/tensorboard_log"}
CKPTS_DIR=${CKPTS_DIR:-"${CKPTS_ROOT}/${PROJECT_NAME}/${EXP_NAME}"}
export TENSORBOARD_DIR=${TENSORBOARD_DIR:-"${TB_ROOT}/${PROJECT_NAME}/${EXP_NAME}"}

# Match the G-OPD launcher defaults and scheduler-provided distributed settings.
_master_hosts=${DISTRIBUTED_MASTER_HOSTS:-localhost}
export MASTER_ADDR=${MASTER_ADDR:-${_master_hosts%%,*}}
export MASTER_PORT=${MASTER_PORT:-${LUBAN_AVAILBLE_PORT_0:-6386}}
export NODE_RANK=${NODE_RANK:-${DISTRIBUTED_NODE_RANK:-0}}
export NNODES=${NNODES:-${DISTRIBUTED_NODE_COUNT:-1}}
export NCCL_TIMEOUT=${NCCL_TIMEOUT:-3600}
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=${TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC:-3600}
export TORCH_DISTRIBUTED_DEBUG=${TORCH_DISTRIBUTED_DEBUG:-INFO}
export TORCH_DISTRIBUTED_TIMEOUT=${TORCH_DISTRIBUTED_TIMEOUT:-3600}
export TORCH_NCCL_BLOCKING_WAIT=${TORCH_NCCL_BLOCKING_WAIT:-1}
export NCCL_P2P_DISABLE=${NCCL_P2P_DISABLE:-1}
export NCCL_CUMEM_ENABLE=${NCCL_CUMEM_ENABLE:-0}
export VLLM_ATTENTION_BACKEND=${VLLM_ATTENTION_BACKEND:-FLASH_ATTN}
export TOKENIZERS_PARALLELISM=${TOKENIZERS_PARALLELISM:-false}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}

RAY_DASHBOARD_PORT=${RAY_DASHBOARD_PORT:-8265}
RAY_DASHBOARD_AGENT_GRPC_PORT=${RAY_DASHBOARD_AGENT_GRPC_PORT:-54405}
RAY_DASHBOARD_AGENT_LISTEN_PORT=${RAY_DASHBOARD_AGENT_LISTEN_PORT:-54005}
RAY_METRICS_EXPORT_PORT=${RAY_METRICS_EXPORT_PORT:-48002}
RAY_RUNTIME_ENV_AGENT_PORT=${RAY_RUNTIME_ENV_AGENT_PORT:-51001}
RAY_MIN_WORKER_PORT=${RAY_MIN_WORKER_PORT:-52000}
RAY_MAX_WORKER_PORT=${RAY_MAX_WORKER_PORT:-53999}
export VETTA_TORCH_PORT_RANGE=${VETTA_TORCH_PORT_RANGE:-20000:29999}
if [[ ! "${VETTA_TORCH_PORT_RANGE}" =~ ^([0-9]+):([0-9]+)$ ]]; then
    echo "Invalid VETTA_TORCH_PORT_RANGE: ${VETTA_TORCH_PORT_RANGE}" >&2
    return 1 2>/dev/null || exit 1
fi
_torch_port_min=${BASH_REMATCH[1]}
_torch_port_max=${BASH_REMATCH[2]}
if (( _torch_port_min < 1 || _torch_port_max > 65535 || _torch_port_min > _torch_port_max ||
      (_torch_port_min <= RAY_MAX_WORKER_PORT && RAY_MIN_WORKER_PORT <= _torch_port_max) )); then
    echo "PyTorch port range ${VETTA_TORCH_PORT_RANGE} overlaps Ray worker ports or is invalid" >&2
    return 1 2>/dev/null || exit 1
fi

for _ray_port in \
    "${MASTER_PORT}" \
    "${RAY_DASHBOARD_PORT}" \
    "${RAY_DASHBOARD_AGENT_GRPC_PORT}" \
    "${RAY_DASHBOARD_AGENT_LISTEN_PORT}" \
    "${RAY_METRICS_EXPORT_PORT}" \
    "${RAY_RUNTIME_ENV_AGENT_PORT}"; do
    if (( _ray_port < 1 || _ray_port > 65535 )); then
        echo "Invalid Ray component port: ${_ray_port}" >&2
        return 1 2>/dev/null || exit 1
    fi
    if (( _ray_port >= RAY_MIN_WORKER_PORT && _ray_port <= RAY_MAX_WORKER_PORT )); then
        echo "Ray component port ${_ray_port} falls inside worker port range ${RAY_MIN_WORKER_PORT}-${RAY_MAX_WORKER_PORT}" >&2
        return 1 2>/dev/null || exit 1
    fi
    if (( _ray_port >= _torch_port_min && _ray_port <= _torch_port_max )); then
        echo "Ray component port ${_ray_port} falls inside PyTorch port range ${VETTA_TORCH_PORT_RANGE}" >&2
        return 1 2>/dev/null || exit 1
    fi
done

RAY_PORT_ARGS=(
    --dashboard-port="${RAY_DASHBOARD_PORT}"
    --dashboard-agent-grpc-port="${RAY_DASHBOARD_AGENT_GRPC_PORT}"
    --dashboard-agent-listen-port="${RAY_DASHBOARD_AGENT_LISTEN_PORT}"
    --metrics-export-port="${RAY_METRICS_EXPORT_PORT}"
    --runtime-env-agent-port="${RAY_RUNTIME_ENV_AGENT_PORT}"
    --min-worker-port="${RAY_MIN_WORKER_PORT}"
    --max-worker-port="${RAY_MAX_WORKER_PORT}"
)

run_training() {
    cd "${REPO_ROOT}"
    if [[ "${CONDA_DEFAULT_ENV:-}" != "${CONDA_ENV:-verl}" ]]; then
        source "${CONDA_SH:-/home/luban/miniconda3/etc/profile.d/conda.sh}"
        conda activate "${CONDA_ENV:-verl}"
    fi
    export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
    if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
        CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=index --format=csv,noheader | paste -sd, -)
    fi
    export CUDA_VISIBLE_DEVICES
    local -a visible_gpus
    IFS=',' read -r -a visible_gpus <<< "${CUDA_VISIBLE_DEVICES}"
    GPUS_PER_NODE=${GPUS_PER_NODE:-${#visible_gpus[@]}}
    if [[ "${GPUS_PER_NODE}" -ne "${#visible_gpus[@]}" ]]; then
        echo "GPUS_PER_NODE must match CUDA_VISIBLE_DEVICES" >&2
        return 1
    fi
    if [[ ! "${NNODES}" =~ ^[1-9][0-9]*$ || ! "${NODE_RANK}" =~ ^[0-9]+$ ]] || (( NODE_RANK >= NNODES )); then
        echo "Invalid NNODES or NODE_RANK" >&2
        return 1
    fi
    local -a command=(python "${REPO_ROOT}/scripts/run.py" "${DATASET}" "${MODE}"
        --local-profile --method "${METHOD}" --model "${STUDENT_MODEL}" --data "${DATA}"
        --output "${OUTPUT_DIR}" --checkpoints "${CKPTS_DIR}" --tensorboard-dir "${TENSORBOARD_DIR}"
        --project "${PROJECT_NAME}" --name "${EXP_NAME}" --gpus "${GPUS_PER_NODE}" --nnodes "${NNODES}"
        --actor-micro "${ACTOR_MICRO:-1}" --critic-micro "${CRITIC_MICRO:-1}")
    [[ -z "${TOTAL_TRAINING_STEPS:-}" || ( "${MODE}" != train && "${MODE}" != config ) ]] || command+=(--steps "${TOTAL_TRAINING_STEPS}")
    [[ -z "${RESUME:-}" ]] || command+=(--resume "${RESUME}")
    [[ -z "${DECODE_SEED:-}" ]] || command+=(--decode-seed "${DECODE_SEED}")
    [[ "${INITIAL_MODEL_EVAL:-0}" != 1 ]] || command+=(--initial-model)
    if [[ "${MODE}" == train || "${MODE}" == config ]]; then
        [[ -z "${SAVE_FREQ:-}" ]] || command+=(--set "trainer.save_freq=${SAVE_FREQ}")
        [[ -z "${TEST_FREQ:-}" ]] || command+=(--set "trainer.test_freq=${TEST_FREQ}")
    fi
    command+=(--set "actor_rollout_ref.rollout.tensor_model_parallel_size=${ROLLOUT_TP:-2}")
    local override
    for override in "${METHOD_OVERRIDES[@]}"; do command+=(--set "${override}"); done
    if [[ -n "${RAY_ADDRESS:-}" ]]; then
        command+=(--ray-address "${RAY_ADDRESS}")
    elif [[ "${MODE}" == config && "${NNODES}" -eq 1 ]]; then
        command+=(--set "ray_init.address=local" --set "ray_init.num_cpus=${RAY_NUM_CPUS:-64}"
            --set "ray_init.object_store_memory=${RAY_OBJECT_STORE_MEMORY:-2147483648}")
    else
        command+=(--ray-address "${MASTER_ADDR}:${MASTER_PORT}")
    fi

    echo "[INFO] method=${METHOD}, model=${STUDENT_MODEL}, nodes=${NNODES}, rank=${NODE_RANK}, GPUs/node=${GPUS_PER_NODE}" >&2
    echo "[INFO] checkpoints=${CKPTS_DIR}" >&2
    echo "[INFO] tensorboard=${TENSORBOARD_DIR}" >&2
    echo "[INFO] console/config=${OUTPUT_DIR}" >&2
    if [[ "${MODE}" == config ]]; then
        "${command[@]}" "$@"
        return
    fi

    VETTA_RAY_NODE_PID=""
    trap 'if [[ -n "${VETTA_RAY_NODE_PID:-}" ]]; then kill -TERM "${VETTA_RAY_NODE_PID}" 2>/dev/null || true; wait "${VETTA_RAY_NODE_PID}" 2>/dev/null || true; fi' EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM
    if [[ -z "${RAY_ADDRESS:-}" ]]; then
        if [[ "${NNODES}" -gt 1 && ( "${MASTER_ADDR}" == localhost || "${MASTER_ADDR}" == 127.0.0.1 ) ]]; then
            echo "Multi-node training requires MASTER_ADDR/DISTRIBUTED_MASTER_HOSTS reachable by all nodes" >&2
            return 1
        fi
        local ray_dir
        ray_dir=$(mktemp -d /tmp/vetta-ray.XXXXXX)
        python "${TRAIN_SCRIPT_DIR}/ray_cluster.py" start \
            --rank "${NODE_RANK}" --address "${MASTER_ADDR}:${MASTER_PORT}" \
            --gpus "${GPUS_PER_NODE}" --cpus "${RAY_NUM_CPUS:-64}" \
            --object-store-memory "${RAY_OBJECT_STORE_MEMORY:-2147483648}" \
            --temp-dir "${ray_dir}" --ready-file "${ray_dir}/ready" &
        VETTA_RAY_NODE_PID=$!
        local waited=0
        until [[ -s "${ray_dir}/ready" ]]; do
            if ! kill -0 "${VETTA_RAY_NODE_PID}" 2>/dev/null || (( waited >= ${RAY_START_TIMEOUT:-180} )); then
                echo "Ray node failed to become ready" >&2
                return 1
            fi
            sleep 1
            waited=$((waited + 1))
        done
        RAY_ADDRESS="${MASTER_ADDR}:${MASTER_PORT}"
    fi
    if [[ "${NODE_RANK}" -ne 0 ]]; then
        if [[ -n "${VETTA_RAY_NODE_PID}" ]]; then wait "${VETTA_RAY_NODE_PID}"; fi
        return
    fi
    if [[ -n "${RAY_ADDRESS:-}" ]]; then
        python "${TRAIN_SCRIPT_DIR}/ray_cluster.py" wait --address "${RAY_ADDRESS}" \
            --nnodes "${NNODES}" --gpus "${GPUS_PER_NODE}" --timeout "${MAX_WAIT_SECONDS:-6000}"
    fi
    "${command[@]}" "$@"
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    METHOD_OVERRIDES=()
    run_training "$@"
fi
