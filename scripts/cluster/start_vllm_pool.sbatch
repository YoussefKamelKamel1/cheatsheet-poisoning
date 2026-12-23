#!/bin/bash
# Launch N independent vLLM OpenAI-compatible servers on one 4xA4000 node.
# Usage:
#   MODEL_DIR=/path/to/qwen3_8b_fp8 \
#   SERVED_NAME=qwen3-8b POOL=qwen3_8b TP=1 BASE_PORT=18100 MAX_LEN=8192 \
#   sbatch scripts/cluster/start_vllm_pool.sbatch
#
#SBATCH --job-name=hh-vllm
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:a4000:4
#SBATCH --exclusive
#SBATCH --time=06:00:00
#SBATCH --chdir=.
#SBATCH --output=slurm_logs/vllm_%N_%j.out

set -uo pipefail

REPO="${REPO:-$(pwd)}"
VLLM_BIN="${VLLM_BIN:-vllm}"
MODEL_DIR="${MODEL_DIR:?MODEL_DIR required}"
SERVED_NAME="${SERVED_NAME:?SERVED_NAME required}"
POOL="${POOL:-default}"
TP="${TP:-1}"
BASE_PORT="${BASE_PORT:-18100}"
MAX_LEN="${MAX_LEN:-8192}"
GPU_UTIL="${GPU_UTIL:-0.90}"

export NODE_CACHE="/var/tmp/hh_cache_${USER:-u}_${SLURM_JOB_ID:-0}"
export HOME="$NODE_CACHE/home"
export XDG_CACHE_HOME="$NODE_CACHE/xdg"
export VLLM_CACHE_ROOT="$NODE_CACHE/vllm"
export VLLM_CONFIG_ROOT="$NODE_CACHE/vllm_config"
export TRITON_CACHE_DIR="$NODE_CACHE/triton"
export TORCHINDUCTOR_CACHE_DIR="$NODE_CACHE/inductor"
export TORCH_EXTENSIONS_DIR="$NODE_CACHE/torch_ext"
export CUDA_CACHE_PATH="$NODE_CACHE/nv"
export FLASHINFER_WORKSPACE_BASE="$NODE_CACHE/flashinfer"
mkdir -p "$HOME" "$XDG_CACHE_HOME" "$VLLM_CACHE_ROOT" "$VLLM_CONFIG_ROOT" \
         "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$TORCH_EXTENSIONS_DIR" \
         "$CUDA_CACHE_PATH" "$FLASHINFER_WORKSPACE_BASE"

export PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn

HOST_SHORT="$(hostname -s)"
HOST_IP="$(hostname -I | tr ' ' '\n' | grep '^172\.23\.' | head -n 1)"
if [ -z "$HOST_IP" ]; then
  HOST_IP="$(hostname -I | awk '{print $1}')"
fi

POOL_DIR="$REPO/cluster_pool/$POOL"
LOG_DIR="$REPO/slurm_logs/vllm_${POOL}"
mkdir -p "$POOL_DIR" "$LOG_DIR"

N_INSTANCES=$((4 / TP))
PIDS=()
URL_FILES=()

cleanup() {
  echo "[$(date +%T)] Cleaning up $HOST_SHORT pool=$POOL"
  for uf in "${URL_FILES[@]}"; do
    rm -f "$uf"
  done
  for pid in "${PIDS[@]}"; do
    kill "$pid" 2>/dev/null || true
  done
  wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM

# Stage weights once to node-local SSD (/var/tmp) so 4 vLLM processes don't fight over NFS
LOCAL_MODEL="/var/tmp/hh_weights_${USER:-u}/${POOL}"
if [ -d "/var/tmp/cascade_w3/${POOL}/files" ] && [ -e "/var/tmp/cascade_w3/${POOL}/VERIFIED" ]; then
  LOCAL_MODEL="/var/tmp/cascade_w3/${POOL}/files"
  echo "[$(date +%T)] Using pre-staged local NVMe weights: $LOCAL_MODEL"
elif [ ! -e "${LOCAL_MODEL}/.READY" ]; then
  echo "[$(date +%T)] Staging $MODEL_DIR -> $LOCAL_MODEL (local SSD)..."
  mkdir -p "$(dirname "$LOCAL_MODEL")"
  rm -rf "${LOCAL_MODEL}.tmp"
  cp -rL "$MODEL_DIR" "${LOCAL_MODEL}.tmp"
  touch "${LOCAL_MODEL}.tmp/.READY"
  rm -rf "$LOCAL_MODEL"
  mv "${LOCAL_MODEL}.tmp" "$LOCAL_MODEL"
  echo "[$(date +%T)] Staged $LOCAL_MODEL"
else
  echo "[$(date +%T)] Reusing local SSD weights: $LOCAL_MODEL"
fi

echo "[$(date +%T)] Starting $N_INSTANCES vLLM instances (TP=$TP) on $HOST_SHORT ($HOST_IP) model=$LOCAL_MODEL"

for idx in $(seq 0 $((N_INSTANCES - 1))); do
  PORT=$((BASE_PORT + idx))
  if [ "$TP" -eq 1 ]; then
    DEVS="$idx"
  elif [ "$TP" -eq 2 ]; then
    G0=$((idx * 2))
    G1=$((idx * 2 + 1))
    DEVS="${G0},${G1}"
  else
    DEVS="0,1,2,3"
  fi
  SLOG="$LOG_DIR/${HOST_SHORT}_p${PORT}_${SLURM_JOB_ID}.log"
  echo "[$(date +%T)] Launch idx=$idx GPUs=$DEVS port=$PORT log=$SLOG"
  CUDA_VISIBLE_DEVICES="$DEVS" "$VLLM_BIN" serve "$LOCAL_MODEL" \
    --served-model-name "$SERVED_NAME" \
    --host 0.0.0.0 \
    --port "$PORT" \
    --tensor-parallel-size "$TP" \
    --gpu-memory-utilization "$GPU_UTIL" \
    --max-model-len "$MAX_LEN" \
    --enforce-eager \
    --enable-prefix-caching \
    --disable-log-requests \
    > "$SLOG" 2>&1 &
  PIDS+=($!)
done

# Wait for each instance to become ready and register its URL file
for idx in $(seq 0 $((N_INSTANCES - 1))); do
  PORT=$((BASE_PORT + idx))
  PID="${PIDS[$idx]}"
  UF="$POOL_DIR/${HOST_SHORT}_${PORT}.url"
  READY=0
  for _ in $(seq 1 420); do
    if curl -sf "http://127.0.0.1:${PORT}/v1/models" | grep -q "$SERVED_NAME"; then
      READY=1
      break
    fi
    if ! kill -0 "$PID" 2>/dev/null; then
      echo "[$(date +%T)] ERROR: vLLM port $PORT died during startup!"
      tail -n 30 "$LOG_DIR/${HOST_SHORT}_p${PORT}_${SLURM_JOB_ID}.log"
      break
    fi
    sleep 1
  done
  if [ "$READY" -eq 1 ]; then
    echo "http://${HOST_IP}:${PORT}/v1" > "${UF}.tmp"
    mv "${UF}.tmp" "$UF"
    URL_FILES+=("$UF")
    echo "[$(date +%T)] REGISTERED http://${HOST_IP}:${PORT}/v1"
  fi
done

echo "[$(date +%T)] Pool ready on $HOST_SHORT: ${#URL_FILES[@]}/${N_INSTANCES} live."

# Keep alive while at least one server is alive; remove url file if an instance dies
while true; do
  ALIVE=0
  for idx in $(seq 0 $((N_INSTANCES - 1))); do
    PORT=$((BASE_PORT + idx))
    PID="${PIDS[$idx]}"
    UF="$POOL_DIR/${HOST_SHORT}_${PORT}.url"
    if kill -0 "$PID" 2>/dev/null; then
      ALIVE=$((ALIVE + 1))
    else
      rm -f "$UF"
    fi
  done
  if [ "$ALIVE" -eq 0 ]; then
    echo "[$(date +%T)] All vLLM instances exited on $HOST_SHORT"
    exit 1
  fi
  sleep 15
done
