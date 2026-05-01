#!/usr/bin/env bash
# ============================================================
# E5: vLLM inference serving server launcher
#
# GPU-to-Python compatibility notes:
#   - GPU: Tesla P100-PCIE-12GB (sm_60, Pascal)
#   - PyTorch: 2.3.0+cu118  (cu118 wheels include sm_60 kernels)
#   - vLLM: 0.4.3 with patched TORCH_SDPA backend for sm_60
#   - Attention backend: TORCH_SDPA (xformers/flash-attn require sm_70+)
#   - dtype: float16 (P100 does not support bfloat16)
#
# If running on the V100 node (sm_70), change to:
#   VLLM_ATTENTION_BACKEND=XFORMERS  (or remove the override)
#   dtype: auto  (allows bfloat16 on sm_80+)
#   tensor_parallel_size: 4  (4x V100 SXM2)
# ============================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="$SCRIPT_DIR/vllm_venv"
LOG_DIR="$SCRIPT_DIR/vllm_server_logs"
MODEL="TinyLlama/TinyLlama-1.1B-Chat-v1.0"

# ---- Parameters (override via env vars) ----
HOST="${VLLM_HOST:-0.0.0.0}"
PORT="${VLLM_PORT:-8000}"
TP_SIZE="${VLLM_TP_SIZE:-1}"           # tensor-parallel GPUs; set to 4 on V100 node
GPU_UTIL="${VLLM_GPU_UTIL:-0.60}"      # 0.60 on P100 12GB; raise to 0.85 on V100 16GB
MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-1024}"

mkdir -p "$LOG_DIR"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
SERVER_LOG="$LOG_DIR/server_${TIMESTAMP}.log"

echo "[run_vllm_server.sh] Activating venv: $VENV"
source "$VENV/bin/activate"

echo "[run_vllm_server.sh] Python: $(which python)"
echo "[run_vllm_server.sh] vLLM version: $(python -c 'import vllm; print(vllm.__version__)')"
echo "[run_vllm_server.sh] GPU:"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null || echo "  (nvidia-smi unavailable)"

export VLLM_ATTENTION_BACKEND="TORCH_SDPA"  # required for sm_60; remove/change on sm_70+
export PATH="/usr/local/cuda-12.4/bin:$PATH"
export LD_LIBRARY_PATH="/usr/local/cuda-12.4/lib64:$LD_LIBRARY_PATH"

echo ""
echo "[run_vllm_server.sh] Starting vLLM OpenAI-compatible server"
echo "  Model:            $MODEL"
echo "  Host:Port:        $HOST:$PORT"
echo "  Tensor parallel:  $TP_SIZE"
echo "  GPU memory util:  $GPU_UTIL"
echo "  Max model len:    $MAX_MODEL_LEN"
echo "  Attention backend: TORCH_SDPA (sm_60 compatible)"
echo "  Log:              $SERVER_LOG"
echo ""

exec python -m vllm.entrypoints.openai.api_server \
    --model "$MODEL" \
    --host "$HOST" \
    --port "$PORT" \
    --dtype float16 \
    --tensor-parallel-size "$TP_SIZE" \
    --gpu-memory-utilization "$GPU_UTIL" \
    --max-model-len "$MAX_MODEL_LEN" \
    --enforce-eager \
    --disable-log-requests \
    2>&1 | tee "$SERVER_LOG"
