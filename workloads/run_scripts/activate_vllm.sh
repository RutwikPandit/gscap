#!/usr/bin/env bash
# Source this file to activate the vLLM virtual environment and set CUDA paths.
# Usage:  source activate_vllm.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export PATH="/usr/local/cuda-12.4/bin:$PATH"
export LD_LIBRARY_PATH="/usr/local/cuda-12.4/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# Required for sm_60 (Pascal P100); remove or set to XFORMERS on sm_70+ (V100)
export VLLM_ATTENTION_BACKEND="TORCH_SDPA"

source "$SCRIPT_DIR/vllm_venv/bin/activate"

echo "vLLM environment activated."
echo "  Python:   $(which python)"
echo "  vLLM:     $(python -c 'import vllm; print(vllm.__version__)' 2>/dev/null)"
echo "  PyTorch:  $(python -c 'import torch; print(torch.__version__)' 2>/dev/null)"
echo "  CUDA:     $(nvcc --version 2>/dev/null | grep release | awk '{print $5}' | tr -d ',')"
echo "  GPU:      $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"
echo ""
echo "Quick start:"
echo "  Server:  ./run_vllm_server.sh"
echo "  Client:  python vllm_load_generator.py --rate 2 --duration 60 --wait-server"
echo "  Sweep:   ./run_e5_sweep.sh"
