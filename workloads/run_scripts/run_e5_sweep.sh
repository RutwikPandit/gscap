#!/usr/bin/env bash
# ============================================================
# E5 full sweep: LLM inference serving with variable request rates
#
# From experiment_plan_v2.md section 5.1 / 8 (E5 spec):
#   Sweep: 0.5, 1, 2, 5, 10 req/s
#   Each run: 4 minutes (240s) — target range 3–5 min per rate
#   Pinning: both (passed as env vars to the profiler wrapper)
#   C-states: both on/off
#
# This script assumes the vLLM server is already running on localhost:8000.
# Start it with:  ./run_vllm_server.sh &
# ============================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="$SCRIPT_DIR/vllm_venv"

# Rates from the experiment plan
RATES=(0.5 1 2 5 10)

# Duration per rate in seconds (240 = 4 min, target: 3–5 min per rate)
DURATION="${E5_DURATION:-240}"

# Server URL
SERVER="${VLLM_SERVER:-http://localhost:8000}"

source "$VENV/bin/activate"

echo "[run_e5_sweep.sh] Starting E5 rate sweep"
echo "  Rates:    ${RATES[*]} req/s"
echo "  Duration: ${DURATION}s per rate"
echo "  Server:   $SERVER"
echo ""

# Wait for server to be ready
python "$SCRIPT_DIR/vllm_load_generator.py" \
    --server "$SERVER" --wait-server --wait-timeout 180 --rate 0.01 --duration 0 2>/dev/null || true

for RATE in "${RATES[@]}"; do
    echo "============================================================"
    echo "[E5] Rate = ${RATE} req/s  |  Duration = ${DURATION}s"
    echo "============================================================"

    python "$SCRIPT_DIR/vllm_load_generator.py" \
        --server "$SERVER" \
        --rate "$RATE" \
        --duration "$DURATION" \
        --prompt-len-min 32 \
        --prompt-len-max 512 \
        --max-tokens-min 64 \
        --max-tokens-max 256 \
        --output "vllm_results/rate${RATE}_dur${DURATION}_$(date +%Y%m%d_%H%M%S).jsonl" \
        --seed 42

    echo "[E5] Finished rate=${RATE}; sleeping 10s before next..."
    sleep 10
done

echo "[run_e5_sweep.sh] Sweep complete."
