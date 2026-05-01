#!/usr/bin/env bash
# =============================================================================
# Master experiment runner for:
#   1. vLLM High-Rate (50 req/s) - C6 Off, C6 On
#   2. vLLM BurstGPT trace replay  - C6 Off, C6 On
#   3. DLRM inference batch=1      - C6 Off, C6 On
# =============================================================================

set -euo pipefail

PRADYUT="/users/sorendu/pradyut"
TOOLKIT="$PRADYUT/profiling_toolkit"
WORKLOAD="$PRADYUT/workload"
RESULTS="$PRADYUT/experiments/results"
VLLM_VENV="$PRADYUT/vllm_venv"
GAN_VENV="/proj/cpu-utilization-PG0/gan_venv"  # has torch+cuda for DLRM

PYTHON_VLLM="$VLLM_VENV/bin/python3"
PYTHON_DLRM="$GAN_VENV/bin/python3"
PYTHON_PROFILER="$VLLM_VENV/bin/python3"

MODEL="TinyLlama/TinyLlama-1.1B-Chat-v1.0"
VLLM_PORT=8000
LLM_SERVER="$VLLM_VENV/bin/python3 $PRADYUT/workload/llm_server.py"

mkdir -p "$RESULTS"

log() { echo "[$(date '+%H:%M:%S')] $*"; }

# =============================================================================
# C-state helpers
# =============================================================================
c6_off() {
    log "Setting C6 OFF (state3 disabled on all CPUs)"
    for i in $(seq 0 39); do
        echo 1 | sudo tee /sys/devices/system/cpu/cpu${i}/cpuidle/state3/disable > /dev/null 2>&1 || true
    done
    sleep 1
}

c6_on() {
    log "Setting C6 ON (state3 enabled on all CPUs)"
    for i in $(seq 0 39); do
        echo 0 | sudo tee /sys/devices/system/cpu/cpu${i}/cpuidle/state3/disable > /dev/null 2>&1 || true
    done
    sleep 1
}

verify_c6_state() {
    local expect="$1"  # "0" for enabled, "1" for disabled
    local actual
    actual=$(cat /sys/devices/system/cpu/cpu0/cpuidle/state3/disable 2>/dev/null || echo "unknown")
    log "C6 disable flag = $actual (expected $expect)"
}

# =============================================================================
# vLLM server helpers
# =============================================================================
start_vllm_server() {
    log "Starting LLM server (model=$MODEL)..."
    source "$VLLM_VENV/bin/activate"
    $LLM_SERVER \
        --model "$MODEL" \
        --port "$VLLM_PORT" \
        --dtype half \
        > "$RESULTS/vllm_server.log" 2>&1 &
    VLLM_PID=$!
    echo "$VLLM_PID" > /tmp/vllm_server.pid
    log "LLM server PID=$VLLM_PID, waiting for startup..."

    # Wait up to 120s for server to be ready (model loading can take time)
    for i in $(seq 1 40); do
        sleep 3
        if curl -s -o /dev/null "http://localhost:$VLLM_PORT/health" 2>/dev/null; then
            log "LLM server ready after $((i*3))s"
            return 0
        fi
    done
    log "ERROR: LLM server did not start in 120s"
    cat "$RESULTS/vllm_server.log" | tail -20
    return 1
}

stop_vllm_server() {
    if [ -f /tmp/vllm_server.pid ]; then
        local pid
        pid=$(cat /tmp/vllm_server.pid)
        log "Stopping vLLM server (PID=$pid)"
        kill "$pid" 2>/dev/null || true
        sleep 5
        kill -9 "$pid" 2>/dev/null || true
        rm -f /tmp/vllm_server.pid
    fi
}

# =============================================================================
# Profiling wrapper
# =============================================================================
run_profiled() {
    local label="$1"
    local out_dir="$2"
    local workload_cmd="$3"

    log "--- Starting profiled run: $label -> $out_dir ---"
    mkdir -p "$out_dir"
    df -h / >> "$out_dir/disk_check.txt"

    sudo "$PYTHON_PROFILER" "$TOOLKIT/profile_orchestrator.py" \
        --cmd "$workload_cmd" \
        --output "$out_dir" \
        --rapl_interval_ms 500 \
        --gpu_interval_ms  500 \
        --cstate_interval_ms 500 \
        --cpuidle_snapshot \
        --msr_snapshot \
        --trace_idle \
        2>&1 | tee "$out_dir/orchestrator.log"

    log "--- Finished: $label ---"
    df -h / >> "$out_dir/disk_check.txt"
}

# =============================================================================
# Experiment 1: vLLM High-Rate (50 req/s)
# =============================================================================
run_vllm_highrate() {
    local c6_label="$1"
    local out_dir="$RESULTS/e_vllm_highrate/${c6_label}"

    log "============ vLLM High-Rate ($c6_label) ============"
    start_vllm_server

    local gen_cmd="$PYTHON_VLLM $WORKLOAD/vllm_load_generator.py \
        --server http://localhost:$VLLM_PORT \
        --rate 1 \
        --duration 180 \
        --prompt-len-min 16 \
        --prompt-len-max 64 \
        --max-tokens-min 8 \
        --max-tokens-max 16 \
        --output $out_dir/vllm_highrate.jsonl \
        --seed 42"

    run_profiled "vllm_highrate_${c6_label}" "$out_dir" "$gen_cmd"
    stop_vllm_server
    sleep 10
}

# =============================================================================
# Experiment 2: vLLM BurstGPT
# =============================================================================
run_vllm_burstgpt() {
    local c6_label="$1"
    local out_dir="$RESULTS/e_vllm_burstgpt/${c6_label}"
    local trace_file="$PRADYUT/burstgpt_trace.csv"

    # Generate BurstGPT trace if not already done
    if [ ! -f "$trace_file" ]; then
        log "Generating BurstGPT trace..."
        "$PYTHON_VLLM" "$WORKLOAD/gen_burstgpt_arrivals.py" \
            --duration_s 600 \
            --output "$trace_file" \
            --seed 42
    fi

    log "============ vLLM BurstGPT ($c6_label) ============"
    start_vllm_server

    local gen_cmd="$PYTHON_VLLM $WORKLOAD/vllm_load_generator.py \
        --server http://localhost:$VLLM_PORT \
        --trace $trace_file \
        --duration 300 \
        --prompt-len-min 16 \
        --prompt-len-max 64 \
        --max-tokens-min 8 \
        --max-tokens-max 16 \
        --output $out_dir/vllm_burstgpt.jsonl \
        --seed 42"

    run_profiled "vllm_burstgpt_${c6_label}" "$out_dir" "$gen_cmd"
    stop_vllm_server
    sleep 10
}

# =============================================================================
# Experiment 3: DLRM batch=1
# =============================================================================
run_dlrm() {
    local c6_label="$1"
    local out_dir="$RESULTS/e_dlrm_batch1/${c6_label}"

    log "============ DLRM batch=1 ($c6_label) ============"

    local dlrm_cmd="$PYTHON_DLRM $WORKLOAD/dlrm_inference.py \
        --batch_size 1 \
        --num_queries 10000 \
        --num_tables 26 \
        --table_size 100000 \
        --embedding_dim 128 \
        --output_dir $out_dir/dlrm_output \
        --warmup 200"

    run_profiled "dlrm_batch1_${c6_label}" "$out_dir" "$dlrm_cmd"
}

# =============================================================================
# Main sequence
# =============================================================================
log "====== Starting all experiments ======"
log "Results -> $RESULTS"

# Check disk
log "Disk before experiments:"
df -h /

# ---- vLLM High-Rate ----
c6_off
verify_c6_state 1
run_vllm_highrate "c6off"

c6_on
verify_c6_state 0
run_vllm_highrate "c6on"

# ---- vLLM BurstGPT ----
c6_off
verify_c6_state 1
run_vllm_burstgpt "c6off"

c6_on
verify_c6_state 0
run_vllm_burstgpt "c6on"

# ---- DLRM batch=1 ----
c6_off
verify_c6_state 1
run_dlrm "c6off"

c6_on
verify_c6_state 0
run_dlrm "c6on"

# Reset C6 to enabled
c6_on

log "====== ALL EXPERIMENTS COMPLETE ======"
log "Results:"
find "$RESULTS" -name "run_metadata.json" | sort | while read f; do
    dir=$(dirname "$f")
    dur=$(python3 -c "import json; d=json.load(open('$f')); print(d.get('train_duration_s','?'))" 2>/dev/null)
    echo "  $dir -> ${dur}s"
done
df -h /
