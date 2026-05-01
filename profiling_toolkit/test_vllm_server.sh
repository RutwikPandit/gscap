#!/usr/bin/env bash
# Quick smoke test: start LLM server, send one request, verify response
set -euo pipefail

VLLM_VENV="/users/sorendu/pradyut/vllm_venv"
MODEL="TinyLlama/TinyLlama-1.1B-Chat-v1.0"
SERVER="$VLLM_VENV/bin/python3 /users/sorendu/pradyut/workload/llm_server.py"
PORT=8000

echo "[smoke] Starting LLM server..."
source "$VLLM_VENV/bin/activate"
$SERVER --model "$MODEL" --port "$PORT" --dtype half > /tmp/vllm_smoke.log 2>&1 &
VLLM_PID=$!
echo "[smoke] PID=$VLLM_PID"

# Wait for server
for i in $(seq 1 40); do
    sleep 3
    if curl -s -o /dev/null "http://localhost:$PORT/health"; then
        echo "[smoke] Server ready after $((i*3))s"
        break
    fi
done

echo "[smoke] Sending test request..."
curl -s "http://localhost:$PORT/v1/completions" \
    -H "Content-Type: application/json" \
    -d '{"model":"default","prompt":"Hello world","max_tokens":20,"temperature":0}' \
    | python3 -c "
import json,sys
d=json.load(sys.stdin)
print('[smoke] Response:', d['choices'][0]['text'][:80])
print('[smoke] Prompt tokens:', d['usage']['prompt_tokens'])
print('[smoke] Completion tokens:', d['usage']['completion_tokens'])
"

echo "[smoke] Stopping server..."
kill $VLLM_PID 2>/dev/null || true
sleep 3
kill -9 $VLLM_PID 2>/dev/null || true
echo "[smoke] DONE"
