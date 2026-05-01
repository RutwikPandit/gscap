#!/usr/bin/env bash
set -euo pipefail

cd /users/sorendu/pradyut
mkdir -p results/deepspeed_run1

exec sudo /users/sorendu/pradyut/llm_profiling/bin/python /users/sorendu/pradyut/profile_orchestrator.py \
  --cmd "/users/sorendu/pradyut/llm_profiling/bin/deepspeed llm_train.py --num_workers 4 --prefetch 2" \
  --output results/deepspeed_run1 \
  --rapl_interval_ms 1 \
  --gpu_interval_ms 100 \
  --cstate_interval_ms 100 \
  --perf_duration 60 \
  --perf_interval 1
