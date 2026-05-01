#!/usr/bin/env bash
set -euo pipefail

cd /users/sorendu/pradyut/18742_Profiler

exec taskset -c 0,2,4,6,8,10,12,14,16,18,20,22,24,26,28,30 \
  /users/sorendu/pradyut/llm_profiling/bin/deepspeed \
  llm_train.py \
  --num_workers 4 \
  --prefetch 2
