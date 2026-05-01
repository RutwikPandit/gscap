#!/usr/bin/env bash
# E10: GNN Training (GraphSAGE on ogbn-products)
# Run with default settings matching the experiment plan.
#
# For socket-0 pinned variant (like E2/E3):
#   taskset -c 0-15 bash run_gnn_e10.sh
#
# For unpinned (default):
#   bash run_gnn_e10.sh

set -euo pipefail

PYTHON=/proj/cpu-utilization-PG0/gnn_venv/bin/python
SCRIPT=/users/sorendu/pradyut/18742_Profiler/gnn_train.py
OUTDIR=/proj/cpu-utilization-PG0/exp/P100s/gnn_results/e10_$(date +%Y%m%d_%H%M%S)

export PATH="/usr/local/cuda-12.4/bin:$PATH"
export LD_LIBRARY_PATH="/usr/local/cuda-12.4/lib64:$LD_LIBRARY_PATH"

echo "Output directory: $OUTDIR"
mkdir -p "$OUTDIR"

# 3 epochs × ~192 steps × ~0.5 s/step ≈ 4.5–5 min on P100
# Pass --max_steps_per_epoch 100 to shorten to ~2.5 min.
$PYTHON "$SCRIPT" \
    --epochs 3 \
    --batch_size 1024 \
    --num_workers 4 \
    --prefetch 2 \
    --hidden_channels 256 \
    --num_layers 3 \
    --num_neighbors "15,10,5" \
    --lr 0.003 \
    --dropout 0.5 \
    --log_interval 50 \
    --eval_every 1 \
    --output_dir "$OUTDIR" \
    "$@"

echo "Run complete. Results in $OUTDIR"
