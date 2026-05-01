#!/usr/bin/env bash
# Activate the GNN training virtual environment.
# Usage: source activate_gnn.sh
source /proj/cpu-utilization-PG0/gnn_venv/bin/activate
export PATH="/usr/local/cuda-12.4/bin:$PATH"
export LD_LIBRARY_PATH="/usr/local/cuda-12.4/lib64:$LD_LIBRARY_PATH"
echo "GNN venv active: $(which python)"
echo "torch: $(python -c 'import torch; print(torch.__version__)')"
echo "torch_geometric: $(python -c 'import torch_geometric; print(torch_geometric.__version__)')"
