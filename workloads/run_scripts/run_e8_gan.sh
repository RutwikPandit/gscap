#!/usr/bin/env bash
# E8: GAN Training (WGAN-GP on CIFAR-10)
# 5:1 discriminator-to-generator ratio -- creates asymmetric repeating idle pattern
# Run for 1000 generator iterations (= 6000 total discriminator iterations)
#
# Usage:
#   ./run_e8_gan.sh               # full 1000-iter run (default)
#   ./run_e8_gan.sh --n_iter 100  # quick test
#   ./run_e8_gan.sh --save_images # also save image grids every 200 iters

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="${SCRIPT_DIR}/gan_venv"
SCRIPT="${SCRIPT_DIR}/gan_train.py"
OUT_DIR="${SCRIPT_DIR}/gan_output"

export PATH="/usr/local/cuda-12.4/bin:${PATH}"
export LD_LIBRARY_PATH="/usr/local/cuda-12.4/lib64:${LD_LIBRARY_PATH}"

source "${VENV}/bin/activate"

echo "=============================================="
echo "E8: WGAN-GP GAN Training"
echo "  venv:   ${VENV}"
echo "  output: ${OUT_DIR}"
echo "  args:   $@"
echo "=============================================="

python "${SCRIPT}" \
    --n_iter 600 \
    --batch_size 64 \
    --n_critic 5 \
    --latent_dim 128 \
    --lambda_gp 10 \
    --lr 1e-4 \
    --out_dir "${OUT_DIR}" \
    "$@"
