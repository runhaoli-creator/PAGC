#!/bin/bash
# Train a PAGC agent
# Usage:
#   bash scripts/train.sh                        # MPE Spread (default)
#   bash scripts/train.sh mpe_spread 0 42        # MPE Spread, GPU 0, seed 42
#   bash scripts/train.sh lbf 1 0                # LBF, GPU 1, seed 0
#   bash scripts/train.sh overcooked 2 0         # Overcooked, GPU 2, seed 0

set -euo pipefail

ENV_NAME=${1:-mpe_spread}
GPU_ID=${2:-0}
SEED=${3:-0}

echo "Training PAGC on ${ENV_NAME} | GPU ${GPU_ID} | Seed ${SEED}"

python -m pagc.training.train \
    --env_name "${ENV_NAME}" \
    --gpu_id "${GPU_ID}" \
    --seed "${SEED}" \
    --output_dir "outputs/${ENV_NAME}/seed_${SEED}"
