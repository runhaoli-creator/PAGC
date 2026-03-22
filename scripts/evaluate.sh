#!/bin/bash
# Evaluate a trained PAGC agent
# Usage:
#   bash scripts/evaluate.sh outputs/mpe_spread/seed_0/checkpoint_best.pt
#   bash scripts/evaluate.sh outputs/lbf/seed_0/checkpoint_best.pt --env lbf --n_episodes 50
#   bash scripts/evaluate.sh outputs/overcooked/seed_0/checkpoint_best.pt --gpu_id 1

set -euo pipefail

CHECKPOINT=${1:?Usage: bash scripts/evaluate.sh <checkpoint_path> [extra_args...]}
shift

echo "Evaluating checkpoint: ${CHECKPOINT}"

python -m pagc.evaluation.evaluate \
    --checkpoint "${CHECKPOINT}" \
    "$@"
