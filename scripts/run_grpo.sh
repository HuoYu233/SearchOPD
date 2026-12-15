#!/usr/bin/env bash
set -euo pipefail

# Stage 2B: Tiered-reward GRPO (G=4 live search trajectories per question).
GPU="${GPU:-0}"
CONFIG="${CONFIG:-configs/grpo.yaml}"

CUDA_VISIBLE_DEVICES="${GPU}" \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python -u -m searchopd.training.grpo --config "${CONFIG}" "$@"
