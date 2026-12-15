#!/usr/bin/env bash
set -euo pipefail

# Stage 2A: Online On-Policy Distillation (0.6B student + frozen 4B teacher reverse KL).
GPU="${GPU:-0}"
CONFIG="${CONFIG:-configs/opd.yaml}"

CUDA_VISIBLE_DEVICES="${GPU}" \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python -u -m searchopd.training.opd --config "${CONFIG}" "$@"
