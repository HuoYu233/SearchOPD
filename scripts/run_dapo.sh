#!/usr/bin/env bash
set -euo pipefail

# Stage 2C: Tiered-reward DAPO (dynamic zero-variance filtering + clip-higher + overlong shaping).
GPU="${GPU:-0}"
CONFIG="${CONFIG:-configs/dapo.yaml}"

CUDA_VISIBLE_DEVICES="${GPU}" \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python -u -m searchopd.training.dapo --config "${CONFIG}" "$@"
