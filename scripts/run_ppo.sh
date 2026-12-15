#!/usr/bin/env bash
set -euo pipefail

# Stage 2D: Tiered-reward PPO (separate LoRA Critic + token-level GAE).
GPU="${GPU:-0}"
CONFIG="${CONFIG:-configs/ppo.yaml}"

CUDA_VISIBLE_DEVICES="${GPU}" \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python -u -m searchopd.training.ppo --config "${CONFIG}" "$@"
