#!/usr/bin/env bash
set -euo pipefail

# Stage 1: Multi-turn search cold-start LoRA SFT (Qwen3-0.6B, 1,902 demos).
GPU="${GPU:-0}"
CONFIG="${CONFIG:-configs/sft.yaml}"

CUDA_VISIBLE_DEVICES="${GPU}" \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python -u -m searchopd.training.sft --config "${CONFIG}" "$@"
