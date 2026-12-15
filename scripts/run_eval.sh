#!/usr/bin/env bash
set -euo pipefail

# Stage 3: Held-out benchmark evaluation & paired bootstrap comparison.
# Example:
#   bash scripts/run_eval.sh --adapter runs/ppo/adapter --name ppo \
#       --compare-jsonl runs/eval_heldout/sft.jsonl --compare-name sft
GPU="${GPU:-0}"
CONFIG="${CONFIG:-configs/eval.yaml}"

CUDA_VISIBLE_DEVICES="${GPU}" \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python -u -m searchopd.evaluation.evaluate --config "${CONFIG}" "$@"
