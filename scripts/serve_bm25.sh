#!/usr/bin/env bash
set -euo pipefail

# Launch the CPU Wiki-18 Anserini BM25 retrieval HTTP server (default: 127.0.0.1:8766).
CONFIG="${CONFIG:-configs/retrieval.yaml}"
python -u -m searchopd.retrieval.server --config "${CONFIG}" "$@"
