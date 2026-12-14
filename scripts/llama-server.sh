#!/usr/bin/env bash
# The vision model that tags portraits. The worker starts and stops it.
set -euo pipefail
: "${LLAMA_SERVER:?path to llama-server, set it in .env}"
: "${TAGGER_MODEL:?path to the GGUF of the vision model, set it in .env}"
: "${TAGGER_MMPROJ:?path to the mmproj GGUF of the same model, set it in .env}"

# Libraries of the CUDA build are next to the binary, CUDA itself may be in LLAMA_LIBS
export LD_LIBRARY_PATH="$(dirname "$LLAMA_SERVER"):${LLAMA_LIBS:-}:/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}"
exec "$LLAMA_SERVER" --model "$TAGGER_MODEL" --mmproj "$TAGGER_MMPROJ" --host 127.0.0.1 --port "$1" \
  --n-gpu-layers 99 --ctx-size 8192 --parallel 1 --cache-ram 0
