#!/usr/bin/env bash
# Runs a command while llama-server with the vision model works, then stops the server to free the GPU.
set -euo pipefail
: "${LLAMA_SERVER:?path to llama-server, set it in .env}"
: "${TAGGER_MODEL:?path to the GGUF of the vision model, set it in .env}"
: "${TAGGER_MMPROJ:?path to the mmproj GGUF of the same model, set it in .env}"

# Libraries of the CUDA build are next to the binary, CUDA itself may be in LLAMA_LIBS
export LD_LIBRARY_PATH="$(dirname "$LLAMA_SERVER"):${LLAMA_LIBS:-}:/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}"
mkdir -p .data
"$LLAMA_SERVER" --model "$TAGGER_MODEL" --mmproj "$TAGGER_MMPROJ" --host 127.0.0.1 --port 8766 \
  --n-gpu-layers 99 --ctx-size 8192 --parallel 1 >.data/llama-server.log 2>&1 &
server=$!
trap 'kill $server 2>/dev/null || true' EXIT

"$@" &
command=$!
# Fail at once if the server dies, for example when the GPU has no free memory
while kill -0 $command 2>/dev/null; do
  if ! kill -0 $server 2>/dev/null; then
    kill $command 2>/dev/null || true
    echo "llama-server stopped, see .data/llama-server.log" >&2
    exit 1
  fi
  sleep 1
done
wait $command
