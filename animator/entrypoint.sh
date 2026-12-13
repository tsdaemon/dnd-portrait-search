#!/usr/bin/env bash
# Runs the engine and the worker. If any of them stops, the container stops too, and Docker starts it again.
set -euo pipefail

mkdir -p /tmp/output /tmp/input /tmp/user
# The text encoder and both models are bigger than the memory, so they are not kept between videos
python /comfyui/main.py --listen 127.0.0.1 --port 8188 --disable-auto-launch --disable-all-custom-nodes \
  --database-url "sqlite:///:memory:" --extra-model-paths-config /app/model_paths.yaml \
  --output-directory /tmp/output --input-directory /tmp/input --user-directory /tmp/user --temp-directory /tmp \
  --cache-none --disable-pinned-memory &
python -m portrait_search.animation.worker &

trap 'kill $(jobs -p) 2>/dev/null' EXIT TERM INT
wait -n
exit 1
