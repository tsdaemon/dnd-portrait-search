#!/usr/bin/env bash
# Runs ComfyUI without its window, to animate portraits from the site. It is not the same server as ComfyUI Desktop.
set -euo pipefail
: "${COMFYUI_DIR:?folder with main.py of ComfyUI, set it in .env}"
: "${COMFYUI_PYTHON:?Python that ComfyUI uses, set it in .env}"
port="${COMFYUI_PORT:-8189}"

cd "$COMFYUI_DIR"
# A separate in-memory database, so that it does not conflict with a running ComfyUI Desktop
args=(main.py --listen 127.0.0.1 --port "$port" --disable-all-custom-nodes --disable-auto-launch
  --database-url "sqlite:///:memory:"
  # Both models with the text encoder are bigger than the memory of most computers, do not keep them between videos
  --cache-none --disable-pinned-memory)
[ -n "${COMFYUI_MODEL_PATHS:-}" ] && args+=(--extra-model-paths-config "$COMFYUI_MODEL_PATHS")
[ -n "${COMFYUI_OUTPUT:-}" ] && args+=(--output-directory "$COMFYUI_OUTPUT")
exec "$COMFYUI_PYTHON" "${args[@]}"
