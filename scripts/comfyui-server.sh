#!/usr/bin/env bash
# ComfyUI without its window, it animates portraits. The worker starts and stops it.
# COMFYUI_PYTHON may be Python of Windows: it reads models from Windows disks several times faster than WSL does.
set -euo pipefail
: "${COMFYUI_DIR:?folder with main.py of ComfyUI, set it in .env}"
: "${COMFYUI_PYTHON:?Python that ComfyUI uses, set it in .env}"

cd "$COMFYUI_DIR"
# A database in memory does not conflict with ComfyUI Desktop. The text encoder and both models are bigger than
# the memory of most computers, so they are not kept between videos
args=(main.py --listen 127.0.0.1 --port "$1" --disable-all-custom-nodes --disable-auto-launch
  --database-url "sqlite:///:memory:" --cache-none --disable-pinned-memory)
[ -n "${COMFYUI_MODEL_PATHS:-}" ] && args+=(--extra-model-paths-config "$COMFYUI_MODEL_PATHS")
[ -n "${COMFYUI_OUTPUT:-}" ] && args+=(--output-directory "$COMFYUI_OUTPUT")
exec "$COMFYUI_PYTHON" "${args[@]}"
