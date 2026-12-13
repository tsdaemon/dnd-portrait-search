# Wan 2.2 in headless ComfyUI, and the worker that takes jobs from the queue
FROM python:3.12-slim

ARG COMFYUI_VERSION=v0.46.4
ARG TORCH_VERSION=2.12.1
ARG TORCHVISION_VERSION=0.27.1

RUN apt-get update && apt-get install -y --no-install-recommends git libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir "torch==${TORCH_VERSION}" "torchvision==${TORCHVISION_VERSION}" \
    --index-url https://download.pytorch.org/whl/cu130
RUN git clone --quiet --depth 1 --branch "${COMFYUI_VERSION}" https://github.com/Comfy-Org/ComfyUI /comfyui
# Workflow templates and docs are only for the interface, which is not used here
RUN grep -vE '^(comfyui-workflow-templates|comfyui-embedded-docs|torch|torchvision)(==|$)' /comfyui/requirements.txt \
    > /tmp/requirements.txt && pip install --no-cache-dir -r /tmp/requirements.txt httpx

COPY animator/entrypoint.sh animator/model_paths.yaml /app/
# The worker only needs these modules, so the image does not have dependencies of the site
COPY portrait_search/__init__.py /app/portrait_search/
COPY portrait_search/animation /app/portrait_search/animation
COPY portrait_search/catalog/__init__.py portrait_search/catalog/entities.py /app/portrait_search/catalog/

WORKDIR /app
ENV ANIMATIONS_FOLDER=/animations PYTHONUNBUFFERED=1
CMD ["/app/entrypoint.sh"]
