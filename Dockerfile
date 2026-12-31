# LZAI production image — minimal: runtime base + source only (<1GB).
#
# NOT baked in (provisioned at bootstrap by docker/entrypoint.sh):
#   - Python deps (uv sync --frozen): torch 2.9.1+cu128 pulls the full CUDA 12.8
#     runtime as nvidia-* pip packages, so no CUDA base image is needed here.
#   - Model artifacts + prebuilt runtime wheels (Wasabi S3 via
#     scripts/download_data.py; flash-attn/pyicu/pycld2/monotonic-align wheels
#     have no compilers available here, they are prebuilt in data/runtime-wheels).
#
# Host requirements: NVIDIA driver + nvidia-container-toolkit, run with --gpus.

# --- Static ffmpeg/ffprobe (~1/4 the size of Debian's ffmpeg + codec stack) ---
FROM debian:bookworm-slim AS ffmpeg-static
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl xz-utils \
    && curl -fsSL https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-linux64-gpl.tar.xz -o /tmp/ffmpeg.tar.xz \
    && tar -xJf /tmp/ffmpeg.tar.xz -C /usr/local/bin --strip-components=2 \
        ffmpeg-master-latest-linux64-gpl/bin/ffmpeg \
        ffmpeg-master-latest-linux64-gpl/bin/ffprobe \
    && chmod +x /usr/local/bin/ffmpeg /usr/local/bin/ffprobe \
    && rm -rf /tmp/ffmpeg.tar.xz /var/lib/apt/lists/*

# --- gpu-render (src/gpu_render): its npm packages and its Chrome ---
FROM node:24-bookworm-slim AS gpu-render
WORKDIR /gpu_render
# unzip: what the installer opens Chrome's download with
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates unzip \
    && rm -rf /var/lib/apt/lists/*
COPY src/gpu_render/package.json src/gpu_render/package-lock.json ./
RUN npm ci --no-audit --no-fund && npm run chrome

FROM python:3.10.12-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    # uv
    UV_LINK_MODE=copy \
    UV_CACHE_DIR=/app/cache/uv \
    UV_TOOL_DIR=/app/cache/uv-tools \
    UV_PYTHON_PREFERENCE=only-system \
    # The 30 s default fails the media venv's big CUDA wheels on a rented host whose link is busy with
    # the deferred model-set download (lzai-flex 2026-12-02: endless "media uv sync failed" retries)
    UV_HTTP_TIMEOUT=300 \
    # HF model downloads at runtime
    HF_HOME=/app/cache/huggingface

# Runtime libraries:
#   libicu72 — PyICU runtime; libsndfile1/libgomp1 — soundfile/torch runtime
#   sox — audio post-processing used by the worker (ffmpeg comes from ffmpeg-static)
#   gcc — runtime C compiler: torch inductor + triton JIT-compile host code at first model load
#   g++ + libicu-dev — build toolchain so uv sync can compile sdist-only C
#     extensions (pyicu, webrtcvad, pesq, monotonic-align) against THIS
#     image's libicu — no prebuilt-wheel/system-library mismatch
#   libegl1 + libgles2 — mediapipe's libmediapipe.so links libEGL.so.1/libGLESv2.so.2 even on CPU
#     (media runtime FaceLandmarker: imagegen rest_frame, lipsync `generate` stills)
#   gpu-render: bubblewrap shuts Chrome in; libegl-mesa0 + libgl1-mesa-dri hold Mesa's d3d12 driver, the
#     way to the card in WSL2; the Noto fonts write map labels in every script; the rest is what
#     Chrome links
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        libegl1 libgles2 \
        sox \
        gcc g++ \
        pkg-config \
        libicu-dev \
        libicu72 \
        libsndfile1 \
        libgomp1 \
        bubblewrap libegl-mesa0 libgl1-mesa-dri \
        fonts-liberation fonts-noto-core fonts-noto-cjk \
        libnss3 libnspr4 libdbus-1-3 libatk1.0-0 libatk-bridge2.0-0 libexpat1 libxcb1 libxkbcommon0 \
        libx11-6 libxcomposite1 libxdamage1 libxext6 libxfixes3 libxrandr2 libgbm1 libasound2 \
    && rm -rf /var/lib/apt/lists/*

# uv binary (uvx is a symlink; `uv tool run` shells out to it)
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
RUN ln -s uv /usr/local/bin/uvx
COPY --from=ffmpeg-static /usr/local/bin/ffmpeg /usr/local/bin/ffprobe /usr/local/bin/

WORKDIR /app

# Source only. local/server.yml (the default server config, extending
# configs/server/base.yml) is baked in (no secrets); credentials and
# runtime settings come from the deployment platform's env vars.
COPY pyproject.toml uv.lock .python-version README.md ./
COPY src/ ./src/
COPY --from=gpu-render /usr/local/bin/node /usr/local/bin/node
COPY --from=gpu-render /gpu_render/node_modules ./src/gpu_render/node_modules
COPY --from=gpu-render /gpu_render/.chrome ./src/gpu_render/.chrome
COPY scripts/ ./scripts/
COPY configs/ ./configs/
COPY local/server.yml ./local/server.yml

COPY docker/entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod +x /usr/local/bin/entrypoint.sh \
    && mkdir -p /app/cache /app/data /app/output

ENV PATH="/app/.venv/bin:${PATH}"

# The commit the image was built from, reported on every heartbeat (scripts/build_image.sh sets it).
ARG LZAI_COMMIT=""
ENV LZAI_COMMIT=${LZAI_COMMIT}

ENTRYPOINT ["entrypoint.sh"]
# Mirrors pm2 (local/ecosystem.config.js): .venv/bin/lzai-worker
CMD ["lzai-worker"]
