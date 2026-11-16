# syntax=docker/dockerfile:1

# --- Stage 1: build the SPA ------------------------------------------------
FROM node:22-alpine AS ui
WORKDIR /ui
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-fund --no-audit
COPY frontend/ ./
RUN npm run build

# --- Stage 2: python runtime, dependencies installed by uv -----------------
# The uv base image already carries CPython, so no `pip`/`venv` bootstrapping.
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim AS runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    LAB_DATA_DIR=/app/data \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

# Langfuse is opt-in, so its SDK is only baked in when asked for:
#   docker compose build --build-arg WITH_TRACING=1
ARG WITH_TRACING=0

WORKDIR /app

# Dependency layer: pinned by uv.lock, so a code-only change reuses this layer.
COPY backend/pyproject.toml backend/uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev $([ "$WITH_TRACING" = "1" ] && echo "--extra tracing")

COPY backend/ ./
COPY --from=ui /ui/dist ./frontend/dist

ENV PATH="/app/.venv/bin:$PATH"

RUN mkdir -p /app/data
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
