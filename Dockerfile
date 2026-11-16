# --- Stage 1: build the SPA ------------------------------------------------
FROM node:22-alpine AS ui
WORKDIR /ui
COPY frontend/package.json frontend/package-lock.json* ./
RUN npm install --no-fund --no-audit
COPY frontend/ ./
RUN npm run build

# --- Stage 2: python runtime ----------------------------------------------
FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    LAB_DATA_DIR=/app/data

# Langfuse is opt-in, so its SDK is only baked in when asked for:
#   docker compose build --build-arg WITH_TRACING=1
ARG WITH_TRACING=0

WORKDIR /app
COPY backend/requirements.txt backend/requirements-tracing.txt ./
RUN pip install --no-cache-dir -r requirements.txt \
    && if [ "$WITH_TRACING" = "1" ]; then pip install --no-cache-dir -r requirements-tracing.txt; fi

COPY backend/ ./
COPY --from=ui /ui/dist ./frontend/dist

RUN mkdir -p /app/data
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
