"""FastAPI application entrypoint.

Run from the `backend/` directory:
    uvicorn app.main:app --reload --port 8000
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.api import chat, rag, system
from app.api import eval as eval_api
from app.config import settings
from app.core.tracing import flush as flush_tracing
from app.rag import ensure_index
from app.tools.database import ensure_db


@asynccontextmanager
async def lifespan(_: FastAPI):
    ensure_index()
    ensure_db()
    yield
    # Short-lived processes would otherwise drop buffered Langfuse spans.
    flush_tracing()


app = FastAPI(
    title="Chatbot Lab API",
    version="0.1.0",
    description="Một lab nhỏ cho từng kỹ thuật chatbot/agent, cùng một giao thức SSE.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.cors_origins),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(system.router)
app.include_router(chat.router)
app.include_router(rag.router)
app.include_router(eval_api.router)

# Serve the built frontend when it exists (single-process deployment).
# In development the repo layout is `backend/app/main.py` -> parents[2] is the
# repo root. In the Docker image the backend is flattened under /app, so the
# frontend lives one level closer. Check both so neither layout breaks.
_dist_candidates = (
    Path(__file__).resolve().parents[2] / "frontend" / "dist",
    Path(__file__).resolve().parents[1] / "frontend" / "dist",
)
_dist = next((path for path in _dist_candidates if path.exists()), _dist_candidates[0])
if _dist.exists():
    app.mount("/", StaticFiles(directory=str(_dist), html=True), name="ui")
