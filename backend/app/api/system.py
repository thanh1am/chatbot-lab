"""System endpoints: health, technique catalogue, current provider, memory."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException

from app.config import settings
from app.core.memory import store
from app.core.tracing import status as tracing_status
from app.graphs.registry import GROUPS, list_techniques
from app.rag import retriever

router = APIRouter(prefix="/api", tags=["system"])


@router.get("/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "provider": settings.provider,
        "model": settings.model,
        "mock": settings.is_mock,
        "rag": retriever.stats(),
        "tracing": tracing_status(),
    }


@router.get("/provider")
async def provider() -> dict[str, Any]:
    return settings.describe()


@router.get("/techniques")
async def techniques() -> dict[str, Any]:
    return {"groups": GROUPS, "techniques": list_techniques()}


@router.get("/memory/{user_id}")
async def get_memory(user_id: str) -> dict[str, Any]:
    return store.get(user_id)


@router.delete("/memory/{user_id}")
async def delete_memory(user_id: str) -> dict[str, Any]:
    if not store.get(user_id)["facts"] and not store.get(user_id)["notes"]:
        raise HTTPException(status_code=404, detail="Không có memory cho user này.")
    store.clear(user_id)
    return {"cleared": True, "user_id": user_id}
