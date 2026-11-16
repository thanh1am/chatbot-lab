"""RAG administration: inspect, query and extend the index at runtime."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.graphs import rag_graph
from app.rag import ensure_index, retriever

router = APIRouter(prefix="/api/rag", tags=["rag"])


class QueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    k: int = Field(default=4, ge=1, le=10)


class IngestRequest(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    text: str = Field(min_length=20, max_length=200_000)


@router.get("/stats")
async def stats() -> dict[str, Any]:
    ensure_index()
    return retriever.stats()


@router.post("/query")
async def query(request: QueryRequest) -> dict[str, Any]:
    hits = await rag_graph.query(request.query, k=request.k)
    return {"query": request.query, "results": hits}


@router.post("/ingest")
async def ingest(request: IngestRequest) -> dict[str, Any]:
    if len(request.text) > 200_000:
        raise HTTPException(status_code=413, detail="Tài liệu quá lớn.")
    return await rag_graph.ingest(request.title, request.text)


@router.post("/reset")
async def reset() -> dict[str, Any]:
    retriever.clear()
    stats = ensure_index()
    return {"reset": True, **stats}
