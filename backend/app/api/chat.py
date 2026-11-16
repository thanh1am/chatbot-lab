"""Chat endpoints. Both return `text/event-stream`."""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.config import settings
from app.core.events import Emitter, encode
from app.core.tracing import reset_context, set_context
from app.graphs import hitl
from app.graphs.registry import get_technique

router = APIRouter(prefix="/api", tags=["chat"])

SSE_HEADERS = {
    "Cache-Control": "no-cache, no-transform",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}


class ChatRequest(BaseModel):
    technique: str = Field(description="Technique id from /api/techniques")
    message: str = Field(min_length=1, max_length=8000)
    thread_id: str | None = None
    user_id: str = "demo-user"
    params: dict[str, Any] = Field(default_factory=dict)


class ResumeRequest(BaseModel):
    thread_id: str
    approved: bool
    user_id: str = "demo-user"
    technique: str = "hitl"


def _stream(producer: Any) -> StreamingResponse:
    queue: asyncio.Queue = asyncio.Queue()
    emitter = Emitter(queue)

    async def runner() -> None:
        try:
            await producer(emitter)
        except Exception as exc:  # noqa: BLE001 - surfaced as an SSE error event
            await emitter.send("error", message=f"{type(exc).__name__}: {exc}")
        finally:
            await emitter.send("end")
            await queue.put(None)

    task = asyncio.create_task(runner())

    async def event_stream():
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                yield encode(item[0], item[1])
        finally:
            if not task.done():
                task.cancel()

    return StreamingResponse(event_stream(), media_type="text/event-stream", headers=SSE_HEADERS)


@router.post("/chat")
async def chat_endpoint(request: ChatRequest) -> StreamingResponse:
    try:
        technique = get_technique(request.technique)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    thread_id = request.thread_id or f"thread-{uuid.uuid4().hex[:12]}"

    async def producer(emitter: Emitter) -> None:
        await emitter.send(
            "start",
            technique=technique.id,
            thread_id=thread_id,
            provider=settings.provider,
            model=settings.model,
        )
        tokens = set_context(
            technique=technique.id,
            user_id=request.user_id,
            thread_id=thread_id,
        )
        try:
            result = await technique.runner(
                emitter,
                thread_id,
                request.message,
                user_id=request.user_id,
                **request.params,
            )
        finally:
            reset_context(tokens)
        if result.get("paused"):
            await emitter.emit("approval_required", result.get("interrupt") or {})
            await emitter.send("final", text="", meta=result.get("meta", {}), paused=True, thread_id=thread_id)
        else:
            await emitter.send(
                "final",
                text=result.get("text", ""),
                meta=result.get("meta", {}),
                paused=False,
                thread_id=thread_id,
            )

    return _stream(producer)


@router.post("/chat/resume")
async def resume_endpoint(request: ResumeRequest) -> StreamingResponse:
    if request.technique != "hitl":
        raise HTTPException(status_code=400, detail="Chỉ kỹ thuật 'hitl' hỗ trợ resume.")

    async def producer(emitter: Emitter) -> None:
        await emitter.send(
            "start",
            technique="hitl",
            thread_id=request.thread_id,
            provider=settings.provider,
            model=settings.model,
            resumed=True,
        )
        tokens = set_context(technique="hitl", user_id=request.user_id, thread_id=request.thread_id)
        try:
            result = await hitl.resume(emitter, request.thread_id, approved=request.approved)
        finally:
            reset_context(tokens)
        await emitter.send(
            "final",
            text=result.get("text", ""),
            meta=result.get("meta", {}),
            paused=False,
            thread_id=request.thread_id,
        )

    return _stream(producer)
