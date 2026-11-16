"""Server-Sent Events protocol shared by every technique.

The wire format is one `event:` line plus one JSON `data:` line per message,
which maps 1:1 onto the browser's `ReadableStream` parser in the frontend.

Event catalogue
---------------
start        {technique, thread_id, provider}
step         {node, status: running|done|skipped, detail?}
token        {text, node}
tool         {name, args, result?, status}
sources      {sources: [{id, title, source, score, snippet}]}
guardrail    {stage: input|output, action: blocked|redacted|passed, detail, severity}
structured   {schema, value}
profile      {user_id, facts}
approval_required {tool, args, prompt}
final        {text, meta}
error        {message}
end          {}
"""

from __future__ import annotations

import json
from typing import Any


def encode(event: str, data: dict[str, Any] | None = None) -> bytes:
    payload = json.dumps(data or {}, ensure_ascii=False, default=str)
    return f"event: {event}\ndata: {payload}\n\n".encode("utf-8")


async def emit(config: dict[str, Any] | None, event: str, **data: Any) -> None:
    """Emit an event from inside a graph node.

    Graphs receive the `Emitter.emit` callable through
    ``config["configurable"]["emit"]`` so nodes stay decoupled from the
    transport (SSE today, a queue in tests, nothing at all in eval).
    """
    configurable = (config or {}).get("configurable") or {}
    fn = configurable.get("emit")
    if fn is not None:
        await fn(event, data)


class Emitter:
    """Pushes SSE events onto an asyncio queue drained by the HTTP handler."""

    def __init__(self, queue: Any) -> None:
        self._queue = queue

    async def emit(self, event: str, data: dict[str, Any] | None = None) -> None:
        await self._queue.put((event, data or {}))

    async def send(self, event: str, **data: Any) -> None:
        await self.emit(event, data)

    async def step(self, node: str, status: str = "done", **extra: Any) -> None:
        await self.emit("step", {"node": node, "status": status, **extra})

    async def token(self, text: str, node: str = "") -> None:
        if text:
            await self.emit("token", {"text": text, "node": node})

    async def tool(self, name: str, args: Any = None, result: Any = None, status: str = "done") -> None:
        await self.emit("tool", {"name": name, "args": args, "result": result, "status": status})

    async def sources(self, items: list[dict[str, Any]]) -> None:
        await self.emit("sources", {"sources": items})

    async def guard(self, stage: str, action: str, detail: str = "", severity: str = "info") -> None:
        await self.emit(
            "guardrail",
            {"stage": stage, "action": action, "detail": detail, "severity": severity},
        )

    async def profile(self, user_id: str, facts: dict[str, Any]) -> None:
        await self.emit("profile", {"user_id": user_id, "facts": facts})


class NullEmitter(Emitter):
    """Swallows events; used by the evaluation runner and unit tests."""

    def __init__(self) -> None:  # noqa: D107 - no queue needed
        pass

    async def emit(self, event: str, data: dict[str, Any] | None = None) -> None:
        return None
