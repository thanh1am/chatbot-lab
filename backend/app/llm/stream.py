"""Model invocation helpers that also drive the SSE token stream."""

from __future__ import annotations

import asyncio
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage

from app.core.events import emit
from app.core.text import message_text, split_tokens

# Pacing keeps the UI readable in mock mode and smooths one-shot provider
# responses. Set to 0 to dump tokens immediately.
TOKEN_DELAY = 0.012


async def invoke(model: BaseChatModel, messages: list[BaseMessage] | list[dict[str, Any]]) -> Any:
    return await model.ainvoke(messages)


async def emit_tokens(text: str, config: dict[str, Any], node: str = "", delay: float = TOKEN_DELAY) -> None:
    """Emit an already-computed answer as token events."""
    for piece in split_tokens(text):
        await emit(config, "token", text=piece, node=node)
        if delay:
            await asyncio.sleep(delay)


async def stream_text(
    model: BaseChatModel,
    messages: list[BaseMessage] | list[dict[str, Any]],
    config: dict[str, Any],
    node: str = "",
    delay: float = TOKEN_DELAY,
) -> str:
    """Invoke the model once, then emit its answer as ordered token events.

    Calling `ainvoke` first (rather than `astream`) keeps tool calls intact for
    providers that only populate them on the non-streaming path. The SSE
    transport is what the browser sees; this flag just controls the pacing.
    """
    message = await model.ainvoke(messages)
    text = message_text(message)
    for piece in split_tokens(text):
        await emit(config, "token", text=piece, node=node)
        if delay:
            await asyncio.sleep(delay)
    return text
