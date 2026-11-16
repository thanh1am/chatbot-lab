"""Shared graph plumbing: config, helpers, message history."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage

from app.core.events import Emitter, emit
from app.core.text import message_text, truncate


def make_config(thread_id: str, emitter: Emitter, **extra: Any) -> dict[str, Any]:
    """LangGraph config carrying the thread id and the emit callable."""
    configurable: dict[str, Any] = {"thread_id": thread_id, "emit": emitter.emit, **extra}
    return {"configurable": configurable, "recursion_limit": 30}


def last_human_text(messages: list[BaseMessage]) -> str:
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            return message_text(message)
    return ""


def history_block(messages: list[BaseMessage], limit: int = 6) -> str:
    """Compact transcript for prompts in graphs that have no checkpointer."""
    lines: list[str] = []
    for message in messages[-limit:]:
        role = getattr(message, "type", "user")
        lines.append(f"{role}: {truncate(message_text(message), 400)}")
    return "\n".join(lines)


__all__ = ["emit", "history_block", "last_human_text", "make_config"]
