"""Optional Langfuse tracing.

Tracing is opt-in and off by default: with no `LANGFUSE_PUBLIC_KEY` /
`LANGFUSE_SECRET_KEY` in the environment nothing is imported, no callbacks are
attached, and the graphs behave exactly as before. The repo can therefore be
demoed offline without an observability account.

When keys are present, every graph run becomes one Langfuse trace:

    trace   chatbot-lab/<technique>       session = thread_id
      └── node  (one span per LangGraph node, from the callback handler)
            └── generation  (prompt, completion, token usage)

The handler is attached through `make_config`, the single seam every graph
already uses for its thread id, so no graph module needs to know about it.
"""

from __future__ import annotations

import importlib.util
import logging
import os
from contextvars import ContextVar, Token
from functools import lru_cache
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_HOST = "https://cloud.langfuse.com"
TAG_ROOT = "chatbot-lab"

# Request-scoped context, set by the API layer so runners pick up the
# technique/user without threading extra parameters through 12 signatures.
_technique: ContextVar[str] = ContextVar("tracing_technique", default="")
_user: ContextVar[str] = ContextVar("tracing_user", default="")
_thread: ContextVar[str] = ContextVar("tracing_thread", default="")


# ------------------------------------------------------------------ context
def set_context(
    technique: str = "",
    user_id: str = "",
    thread_id: str = "",
) -> tuple[Token[str], Token[str], Token[str]]:
    """Pin the current technique/user/thread for the enclosing request."""
    return (
        _technique.set(technique),
        _user.set(user_id),
        _thread.set(thread_id),
    )


def reset_context(tokens: tuple[Token[str], Token[str], Token[str]]) -> None:
    technique_token, user_token, thread_token = tokens
    _technique.reset(technique_token)
    _user.reset(user_token)
    _thread.reset(thread_token)


def current_technique() -> str:
    return _technique.get()


def current_user() -> str:
    return _user.get()


# ------------------------------------------------------------------ settings
def public_key() -> str:
    return (os.getenv("LANGFUSE_PUBLIC_KEY") or "").strip()


def secret_key() -> str:
    return (os.getenv("LANGFUSE_SECRET_KEY") or "").strip()


def host() -> str:
    return (
        os.getenv("LANGFUSE_BASE_URL")
        or os.getenv("LANGFUSE_HOST")
        or DEFAULT_HOST
    ).strip()


def enabled() -> bool:
    """Tracing needs both keys; partial config is treated as off."""
    return bool(public_key() and secret_key())


def installed() -> bool:
    return importlib.util.find_spec("langfuse") is not None


def status() -> dict[str, Any]:
    return {
        "provider": "langfuse",
        "enabled": enabled(),
        "installed": installed(),
        "active": enabled() and installed(),
        "host": host(),
        "session": "thread_id",
    }


# ------------------------------------------------------------------ handler
@lru_cache(maxsize=1)
def _handler() -> Any | None:
    """Build the LangChain callback handler once, or None when unusable."""
    if not enabled():
        return None
    try:
        from langfuse.langchain import CallbackHandler
    except Exception as exc:  # noqa: BLE001 - optional dependency
        logger.warning("Langfuse tracing bật nhưng không import được SDK: %s", exc)
        return None

    try:
        return CallbackHandler()
    except Exception as exc:  # noqa: BLE001 - bad keys must not break chat
        logger.warning("Không khởi tạo được Langfuse handler: %s", exc)
        return None


def reset_handler() -> None:
    """Drop the cached handler (tests / key rotation)."""
    _handler.cache_clear()


def tracing_config(thread_id: str, user_id: str = "") -> dict[str, Any]:
    """LangChain config fragment: callbacks + metadata for one trace.

    Returns `{}` when tracing is off, so `config.update(...)` is a no-op.
    """
    handler = _handler()
    if handler is None:
        return {}

    technique = current_technique() or "unknown"
    resolved_user = user_id or current_user()
    resolved_thread = thread_id or _thread.get()

    metadata: dict[str, Any] = {
        "langfuse_session_id": resolved_thread,
        "langfuse_tags": [TAG_ROOT, f"technique:{technique}"],
    }
    if resolved_user:
        metadata["langfuse_user_id"] = resolved_user

    return {
        "callbacks": [handler],
        "metadata": metadata,
        "run_name": f"{TAG_ROOT}/{technique}",
    }


def flush() -> None:
    """Flush buffered spans on shutdown so short-lived runs are not lost."""
    if not enabled() or not installed():
        return
    try:
        import langfuse

        client = langfuse.get_client()
        client.flush()
    except Exception as exc:  # noqa: BLE001 - never fail shutdown
        logger.debug("Langfuse flush bỏ qua: %s", exc)


__all__ = [
    "current_technique",
    "current_user",
    "enabled",
    "flush",
    "host",
    "installed",
    "reset_context",
    "reset_handler",
    "set_context",
    "status",
    "tracing_config",
]
