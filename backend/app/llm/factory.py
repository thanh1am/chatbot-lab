"""Provider factory: the single seam between the graphs and any LLM backend.

Supported:
  * mock    - deterministic offline model (default when nothing is configured)
  * openai  - OpenAI itself, or any OpenAI-compatible gateway via LLM_URL
  * groq    - Groq's OpenAI-compatible endpoint
  * ollama  - local Ollama server
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Sequence

from langchain_core.language_models.chat_models import BaseChatModel

from app.config import settings
from app.llm.base import MockChatModel


class ProviderError(RuntimeError):
    """Raised when a provider is selected but cannot be constructed."""


def _chat_openai() -> BaseChatModel:
    if not settings.api_key:
        raise ProviderError(
            f"LLM_PROVIDER={settings.provider} nhưng chưa có API key. "
            "Đặt LLM_API_KEY (hoặc OPENAI_API_KEY/GROQ_API_KEY) trong .env, "
            "hoặc dùng LLM_PROVIDER=mock."
        )
    try:
        from langchain_openai import ChatOpenAI
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ProviderError(
            "Cần cài client OpenAI-compatible: pip install -r requirements.txt"
        ) from exc

    kwargs: dict[str, Any] = {
        "model": settings.model,
        "temperature": settings.temperature,
        "max_tokens": settings.max_tokens,
        "api_key": settings.api_key,
        "timeout": settings.timeout,
        "max_retries": 1,
    }
    if settings.base_url:
        kwargs["base_url"] = settings.base_url
    return ChatOpenAI(**kwargs)


def _chat_ollama() -> BaseChatModel:
    try:
        from langchain_ollama import ChatOllama
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ProviderError(
            "Cần cài provider Ollama: pip install -r requirements-providers.txt"
        ) from exc
    return ChatOllama(
        model=settings.model,
        base_url=settings.base_url or "http://localhost:11434",
        temperature=settings.temperature,
        num_predict=settings.max_tokens,
    )


@lru_cache(maxsize=1)
def _base_model() -> BaseChatModel:
    provider = settings.provider
    if provider == "mock":
        return MockChatModel(temperature=settings.temperature, max_tokens=settings.max_tokens)
    if provider in ("openai", "groq"):
        return _chat_openai()
    if provider == "ollama":
        return _chat_ollama()
    raise ProviderError(f"Provider không hỗ trợ: {provider}")


def get_model(tools: Sequence[Any] | None = None) -> BaseChatModel:
    """Return the configured model, optionally with tools bound."""
    model = _base_model()
    if tools:
        return model.bind_tools(list(tools))
    return model


def reset_model_cache() -> None:
    """Drop the cached client (used by tests that swap providers)."""
    _base_model.cache_clear()


def describe_provider() -> dict[str, Any]:
    info = settings.describe()
    info["tools"] = None
    return info
