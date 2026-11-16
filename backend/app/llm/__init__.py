"""LLM layer: provider factory, mock model and streaming helpers."""

from app.llm.factory import ProviderError, describe_provider, get_model

__all__ = ["ProviderError", "describe_provider", "get_model"]
