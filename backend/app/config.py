"""Runtime configuration.

Everything is driven by environment variables so the same code can run in
mock mode (no API key), against a hosted OpenAI/Groq endpoint, against a local
Ollama server, or against any OpenAI-compatible gateway via `LLM_URL`.

A `.env` file next to `backend/` (or at the repo root) is loaded automatically;
real environment variables always win over `.env` values.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent


def _load_dotenv() -> None:
    """Minimal .env loader so the app has no python-dotenv dependency."""
    for candidate in (BACKEND_DIR / ".env", BACKEND_DIR.parent / ".env"):
        if not candidate.exists():
            continue
        try:
            lines = candidate.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for raw in lines:
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[len("export ") :]
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key:
                os.environ.setdefault(key, value)
        return


_load_dotenv()

DATA_DIR = Path(os.getenv("LAB_DATA_DIR") or (BACKEND_DIR / "data"))

DEFAULT_MODELS = {
    "mock": "mock-1",
    "openai": "gpt-4o-mini",
    "groq": "llama-3.3-70b-versatile",
    "ollama": "llama3.1",
}

DEFAULT_BASE_URLS = {
    "groq": "https://api.groq.com/openai/v1",
    "ollama": "http://localhost:11434",
}

PROVIDER_ALIASES = {
    "openai-compatible": "openai",
    "openai_compatible": "openai",
    "vllm": "openai",
    "gateway": "openai",
    "local": "openai",
}


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    provider: str
    model: str
    api_key: str
    base_url: str
    temperature: float
    max_tokens: int
    timeout: float
    data_dir: Path
    cors_origins: tuple[str, ...] = ("http://localhost:5173", "http://127.0.0.1:5173")

    @property
    def is_mock(self) -> bool:
        return self.provider == "mock"

    @property
    def is_openai_compatible(self) -> bool:
        return self.provider in ("openai", "groq", "openai_compatible")

    def describe(self) -> dict[str, object]:
        return {
            "provider": self.provider,
            "model": self.model,
            "base_url": self.base_url,
            "mock": self.is_mock,
            "has_api_key": bool(self.api_key),
        }


def load_settings() -> Settings:
    provider = (os.getenv("LLM_PROVIDER") or "").strip().lower()
    provider = PROVIDER_ALIASES.get(provider, provider)

    base_url = (
        os.getenv("LLM_URL")
        or os.getenv("LLM_BASE_URL")
        or os.getenv("OPENAI_BASE_URL")
        or DEFAULT_BASE_URLS.get(provider, "")
    )

    # No explicit provider: use a custom gateway when a URL is configured.
    if not provider:
        provider = "openai" if base_url else "mock"
    if provider not in DEFAULT_MODELS:
        provider = "mock"

    model = os.getenv("LLM_MODEL") or DEFAULT_MODELS[provider]
    api_key = (
        os.getenv("LLM_API_KEY")
        or (os.getenv("OPENAI_API_KEY") if provider == "openai" else "")
        or (os.getenv("GROQ_API_KEY") if provider == "groq" else "")
        or ""
    )

    origins = tuple(
        origin.strip()
        for origin in (
            os.getenv("LAB_CORS_ORIGINS") or "http://localhost:5173,http://127.0.0.1:5173"
        ).split(",")
        if origin.strip()
    )

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    return Settings(
        provider=provider,
        model=model,
        api_key=api_key,
        base_url=base_url,
        temperature=_env_float("LLM_TEMPERATURE", 0.2),
        max_tokens=_env_int("LLM_MAX_TOKENS", 900),
        timeout=_env_float("LLM_TIMEOUT", 180.0),
        data_dir=DATA_DIR,
        cors_origins=origins,
    )


settings = load_settings()
