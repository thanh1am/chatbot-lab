"""Small text utilities: language sniffing, tokenisation, JSON recovery."""

from __future__ import annotations

import json
import re
from typing import Any, Iterable

VIETNAMESE_CHARS = set(
    "ăâđêôơư"
    "àáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ"
)

_WORD_RE = re.compile(r"[\w]+", re.UNICODE)


def detect_lang(text: str) -> str:
    """Crude vi/en detection: Vietnamese diacritics or common particles."""
    lowered = text.lower()
    if any(ch in VIETNAMESE_CHARS for ch in lowered):
        return "vi"
    if any(w in lowered.split() for w in ("la", "cua", "va", "khong", "toi", "ban", "nhu")):
        return "vi"
    return "en"


def words(text: str) -> list[str]:
    return [w.lower() for w in _WORD_RE.findall(text)]


def message_text(message: Any) -> str:
    """Normalise a LangChain message (or anything) into plain text."""
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and isinstance(block.get("text"), str):
                parts.append(block["text"])
        return "".join(parts).strip()
    return str(content).strip()


def split_tokens(text: str, group: int = 4) -> list[str]:
    """Split into word groups so the SSE stream stays readable but cheap."""
    pieces = re.findall(r"\S+\s*", text)
    if not pieces:
        return []
    out: list[str] = []
    for i in range(0, len(pieces), group):
        out.append("".join(pieces[i : i + group]))
    return out


def first_sentences(text: str, count: int = 2, limit: int = 320) -> str:
    text = " ".join(text.split())
    parts = re.split(r"(?<=[.!?])\s+", text)
    joined = " ".join(parts[:count]).strip()
    return joined[:limit]


def extract_json(text: str) -> dict[str, Any] | None:
    """Pull the first balanced JSON object out of a model response."""
    if not text:
        return None
    cleaned = re.sub(r"```(?:json)?", "", text).strip()
    start = cleaned.find("{")
    while start != -1:
        depth = 0
        in_string = False
        escaped = False
        for idx in range(start, len(cleaned)):
            ch = cleaned[idx]
            if in_string:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_string = False
                continue
            if ch == '"':
                in_string = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        parsed = json.loads(cleaned[start : idx + 1])
                        if isinstance(parsed, dict):
                            return parsed
                    except json.JSONDecodeError:
                        break
        start = cleaned.find("{", start + 1)
    return None


def truncate(text: str, limit: int = 160) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def bullets(items: Iterable[str]) -> str:
    return "\n".join(f"- {item}" for item in items if item)
