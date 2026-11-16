"""Long-term memory: durable per-user facts kept outside the graph state.

Short-term memory lives in the LangGraph checkpointer (thread state). This
store is the complementary half: facts that must survive across threads and
across process restarts.
"""

from __future__ import annotations

import json
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.config import settings

MAX_FACTS = 40


class LongTermStore:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path or (settings.data_dir / "memory.json")
        # Re-entrant: update() re-reads the profile via get() while holding it.
        self._lock = threading.RLock()
        self._data: dict[str, dict[str, Any]] = {}
        self._load()

    # ---------------------------------------------------------------- storage
    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            self._data = json.loads(self.path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            self._data = {}

    def _save(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._data, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    # ------------------------------------------------------------------- api
    def get(self, user_id: str) -> dict[str, Any]:
        with self._lock:
            profile = self._data.get(user_id, {})
            return {
                "user_id": user_id,
                "facts": dict(profile.get("facts", {})),
                "notes": list(profile.get("notes", [])),
                "updated_at": profile.get("updated_at"),
            }

    def update(self, user_id: str, facts: dict[str, Any] | None = None, notes: list[str] | None = None) -> dict[str, Any]:
        with self._lock:
            profile = self._data.setdefault(user_id, {"facts": {}, "notes": []})
            if facts:
                profile["facts"].update({k: v for k, v in facts.items() if v not in (None, "")})
                if len(profile["facts"]) > MAX_FACTS:
                    profile["facts"] = dict(list(profile["facts"].items())[-MAX_FACTS:])
            if notes:
                merged = profile.setdefault("notes", [])
                for note in notes:
                    if note and note not in merged:
                        merged.append(note)
                profile["notes"] = merged[-MAX_FACTS:]
            profile["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            self._save()
            return self.get(user_id)

    def clear(self, user_id: str) -> None:
        with self._lock:
            self._data.pop(user_id, None)
            self._save()

    def as_prompt(self, user_id: str) -> str:
        profile = self.get(user_id)
        lines: list[str] = []
        for key, value in profile["facts"].items():
            lines.append(f"- {key}: {value}")
        for note in profile["notes"]:
            lines.append(f"- note: {note}")
        if not lines:
            return ""
        return "Known facts about the user (long-term memory):\n" + "\n".join(lines)

    # ------------------------------------------------------------- extraction
    NAME_PATTERNS = (
        r"(?:tên (?:tôi|mình|em) là|tôi tên là|my name is|i am called)\s+([A-ZÀ-Ỹ][\w'’\-]*(?:\s+[A-ZÀ-Ỹ][\w'’\-]*){0,3})",
        r"(?:gọi (?:tôi|mình) là|call me)\s+([A-ZÀ-Ỹ][\w'’\-]*(?:\s+[A-ZÀ-Ỹ][\w'’\-]*){0,3})",
    )
    PREFERENCE_PATTERNS = (
        r"(?:tôi|mình) (?:thích|ưa|muốn)\s+([^.,;!?\n]{2,60})",
        r"i (?:like|prefer|want)\s+([^.,;!?\n]{2,60})",
    )
    ROLE_PATTERNS = (
        r"(?:tôi là|mình là|i am (?:a|an))\s+([^.,;!?\n]{2,50})",
    )

    def extract(self, text: str) -> dict[str, Any]:
        facts: dict[str, Any] = {}
        for pattern in self.NAME_PATTERNS:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                facts["name"] = match.group(1).strip()
                break
        for pattern in self.ROLE_PATTERNS:
            match = re.search(pattern, text, re.IGNORECASE)
            if match and "name" not in facts:
                facts["role"] = match.group(1).strip()
                break
        prefs = []
        for pattern in self.PREFERENCE_PATTERNS:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                value = match.group(1).strip()
                if value and value.lower() not in {p.lower() for p in prefs}:
                    prefs.append(value)
        if prefs:
            facts["preferences"] = "; ".join(prefs[:3])
        return facts

    def remember_from_message(self, user_id: str, text: str) -> dict[str, Any]:
        facts = self.extract(text)
        if not facts:
            return self.get(user_id)
        return self.update(user_id, facts=facts)


store = LongTermStore()
