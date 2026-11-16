"""Shared request/run types."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class RunContext:
    thread_id: str
    user_id: str = "demo-user"
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class RunResult:
    text: str
    meta: dict[str, Any] = field(default_factory=dict)
    paused: bool = False
    interrupt: dict[str, Any] | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "meta": self.meta,
            "paused": self.paused,
            "interrupt": self.interrupt,
        }
