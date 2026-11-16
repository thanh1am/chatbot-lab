"""Trivial deterministic weather tool (no network, same answer every run)."""

from __future__ import annotations

import hashlib

from langchain_core.tools import tool

CONDITIONS = ["nắng nhẹ", "nhiều mây", "mưa rào", "âm u", "hanh khô"]


@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city.

    Args:
        city: City name, for example "Hanoi" or "Đà Nẵng".
    """
    digest = int(hashlib.sha256(city.lower().encode()).hexdigest(), 16)
    temperature = 20 + digest % 15
    condition = CONDITIONS[digest % len(CONDITIONS)]
    return f"{city}: {temperature}°C, {condition}, độ ẩm {55 + digest % 30}%"
