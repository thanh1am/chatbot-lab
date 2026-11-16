"""Tool registry used by the tool-calling and human-in-the-loop graphs."""

from __future__ import annotations

from langchain_core.tools import BaseTool

from app.tools.calculator import calculator
from app.tools.database import run_sql
from app.tools.email import send_email
from app.tools.search import search_web
from app.tools.weather import get_weather

SAFE_TOOLS: list[BaseTool] = [calculator, search_web, run_sql, get_weather]
SENSITIVE_TOOLS: list[BaseTool] = [send_email]

ALL_TOOLS: list[BaseTool] = [*SAFE_TOOLS, *SENSITIVE_TOOLS]
TOOL_MAP: dict[str, BaseTool] = {tool.name: tool for tool in ALL_TOOLS}

__all__ = ["ALL_TOOLS", "SAFE_TOOLS", "SENSITIVE_TOOLS", "TOOL_MAP"]
