"""Technique 12 — structured output with validation and one repair retry.

The contract is a Pydantic model, not a polite request in the prompt. If the
first response does not validate, the validation error is fed back once; a
second failure is reported instead of being papered over.
"""

from __future__ import annotations

from langchain_core.runnables import RunnableConfig

import json
from typing import Any, Literal, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field, ValidationError

from app.core.events import Emitter, emit
from app.core.text import extract_json, message_text
from app.graphs.common import make_config
from app.llm.factory import get_model
from app.llm.stream import emit_tokens, invoke


class JobPosting(BaseModel):
    """Schema the model must satisfy."""

    title: str = Field(description="Job title")
    company: str | None = Field(default=None, description="Hiring company")
    seniority: Literal["intern", "junior", "mid", "senior", "lead"] | None = None
    skills: list[str] = Field(default_factory=list)
    salary_range: str | None = None
    summary: str = Field(description="One or two sentence summary")


SCHEMA_HINT = """{
  "title": "string",
  "company": "string|null",
  "seniority": "intern|junior|mid|senior|lead|null",
  "skills": ["string"],
  "salary_range": "string|null",
  "summary": "string"
}"""

SYSTEM = (
    "[JSON] Trích xuất thông tin tuyển dụng từ văn bản người dùng. "
    "Trả về DUY NHẤT một JSON object đúng schema, không markdown, không giải thích. "
    f"Schema: {SCHEMA_HINT}"
)


class StructuredState(TypedDict, total=False):
    text: str
    data: dict[str, Any]
    error: str
    attempts: int


async def extract_node(state: StructuredState, config: RunnableConfig) -> dict[str, Any]:
    model = get_model()
    attempts = state.get("attempts", 0)
    await emit(config, "step", node="extract", status="running", detail=f"lần {attempts + 1}")

    messages = [SystemMessage(SYSTEM), HumanMessage(state["text"])]
    if state.get("error"):
        messages.append(HumanMessage(f"Lần trước JSON không hợp lệ: {state['error']}. Sửa và trả lại JSON."))

    answer = await invoke(model, messages)
    raw = message_text(answer)
    data = extract_json(raw)

    if data is None:
        await emit(config, "step", node="extract", status="done", detail="không tìm thấy JSON")
        return {"error": "Không tìm thấy JSON object trong phản hồi.", "attempts": attempts + 1}

    try:
        validated = JobPosting.model_validate(data)
    except ValidationError as exc:
        brief = "; ".join(f"{err['loc'][0]}: {err['msg']}" for err in exc.errors()[:3])
        await emit(config, "step", node="extract", status="done", detail=f"schema lỗi: {brief}")
        return {"error": brief, "attempts": attempts + 1}

    payload = validated.model_dump()
    await emit(config, "structured", schema="JobPosting", value=payload)
    await emit(config, "step", node="extract", status="done", detail="JSON hợp lệ")
    return {"data": payload, "error": "", "attempts": attempts + 1}


def _route(state: StructuredState) -> str:
    if state.get("data"):
        return END
    if state.get("attempts", 0) >= 2:
        return END
    return "extract"


_builder = StateGraph(StructuredState)
_builder.add_node("extract", extract_node)
_builder.add_edge(START, "extract")
_builder.add_conditional_edges("extract", _route, ["extract", END])
graph = _builder.compile()


def _summary_text(data: dict[str, Any]) -> str:
    skills = ", ".join(data.get("skills") or []) or "không nêu"
    company = data.get("company") or "không rõ"
    seniority = data.get("seniority") or "không rõ"
    salary = data.get("salary_range") or "không nêu"
    return (
        f"**{data.get('title', 'Không rõ vị trí')}** — {company}\n"
        f"- Cấp bậc: {seniority}\n- Kỹ năng: {skills}\n- Lương: {salary}\n"
        f"- Tóm tắt: {data.get('summary', '')}"
    )


async def run(emitter: Emitter, thread_id: str, message: str, **params: Any) -> dict[str, Any]:
    config = make_config(thread_id, emitter)
    result = await graph.ainvoke({"text": message, "attempts": 0}, config)
    data = result.get("data")

    if not data:
        text = (
            "Không trích xuất được JSON hợp lệ sau 2 lần thử.\n"
            f"Lỗi cuối: {result.get('error', 'không rõ')}"
        )
        await emit_tokens(text, config, node="final")
        return {"text": text, "meta": {"valid": False, "attempts": result.get("attempts", 0)}}

    text = _summary_text(data)
    await emit_tokens(text, config, node="final")
    return {
        "text": text,
        "meta": {"valid": True, "attempts": result.get("attempts", 1), "schema": "JobPosting"},
    }


def dumps(data: dict[str, Any]) -> str:
    return json.dumps(data, ensure_ascii=False, indent=2)
