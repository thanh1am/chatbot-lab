"""Technique 9 — supervisor multi-agent.

A supervisor node decides who works next, three specialists do the work, and
the loop ends when the supervisor returns FINISH. The decision is validated
against an allow-list, with a deterministic fallback, so a hallucinated route
can never break the run.
"""

from __future__ import annotations

import re
from typing import Any, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph

from app.core.events import Emitter, emit
from app.core.text import message_text, truncate
from app.graphs.common import make_config
from app.llm.factory import get_model
from app.llm.stream import emit_tokens, invoke

MAX_WRITER_PASSES = 2
MAX_DECISIONS = 9
ALLOWED = ("researcher", "writer", "critic", "FINISH")

AGENT_PROMPTS = {
    "researcher": (
        "[AGENT:researcher] Thu thập 3-4 ghi chú kỹ thuật liên quan tới yêu cầu. "
        "Mỗi ghi chú một dòng, không viết đoạn văn."
    ),
    "writer": (
        "[AGENT:writer] Viết câu trả lời hoàn chỉnh (dưới 150 từ) dựa trên nghiên cứu. "
        "Nếu có góp ý của critic, phải sửa đúng các điểm đó."
    ),
    "critic": (
        "[AGENT:critic] Chấm bản nháp trên thang 10. Nêu tối đa 2 điểm cần sửa. "
        "Kết thúc bằng 'PASS' nếu đạt từ 8 điểm trở lên."
    ),
}


class SupState(TypedDict, total=False):
    question: str
    research: str
    draft: str
    critique: str
    iterations: int
    decisions: int
    route: str


def _fallback_route(state: SupState) -> str:
    if not state.get("research"):
        return "researcher"
    if not state.get("draft"):
        return "writer"
    if not state.get("critique"):
        return "critic"
    if state.get("iterations", 0) < MAX_WRITER_PASSES:
        return "writer"
    return "FINISH"


def _router_prompt(state: SupState) -> str:
    counts = {
        "research": "yes" if state.get("research") else "no",
        "draft": "yes" if state.get("draft") else "no",
        "critique": "yes" if state.get("critique") else "no",
        "iterations": str(state.get("iterations", 0)),
    }
    return (
        f"[ROUTER] research={counts['research']} draft={counts['draft']} "
        f"critique={counts['critique']} iterations={counts['iterations']} "
        "candidates=researcher,writer,critic,FINISH"
    )


async def supervisor_node(state: SupState, config: RunnableConfig) -> dict[str, Any]:
    await emit(config, "step", node="supervisor", status="running", detail="chọn bước tiếp theo")
    decisions = state.get("decisions", 0) + 1

    if decisions > MAX_DECISIONS:
        await emit(config, "step", node="supervisor", status="done", detail="next=FINISH (hard stop)", route="FINISH")
        return {"route": "FINISH", "decisions": decisions}

    model = get_model()
    suggestion = await invoke(
        model,
        [
            SystemMessage(
                "[ROUTER] Bạn là supervisor điều phối 3 agent. Áp dụng đúng thứ tự quy tắc sau, "
                "dừng ở quy tắc đầu tiên khớp:\n"
                "1. Chưa có research → researcher\n"
                "2. Có research, chưa có draft → writer\n"
                "3. Có draft, chưa có critique → critic\n"
                "4. Có critique và iterations < 2 → writer\n"
                "5. Còn lại → FINISH\n"
                "Chỉ trả về đúng một từ: researcher, writer, critic hoặc FINISH. Không giải thích."
            ),
            HumanMessage(_router_prompt(state)),
        ],
    )
    raw = message_text(suggestion).strip()
    route = next(
        (name for name in ALLOWED if re.search(rf"\b{name}\b", raw, re.IGNORECASE)),
        "",
    )
    source = "model"

    # Hard prerequisites: a route that cannot legally run yet is a fallback.
    prerequisites = {
        "researcher": not state.get("research"),
        "writer": bool(state.get("research"))
        and (not state.get("draft") or bool(state.get("critique"))),
        "critic": bool(state.get("draft")) and not state.get("critique"),
        "FINISH": bool(state.get("draft")) and bool(state.get("critique")),
    }
    if route not in ALLOWED or not prerequisites.get(route, False):
        route, source = _fallback_route(state), "fallback"
    if route == "writer" and state.get("iterations", 0) >= MAX_WRITER_PASSES and state.get("critique"):
        route, source = "FINISH", "guard"

    await emit(
        config,
        "step",
        node="supervisor",
        status="done",
        detail=f"next={route} ({source})",
        route=route,
    )
    return {"route": route, "decisions": decisions}


async def researcher_node(state: SupState, config: RunnableConfig) -> dict[str, Any]:
    await emit(config, "step", node="researcher", status="running", detail="thu thập ghi chú")
    model = get_model()
    answer = await invoke(
        model,
        [
            SystemMessage(AGENT_PROMPTS["researcher"]),
            HumanMessage(state["question"]),
        ],
    )
    text = message_text(answer)
    await emit(config, "step", node="researcher", status="done", detail=truncate(text, 110))
    return {"research": text}


async def writer_node(state: SupState, config: RunnableConfig) -> dict[str, Any]:
    iteration = state.get("iterations", 0) + 1
    await emit(config, "step", node="writer", status="running", detail=f"bản nháp vòng {iteration}")
    model = get_model()
    payload = (
        f"Yêu cầu: {state['question']}\n\nNghiên cứu:\n{state.get('research', '')}\n\n"
        f"Góp ý trước đó:\n{state.get('critique') or '(chưa có)'}\n\n"
        f"[ITERATION:{iteration}]"
    )
    answer = await invoke(model, [SystemMessage(AGENT_PROMPTS["writer"]), HumanMessage(payload)])
    draft = message_text(answer)
    await emit(config, "step", node="writer", status="done", detail=f"{len(draft)} ký tự")
    return {"draft": draft, "iterations": iteration, "critique": ""}


async def critic_node(state: SupState, config: RunnableConfig) -> dict[str, Any]:
    await emit(config, "step", node="critic", status="running", detail="chấm bản nháp")
    model = get_model()
    payload = f"Yêu cầu: {state['question']}\n\nBản nháp:\n{state.get('draft', '')}\n\n[ITERATION:{state.get('iterations', 1)}]"
    answer = await invoke(model, [SystemMessage(AGENT_PROMPTS["critic"]), HumanMessage(payload)])
    critique = message_text(answer)
    await emit(config, "step", node="critic", status="done", detail=truncate(critique, 110))
    return {"critique": critique}


_builder = StateGraph(SupState)
_builder.add_node("supervisor", supervisor_node)
_builder.add_node("researcher", researcher_node)
_builder.add_node("writer", writer_node)
_builder.add_node("critic", critic_node)
_builder.add_edge(START, "supervisor")
_builder.add_conditional_edges(
    "supervisor",
    lambda state: state["route"],
    {"researcher": "researcher", "writer": "writer", "critic": "critic", "FINISH": END},
)
_builder.add_edge("researcher", "supervisor")
_builder.add_edge("writer", "supervisor")
_builder.add_edge("critic", "supervisor")
graph = _builder.compile()


async def run(emitter: Emitter, thread_id: str, message: str, **params: Any) -> dict[str, Any]:
    config = make_config(thread_id, emitter)
    result = await graph.ainvoke({"question": message, "iterations": 0, "decisions": 0}, config)
    draft = result.get("draft", "")
    await emit_tokens(draft, config, node="final")
    return {
        "text": draft,
        "meta": {
            "writer_passes": result.get("iterations", 0),
            "critique": truncate(result.get("critique", ""), 220),
            "research_notes": truncate(result.get("research", ""), 300),
        },
    }
