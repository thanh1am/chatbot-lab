"""Technique 10 — human in the loop.

A sensitive tool call pauses the graph with `interrupt()`. The state is
checkpointed, so a later `Command(resume=...)` continues in the same node
without re-running the previous steps.
"""

from __future__ import annotations

from langchain_core.runnables import RunnableConfig

from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.types import Command, interrupt

from app.core.events import Emitter, emit
from app.core.text import message_text
from app.graphs.common import make_config
from app.llm.factory import get_model
from app.llm.stream import stream_text
from app.tools import SENSITIVE_TOOLS, TOOL_MAP

SYSTEM = (
    "Bạn là trợ lý soạn thảo email. Khi người dùng yêu cầu gửi email, hãy gọi công cụ send_email "
    "với người nhận, tiêu đề và nội dung hợp lý. Không tự bịa địa chỉ nếu người dùng đã nêu. "
    "Sau khi công cụ chạy, xác nhận ngắn gọn bằng tiếng Việt."
)


class HitlState(MessagesState, total=False):
    decision: str
    interrupt_payload: dict[str, Any]


async def assistant_node(state: HitlState, config: RunnableConfig) -> dict[str, Any]:
    model = get_model(tools=SENSITIVE_TOOLS)
    response = await model.ainvoke([SystemMessage(SYSTEM), *state["messages"]])
    calls = getattr(response, "tool_calls", None) or []
    if calls:
        call = calls[0]
        await emit(
            config,
            "step",
            node="assistant",
            status="running",
            detail=f"đề xuất gọi {call['name']} — cần con người duyệt",
        )
        return {"messages": [response]}
    text = message_text(response)
    await emit(config, "step", node="assistant", status="running", detail="trả lời trực tiếp")
    return {"messages": [AIMessage(text)]}


async def approval_node(state: HitlState, config: RunnableConfig) -> dict[str, Any]:
    last = state["messages"][-1]
    call = (getattr(last, "tool_calls", None) or [{}])[0]
    name = call.get("name", "unknown")
    args = call.get("args") or {}

    payload = {
        "tool": name,
        "args": args,
        "prompt": f"Agent muốn chạy công cụ `{name}`. Đây là hành động không thể hoàn tác — duyệt?",
    }
    await emit(config, "step", node="approval", status="running", detail="chờ phê duyệt của người dùng")

    decision = interrupt(payload)
    approved = bool(decision.get("approved")) if isinstance(decision, dict) else bool(decision)

    if not approved:
        await emit(config, "step", node="approval", status="done", detail="bị từ chối")
        return {
            "messages": [
                ToolMessage(
                    content="Người dùng đã từ chối chạy công cụ. Không có email nào được gửi.",
                    tool_call_id=call.get("id", name),
                    name=name,
                )
            ],
            "decision": "rejected",
        }

    tool = TOOL_MAP.get(name)
    try:
        result = await tool.ainvoke(args) if tool else f"Công cụ không tồn tại: {name}"
    except Exception as exc:  # noqa: BLE001 - surfaced through the UI
        result = f"Lỗi khi chạy {name}: {exc}"
    await emit(config, "step", node="approval", status="done", detail="đã duyệt, công cụ đã chạy")
    await emit(config, "tool", name=name, args=args, result=str(result)[:600], status="done")
    return {
        "messages": [
            ToolMessage(content=str(result), tool_call_id=call.get("id", name), name=name)
        ],
        "decision": "approved",
    }


async def summarise_node(state: HitlState, config: RunnableConfig) -> dict[str, Any]:
    await emit(config, "step", node="summarise", status="running", detail="xác nhận kết quả")
    model = get_model()
    text = await stream_text(
        model,
        [SystemMessage("Tóm tắt kết quả hành động vừa thực hiện trong 1-2 câu tiếng Việt."), *state["messages"]],
        config,
        node="summarise",
    )
    await emit(config, "step", node="summarise", status="done")
    return {"messages": [AIMessage(text)]}


def _route(state: HitlState) -> str:
    last = state["messages"][-1]
    if getattr(last, "tool_calls", None):
        return "approval"
    return END


_builder = StateGraph(HitlState)
_builder.add_node("assistant", assistant_node)
_builder.add_node("approval", approval_node)
_builder.add_node("summarise", summarise_node)
_builder.add_edge(START, "assistant")
_builder.add_conditional_edges("assistant", _route, ["approval", END])
_builder.add_edge("approval", "summarise")
_builder.add_edge("summarise", END)
graph = _builder.compile(checkpointer=InMemorySaver())


async def run(emitter: Emitter, thread_id: str, message: str, **params: Any) -> dict[str, Any]:
    config = make_config(thread_id, emitter)
    result = await graph.ainvoke({"messages": [HumanMessage(message)]}, config)

    interrupts = result.get("__interrupt__") or []
    if interrupts:
        value = getattr(interrupts[0], "value", {}) or {}
        return {
            "text": "",
            "paused": True,
            "interrupt": {
                "tool": value.get("tool"),
                "args": value.get("args"),
                "prompt": value.get("prompt", "Cần phê duyệt để tiếp tục."),
            },
            "meta": {"waiting_for": "human_approval"},
        }

    text = message_text(result["messages"][-1])
    return {
        "text": text,
        "meta": {"decision": result.get("decision", "no_action"), "tool_calls": len(result["messages"])},
    }


async def resume(emitter: Emitter, thread_id: str, approved: bool, **params: Any) -> dict[str, Any]:
    config = make_config(thread_id, emitter)
    result = await graph.ainvoke(Command(resume={"approved": approved}), config)
    text = message_text(result["messages"][-1])
    return {
        "text": text,
        "meta": {"decision": result.get("decision"), "approved": approved},
    }
