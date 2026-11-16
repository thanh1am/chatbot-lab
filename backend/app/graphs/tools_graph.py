"""Technique 6 — tool calling with a bounded ReAct-style loop.

assistant --(tool_calls)--> tools --> assistant --> ... --> END
The loop is capped by MAX_ITERATIONS so a model cannot spin forever, and every
call is emitted as a `tool` event so the UI can show arguments and results.
"""

from __future__ import annotations

from langchain_core.runnables import RunnableConfig

from typing import Any, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, MessagesState, StateGraph

from app.core.events import Emitter, emit
from app.core.text import message_text
from app.graphs.common import make_config
from app.llm.factory import get_model
from app.llm.stream import emit_tokens
from app.tools import SAFE_TOOLS, TOOL_MAP

MAX_ITERATIONS = 4

TOOL_SYSTEM = (
    "Bạn có các công cụ: calculator (số học chính xác), search_web (tra cứu offline về LLM agents), "
    "run_sql (truy vấn read-only bảng employees), get_weather (thời tiết). "
    "Khi câu hỏi cần số liệu chính xác hoặc dữ liệu thật, hãy gọi công cụ thay vì đoán. "
    "Không gọi công cụ khi không cần. Trả lời tiếng Việt, dưới 150 từ."
)


class ToolState(MessagesState, total=False):
    iterations: int


async def assistant_node(state: ToolState, config: RunnableConfig) -> dict[str, Any]:
    model = get_model(tools=SAFE_TOOLS)
    response = await model.ainvoke([SystemMessage(TOOL_SYSTEM), *state["messages"]])
    calls = getattr(response, "tool_calls", None) or []
    iterations = state.get("iterations", 0)

    if calls:
        names = ", ".join(call["name"] for call in calls)
        await emit(
            config,
            "step",
            node="assistant",
            status="running",
            detail=f"quyết định gọi: {names} (vòng {iterations + 1})",
        )
        return {"messages": [response], "iterations": iterations + 1}

    text = message_text(response)
    await emit(config, "step", node="assistant", status="running", detail="tổng hợp câu trả lời")
    await emit_tokens(text, config, node="assistant")
    await emit(config, "step", node="assistant", status="done")
    return {"messages": [AIMessage(text)], "iterations": iterations}


async def tools_node(state: ToolState, config: RunnableConfig) -> dict[str, Any]:
    last = state["messages"][-1]
    outputs: list[ToolMessage] = []
    for call in getattr(last, "tool_calls", []) or []:
        name = call["name"]
        args = call.get("args") or {}
        tool = TOOL_MAP.get(name)
        await emit(config, "tool", name=name, args=args, status="running")
        if tool is None:
            result = f"Công cụ không tồn tại: {name}"
        else:
            try:
                result = await tool.ainvoke(args)
            except Exception as exc:  # noqa: BLE001 - surfaced to the UI
                result = f"Lỗi khi chạy {name}: {exc}"
        result_text = str(result)
        await emit(config, "tool", name=name, args=args, result=result_text[:900], status="done")
        outputs.append(ToolMessage(content=result_text, tool_call_id=call.get("id", name), name=name))
    return {"messages": outputs}


def _route(state: ToolState) -> str:
    last = state["messages"][-1]
    calls = getattr(last, "tool_calls", None) or []
    if calls and state.get("iterations", 0) < MAX_ITERATIONS:
        return "tools"
    return END


_builder = StateGraph(ToolState)
_builder.add_node("assistant", assistant_node)
_builder.add_node("tools", tools_node)
_builder.add_edge(START, "assistant")
_builder.add_conditional_edges("assistant", _route, ["tools", END])
_builder.add_edge("tools", "assistant")
graph = _builder.compile()


async def run(emitter: Emitter, thread_id: str, message: str, **params: Any) -> dict[str, Any]:
    result = await graph.ainvoke(
        {"messages": [HumanMessage(message)], "iterations": 0},
        make_config(thread_id, emitter),
    )
    messages = result["messages"]
    text = message_text(messages[-1])
    tools_used = [m.name for m in messages if isinstance(m, ToolMessage)]
    return {
        "text": text,
        "meta": {"tools_used": tools_used, "iterations": result.get("iterations", 0)},
    }
