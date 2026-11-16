"""Technique 1 — baseline streaming chat with short-term memory.

This is the reference graph: one node, one model call, a checkpointer so the
conversation survives across requests. Every other technique in the repo is a
variation you can diff against this file.
"""

from __future__ import annotations

from langchain_core.runnables import RunnableConfig

from typing import Any

from langchain_core.messages import AIMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph

from app.core.events import Emitter, emit
from app.core.text import message_text
from app.graphs.common import make_config
from app.llm.factory import get_model
from app.llm.stream import stream_text

SYSTEM = (
    "Bạn là trợ lý kỹ thuật của một lab về LLM agents. "
    "Trả lời ngắn gọn, cụ thể, ưu tiên ví dụ. Nếu không chắc, nói rõ là không chắc. "
    "Giữ câu trả lời dưới 180 từ."
)


async def chat_node(state: MessagesState, config: RunnableConfig) -> dict[str, Any]:
    await emit(config, "step", node="chat", status="running", detail="gọi model")
    model = get_model()
    messages = [SystemMessage(SYSTEM), *state["messages"]]
    text = await stream_text(model, messages, config, node="chat")
    await emit(config, "step", node="chat", status="done")
    return {"messages": [AIMessage(text)]}


_builder = StateGraph(MessagesState)
_builder.add_node("chat", chat_node)
_builder.add_edge(START, "chat")
_builder.add_edge("chat", END)
graph = _builder.compile(checkpointer=InMemorySaver())


async def run(emitter: Emitter, thread_id: str, message: str, **params: Any) -> dict[str, Any]:
    from langchain_core.messages import HumanMessage

    config = make_config(thread_id, emitter)
    result = await graph.ainvoke({"messages": [HumanMessage(message)]}, config)
    text = message_text(result["messages"][-1])
    turns = sum(1 for m in result["messages"] if m.type == "human")
    return {"text": text, "meta": {"turns": turns, "checkpointed": True}}
