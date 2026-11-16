"""Technique 8 — two-layer memory.

Short-term: the checkpointer keeps the full message list per thread.
Long-term:  facts extracted after each turn are stored per user and injected
            into the system prompt on later turns (even in a new thread).
"""

from __future__ import annotations

from langchain_core.runnables import RunnableConfig

from typing import Any, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph

from app.core.events import Emitter, emit
from app.core.memory import store
from app.core.text import message_text, truncate
from app.graphs.common import make_config
from app.llm.factory import get_model
from app.llm.stream import stream_text

BASE_SYSTEM = (
    "Bạn là trợ lý cá nhân. Trả lời tiếng Việt, ngắn gọn. "
    "Nếu có thông tin người dùng trong phần memory, hãy dùng nó một cách tự nhiên, không nhắc lại máy móc."
)


class MemoryState(MessagesState, total=False):
    profile: str


async def load_profile_node(state: MemoryState, config: RunnableConfig) -> dict[str, Any]:
    user_id = (config.get("configurable") or {}).get("user_id", "demo-user")
    profile = store.get(user_id)
    await emit(config, "step", node="load-memory", status="running", detail=f"{len(profile['facts'])} fact")
    await emit(config, "profile", user_id=user_id, facts=profile["facts"])
    await emit(config, "step", node="load-memory", status="done")
    return {"profile": store.as_prompt(user_id)}


async def chat_node(state: MemoryState, config: RunnableConfig) -> dict[str, Any]:
    await emit(config, "step", node="chat", status="running", detail="gọi model kèm memory")
    system = BASE_SYSTEM
    if state.get("profile"):
        system = f"{system}\n\n{state['profile']}"
    model = get_model()
    text = await stream_text(
        model,
        [SystemMessage(system), *state["messages"]],
        config,
        node="chat",
    )
    await emit(config, "step", node="chat", status="done")
    return {"messages": [AIMessage(text)]}


async def remember_node(state: MemoryState, config: RunnableConfig) -> dict[str, Any]:
    user_id = (config.get("configurable") or {}).get("user_id", "demo-user")
    human = next((m for m in reversed(state["messages"]) if isinstance(m, HumanMessage)), None)
    if human is None:
        return {}
    extracted = store.extract(message_text(human))
    if extracted:
        profile = store.update(user_id, facts=extracted)
        await emit(config, "step", node="save-memory", status="done", detail=", ".join(extracted.keys()))
        await emit(config, "profile", user_id=user_id, facts=profile["facts"])
    else:
        await emit(config, "step", node="save-memory", status="skipped", detail="không có fact mới")
    return {}


_builder = StateGraph(MemoryState)
_builder.add_node("load-memory", load_profile_node)
_builder.add_node("chat", chat_node)
_builder.add_node("save-memory", remember_node)
_builder.add_edge(START, "load-memory")
_builder.add_edge("load-memory", "chat")
_builder.add_edge("chat", "save-memory")
_builder.add_edge("save-memory", END)
graph = _builder.compile(checkpointer=InMemorySaver())


async def run(
    emitter: Emitter,
    thread_id: str,
    message: str,
    user_id: str = "demo-user",
    **params: Any,
) -> dict[str, Any]:
    config = make_config(thread_id, emitter, user_id=user_id)
    result = await graph.ainvoke({"messages": [HumanMessage(message)]}, config)
    text = message_text(result["messages"][-1])
    profile = store.get(user_id)
    return {
        "text": text,
        "meta": {
            "long_term_facts": profile["facts"],
            "short_term_turns": sum(1 for m in result["messages"] if m.type == "human"),
            "profile_summary": truncate(str(profile["facts"]), 200),
        },
    }
