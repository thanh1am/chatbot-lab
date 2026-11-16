"""Technique 2-5 — the four workflow patterns, each as its own graph.

chaining      outline -> draft -> polish        (fixed sequence)
routing       classify -> one specialist branch  (conditional edge)
parallelisation  three analyses at once -> merge (fan-out, asyncio.gather)
orchestrator  plan -> workers -> synthesis       (orchestrator-worker)
"""

from __future__ import annotations

from langchain_core.runnables import RunnableConfig

import asyncio
import re
from typing import Any, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from app.core.events import Emitter, emit
from app.core.text import first_sentences, message_text, truncate
from app.graphs.common import make_config
from app.llm.factory import get_model
from app.llm.stream import invoke, stream_text
from app.llm.stream import emit_tokens

BASE_RULES = (
    "Viết bằng tiếng Việt, ngắn gọn, cụ thể. Không mở bài sáo rỗng. "
    "Mỗi đoạn một ý, tổng cộng dưới 200 từ."
)


# --------------------------------------------------------------- 1. chaining
class ChainState(TypedDict, total=False):
    topic: str
    outline: str
    draft: str
    final: str


async def outline_node(state: ChainState, config: RunnableConfig) -> dict[str, Any]:
    await emit(config, "step", node="outline", status="running", detail="lập dàn ý")
    model = get_model()
    answer = await invoke(
        model,
        [
            SystemMessage("[CHAIN:outline] " + BASE_RULES + " Chỉ trả về dàn ý 3-4 dòng, mỗi dòng một ý."),
            HumanMessage(state["topic"]),
        ],
    )
    outline = message_text(answer)
    await emit(config, "step", node="outline", status="done", detail=truncate(outline, 120))
    return {"outline": outline}


async def draft_node(state: ChainState, config: RunnableConfig) -> dict[str, Any]:
    await emit(config, "step", node="draft", status="running", detail="viết bản nháp từ dàn ý")
    model = get_model()
    answer = await invoke(
        model,
        [
            SystemMessage("[CHAIN:draft] " + BASE_RULES + " Viết bản nháp dựa trên dàn ý."),
            HumanMessage(f"Chủ đề: {state['topic']}\n\nDàn ý:\n{state['outline']}"),
        ],
    )
    draft = message_text(answer)
    await emit(config, "step", node="draft", status="done", detail=f"{len(draft)} ký tự")
    return {"draft": draft}


async def polish_node(state: ChainState, config: RunnableConfig) -> dict[str, Any]:
    await emit(config, "step", node="polish", status="running", detail="biên tập lần cuối")
    model = get_model()
    final = await stream_text(
        model,
        [
            SystemMessage("[CHAIN:polish] " + BASE_RULES + " Biên tập bản nháp: câu ngắn hơn, bỏ lặp, giữ đúng ý."),
            HumanMessage(state["draft"]),
        ],
        config,
        node="polish",
    )
    await emit(config, "step", node="polish", status="done")
    return {"final": final}


_chain = StateGraph(ChainState)
_chain.add_node("outline", outline_node)
_chain.add_node("draft", draft_node)
_chain.add_node("polish", polish_node)
_chain.add_edge(START, "outline")
_chain.add_edge("outline", "draft")
_chain.add_edge("draft", "polish")
_chain.add_edge("polish", END)
chain_graph = _chain.compile()


async def run_chain(emitter: Emitter, thread_id: str, message: str, **params: Any) -> dict[str, Any]:
    result = await chain_graph.ainvoke({"topic": message}, make_config(thread_id, emitter))
    return {
        "text": result["final"],
        "meta": {"steps": 3, "outline": truncate(result["outline"], 200)},
    }


# ---------------------------------------------------------------- 2. routing
ROUTES = ("technical", "product", "business")


class RouteState(TypedDict, total=False):
    question: str
    route: str
    answer: str


def _heuristic_route(question: str) -> str:
    lowered = question.lower()
    if any(k in lowered for k in ("chi phí", "doanh thu", "roi", "pricing", "giá", "khách hàng")):
        return "business"
    if any(k in lowered for k in ("ux", "người dùng", "tính năng", "feature", "roadmap", "sản phẩm")):
        return "product"
    return "technical"


async def classify_node(state: RouteState, config: RunnableConfig) -> dict[str, Any]:
    await emit(config, "step", node="classify", status="running", detail="phân loại câu hỏi")
    model = get_model()
    answer = await invoke(
        model,
        [
            SystemMessage(
                "Phân loại câu hỏi vào đúng một nhóm: technical, product, business. "
                "Chỉ trả về đúng một từ, không giải thích."
            ),
            HumanMessage(state["question"]),
        ],
    )
    raw = message_text(answer).lower()
    route = next((r for r in ROUTES if r in raw), "")
    if route not in ROUTES:
        route = _heuristic_route(state["question"])
    await emit(config, "step", node="classify", status="done", detail=f"route={route}", route=route)
    return {"route": route}


def _specialist(domain: str, instruction: str):
    async def node(state: RouteState, config: RunnableConfig) -> dict[str, Any]:
        await emit(config, "step", node=domain, status="running", detail="nhánh chuyên biệt")
        model = get_model()
        text = await stream_text(
            model,
            [
                SystemMessage(f"[SPECIALIST:{domain}] {instruction} " + BASE_RULES),
                HumanMessage(state["question"]),
            ],
            config,
            node=domain,
        )
        await emit(config, "step", node=domain, status="done")
        return {"answer": text}

    return node


_route = StateGraph(RouteState)
_route.add_node("classify", classify_node)
_route.add_node("technical", _specialist("technical", "Trả lời như một kỹ sư: đúng, có trade-off, có bước kiểm chứng."))
_route.add_node("product", _specialist("product", "Trả lời như một product manager: giá trị người dùng, phạm vi, thứ tự ưu tiên."))
_route.add_node("business", _specialist("business", "Trả lời như một nhà phân tích kinh doanh: chi phí, rủi ro, ROI."))
_route.add_edge(START, "classify")
_route.add_conditional_edges("classify", lambda state: state["route"], ["technical", "product", "business"])
for _branch in ROUTES:
    _route.add_edge(_branch, END)
route_graph = _route.compile()


async def run_routing(emitter: Emitter, thread_id: str, message: str, **params: Any) -> dict[str, Any]:
    result = await route_graph.ainvoke({"question": message}, make_config(thread_id, emitter))
    return {
        "text": result.get("answer", ""),
        "meta": {"route": result.get("route"), "branches": list(ROUTES)},
    }


# ---------------------------------------------------------- 3. parallelisation
class ParallelState(TypedDict, total=False):
    question: str
    risk: str
    opportunity: str
    next_step: str
    final: str


PARALLEL_PROMPTS = {
    "risk": "Nêu 2 rủi ro chính, mỗi rủi ro một câu.",
    "opportunity": "Nêu 2 cơ hội chính, mỗi cơ hội một câu.",
    "next": "Nêu 2 bước tiếp theo cụ thể, mỗi bước một câu.",
}


async def fan_out_node(state: ParallelState, config: RunnableConfig) -> dict[str, Any]:
    model = get_model()
    await emit(config, "step", node="fan-out", status="running", detail="chạy 3 nhánh song song")

    async def branch(name: str, prompt: str) -> tuple[str, str]:
        await emit(config, "step", node=name, status="running", detail="đang chạy")
        answer = await invoke(
            model,
            [
                SystemMessage(f"[PARALLEL:{name}] {prompt} " + BASE_RULES),
                HumanMessage(state["question"]),
            ],
        )
        text = message_text(answer)
        await emit(config, "step", node=name, status="done", detail=truncate(text, 100))
        return name, text

    results = await asyncio.gather(
        *(branch(name, prompt) for name, prompt in PARALLEL_PROMPTS.items())
    )
    payload = {name: text for name, text in results}
    await emit(config, "step", node="fan-out", status="done", detail="3/3 nhánh hoàn tất")
    return {
        "risk": payload.get("risk", ""),
        "opportunity": payload.get("opportunity", ""),
        "next_step": payload.get("next", ""),
    }


async def merge_node(state: ParallelState, config: RunnableConfig) -> dict[str, Any]:
    await emit(config, "step", node="merge", status="running", detail="tổng hợp 3 nhánh")
    model = get_model()
    blocks = "\n\n".join(
        f"## {label}\n{value}"
        for label, value in (
            ("Rủi ro", state.get("risk", "")),
            ("Cơ hội", state.get("opportunity", "")),
            ("Bước tiếp theo", state.get("next_step", "")),
        )
    )
    final = await stream_text(
        model,
        [
            SystemMessage("[SYNTH] Tổng hợp ba phần dưới thành một câu trả lời liền mạch, giữ nguyên ý."),
            HumanMessage(blocks),
        ],
        config,
        node="merge",
    )
    await emit(config, "step", node="merge", status="done")
    return {"final": final}


_parallel = StateGraph(ParallelState)
_parallel.add_node("fan-out", fan_out_node)
_parallel.add_node("merge", merge_node)
_parallel.add_edge(START, "fan-out")
_parallel.add_edge("fan-out", "merge")
_parallel.add_edge("merge", END)
parallel_graph = _parallel.compile()


async def run_parallel(emitter: Emitter, thread_id: str, message: str, **params: Any) -> dict[str, Any]:
    result = await parallel_graph.ainvoke({"question": message}, make_config(thread_id, emitter))
    return {
        "text": result["final"],
        "meta": {
            "branches": 3,
            "risk": truncate(result.get("risk", ""), 160),
            "opportunity": truncate(result.get("opportunity", ""), 160),
        },
    }


# ----------------------------------------------------------- 4. orchestrator
class OrchestratorState(TypedDict, total=False):
    question: str
    plan: list[str]
    results: list[str]
    final: str


def _parse_plan(text: str, fallback: str) -> list[str]:
    lines = []
    for line in text.splitlines():
        cleaned = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip()
        if len(cleaned) > 3:
            lines.append(cleaned)
    return lines[:3] if lines else [f"Phân tích yêu cầu: {fallback}"]


async def plan_node(state: OrchestratorState, config: RunnableConfig) -> dict[str, Any]:
    await emit(config, "step", node="orchestrator", status="running", detail="chia nhiệm vụ")
    model = get_model()
    answer = await invoke(
        model,
        [
            SystemMessage(
                "[ORCH:plan] Chia yêu cầu thành đúng 3 nhiệm vụ con độc lập. "
                "Mỗi nhiệm vụ một dòng, bắt đầu bằng '1.', '2.', '3.'. Không giải thích."
            ),
            HumanMessage(state["question"]),
        ],
    )
    plan = _parse_plan(message_text(answer), state["question"])
    await emit(config, "step", node="orchestrator", status="done", detail=f"{len(plan)} nhiệm vụ")
    return {"plan": plan}


async def workers_node(state: OrchestratorState, config: RunnableConfig) -> dict[str, Any]:
    model = get_model()
    plan = state.get("plan") or []

    async def work(index: int, task: str) -> str:
        await emit(config, "step", node=f"worker-{index}", status="running", detail=truncate(task, 90))
        answer = await invoke(
            model,
            [
                SystemMessage("[ORCH:worker] Hoàn thành nhiệm vụ con sau trong 2-3 câu. " + BASE_RULES),
                HumanMessage(task),
            ],
        )
        text = message_text(answer)
        await emit(config, "step", node=f"worker-{index}", status="done", detail=truncate(text, 90))
        return text

    results = await asyncio.gather(*(work(i + 1, task) for i, task in enumerate(plan)))
    return {"results": list(results)}


async def synthesise_node(state: OrchestratorState, config: RunnableConfig) -> dict[str, Any]:
    await emit(config, "step", node="synthesiser", status="running", detail="gộp kết quả worker")
    model = get_model()
    merged = "\n\n".join(
        f"Nhiệm vụ {i + 1}: {task}\nKết quả: {result}"
        for i, (task, result) in enumerate(zip(state.get("plan", []), state.get("results", [])))
    )
    final = await stream_text(
        model,
        [
            SystemMessage("[ORCH:synth] Gộp các kết quả thành một câu trả lời duy nhất, có cấu trúc, không lặp."),
            HumanMessage(merged),
        ],
        config,
        node="synthesiser",
    )
    await emit(config, "step", node="synthesiser", status="done")
    return {"final": final}


_orchestrator = StateGraph(OrchestratorState)
_orchestrator.add_node("orchestrator", plan_node)
_orchestrator.add_node("workers", workers_node)
_orchestrator.add_node("synthesiser", synthesise_node)
_orchestrator.add_edge(START, "orchestrator")
_orchestrator.add_edge("orchestrator", "workers")
_orchestrator.add_edge("workers", "synthesiser")
_orchestrator.add_edge("synthesiser", END)
orchestrator_graph = _orchestrator.compile()


async def run_orchestrator(emitter: Emitter, thread_id: str, message: str, **params: Any) -> dict[str, Any]:
    result = await orchestrator_graph.ainvoke({"question": message}, make_config(thread_id, emitter))
    return {
        "text": result["final"],
        "meta": {"subtasks": len(result.get("plan", [])), "plan": result.get("plan", [])},
    }
