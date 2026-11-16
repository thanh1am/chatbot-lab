"""Offline search tool backed by a tiny curated index.

A real deployment would call Tavily/Bing/SerpAPI here. Keeping it offline makes
the demo reproducible: no keys, no flaky network, same output on every run.
Swap `_score` + `INDEX` for a live client and the graph does not change.
"""

from __future__ import annotations

import re
from typing import Any

from langchain_core.tools import tool

INDEX: list[dict[str, Any]] = [
    {
        "title": "LangGraph: agentic workflows as graphs",
        "url": "https://langchain-ai.github.io/langgraph/",
        "text": (
            "LangGraph models an agent as a stateful graph. Nodes are functions that read and write "
            "state, edges decide what runs next, and a checkpointer persists state per thread so a run "
            "can be resumed, inspected or replayed."
        ),
    },
    {
        "title": "Agentic design patterns: chaining, routing, parallelisation",
        "url": "https://www.anthropic.com/research/building-effective-agents",
        "text": (
            "Prompt chaining splits a task into ordered steps. Routing classifies an input and sends it "
            "to a specialised branch. Parallelisation runs independent subtasks concurrently and merges "
            "the results. An orchestrator-worker pattern lets a planner decompose work for several workers."
        ),
    },
    {
        "title": "Tool calling and the ReAct loop",
        "url": "https://python.langchain.com/docs/concepts/tool_calling/",
        "text": (
            "Tool calling lets the model emit a structured request (name + JSON arguments). The runtime "
            "executes the tool, returns the result as a ToolMessage, and the model continues until it "
            "produces a final answer or hits an iteration budget."
        ),
    },
    {
        "title": "Retrieval augmented generation with citations",
        "url": "https://python.langchain.com/docs/concepts/rag/",
        "text": (
            "RAG retrieves passages from an external index, injects them into the prompt with numbered "
            "markers, and asks the model to answer only from that context. Emitting the source ids back "
            "to the UI makes answers auditable and reduces hallucination."
        ),
    },
    {
        "title": "Human-in-the-loop with interrupt()",
        "url": "https://langchain-ai.github.io/langgraph/how-tos/human_in_the_loop/",
        "text": (
            "LangGraph's interrupt() pauses a node and surfaces a payload to the caller. The graph state "
            "is checkpointed, so a later Command(resume=...) continues exactly where it stopped. This is "
            "the mechanism behind approve/reject flows for sensitive tools."
        ),
    },
    {
        "title": "Guardrails for LLM applications",
        "url": "https://owasp.org/www-project-top-10-for-large-language-model-applications/",
        "text": (
            "Input guardrails detect prompt injection and PII before the model sees them. Output "
            "guardrails scan for leaked secrets and policy violations. Tool allow-lists and least "
            "privilege limit the blast radius when a model is manipulated."
        ),
    },
]

_WORD = re.compile(r"[\w]+", re.UNICODE)
STOP = {
    "the", "a", "an", "of", "is", "are", "to", "and", "in", "for", "on", "with", "what",
    "how", "why", "là", "gì", "của", "và", "có", "cho", "thế", "nào", "về", "một",
}


def _tokens(text: str) -> list[str]:
    return [w for w in (t.lower() for t in _WORD.findall(text)) if len(w) > 1 and w not in STOP]


def _score(query: str, doc: dict[str, Any]) -> float:
    q = set(_tokens(query))
    if not q:
        return 0.0
    haystack = f"{doc['title']} {doc['text']}"
    d = _tokens(haystack)
    if not d:
        return 0.0
    hits = sum(1 for t in d if t in q)
    return hits / (len(d) ** 0.5)


@tool
def search_web(query: str) -> str:
    """Search a small offline index about LLM agents, LangGraph and RAG.

    Returns the three most relevant entries with title, URL and snippet.
    """
    ranked = sorted(INDEX, key=lambda doc: _score(query, doc), reverse=True)[:3]
    lines = []
    for rank, doc in enumerate(ranked, start=1):
        lines.append(f"{rank}. {doc['title']} — {doc['url']}\n   {doc['text'][:280]}")
    return "\n".join(lines) if lines else "Không tìm thấy kết quả phù hợp."
