"""Technique 7 — retrieval augmented generation with citations.

retrieve -> answer. The retrieved chunks are injected with numbered markers and
emitted to the UI as a `sources` event, so every claim can be traced back to a
document instead of being taken on faith.
"""

from __future__ import annotations

from langchain_core.runnables import RunnableConfig

from typing import Any, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from app.core.events import Emitter, emit
from app.core.text import message_text
from app.graphs.common import make_config
from app.llm.factory import get_model
from app.llm.stream import stream_text
from app.rag import ensure_index, retriever

TOP_K = 4

RAG_SYSTEM = (
    "[CONTEXT] Trả lời câu hỏi CHỈ dựa trên các đoạn tài liệu được cung cấp. "
    "Trích dẫn nguồn bằng ký hiệu [1], [2] ngay sau thông tin tương ứng. "
    "Nếu tài liệu không đề cập, trả lời đúng một câu: 'Tài liệu hiện có không đề cập tới nội dung này.' "
    "Không bịa thêm kiến thức bên ngoài."
)


class RagState(TypedDict, total=False):
    question: str
    docs: list[dict[str, Any]]
    answer: str


async def retrieve_node(state: RagState, config: RunnableConfig) -> dict[str, Any]:
    ensure_index()
    await emit(config, "step", node="retrieve", status="running", detail=f"TF-IDF top-{TOP_K}")
    hits = retriever.search(state["question"], k=TOP_K)
    await emit(
        config,
        "sources",
        sources=[
            {
                "id": hit["id"],
                "title": hit["title"],
                "source": hit["source"],
                "score": hit["score"],
                "snippet": hit["snippet"],
            }
            for hit in hits
        ],
    )
    detail = f"{len(hits)} đoạn" + (f", top={hits[0]['score']:.2f}" if hits else "")
    await emit(config, "step", node="retrieve", status="done", detail=detail)
    return {"docs": hits}


async def answer_node(state: RagState, config: RunnableConfig) -> dict[str, Any]:
    docs = state.get("docs") or []
    if not docs:
        return {"answer": "Tài liệu hiện có không đề cập tới nội dung này."}

    context = "\n\n".join(
        f"[{index}] {doc['title']}\n{doc['text']}" for index, doc in enumerate(docs, start=1)
    )
    await emit(config, "step", node="answer", status="running", detail="sinh câu trả lời có trích dẫn")
    model = get_model()
    answer = await stream_text(
        model,
        [
            SystemMessage(RAG_SYSTEM),
            HumanMessage(f"Tài liệu:\n{context}\n\nCâu hỏi: {state['question']}"),
        ],
        config,
        node="answer",
    )
    await emit(config, "step", node="answer", status="done")
    return {"answer": answer}


_builder = StateGraph(RagState)
_builder.add_node("retrieve", retrieve_node)
_builder.add_node("answer", answer_node)
_builder.add_edge(START, "retrieve")
_builder.add_edge("retrieve", "answer")
_builder.add_edge("answer", END)
graph = _builder.compile()


async def run(emitter: Emitter, thread_id: str, message: str, **params: Any) -> dict[str, Any]:
    result = await graph.ainvoke({"question": message}, make_config(thread_id, emitter))
    docs = result.get("docs") or []
    citations = [f"[{i}] {d['title']}" for i, d in enumerate(docs, start=1)]
    return {
        "text": result.get("answer", ""),
        "meta": {"retrieved": len(docs), "citations": citations},
    }


async def query(message: str, k: int = TOP_K) -> list[dict[str, Any]]:
    """Plain retriever access for the /api/rag/query endpoint."""
    ensure_index()
    return retriever.search(message, k=k)


async def ingest(title: str, text: str) -> dict[str, Any]:
    ensure_index()
    doc_id = f"user-{len(retriever.chunks)}"
    retriever.add_document(doc_id, title, "user upload", text)
    retriever.build()
    retriever.save()
    return {"doc_id": doc_id, "chunks": len(retriever.chunks), "stats": retriever.stats()}


def last_message(state: dict[str, Any]) -> str:
    return message_text(state.get("answer", ""))
