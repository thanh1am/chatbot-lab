"""Retriever tests: chunking, scoring, persistence."""

from __future__ import annotations

from app.rag import ensure_index, retriever
from app.rag.store import Retriever, chunk_text


def test_chunking_respects_size_and_overlap() -> None:
    text = "Đoạn một.\n\n" + ("từ " * 400)
    chunks = chunk_text(text, size=200, overlap=40)
    assert len(chunks) > 1
    assert all(len(chunk) <= 220 for chunk in chunks)


def test_corpus_is_indexed_and_searchable() -> None:
    ensure_index()
    hits = retriever.search("checkpointer thread state", k=3)
    assert hits, "phải truy xuất được ít nhất một đoạn"
    assert hits[0]["score"] > 0
    joined = " ".join(hit["text"].lower() for hit in hits)
    assert "checkpoint" in joined or "state" in joined


def test_unknown_query_returns_no_hits() -> None:
    ensure_index()
    hits = retriever.search("zzzz qqqq xxxx", k=3)
    assert hits == []


def test_persistence_round_trip(tmp_path) -> None:
    retriever_local = Retriever()
    retriever_local.add_document("doc-1", "Doc", "test.md", "LangGraph state machine with checkpointer.")
    retriever_local.build()
    path = tmp_path / "index.json"
    retriever_local.save(path)

    restored = Retriever()
    assert restored.load(path) is True
    assert restored.search("checkpointer")[0]["doc_id"] == "doc-1"
