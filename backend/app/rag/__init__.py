"""RAG package: retriever + corpus loading."""

from __future__ import annotations

from pathlib import Path

from app.rag.store import Retriever, chunk_text, load_corpus, retriever

CORPUS_DIR = Path(__file__).resolve().parent / "corpus"


def ensure_index() -> dict[str, int]:
    """Load the persisted index, or build it from the bundled corpus."""
    if retriever.load():
        return {"chunks": len(retriever.chunks), "ingested": 0}
    added = load_corpus(CORPUS_DIR)
    if added:
        retriever.save()
    return {"chunks": len(retriever.chunks), "ingested": added}


__all__ = ["CORPUS_DIR", "Retriever", "chunk_text", "ensure_index", "load_corpus", "retriever"]
