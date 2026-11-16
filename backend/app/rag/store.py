"""A dependency-free retriever.

A production RAG stack would use a vector database with embeddings. This module
implements TF-IDF + cosine similarity in pure Python so the demo has zero heavy
dependencies and stays deterministic, while exposing the same interface a
vector store would (chunk → index → search with scores).

Swapping in Chroma/pgvector means replacing this one class: the graph only
calls `search()`.
"""

from __future__ import annotations

import json
import math
import re
import threading
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from app.config import settings
from app.core.text import words

STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "with", "is", "are",
    "was", "were", "be", "been", "it", "its", "this", "that", "these", "those", "as",
    "at", "by", "from", "into", "than", "then", "so", "if", "not", "no", "but", "can",
    "will", "would", "should", "may", "might", "do", "does", "did", "has", "have", "had",
    "là", "của", "và", "có", "cho", "một", "những", "các", "được", "trong", "khi", "thì",
    "này", "đó", "với", "để", "không", "ra", "vào", "như", "từ", "về", "là", "ở",
}


def _tokens(text: str) -> list[str]:
    return [w for w in words(text) if len(w) > 1 and w not in STOPWORDS]


def chunk_text(text: str, size: int = 640, overlap: int = 120) -> list[str]:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    current = ""
    for paragraph in paragraphs:
        if len(current) + len(paragraph) + 2 <= size:
            current = f"{current}\n\n{paragraph}".strip()
            continue
        if current:
            chunks.append(current)
        if len(paragraph) <= size:
            current = paragraph
        else:
            for start in range(0, len(paragraph), size - overlap):
                piece = paragraph[start : start + size]
                if piece:
                    chunks.append(piece.strip())
            current = ""
    if current:
        chunks.append(current)
    return chunks


class Retriever:
    def __init__(self) -> None:
        self.chunks: list[dict[str, Any]] = []
        self._vectors: list[dict[str, float]] = []
        self._idf: dict[str, float] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ index
    def add_document(self, doc_id: str, title: str, source: str, text: str) -> int:
        with self._lock:
            for index, chunk in enumerate(chunk_text(text)):
                self.chunks.append(
                    {
                        "id": f"{doc_id}#{index}",
                        "doc_id": doc_id,
                        "title": title,
                        "source": source,
                        "text": chunk,
                    }
                )
        return len(self.chunks)

    def build(self) -> None:
        with self._lock:
            tokenised = [_tokens(chunk["text"]) for chunk in self.chunks]
            doc_freq: Counter[str] = Counter()
            for tokens in tokenised:
                doc_freq.update(set(tokens))
            total = max(len(tokenised), 1)
            self._idf = {
                term: math.log((total + 1) / (freq + 0.5))
                for term, freq in doc_freq.items()
            }
            self._vectors = [self._weigh(tokens) for tokens in tokenised]

    def _weigh(self, tokens: Iterable[str]) -> dict[str, float]:
        counts = Counter(tokens)
        if not counts:
            return {}
        vector = {
            term: (1 + math.log(count)) * self._idf.get(term, 1.0)
            for term, count in counts.items()
        }
        norm = math.sqrt(sum(value * value for value in vector.values())) or 1.0
        return {term: value / norm for term, value in vector.items()}

    # ----------------------------------------------------------------- search
    def search(self, query: str, k: int = 4, min_score: float = 0.02) -> list[dict[str, Any]]:
        if not self.chunks:
            return []
        if not self._vectors:
            self.build()
        query_vector = self._weigh(_tokens(query))
        if not query_vector:
            return []
        scored: list[tuple[float, int]] = []
        for index, vector in enumerate(self._vectors):
            score = sum(value * vector.get(term, 0.0) for term, value in query_vector.items())
            if score >= min_score:
                scored.append((score, index))
        scored.sort(reverse=True)
        results = []
        for score, index in scored[:k]:
            chunk = self.chunks[index]
            results.append(
                {
                    "id": chunk["id"],
                    "doc_id": chunk["doc_id"],
                    "title": chunk["title"],
                    "source": chunk["source"],
                    "score": round(score, 4),
                    "text": chunk["text"],
                    "snippet": " ".join(chunk["text"].split())[:280],
                }
            )
        return results

    # ------------------------------------------------------------ persistence
    @property
    def path(self) -> Path:
        return settings.data_dir / "rag_index.json"

    def save(self, path: Path | None = None) -> Path:
        target = path or self.path
        target.write_text(
            json.dumps({"chunks": self.chunks}, ensure_ascii=False, indent=1),
            encoding="utf-8",
        )
        return target

    def load(self, path: Path | None = None) -> bool:
        target = path or self.path
        if not target.exists():
            return False
        try:
            payload = json.loads(target.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return False
        self.chunks = payload.get("chunks", [])
        self.build()
        return bool(self.chunks)

    def clear(self) -> None:
        with self._lock:
            self.chunks = []
            self._vectors = []
            self._idf = {}

    def stats(self) -> dict[str, Any]:
        documents = {(c["doc_id"], c["title"], c["source"]) for c in self.chunks}
        return {
            "documents": len(documents),
            "chunks": len(self.chunks),
            "terms": len(self._idf),
            "persisted": self.path.exists(),
        }


retriever = Retriever()


def load_corpus(directory: Path) -> int:
    """Ingest every markdown file in `directory` (used at startup)."""
    added = 0
    for file in sorted(directory.glob("*.md")):
        text = file.read_text(encoding="utf-8")
        title = next(
            (line.lstrip("# ").strip() for line in text.splitlines() if line.startswith("#")),
            file.stem,
        )
        added += retriever.add_document(file.stem, title, file.name, text)
    retriever.build()
    return added
