"""Unit tests for Retriever — no real Chroma, no real model."""

from __future__ import annotations

import hashlib
import struct
from unittest.mock import MagicMock

from core.models import Chunk
from core.rag.retriever import Retriever


def _vec(text: str) -> list[float]:
    """Deterministic 768-dim hash vector, L2-normalised."""
    digest = hashlib.sha256(text.encode()).digest()
    extended = (digest * 96)[: 768 * 4]
    floats = list(struct.unpack(f"{768}f", extended))
    norm = sum(x * x for x in floats) ** 0.5 or 1.0
    return [x / norm for x in floats]


def make_chunk(doc_id: str = "doc1", page: int = 1, text: str = "hello world") -> Chunk:
    return Chunk(
        doc_id=doc_id,
        page=page,
        text=text,
        metadata={"doc_id": doc_id, "page": str(page), "doc_type": "pdf"},
    )


class FakeChromaStore:
    """Fake store returning pre-set results."""

    def __init__(self, results: list[tuple[Chunk, list[float]]] | None = None):
        self._results = results or []
        self._embedder = MagicMock()
        self._embedder.embed_query.side_effect = lambda q: _vec(q)
        # Track what filter was passed to search_with_embeddings
        self.last_filter = None

    def search_with_embeddings(
        self, query: str, k: int, filter: dict | None = None
    ) -> list[tuple[Chunk, list[float]]]:
        self.last_filter = filter
        return self._results[:k]

    def exists(self, doc_id: str) -> bool:
        return False

    def add(self, chunks: list[Chunk]) -> None:
        pass

    def search(self, query: str, k: int, filter: dict | None = None) -> list[Chunk]:
        return [c for c, _ in self._results[:k]]

    def delete(self, doc_id: str) -> None:
        pass


class TestRetrieve:
    def test_returns_empty_when_no_results(self) -> None:
        store = FakeChromaStore(results=[])
        r = Retriever(store)  # type: ignore[arg-type]
        assert r.retrieve("query", k=5) == []

    def test_returns_up_to_k_chunks(self) -> None:
        chunks = [(make_chunk(text=f"chunk {i}"), _vec(f"chunk {i}")) for i in range(10)]
        store = FakeChromaStore(results=chunks)
        r = Retriever(store)  # type: ignore[arg-type]
        result = r.retrieve("test", k=3)
        assert len(result) <= 3

    def test_fewer_than_k_available_returns_all(self) -> None:
        chunks = [(make_chunk(text="only one"), _vec("only one"))]
        store = FakeChromaStore(results=chunks)
        r = Retriever(store)  # type: ignore[arg-type]
        result = r.retrieve("test", k=5)
        assert len(result) == 1

    def test_filter_passed_to_store(self) -> None:
        store = FakeChromaStore(results=[])
        r = Retriever(store)  # type: ignore[arg-type]
        r.retrieve("query", k=3, filter={"doc_id": "abc"})
        assert store.last_filter == {"doc_id": "abc"}


class TestAnnotate:
    def test_citation_suffix_added(self) -> None:
        r = Retriever(FakeChromaStore())  # type: ignore[arg-type]
        chunk = make_chunk(doc_id="sha256abc", page=7, text="contract clause")
        annotated = r._annotate(chunk)
        assert annotated.text.endswith("[sha256abc, page 7]")
        assert annotated.text.startswith("contract clause")

    def test_missing_doc_id_uses_unknown(self) -> None:
        # Chunk.metadata validates that required keys exist, so we pass an empty string
        # for doc_id — _annotate's `or "unknown"` fallback converts it to "unknown".
        r = Retriever(FakeChromaStore())  # type: ignore[arg-type]
        chunk = Chunk(
            doc_id="x",
            page=1,
            text="text",
            metadata={"doc_id": "", "page": "1", "doc_type": "pdf"},
        )
        annotated = r._annotate(chunk)
        assert "[unknown, page 1]" in annotated.text

    def test_missing_page_uses_unknown(self) -> None:
        # Same pattern: empty string triggers `or "unknown"` in _annotate.
        r = Retriever(FakeChromaStore())  # type: ignore[arg-type]
        chunk = Chunk(
            doc_id="x",
            page=1,
            text="text",
            metadata={"doc_id": "x", "page": "", "doc_type": "pdf"},
        )
        annotated = r._annotate(chunk)
        assert "[x, page unknown]" in annotated.text
