"""In-memory VectorStore — no external dependencies, ephemeral per process.

Replaces ChromaStore for stateless / low-memory cloud deployments. All chunks
live in a plain Python list; similarity search uses cosine distance computed
with the standard library only (no numpy, no torch).

Concurrency is safe: a single ``threading.Lock`` guards every mutation.
"""

from __future__ import annotations

import math
import threading
from typing import Any

from core.exceptions import StoreError
from core.models import Chunk
from core.processing.embedder import TextEmbedder
from core.store import VectorStore

MAX_K = 200


def _cosine(a: list[float], b: list[float]) -> float:
    """Return the cosine similarity of two equal-length vectors."""
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0


class MemoryStore(VectorStore):
    """Thread-safe in-memory vector store backed by a list of (Chunk, vector) pairs.

    Args:
        embedder: Used for both document chunks and search queries.
    """

    def __init__(self, embedder: TextEmbedder) -> None:
        self._embedder = embedder
        self._store: list[tuple[Chunk, list[float]]] = []
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ VectorStore

    def add(self, chunks: list[Chunk]) -> None:
        """Embed and store chunks, replacing any existing chunks for the same doc_ids.

        Args:
            chunks: Chunks to index.

        Raises:
            StoreError: On embedding failure.
        """
        if not chunks:
            return
        try:
            pairs = self._embedder.embed(chunks)
        except Exception as exc:
            raise StoreError(f"Embedding failed: {exc}") from exc
        doc_ids = {c.doc_id for c in chunks}
        with self._lock:
            self._store = [(c, v) for c, v in self._store if c.doc_id not in doc_ids]
            self._store.extend(pairs)

    def search(self, query: str, k: int, filter: dict[str, Any] | None = None) -> list[Chunk]:
        """Return up to k chunks closest to query by cosine similarity.

        Args:
            query: Search string.
            k: Number of results.
            filter: Optional flat ``{key: value}`` or ``{key: [v1, v2]}`` metadata filter.

        Returns:
            Chunks in descending similarity order.
        """
        _, pairs = self.search_with_vectors(query, k, filter)
        return [chunk for chunk, _ in pairs]

    def search_with_vectors(
        self, query: str, k: int, filter: dict[str, Any] | None = None
    ) -> tuple[list[float] | None, list[tuple[Chunk, list[float] | None]]]:
        """Return the query vector and up to k (chunk, vector) pairs.

        Args:
            query: Search string.
            k: Number of results.
            filter: Optional metadata filter (see ``search``).

        Returns:
            Tuple of (query_vector, [(chunk, chunk_vector), ...]).
        """
        try:
            query_vector = self._embedder.embed_query(query or " ")
        except Exception as exc:
            raise StoreError(f"Query embedding failed: {exc}") from exc

        with self._lock:
            candidates = [(c, v) for c, v in self._store if _matches(c, filter)]

        scored = sorted(
            candidates,
            key=lambda cv: _cosine(query_vector, cv[1]),
            reverse=True,
        )
        top = scored[:k]
        return query_vector, [(c, v) for c, v in top]

    def exists(self, doc_id: str) -> bool:
        """Return True if at least one chunk for doc_id is stored.

        Args:
            doc_id: Document identifier.
        """
        with self._lock:
            return any(c.doc_id == doc_id for c, _ in self._store)

    def delete(self, doc_id: str) -> None:
        """Remove all chunks for doc_id (no-op when absent).

        Args:
            doc_id: Document identifier.
        """
        with self._lock:
            self._store = [(c, v) for c, v in self._store if c.doc_id != doc_id]


# ------------------------------------------------------------------ helpers


def _matches(chunk: Chunk, filter: dict[str, Any] | None) -> bool:
    """Return True if chunk metadata satisfies the filter (or no filter given)."""
    if not filter:
        return True
    for key, value in filter.items():
        meta_val = chunk.metadata.get(key)
        if isinstance(value, list):
            if str(meta_val) not in [str(v) for v in value]:
                return False
        else:
            if str(meta_val) != str(value):
                return False
    return True
