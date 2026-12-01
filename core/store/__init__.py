from __future__ import annotations

from abc import ABC, abstractmethod

from core.models import Chunk


class VectorStore(ABC):
    """Abstract interface for vector storage and semantic retrieval.

    All concrete implementations must live in separate modules; only
    ``core/store/chroma_store.py`` is permitted to import ``chromadb``.
    """

    @abstractmethod
    def add(self, chunks: list[Chunk]) -> None:
        """Persist chunks with their embeddings.

        Overwrites any existing chunks that share a ``doc_id`` with a chunk
        in the supplied list. No-op for an empty list.

        Args:
            chunks: Chunks to store.

        Raises:
            StoreError: If the underlying store is unavailable.
        """

    @abstractmethod
    def search(
        self,
        query: str,
        k: int,
        filter: dict | None = None,
    ) -> list[Chunk]:
        """Return at most *k* chunks ranked by cosine similarity to *query*.

        Args:
            query: Free-text search string.
            k: Maximum number of results (1–50 inclusive).
            filter: Optional metadata filter dict passed to the backing store.

        Returns:
            Up to *k* Chunk objects, highest similarity first.

        Raises:
            StoreError: If the underlying store is unavailable.
        """

    @abstractmethod
    def exists(self, doc_id: str) -> bool:
        """Return True iff at least one chunk with *doc_id* is stored.

        Raises:
            StoreError: If the underlying store is unavailable.
        """

    @abstractmethod
    def delete(self, doc_id: str) -> None:
        """Remove all chunks for *doc_id*. Silent no-op if absent.

        Raises:
            StoreError: If the underlying store is unavailable.
        """
