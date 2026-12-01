"""Chroma-backed VectorStore implementation.

This is the ONLY file in the codebase permitted to import ``chromadb``.
"""

from __future__ import annotations

import os

import chromadb  # only allowed import of chromadb in the codebase

from core.exceptions import StoreError
from core.models import Chunk
from core.processing.embedder import TextEmbedder
from core.store import VectorStore

_DEFAULT_COLLECTION = "docbones"
_DEFAULT_PATH = ".chroma"


class ChromaStore(VectorStore):
    """VectorStore backed by Chroma with cosine distance.

    Args:
        embedder: TextEmbedder used to embed chunks and queries.
        collection_name: Chroma collection name (default from CHROMA_COLLECTION env var).
        persist_path: Directory for Chroma persistence (default from CHROMA_PATH env var).
    """

    def __init__(
        self,
        embedder: TextEmbedder,
        collection_name: str | None = None,
        persist_path: str | None = None,
    ) -> None:
        self._embedder = embedder
        name = collection_name or os.environ.get("CHROMA_COLLECTION", _DEFAULT_COLLECTION)
        path = persist_path or os.environ.get("CHROMA_PATH", _DEFAULT_PATH)
        try:
            self._client = chromadb.PersistentClient(path=path)
            self._collection = self._client.get_or_create_collection(
                name=name,
                metadata={"hnsw:space": "cosine"},
            )
        except Exception as exc:
            raise StoreError(f"Cannot initialise Chroma collection {name!r}: {exc}") from exc

    def add(self, chunks: list[Chunk]) -> None:
        """Embed and upsert chunks. Overwrites existing chunks for the same doc_id."""
        if not chunks:
            return
        try:
            # Delete old chunks for every doc_id present in this batch
            doc_ids = {c.doc_id for c in chunks}
            for doc_id in doc_ids:
                if self.exists(doc_id):
                    self._collection.delete(where={"doc_id": doc_id})

            embeddings_data = self._embedder.embed(chunks)
            ids = [c.id for c in chunks]
            documents = [c.text for c in chunks]
            # All metadata values must be strings for Chroma
            metadatas = [{k: str(v) for k, v in c.metadata.items()} for c in chunks]
            embeddings = [vec for _, vec in embeddings_data]

            self._collection.upsert(
                ids=ids,
                documents=documents,
                metadatas=metadatas,
                embeddings=embeddings,
            )
        except StoreError:
            raise
        except Exception as exc:
            raise StoreError(f"add() failed: {exc}") from exc

    def search(
        self,
        query: str,
        k: int,
        filter: dict | None = None,
    ) -> list[Chunk]:
        """Return top-k chunks by cosine similarity. See search_with_embeddings for vectors."""
        return [chunk for chunk, _ in self.search_with_embeddings(query, k, filter)]

    def search_with_embeddings(
        self,
        query: str,
        k: int,
        filter: dict | None = None,
    ) -> list[tuple[Chunk, list[float]]]:
        """Return top-k (Chunk, embedding_vector) pairs for use by the Retriever's MMR.

        Args:
            query: Free-text query string.
            k: Maximum results (1–50).
            filter: Optional Chroma metadata where-filter.

        Returns:
            List of (Chunk, vector) pairs, highest similarity first.

        Raises:
            StoreError: If Chroma is unavailable.
        """
        try:
            query_embedding = self._embedder.embed_query(query)
            where = {k_: str(v) for k_, v in filter.items()} if filter else None
            results = self._collection.query(
                query_embeddings=[query_embedding],
                n_results=k,
                where=where,
                include=["documents", "metadatas", "embeddings"],
            )
            chunks_with_vecs: list[tuple[Chunk, list[float]]] = []
            if not results["ids"] or not results["ids"][0]:
                return []
            for i, chunk_id in enumerate(results["ids"][0]):
                meta = results["metadatas"][0][i]
                doc = results["documents"][0][i]
                vec = results["embeddings"][0][i]
                chunk = Chunk(
                    id=chunk_id,
                    doc_id=meta.get("doc_id", ""),
                    page=int(meta.get("page", 1)),
                    text=doc,
                    metadata=meta,
                )
                chunks_with_vecs.append((chunk, list(vec)))
            return chunks_with_vecs
        except StoreError:
            raise
        except Exception as exc:
            raise StoreError(f"search() failed: {exc}") from exc

    def exists(self, doc_id: str) -> bool:
        """Return True iff at least one chunk with doc_id is stored."""
        try:
            result = self._collection.get(
                where={"doc_id": doc_id},
                limit=1,
                include=[],
            )
            return len(result["ids"]) > 0
        except Exception as exc:
            raise StoreError(f"exists() failed: {exc}") from exc

    def delete(self, doc_id: str) -> None:
        """Remove all chunks for doc_id. Silent no-op if absent."""
        try:
            if self.exists(doc_id):
                self._collection.delete(where={"doc_id": doc_id})
        except StoreError:
            raise
        except Exception as exc:
            raise StoreError(f"delete() failed: {exc}") from exc
