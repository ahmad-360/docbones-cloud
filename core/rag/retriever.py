"""Retriever: top-k*4 candidate fetch followed by MMR re-ranking with citation annotation.

Each returned chunk's text is suffixed with ``" [<doc_id>, page <N>]"`` so that
downstream LLM calls can cite sources without additional post-processing.
"""

from __future__ import annotations

import numpy as np

from core.models import Chunk
from core.store.chroma_store import ChromaStore


class Retriever:
    """Retrieve relevant chunks using top-k*4 fetch followed by MMR re-ranking.

    Each returned chunk's text is annotated with a ``[doc_id, page N]`` citation suffix.

    Args:
        store: ChromaStore instance (needed for search_with_embeddings).
    """

    def __init__(self, store: ChromaStore) -> None:
        self._store = store

    def retrieve(
        self,
        query: str,
        k: int,
        filter: dict | None = None,
    ) -> list[Chunk]:
        """Retrieve top-k chunks by MMR, each annotated with citation suffix.

        Args:
            query: Free-text search query.
            k: Number of chunks to return (1–50).
            filter: Optional metadata filter passed to the store.

        Returns:
            Up to k annotated Chunks.
        """
        candidate_k = min(k * 4, 200)
        candidates_with_vecs = self._store.search_with_embeddings(query, candidate_k, filter)
        if not candidates_with_vecs:
            return []

        query_embedding = self._store._embedder.embed_query(query)
        candidates = [c for c, _ in candidates_with_vecs]
        embeddings = [v for _, v in candidates_with_vecs]

        ranked = self._mmr(candidates, embeddings, query_embedding, k)
        return [self._annotate(chunk) for chunk in ranked]

    def _mmr(
        self,
        candidates: list[Chunk],
        embeddings: list[list[float]],
        query_embedding: list[float],
        k: int,
        lambda_: float = 0.5,
    ) -> list[Chunk]:
        """Maximal Marginal Relevance re-ranking.

        Iteratively select the chunk that maximises:
            lambda_ * cosine_sim(chunk, query) - (1 - lambda_) * max_cosine_sim(chunk, selected)

        Args:
            candidates: Candidate chunks from the store.
            embeddings: Corresponding embedding vectors.
            query_embedding: Query vector.
            k: Number of results to return.
            lambda_: Balance between relevance (1.0) and diversity (0.0).

        Returns:
            Up to k re-ranked Chunks.
        """
        if not candidates:
            return []

        q = np.array(query_embedding, dtype=np.float32)
        vecs = np.array(embeddings, dtype=np.float32)

        # Cosine similarity to query (vectors are already normalised)
        query_sims = (vecs @ q).tolist()

        selected_indices: list[int] = []
        remaining = list(range(len(candidates)))

        for _ in range(min(k, len(candidates))):
            if not remaining:
                break
            if not selected_indices:
                # Pick the most relevant first
                best = max(remaining, key=lambda i: query_sims[i])
            else:
                selected_vecs = vecs[selected_indices]
                # For each remaining candidate, compute max similarity to already-selected
                mmr_scores = []
                for i in remaining:
                    rel = query_sims[i]
                    red = float(np.max(vecs[i] @ selected_vecs.T))
                    mmr_scores.append(lambda_ * rel - (1 - lambda_) * red)
                best = remaining[int(np.argmax(mmr_scores))]
            selected_indices.append(best)
            remaining.remove(best)

        return [candidates[i] for i in selected_indices]

    def _annotate(self, chunk: Chunk) -> Chunk:
        """Return a copy of chunk with citation suffix appended to text.

        The suffix format is: `` [<doc_id>, page <N>]``.
        Missing metadata values are replaced with ``"unknown"``.

        Args:
            chunk: Original chunk.

        Returns:
            New Chunk instance with annotated text.
        """
        doc_id = chunk.metadata.get("doc_id", "unknown") or "unknown"
        page = chunk.metadata.get("page", "unknown") or "unknown"
        suffix = f" [{doc_id}, page {page}]"
        new_meta = dict(chunk.metadata)
        return Chunk(
            id=chunk.id,
            doc_id=chunk.doc_id,
            page=chunk.page,
            text=chunk.text + suffix,
            metadata=new_meta,
        )
