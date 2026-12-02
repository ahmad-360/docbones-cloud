"""Multilingual embeddings via the Gemini Embedding API.

Uses ``models/gemini-embedding-001`` (truncated to 768 dimensions via
``outputDimensionality``) with ``taskType`` for indexed passages and search
queries.

The heavy ``sentence-transformers`` / ``torch`` stack is gone; this module only needs
``httpx`` (already a core dependency).
"""

from __future__ import annotations

import os
import time
from typing import Any

import httpx

from core.models import Chunk

GEMINI_EMBED_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models"
    "/{model}:batchEmbedContents"
)
DEFAULT_EMBED_MODEL = "gemini-embedding-001"
VECTOR_DIM = 768
_BATCH_SIZE = 100  # Gemini batch embed limit
_TIMEOUT_S = 60.0


def _api_key() -> str:
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        raise RuntimeError("GEMINI_API_KEY is not set; embeddings are unavailable")
    return key


def _embed_batch(texts: list[str], task_type: str, model: str) -> list[list[float]]:
    """Call Gemini batchEmbedContents for a single batch; retry once on 429/503."""
    url = GEMINI_EMBED_URL.format(model=model)
    body: dict[str, Any] = {
        "requests": [
            {
                "model": f"models/{model}",
                "content": {"parts": [{"text": t}]},
                "taskType": task_type,
                "outputDimensionality": VECTOR_DIM,
            }
            for t in texts
        ]
    }
    headers = {
        "x-goog-api-key": _api_key(),
        "Content-Type": "application/json",
    }
    for attempt in range(3):
        try:
            resp = httpx.post(url, json=body, headers=headers, timeout=_TIMEOUT_S)
            if resp.status_code in (429, 503) and attempt < 2:
                time.sleep(1.5 * (attempt + 1))
                continue
            resp.raise_for_status()
            data = resp.json()
            return [emb["values"] for emb in data["embeddings"]]
        except httpx.HTTPStatusError as exc:
            raise RuntimeError(
                f"Gemini embed: HTTP {exc.response.status_code}: {exc.response.text[:300]}"
            ) from exc
        except Exception as exc:
            raise RuntimeError(f"Gemini embed: {exc}") from exc
    raise RuntimeError("Gemini embed: exceeded retry attempts")


class TextEmbedder:
    """Produce 768-dimensional embeddings using the Gemini Embedding API.

    Args:
        model_name: Override the model (defaults to ``EMBEDDINGS_MODEL`` env var or
            ``gemini-embedding-001``).
    """

    VECTOR_DIM: int = VECTOR_DIM

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name: str = (
            model_name
            or os.environ.get("EMBEDDINGS_MODEL", DEFAULT_EMBED_MODEL)
        )

    def embed(self, chunks: list[Chunk]) -> list[tuple[Chunk, list[float]]]:
        """Embed chunks as retrieval documents.

        Args:
            chunks: Chunks to embed. All must have non-empty text.

        Returns:
            (chunk, vector) pairs in input order.

        Raises:
            ValueError: If any chunk has empty text.
            RuntimeError: On Gemini API failure.
        """
        for chunk in chunks:
            if not chunk.text.strip():
                raise ValueError(f"Chunk {chunk.id} has empty text")
        vectors = self._embed_many([c.text for c in chunks], "RETRIEVAL_DOCUMENT")
        return list(zip(chunks, vectors, strict=True))

    def embed_query(self, query: str) -> list[float]:
        """Embed a search query.

        Args:
            query: The search string.

        Returns:
            768-dimensional float vector.
        """
        return self._embed_many([query or " "], "RETRIEVAL_QUERY")[0]

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed raw strings with no task-type prefix (generic use).

        Args:
            texts: Strings to embed.

        Returns:
            One 768-dimensional vector per string.
        """
        if not texts:
            return []
        return self._embed_many(texts, "RETRIEVAL_DOCUMENT")

    def _embed_many(self, texts: list[str], task_type: str) -> list[list[float]]:
        """Embed an arbitrary number of texts in batches of _BATCH_SIZE."""
        result: list[list[float]] = []
        for i in range(0, len(texts), _BATCH_SIZE):
            batch = texts[i : i + _BATCH_SIZE]
            result.extend(_embed_batch(batch, task_type, self.model_name))
        return result