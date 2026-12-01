"""Text embedder using intfloat/multilingual-e5-base via sentence-transformers.

The sentence-transformers model is loaded at most once per process (module-level
singleton). Chunk texts are prefixed with ``"passage: "`` and query strings with
``"query: "`` as required by the e5 model family. Embeddings are L2-normalised.
"""

from __future__ import annotations

from core.models import Chunk

# Module-level singleton — loaded at most once per process
_MODEL: SentenceTransformer | None = None  # noqa: F821

MODEL_NAME = "intfloat/multilingual-e5-base"
VECTOR_DIM = 768
PASSAGE_PREFIX = "passage: "
QUERY_PREFIX = "query: "


class TextEmbedder:
    """Produce 768-dimensional embeddings using intfloat/multilingual-e5-base.

    The sentence-transformers model is loaded once per process (module-level
    singleton). Chunk texts are prefixed with ``"passage: "`` and query strings
    with ``"query: "`` as required by the e5 model family.
    Embeddings are L2-normalised (``normalize_embeddings=True``).
    """

    def __init__(self) -> None:
        """Load the model (no-op if already loaded). Raises RuntimeError on failure."""
        global _MODEL
        if _MODEL is None:
            try:
                from sentence_transformers import SentenceTransformer

                _MODEL = SentenceTransformer(MODEL_NAME)
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to load sentence-transformers model {MODEL_NAME!r}: {exc}"
                ) from exc
        self._model = _MODEL

    def embed(self, chunks: list[Chunk]) -> list[tuple[Chunk, list[float]]]:
        """Embed chunks using the e5 passage prefix.

        Args:
            chunks: Chunks whose text will be embedded.

        Returns:
            List of (chunk, embedding_vector) pairs in input order.
            Each embedding is a list of 768 floats (L2-normalised).

        Raises:
            ValueError: If any chunk has empty or whitespace-only text.
        """
        for chunk in chunks:
            if not chunk.text or not chunk.text.strip():
                raise ValueError(f"Chunk {chunk.id!r} has empty text; cannot embed.")

        texts = [PASSAGE_PREFIX + c.text for c in chunks]
        vectors = self._model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [(chunk, vec.tolist()) for chunk, vec in zip(chunks, vectors, strict=True)]

    def embed_query(self, query: str) -> list[float]:
        """Embed a query string using the e5 query prefix.

        Args:
            query: Free-text query.

        Returns:
            L2-normalised embedding vector of length 768.
        """
        vec = self._model.encode(
            [QUERY_PREFIX + query],
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vec[0].tolist()
