"""Unit tests for TextEmbedder — always mock SentenceTransformer, never load real model."""

from __future__ import annotations

import sys
from types import ModuleType
from unittest.mock import MagicMock

import numpy as np
import pytest

from core.models import Chunk


def make_chunk(text: str = "hello world", doc_id: str = "abc123") -> Chunk:
    return Chunk(
        doc_id=doc_id,
        page=1,
        text=text,
        metadata={"doc_id": doc_id, "page": "1", "doc_type": "pdf"},
    )


def _build_st_module(mock_model: MagicMock) -> ModuleType:
    """Return a fake ``sentence_transformers`` module whose SentenceTransformer is a mock class."""
    fake_module = ModuleType("sentence_transformers")
    fake_cls = MagicMock(return_value=mock_model)
    fake_module.SentenceTransformer = fake_cls  # type: ignore[attr-defined]
    return fake_module


@pytest.fixture(autouse=True)
def reset_model_singleton():
    """Reset the module-level _MODEL singleton before each test."""
    import core.processing.embedder as emb_module

    emb_module._MODEL = None
    yield
    emb_module._MODEL = None


@pytest.fixture()
def mock_st():
    """Inject a fake sentence_transformers module into sys.modules.

    Because ``sentence_transformers`` hangs on import (network access), we
    replace the entire module with a lightweight stand-in that exposes a
    ``SentenceTransformer`` mock class returning a 768-dim vector mock.
    """
    mock_model = MagicMock()
    mock_model.encode.side_effect = lambda texts, **kw: np.random.randn(len(texts), 768).astype(
        "float32"
    )

    fake_module = _build_st_module(mock_model)
    mock_cls = fake_module.SentenceTransformer  # type: ignore[attr-defined]

    # Remove any cached real module so our fake takes effect
    original = sys.modules.pop("sentence_transformers", None)
    sys.modules["sentence_transformers"] = fake_module

    yield mock_cls, mock_model

    # Restore original state
    sys.modules.pop("sentence_transformers", None)
    if original is not None:
        sys.modules["sentence_transformers"] = original


class TestEmbedderInit:
    def test_model_loaded_once(self, mock_st):
        mock_cls, _ = mock_st
        from core.processing.embedder import TextEmbedder

        TextEmbedder()
        TextEmbedder()
        # SentenceTransformer constructor called only once (singleton)
        mock_cls.assert_called_once()

    def test_runtime_error_on_load_failure(self, mock_st):
        mock_cls, _ = mock_st
        # Override the fake class to raise on call
        mock_cls.side_effect = OSError("no model")

        from core.processing.embedder import TextEmbedder

        with pytest.raises(RuntimeError, match="Failed to load"):
            TextEmbedder()


class TestEmbedderEmbed:
    def test_returns_one_tuple_per_chunk(self, mock_st):
        from core.processing.embedder import TextEmbedder

        e = TextEmbedder()
        chunks = [make_chunk("text one"), make_chunk("text two")]
        result = e.embed(chunks)
        assert len(result) == 2

    def test_vector_length_is_768(self, mock_st):
        from core.processing.embedder import TextEmbedder

        e = TextEmbedder()
        result = e.embed([make_chunk()])
        _, vec = result[0]
        assert len(vec) == 768

    def test_passage_prefix_applied(self, mock_st):
        _, mock_model = mock_st
        from core.processing.embedder import TextEmbedder

        e = TextEmbedder()
        e.embed([make_chunk("my text")])
        called_texts = mock_model.encode.call_args[0][0]
        assert called_texts[0] == "passage: my text"

    def test_empty_text_raises_value_error(self, mock_st):
        from core.processing.embedder import TextEmbedder

        e = TextEmbedder()
        with pytest.raises(ValueError, match="empty text"):
            e.embed([make_chunk(text=" ")])

    def test_whitespace_only_raises_value_error(self, mock_st):
        from core.processing.embedder import TextEmbedder

        e = TextEmbedder()
        with pytest.raises(ValueError):
            e.embed([make_chunk(text="   ")])


class TestEmbedderQuery:
    def test_query_prefix_applied(self, mock_st):
        _, mock_model = mock_st
        from core.processing.embedder import TextEmbedder

        mock_model.encode.side_effect = lambda texts, **kw: np.ones(
            (len(texts), 768), dtype="float32"
        )
        e = TextEmbedder()
        e.embed_query("find me something")
        called_texts = mock_model.encode.call_args[0][0]
        assert called_texts[0] == "query: find me something"

    def test_query_returns_list_of_768_floats(self, mock_st):
        from core.processing.embedder import TextEmbedder

        e = TextEmbedder()
        result = e.embed_query("test query")
        assert isinstance(result, list)
        assert len(result) == 768
