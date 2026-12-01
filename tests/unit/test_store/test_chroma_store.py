"""Unit tests for ChromaStore — chromadb is always mocked; real model never loaded."""

from __future__ import annotations

import hashlib
import struct
import uuid
from unittest.mock import MagicMock, patch

import pytest

from core.exceptions import StoreError
from core.models import Chunk


def make_chunk(doc_id: str = "doc1", page: int = 1, text: str = "hello world") -> Chunk:
    return Chunk(
        doc_id=doc_id,
        page=page,
        text=text,
        metadata={"doc_id": doc_id, "page": str(page), "doc_type": "pdf"},
    )


class FakeEmbedder:
    """Deterministic hash-based embedder — never loads a real model."""

    def embed(self, chunks: list[Chunk]) -> list[tuple[Chunk, list[float]]]:
        return [(c, self._vec(c.text)) for c in chunks]

    def embed_query(self, query: str) -> list[float]:
        return self._vec(query)

    @staticmethod
    def _vec(text: str) -> list[float]:
        # Deterministic 768-dim vector from SHA-256 hash of text
        digest = hashlib.sha256(text.encode()).digest()
        # Repeat digest to fill 768 floats (each float from 4 bytes)
        extended = (digest * 96)[: 768 * 4]
        floats = list(struct.unpack(f"{768}f", extended))
        # Normalise
        norm = sum(x * x for x in floats) ** 0.5 or 1.0
        return [x / norm for x in floats]


@pytest.fixture()
def mock_chroma():
    """Patch chromadb with a MagicMock collection."""
    mock_collection = MagicMock()
    mock_collection.get.return_value = {"ids": []}
    mock_collection.query.return_value = {
        "ids": [[]],
        "documents": [[]],
        "metadatas": [[]],
        "embeddings": [[]],
    }
    mock_client = MagicMock()
    mock_client.get_or_create_collection.return_value = mock_collection
    with patch("core.store.chroma_store.chromadb") as mock_chromadb:
        mock_chromadb.PersistentClient.return_value = mock_client
        yield mock_chromadb, mock_client, mock_collection


def make_store(mock_chroma):
    from core.store.chroma_store import ChromaStore

    _, _, _ = mock_chroma
    return ChromaStore(
        embedder=FakeEmbedder(),
        collection_name="test",
        persist_path="/tmp/test_chroma",
    )


class TestAdd:
    def test_empty_list_is_noop(self, mock_chroma):
        store = make_store(mock_chroma)
        _, _, mock_coll = mock_chroma
        store.add([])
        mock_coll.upsert.assert_not_called()

    def test_add_calls_upsert(self, mock_chroma):
        store = make_store(mock_chroma)
        _, _, mock_coll = mock_chroma
        chunks = [make_chunk()]
        store.add(chunks)
        mock_coll.upsert.assert_called_once()

    def test_add_overwrites_existing_doc_id(self, mock_chroma):
        store = make_store(mock_chroma)
        _, _, mock_coll = mock_chroma
        # Simulate that doc1 already exists
        mock_coll.get.return_value = {"ids": ["existing-chunk-id"]}
        store.add([make_chunk(doc_id="doc1")])
        mock_coll.delete.assert_called_once_with(where={"doc_id": "doc1"})

    def test_metadata_values_are_strings(self, mock_chroma):
        store = make_store(mock_chroma)
        _, _, mock_coll = mock_chroma
        store.add([make_chunk(page=5)])
        call_kwargs = mock_coll.upsert.call_args[1]
        for meta in call_kwargs["metadatas"]:
            for v in meta.values():
                assert isinstance(v, str), f"Metadata value {v!r} is not a string"

    def test_add_raises_store_error_on_chroma_failure(self, mock_chroma):
        store = make_store(mock_chroma)
        _, _, mock_coll = mock_chroma
        mock_coll.upsert.side_effect = RuntimeError("chroma down")
        with pytest.raises(StoreError):
            store.add([make_chunk()])


class TestExists:
    def test_exists_true_when_chunk_found(self, mock_chroma):
        store = make_store(mock_chroma)
        _, _, mock_coll = mock_chroma
        mock_coll.get.return_value = {"ids": ["some-id"]}
        assert store.exists("doc1") is True

    def test_exists_false_when_no_chunk(self, mock_chroma):
        store = make_store(mock_chroma)
        _, _, mock_coll = mock_chroma
        mock_coll.get.return_value = {"ids": []}
        assert store.exists("doc1") is False

    def test_exists_raises_store_error_on_failure(self, mock_chroma):
        store = make_store(mock_chroma)
        _, _, mock_coll = mock_chroma
        mock_coll.get.side_effect = RuntimeError("boom")
        with pytest.raises(StoreError):
            store.exists("doc1")


class TestDelete:
    def test_delete_absent_doc_is_noop(self, mock_chroma):
        store = make_store(mock_chroma)
        _, _, mock_coll = mock_chroma
        mock_coll.get.return_value = {"ids": []}
        store.delete("nonexistent")
        mock_coll.delete.assert_not_called()

    def test_delete_present_doc_calls_delete(self, mock_chroma):
        store = make_store(mock_chroma)
        _, _, mock_coll = mock_chroma
        mock_coll.get.return_value = {"ids": ["x"]}
        store.delete("doc1")
        mock_coll.delete.assert_called_once_with(where={"doc_id": "doc1"})

    def test_delete_raises_store_error_on_failure(self, mock_chroma):
        store = make_store(mock_chroma)
        _, _, mock_coll = mock_chroma
        mock_coll.get.return_value = {"ids": ["x"]}
        mock_coll.delete.side_effect = RuntimeError("boom")
        with pytest.raises(StoreError):
            store.delete("doc1")


class TestSearch:
    def test_search_returns_empty_when_no_results(self, mock_chroma):
        store = make_store(mock_chroma)
        result = store.search("hello", k=5)
        assert result == []

    def test_search_returns_chunks(self, mock_chroma):
        store = make_store(mock_chroma)
        _, _, mock_coll = mock_chroma
        cid = str(uuid.uuid4())
        mock_coll.query.return_value = {
            "ids": [[cid]],
            "documents": [["hello world"]],
            "metadatas": [[{"doc_id": "doc1", "page": "1", "doc_type": "pdf"}]],
            "embeddings": [[[0.1] * 768]],
        }
        result = store.search("hello", k=1)
        assert len(result) == 1
        assert result[0].doc_id == "doc1"

    def test_search_raises_store_error_on_failure(self, mock_chroma):
        store = make_store(mock_chroma)
        _, _, mock_coll = mock_chroma
        mock_coll.query.side_effect = RuntimeError("boom")
        with pytest.raises(StoreError):
            store.search("hello", k=5)


class TestImportBoundary:
    def test_no_other_test_file_imports_chromadb(self):
        """Verify chromadb is not imported directly in any test file."""
        import ast
        from pathlib import Path

        test_root = Path("tests")
        violations = []
        for py_file in test_root.rglob("*.py"):
            source = py_file.read_text(encoding="utf-8")
            try:
                tree = ast.parse(source)
            except SyntaxError:
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name == "chromadb":
                            violations.append(str(py_file))
                elif isinstance(node, ast.ImportFrom):
                    if node.module and node.module.startswith("chromadb"):
                        violations.append(str(py_file))
        assert violations == [], f"chromadb imported directly in test files: {violations}"
