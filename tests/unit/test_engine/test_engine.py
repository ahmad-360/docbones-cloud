"""Unit tests for Engine — all external components (store, retriever, LLM) are mocked."""

from __future__ import annotations

import hashlib
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from pydantic import BaseModel

import core.loaders.docx  # noqa: F401

# Importing loaders registers them with core.registry so ingest tests can run.
import core.loaders.pdf  # noqa: F401
from core.engine import Engine
from core.models import AnswerWithCitations, Chunk
from core.packs import PackConfig, TaskConfig

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_chunk(doc_id: str = "doc1", page: int = 1, text: str = "some text") -> Chunk:
    return Chunk(
        doc_id=doc_id,
        page=page,
        text=text,
        metadata={"doc_id": doc_id, "page": str(page), "doc_type": "pdf"},
    )


class FakeSchema(BaseModel):
    result: str


def make_engine(
    store=None,
    retriever=None,
    packs=None,
) -> Engine:
    store = store or MagicMock()
    retriever = retriever or MagicMock()
    packs = packs or {}
    return Engine(store=store, retriever=retriever, packs=packs)


# ---------------------------------------------------------------------------
# Ingest tests
# ---------------------------------------------------------------------------


class TestIngest:
    def test_returns_existing_doc_id_when_already_indexed(self, tmp_path):
        content = b"hello world"
        doc_id = hashlib.sha256(content).hexdigest()
        path = tmp_path / "test.pdf"
        path.write_bytes(content)

        store = MagicMock()
        store.exists.return_value = True
        engine = make_engine(store=store)

        result = engine.ingest(path)
        assert result == doc_id
        store.add.assert_not_called()

    def test_ingest_calls_load_any_and_stores_chunks(self, tmp_path):
        import fitz

        doc = fitz.open()
        page = doc.new_page()
        page.insert_text(
            (50, 100),
            "This is a test document with enough text to pass the threshold.",
            fontsize=12,
        )
        path = tmp_path / "test.pdf"
        doc.save(str(path))
        doc.close()

        store = MagicMock()
        store.exists.return_value = False
        engine = make_engine(store=store)

        result = engine.ingest(path)
        expected_id = hashlib.sha256(path.read_bytes()).hexdigest()
        assert result == expected_id
        store.add.assert_called_once()

    def test_status_set_to_ready_on_success(self, tmp_path):
        import fitz

        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((50, 100), "X" * 60, fontsize=12)
        path = tmp_path / "test.pdf"
        doc.save(str(path))
        doc.close()

        store = MagicMock()
        store.exists.return_value = False
        engine = make_engine(store=store)
        doc_id = engine.ingest(path)
        assert engine.get_status(doc_id) == "ready"

    def test_status_set_to_error_on_failure(self, tmp_path):
        path = tmp_path / "bad.pdf"
        path.write_bytes(b"not a pdf at all")
        store = MagicMock()
        store.exists.return_value = False
        engine = make_engine(store=store)
        with pytest.raises(Exception):
            engine.ingest(path)
        # Find the doc_id that was set to error
        error_ids = [k for k, v in engine._status.items() if v == "error"]
        assert len(error_ids) == 1


# ---------------------------------------------------------------------------
# Ask tests
# ---------------------------------------------------------------------------


class TestAsk:
    def test_raises_value_error_for_unknown_doc_id(self):
        store = MagicMock()
        store.exists.return_value = False
        engine = make_engine(store=store)
        with pytest.raises(ValueError, match="not found"):
            engine.ask("unknown_doc", "what is this?")

    def test_returns_answer_with_citations(self):
        store = MagicMock()
        store.exists.return_value = True
        retriever = MagicMock()
        retriever.retrieve.return_value = [make_chunk(doc_id="sha256abc", page=3)]
        engine = make_engine(store=store, retriever=retriever)

        with patch("core.llm.client.complete") as mock_complete:
            mock_complete.return_value = "The answer is here [sha256abc, page 3]."
            result = engine.ask("sha256abc", "what clause?")

        assert isinstance(result, AnswerWithCitations)
        assert len(result.citations) >= 1
        assert result.citations[0].page == 3

    def test_retries_when_no_citation_first_attempt(self):
        store = MagicMock()
        store.exists.return_value = True
        retriever = MagicMock()
        retriever.retrieve.return_value = [make_chunk()]
        engine = make_engine(store=store, retriever=retriever)

        with patch("core.llm.client.complete") as mock_complete:
            mock_complete.side_effect = [
                "No citation here.",
                "Now with citation [docid123, page 2].",
            ]
            result = engine.ask("docid", "question?")

        assert mock_complete.call_count == 2
        assert len(result.citations) == 1

    def test_returns_not_found_when_both_attempts_lack_citations(self):
        store = MagicMock()
        store.exists.return_value = True
        retriever = MagicMock()
        retriever.retrieve.return_value = [make_chunk()]
        engine = make_engine(store=store, retriever=retriever)

        with patch("core.llm.client.complete") as mock_complete:
            mock_complete.return_value = "I do not know."
            result = engine.ask("docid", "question?")

        assert result.answer == "not found in document"
        assert result.citations == []


# ---------------------------------------------------------------------------
# run_task tests
# ---------------------------------------------------------------------------


class TestRunTask:
    def _make_task_config(self, tmp_path: Path) -> tuple[TaskConfig, Path]:
        prompt_file = tmp_path / "task.md"
        prompt_file.write_text("Context: {context}\nQuestion: {question}", encoding="utf-8")
        config = TaskConfig(
            id="test_task",
            prompt_path=prompt_file,
            output_class=FakeSchema,
            retrieval_k=5,
        )
        return config, prompt_file

    def test_raises_value_error_for_unknown_app(self):
        engine = make_engine()
        with pytest.raises(ValueError, match="not registered"):
            engine.run_task("nonexistent_app", "task", "doc1")

    def test_raises_value_error_for_unknown_task(self, tmp_path):
        config, _ = self._make_task_config(tmp_path)
        pack = PackConfig(name="myapp", display_name="My App", description="test", tasks=[config])
        engine = make_engine(packs={"myapp": pack})
        with pytest.raises(ValueError, match="not found in pack"):
            engine.run_task("myapp", "nonexistent_task", "doc1")

    def test_run_task_returns_validated_model(self, tmp_path):
        config, _ = self._make_task_config(tmp_path)
        pack = PackConfig(name="myapp", display_name="My App", description="test", tasks=[config])
        store = MagicMock()
        store.exists.return_value = True
        retriever = MagicMock()
        retriever.retrieve.return_value = [make_chunk()]
        engine = make_engine(store=store, retriever=retriever, packs={"myapp": pack})

        with patch("core.llm.client.complete_json") as mock_complete_json:
            mock_complete_json.return_value = FakeSchema(result="ok")
            result = engine.run_task("myapp", "test_task", "doc1")

        assert isinstance(result, FakeSchema)
        assert result.result == "ok"

    def test_python_check_called_and_error_propagated(self, tmp_path):
        config, _ = self._make_task_config(tmp_path)

        def bad_check(model: BaseModel) -> None:
            raise ValueError("domain rule violated")

        config.python_check_fn = bad_check
        pack = PackConfig(name="myapp", display_name="My App", description="test", tasks=[config])
        store = MagicMock()
        store.exists.return_value = True
        retriever = MagicMock()
        retriever.retrieve.return_value = [make_chunk()]
        engine = make_engine(store=store, retriever=retriever, packs={"myapp": pack})

        with patch("core.llm.client.complete_json") as mock_complete_json:
            mock_complete_json.return_value = FakeSchema(result="data")
            with pytest.raises(ValueError, match="domain rule violated"):
                engine.run_task("myapp", "test_task", "doc1")
