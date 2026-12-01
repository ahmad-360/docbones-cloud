"""Unit tests for api/main.py using FastAPI TestClient with injected mock Engine."""

from __future__ import annotations

import hashlib
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from core.models import AnswerWithCitations, Citation


def make_mock_engine(
    status: str = "ready",
    ask_result: AnswerWithCitations | None = None,
) -> MagicMock:
    """Build a MagicMock that satisfies the Engine interface used by create_app."""
    engine = MagicMock()
    engine.get_status.return_value = status
    engine._status = {}
    engine._packs = {}
    if ask_result is None:
        ask_result = AnswerWithCitations(
            answer="The answer [sha256doc, page 2].",
            citations=[Citation(doc_id="sha256doc", page=2)],
        )
    engine.ask.return_value = ask_result
    return engine


@pytest.fixture()
def client():
    engine = make_mock_engine()
    app = create_app(engine=engine)
    return TestClient(app), engine


class TestUpload:
    def test_upload_pdf_returns_doc_id_and_processing(self):
        import fitz

        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((50, 100), "X" * 60, fontsize=12)
        pdf_bytes = doc.tobytes()
        doc.close()

        engine = make_mock_engine()
        engine.ingest.return_value = hashlib.sha256(pdf_bytes).hexdigest()
        app = create_app(engine=engine)
        c = TestClient(app)

        response = c.post(
            "/documents/upload",
            files={"file": ("contract.pdf", pdf_bytes, "application/pdf")},
        )
        assert response.status_code == 200
        data = response.json()
        assert "doc_id" in data
        assert data["status"] == "processing"

    def test_upload_unsupported_type_returns_422(self):
        engine = make_mock_engine()
        app = create_app(engine=engine)
        c = TestClient(app)
        response = c.post(
            "/documents/upload",
            files={"file": ("report.txt", b"hello", "text/plain")},
        )
        assert response.status_code == 422

    def test_upload_too_large_returns_422(self):
        engine = make_mock_engine()
        app = create_app(engine=engine)
        c = TestClient(app)
        big_content = b"a" * (51 * 1024 * 1024)
        response = c.post(
            "/documents/upload",
            files={"file": ("big.pdf", big_content, "application/pdf")},
        )
        assert response.status_code == 422


class TestGetDocument:
    def test_returns_404_for_unknown_doc(self, client):
        c, engine = client
        response = c.get("/documents/unknowndocid")
        assert response.status_code == 404

    def test_returns_status_for_known_doc(self):
        engine = make_mock_engine(status="ready")
        engine._status = {"sha256abc": "ready"}
        app = create_app(engine=engine)
        c = TestClient(app)
        response = c.get("/documents/sha256abc")
        assert response.status_code == 200
        assert response.json()["ingestion_status"] == "ready"


class TestAsk:
    def test_ask_returns_answer_and_citations(self):
        engine = make_mock_engine(status="ready")
        engine._status = {"sha256abc": "ready"}
        app = create_app(engine=engine)
        c = TestClient(app)
        response = c.post(
            "/documents/sha256abc/ask",
            json={"question": "What is the liability clause?"},
        )
        assert response.status_code == 200
        data = response.json()
        assert "answer" in data
        assert "citations" in data

    def test_ask_returns_409_when_pending(self):
        engine = make_mock_engine(status="pending")
        engine._status = {"sha256abc": "pending"}
        app = create_app(engine=engine)
        c = TestClient(app)
        response = c.post(
            "/documents/sha256abc/ask",
            json={"question": "question"},
        )
        assert response.status_code == 409

    def test_ask_returns_409_when_error(self):
        engine = make_mock_engine(status="error")
        engine._status = {"sha256abc": "error"}
        app = create_app(engine=engine)
        c = TestClient(app)
        response = c.post(
            "/documents/sha256abc/ask",
            json={"question": "question"},
        )
        assert response.status_code == 409

    def test_ask_empty_question_returns_422(self):
        engine = make_mock_engine(status="ready")
        engine._status = {"sha256abc": "ready"}
        app = create_app(engine=engine)
        c = TestClient(app)
        response = c.post(
            "/documents/sha256abc/ask",
            json={"question": ""},
        )
        assert response.status_code == 422
