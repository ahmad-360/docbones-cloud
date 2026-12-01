"""Gate 2 integration test.

Requires:
- Ollama running at OLLAMA_BASE_URL (default http://localhost:11434)
- intfloat/multilingual-e5-base loadable from sentence-transformers

Skip automatically if Ollama is not reachable.
Marked @pytest.mark.integration — excluded from default unit test runs.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

# ---------------------------------------------------------------------------
# Set Ollama backend BEFORE any llm module imports.
# client.py selects the backend once at module import time, so this must
# happen before any line that transitively imports core.llm.client.
# ---------------------------------------------------------------------------
os.environ.setdefault("LLM_BACKEND", "ollama")
os.environ.setdefault("OLLAMA_MODEL_ID", "llama3.1")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _ollama_available() -> bool:
    """Return True if Ollama is reachable at OLLAMA_BASE_URL."""
    try:
        import ollama

        host = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
        client = ollama.Client(host=host)
        client.list()
        return True
    except Exception:
        return False


def _get_contract_path() -> Path:
    """Return path to sample_contract.pdf, generating it if absent."""
    p = Path("data/samples/sample_contract.pdf")
    if not p.exists():
        subprocess.run(
            [sys.executable, "scripts/create_samples.py"],
            check=False,
        )
    return p


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def engine(tmp_path_factory: pytest.TempPathFactory):
    """Build a real Engine with an isolated Chroma store (temp dir)."""
    # Reset the embedder singleton so this module-scoped fixture gets a fresh
    # load (guards against other tests having already set it differently).
    import core.processing.embedder as _emb_mod

    _emb_mod._MODEL = None

    chroma_dir = str(tmp_path_factory.mktemp("chroma_gate2"))
    os.environ["CHROMA_PATH"] = chroma_dir
    os.environ["CHROMA_COLLECTION"] = "gate2_test"

    try:
        from core.processing.embedder import TextEmbedder

        embedder = TextEmbedder()
    except Exception as exc:
        pytest.skip(f"Cannot load sentence-transformers model: {exc}")

    from core.engine import Engine
    from core.packs import load_packs
    from core.rag.retriever import Retriever
    from core.store.chroma_store import ChromaStore

    store = ChromaStore(
        embedder=embedder,
        collection_name="gate2_test",
        persist_path=chroma_dir,
    )
    retriever = Retriever(store=store)
    packs = load_packs(Path("apps"))
    return Engine(store=store, retriever=retriever, packs=packs)


@pytest.fixture(scope="module")
def api_client(engine):
    """FastAPI TestClient backed by the real engine, with pack routes registered."""
    from fastapi.testclient import TestClient

    from api.main import create_app
    from core.packs import register_routes

    app = create_app(engine=engine)
    # create_app does not register pack routes when engine is injected
    # (it only registers them lazily via build_engine in production).
    # We register them here explicitly.
    register_routes(engine._packs, app, engine)
    return TestClient(app), engine


# ---------------------------------------------------------------------------
# Gate 2 tests
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_gate2_contract_pdf_exists() -> None:
    """data/samples/sample_contract.pdf exists (or can be generated) for the demo."""
    p = _get_contract_path()
    assert p.exists(), (
        "Sample contract PDF missing. Run: uv run python scripts/create_samples.py"
    )


@pytest.mark.integration
@pytest.mark.skipif(not _ollama_available(), reason="Ollama not running")
def test_gate2_upload_contract_and_get_clauses(api_client, tmp_path: Path) -> None:
    """Gate 2: upload PDF contract via API → legal/clauses returns cited clauses.

    Every clause in the response must have a source_page field that is an
    integer greater than zero.
    """
    client, engine = api_client
    contract_path = _get_contract_path()

    if not contract_path.exists():
        pytest.skip("Sample contract PDF not found and could not be generated.")

    # 1. Upload the contract ------------------------------------------------
    with contract_path.open("rb") as f:
        upload_resp = client.post(
            "/documents/upload",
            files={"file": ("sample_contract.pdf", f, "application/pdf")},
        )
    assert upload_resp.status_code == 200, f"Upload failed: {upload_resp.text}"
    doc_id = upload_resp.json()["doc_id"]

    # 2. Poll until ingestion is complete (up to 60 s) ----------------------
    deadline = time.time() + 60
    while time.time() < deadline:
        status_resp = client.get(f"/documents/{doc_id}")
        assert status_resp.status_code == 200, f"Status check failed: {status_resp.text}"
        status = status_resp.json()["ingestion_status"]
        if status == "ready":
            break
        if status == "error":
            pytest.fail(f"Ingestion failed for doc_id={doc_id}")
        time.sleep(1)
    else:
        pytest.fail("Ingestion did not complete within 60 seconds")

    # 3. Run the clauses task -----------------------------------------------
    clauses_resp = client.post(f"/legal/{doc_id}/clauses", json={})
    assert clauses_resp.status_code == 200, f"Clauses task failed: {clauses_resp.text}"

    data = clauses_resp.json()

    # 4. Structural assertions ----------------------------------------------
    assert "clauses" in data, f"Response missing 'clauses' key: {data}"
    clauses = data["clauses"]
    assert len(clauses) >= 1, f"Expected at least one clause, got: {clauses}"

    # 5. Gate 2 assertion: every clause has source_page > 0 ----------------
    for clause in clauses:
        assert "source_page" in clause, f"Clause missing 'source_page': {clause}"
        assert isinstance(clause["source_page"], int), (
            f"source_page is not an int in clause: {clause}"
        )
        assert clause["source_page"] > 0, (
            f"source_page is zero or negative in clause: {clause}"
        )

    # 6. Disclaimer must be present (legal-disclaimer rule) ----------------
    assert "disclaimer" in data, (
        f"Response missing 'disclaimer' field — legal-disclaimer rule violated: {data}"
    )

    # 7. Print results for the demo ----------------------------------------
    risk_map = {"low": "Safe 🕯️", "medium": "Haunted 👻", "high": "Deadly 💀"}
    print(f"\n=== GATE 2 RESULT: {len(clauses)} clauses found ===")
    for c in clauses:
        display_risk = risk_map.get(c.get("risk_level", ""), c.get("risk_level", "?"))
        print(
            f"  [{display_risk}] {c['clause_type']} (page {c['source_page']}): "
            f"{c['text'][:80]}..."
        )
    if data.get("disclaimer"):
        print(f"\n  ⚠️  {data['disclaimer']}")
