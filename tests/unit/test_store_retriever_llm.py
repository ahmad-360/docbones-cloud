"""Unit tests for MemoryStore, Retriever and LLMClient (Gemini backend)."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import BaseModel

from core.exceptions import LLMOutputError
from core.llm.client import GeminiBackend, LLMClient, extract_json
from core.models import Chunk
from core.rag.retriever import Retriever
from core.store.memory_store import MemoryStore as ProductionMemoryStore
from tests.fakes import FakeEmbedder, MemoryStore, ScriptedBackend

A, B = "a" * 64, "b" * 64


def chunk(doc_id: str, page: int, text: str) -> Chunk:
    return Chunk(
        doc_id=doc_id,
        page=page,
        text=text,
        metadata={"doc_id": doc_id, "page": str(page), "doc_type": "pdf"},
    )


# ----------------------------------------------------------------------------- MemoryStore (production)


@pytest.fixture
def mem_store() -> ProductionMemoryStore:
    return ProductionMemoryStore(FakeEmbedder())  # type: ignore[arg-type]


def test_memory_store_add_search_exists_delete(mem_store: ProductionMemoryStore) -> None:
    mem_store.add([])
    assert not mem_store.exists(A)
    mem_store.add([chunk(A, 1, "automatic renewal clause"), chunk(B, 2, "photosynthesis lecture")])
    assert mem_store.exists(A) and mem_store.exists(B)
    found = mem_store.search("renewal", k=5, filter={"doc_id": A})
    assert [c.doc_id for c in found] == [A]
    assert found[0].page == 1
    mem_store.delete(A)
    mem_store.delete(A)  # no-op
    assert not mem_store.exists(A)
    assert mem_store.search("renewal", k=5, filter={"doc_id": A}) == []


def test_memory_store_add_overwrites_same_doc(mem_store: ProductionMemoryStore) -> None:
    mem_store.add([chunk(A, 1, "old text"), chunk(A, 2, "old text two")])
    mem_store.add([chunk(A, 1, "new text")])
    results = [c.text for c in mem_store.search("text", k=10, filter={"doc_id": A})]
    assert results == ["new text"]


def test_no_chromadb_imports_anywhere() -> None:
    """Confirm chromadb has been fully removed from every non-store file."""
    root = Path(__file__).resolve().parents[2]
    offenders = [
        p
        for p in [
            *root.glob("core/**/*.py"),
            *root.glob("api/**/*.py"),
            *root.glob("apps/**/*.py"),
            *root.glob("*.py"),
        ]
        if "import chromadb" in p.read_text(encoding="utf-8", errors="ignore")
    ]
    assert offenders == [], f"Unexpected chromadb imports: {offenders}"


def test_no_sentence_transformers_imports_anywhere() -> None:
    """Confirm sentence-transformers has been fully removed."""
    root = Path(__file__).resolve().parents[2]
    offenders = [
        p
        for p in [
            *root.glob("core/**/*.py"),
            *root.glob("api/**/*.py"),
            *root.glob("*.py"),
        ]
        if "sentence_transformers" in p.read_text(encoding="utf-8", errors="ignore")
        or "SentenceTransformer" in p.read_text(encoding="utf-8", errors="ignore")
    ]
    assert offenders == [], f"Unexpected sentence_transformers imports: {offenders}"


# ----------------------------------------------------------------------------- retriever


def test_retriever_annotates_and_filters() -> None:
    store = MemoryStore()
    store.add([chunk(A, 3, "liability without limit"), chunk(B, 1, "liability cap")])
    result = Retriever(store).retrieve("liability", k=5, filter={"doc_id": A})
    assert store.last_filter == {"doc_id": A}
    assert len(result) == 1
    assert result[0].text.endswith(f"[{A}, page 3]")


def test_retriever_returns_fewer_than_k_without_error() -> None:
    store = MemoryStore()
    store.add([chunk(A, 1, "one")])
    assert len(Retriever(store).retrieve("one", k=10)) == 1


def test_annotate_unknown_metadata() -> None:
    bare = Chunk.model_construct(id="x", doc_id=A, page=1, text="t", metadata={})
    assert Retriever._annotate(bare).text == "t [unknown, page unknown]"


def test_mmr_prefers_diverse_chunks() -> None:
    store = MemoryStore()
    store.add(
        [
            chunk(A, 1, "renewal renewal renewal term"),
            chunk(A, 2, "renewal renewal renewal term"),
            chunk(A, 3, "renewal term notice payment"),
        ]
    )
    pages = [c.page for c in Retriever(store).retrieve("renewal term", k=2)]
    assert 3 in pages


# ----------------------------------------------------------------------------- LLM client


class Answer(BaseModel):
    answer: str
    source_page: int


def test_complete_json_first_try() -> None:
    backend = ScriptedBackend('```json\n{"answer": "yes", "source_page": 2}\n```')
    result = LLMClient(backend).complete_json("q", Answer)
    assert result == Answer(answer="yes", source_page=2)
    assert len(backend.prompts) == 1


def test_complete_json_retries_once_with_error() -> None:
    backend = ScriptedBackend("not json", '{"answer": "ok", "source_page": 1}')
    assert LLMClient(backend).complete_json("q", Answer).answer == "ok"
    assert "previous answer was invalid" in backend.prompts[1]


def test_complete_json_fails_after_two_bad_answers() -> None:
    backend = ScriptedBackend('{"answer": 1}', "nope")
    with pytest.raises(LLMOutputError):
        LLMClient(backend).complete_json("q", Answer)


def test_extract_json_ignores_chatter() -> None:
    assert extract_json('Sure! {"a": {"b": 1}} hope it helps') == '{"a": {"b": 1}}'


def test_gemini_backend_needs_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        GeminiBackend()


def test_gemini_backend_calls_generate_content(monkeypatch: pytest.MonkeyPatch) -> None:
    from core.llm import client as llm_mod

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.0-flash-lite")
    seen: dict = {}

    class FakeResponse:
        status_code = 200

        def raise_for_status(self) -> None: ...

        def json(self) -> dict:
            return {
                "candidates": [
                    {"content": {"parts": [{"text": '{"answer": "ok", "source_page": 1}'}]}}
                ]
            }

    def fake_post(url: str, json: dict, headers: dict, timeout: float) -> FakeResponse:
        seen.update(url=url, key=headers["x-goog-api-key"])
        return FakeResponse()

    monkeypatch.setattr(llm_mod.httpx, "post", fake_post)
    backend = GeminiBackend()
    result = LLMClient(backend).complete_json("q", Answer)
    assert result.answer == "ok"
    assert "gemini-2.0-flash-lite:generateContent" in seen["url"]
    assert seen["key"] == "test-key"


def test_no_other_module_calls_removed_sdks() -> None:
    """Confirm boto3, ollama SDK, and bedrock-runtime are not imported outside client.py."""
    root = Path(__file__).resolve().parents[2]
    removed_patterns = ("import boto3", "import ollama", "bedrock-runtime")
    offenders = [
        p
        for p in [*root.glob("core/**/*.py"), *root.glob("api/**/*.py"), *root.glob("*.py")]
        if p.name != "client.py"
        and any(s in p.read_text(encoding="utf-8", errors="ignore") for s in removed_patterns)
    ]
    assert offenders == []
