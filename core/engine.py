from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from core.models import AnswerWithCitations, Citation, Page
from core.packs import PackConfig
from core.processing.chunker import TextChunker
from core.processing.cleaner import TextCleaner
from core.rag.retriever import Retriever
from core.registry import load_any
from core.store.chroma_store import ChromaStore

IngestionStatus = Literal["pending", "ready", "error"]

# Pattern to detect [<anything>, page <int>] in LLM responses
_CITATION_RE = re.compile(r"\[([^\]]+),\s*page\s+(\d+)\]", re.IGNORECASE)

_ASK_K = 10  # default k for ask()


class Engine:
    """Central orchestrator for DocBones.

    Coordinates ingestion, retrieval, and task execution.
    Contains NO domain logic — all domain knowledge lives in App Packs.

    Args:
        store: ChromaStore instance.
        retriever: Retriever instance.
        packs: Mapping of pack name → PackConfig, populated by core.packs.load_packs().
        cleaner: TextCleaner instance (optional; defaults to a standard one).
        chunker: TextChunker instance (optional; defaults to a standard one).
    """

    def __init__(
        self,
        store: ChromaStore,
        retriever: Retriever,
        packs: dict[str, PackConfig],
        cleaner: TextCleaner | None = None,
        chunker: TextChunker | None = None,
    ) -> None:
        self._store = store
        self._retriever = retriever
        self._packs = packs
        self._cleaner = cleaner or TextCleaner()
        self._chunker = chunker or TextChunker()
        # In-memory ingestion status: doc_id → status
        self._status: dict[str, IngestionStatus] = {}

    # ------------------------------------------------------------------
    # Ingestion
    # ------------------------------------------------------------------

    def ingest(self, path: Path) -> str:
        """Ingest a file: load → clean → chunk → embed → store.

        Returns the doc_id immediately if the file is already indexed.

        Args:
            path: Path to the file to ingest.

        Returns:
            SHA-256 hex doc_id.

        Raises:
            FileNotFoundError: If path does not exist.
            DocumentLoadError: If the file cannot be parsed.
            StoreError: If the vector store is unavailable.
        """
        raw_bytes = path.read_bytes()
        doc_id = hashlib.sha256(raw_bytes).hexdigest()

        if self._store.exists(doc_id):
            return doc_id

        self._status[doc_id] = "pending"
        try:
            doc = load_any(path)
            page_pairs = [(p.number, p.text) for p in doc.pages]
            cleaned_pairs = self._cleaner.clean_pages(page_pairs)
            # Update page texts in-place for chunking
            cleaned_pages = []
            for page, (_, cleaned_text) in zip(doc.pages, cleaned_pairs, strict=True):
                cleaned_pages.append(
                    Page(
                        number=page.number,
                        text=cleaned_text,
                        ocr_used=page.ocr_used,
                        confidence=page.confidence,
                        metadata=page.metadata,
                    )
                )
            chunks = self._chunker.chunk(doc_id, doc.doc_type.value, cleaned_pages)
            if chunks:
                self._store.add(chunks)
            self._status[doc_id] = "ready"
        except Exception:
            self._status[doc_id] = "error"
            raise
        return doc_id

    def get_status(self, doc_id: str) -> IngestionStatus:
        """Return current ingestion status for doc_id.

        Returns 'pending' for unknown doc_ids (not yet seen).
        """
        return self._status.get(doc_id, "pending")

    # ------------------------------------------------------------------
    # Ask
    # ------------------------------------------------------------------

    def ask(self, doc_id: str, question: str) -> AnswerWithCitations:
        """Answer a free question about an ingested document.

        Retrieves relevant chunks, calls the LLM, parses citations.
        Retries once if no citation pattern is found.

        Args:
            doc_id: SHA-256 doc_id of the document to query.
            question: Free-text question.

        Returns:
            AnswerWithCitations with answer text and citation list.

        Raises:
            ValueError: If doc_id is not in the vector store.
        """
        if not self._store.exists(doc_id):
            raise ValueError(f"Document {doc_id!r} not found in the vector store.")

        chunks = self._retriever.retrieve(question, k=_ASK_K, filter={"doc_id": doc_id})
        prompt = self._build_ask_prompt(question, chunks)

        from core.llm import client as llm

        answer_text = llm.complete(prompt)
        citations = self._parse_citations(answer_text)

        if not citations:
            answer_text = llm.complete(prompt)
            citations = self._parse_citations(answer_text)

        if not citations:
            return AnswerWithCitations(answer="not found in document", citations=[])

        return AnswerWithCitations(answer=answer_text, citations=citations)

    # ------------------------------------------------------------------
    # run_task
    # ------------------------------------------------------------------

    def run_task(
        self,
        app: str,
        task: str,
        doc_id: str,
        question: str | None = None,
    ) -> BaseModel:
        """Run an App Pack task against an ingested document.

        Args:
            app: App Pack name (matches directory name).
            task: Task id (as declared in app.yaml).
            doc_id: SHA-256 doc_id of the document.
            question: Optional free-text question (substituted into {question} in prompt).

        Returns:
            Validated Pydantic model instance of the task's output class.

        Raises:
            ValueError: If app or task name is not registered, or python_check fails.
            RuntimeError: If the LLM backend raises a hard error.
        """
        if app not in self._packs:
            raise ValueError(f"App pack {app!r} is not registered.")
        pack = self._packs[app]

        task_config = next((t for t in pack.tasks if t.id == task), None)
        if task_config is None:
            raise ValueError(f"Task {task!r} not found in pack {app!r}.")

        chunks = self._retriever.retrieve(
            question or "",
            k=task_config.retrieval_k,
            filter=task_config.retrieval_filter or {"doc_id": doc_id},
        )
        context = "\n\n".join(c.text for c in chunks)
        prompt_template = task_config.prompt_path.read_text(encoding="utf-8")
        prompt = prompt_template.replace("{context}", context).replace("{question}", question or "")

        from core.llm import client as llm

        result = llm.complete_json(prompt, task_config.output_class)

        if task_config.python_check_fn is not None:
            task_config.python_check_fn(result)

        return result

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _build_ask_prompt(self, question: str, chunks: list) -> str:
        """Build an ask prompt from retrieved chunks and the question."""
        context = "\n\n".join(c.text for c in chunks)
        return (
            "Use only the information in the context below. Do not use outside knowledge.\n"
            "For every fact you include, cite the page number in brackets, e.g. [doc_id, page 3].\n"
            "If the information is not present in the context, write 'not found in document'.\n\n"
            f"## Context\n{context}\n\n"
            f"## Question\n{question}"
        )

    def _parse_citations(self, text: str) -> list[Citation]:
        """Extract [doc_id, page N] citation patterns from LLM response text."""
        citations = []
        for match in _CITATION_RE.finditer(text):
            doc_id_part = match.group(1).strip()
            page_num = int(match.group(2))
            citations.append(Citation(doc_id=doc_id_part, page=page_num))
        return citations
