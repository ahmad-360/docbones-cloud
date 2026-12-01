"""DocBones FastAPI application.

Endpoints:
  POST /documents/upload    — Upload a file; ingestion runs in background.
  GET  /documents/{id}      — Document metadata + ingestion status.
  POST /documents/{id}/ask  — Free question with citations.
  POST /{pack}/{doc_id}/{task} — App Pack task routes (auto-registered).
"""

from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from core.engine import Engine, IngestionStatus
from core.models import Citation

# ---------------------------------------------------------------------------
# Request / response models (all Pydantic v2)
# ---------------------------------------------------------------------------


class UploadResponse(BaseModel):
    """Response from POST /documents/upload."""

    doc_id: str
    status: str = "processing"


class DocumentStatusResponse(BaseModel):
    """Response from GET /documents/{id}."""

    doc_id: str
    filename: str | None = None
    doc_type: str | None = None
    ingestion_status: IngestionStatus
    page_count: int | None = None


class AskRequest(BaseModel):
    """Request body for POST /documents/{id}/ask."""

    question: str = Field(min_length=1, max_length=2000)


class AskResponse(BaseModel):
    """Response from POST /documents/{id}/ask."""

    answer: str
    citations: list[Citation]


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------

_ALLOWED_EXTENSIONS = frozenset({".pdf", ".docx", ".xlsx", ".csv"})
_MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB


def create_app(engine: Engine | None = None) -> FastAPI:
    """Create and configure the FastAPI application.

    Args:
        engine: Engine instance to use (injected for testing; defaults to
                production engine built at startup).

    Returns:
        Configured FastAPI application.
    """
    app = FastAPI(
        title="DocBones",
        description="The engine is the skeleton. Your app is the costume.",
        version="0.1.0",
    )

    # Per-request document metadata (filename, doc_type, path)
    _doc_meta: dict[str, dict] = {}

    # Lazy engine initialisation for production
    _engine_ref: list[Engine] = []

    def get_engine() -> Engine:
        if engine is not None:
            return engine
        if not _engine_ref:
            from api.app_state import build_engine
            from core.packs import register_routes

            _engine_ref.append(build_engine())
            register_routes(_engine_ref[0]._packs, app, _engine_ref[0])
        return _engine_ref[0]

    # ------------------------------------------------------------------
    # Routes
    # ------------------------------------------------------------------

    @app.post("/documents/upload", response_model=UploadResponse, tags=["documents"])
    async def upload_document(
        background_tasks: BackgroundTasks,
        file: UploadFile = File(...),
    ) -> UploadResponse:
        """Upload a document for ingestion.

        Ingestion runs in the background. Poll GET /documents/{id} for status.
        Accepts: PDF, DOCX, XLSX, CSV. Max size: 50 MB.
        """
        suffix = Path(file.filename or "").suffix.lower()
        if suffix not in _ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"Unsupported file type {suffix!r}. "
                    f"Allowed: {', '.join(sorted(_ALLOWED_EXTENSIONS))}"
                ),
            )

        content = await file.read()
        if len(content) > _MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=422, detail="File exceeds 50 MB limit.")

        doc_id = hashlib.sha256(content).hexdigest()
        tmp_dir = Path(tempfile.gettempdir()) / "docbones_uploads"
        tmp_dir.mkdir(exist_ok=True)
        tmp_path = tmp_dir / f"{doc_id}{suffix}"
        tmp_path.write_bytes(content)

        _doc_meta[doc_id] = {
            "filename": file.filename,
            "doc_type": suffix.lstrip("."),
            "path": str(tmp_path),
        }

        def _ingest() -> None:
            eng = get_engine()
            try:
                eng.ingest(tmp_path)
            except Exception:
                pass  # Engine.ingest sets status to "error" on failure

        background_tasks.add_task(_ingest)
        get_engine()._status[doc_id] = "pending"

        return UploadResponse(doc_id=doc_id, status="processing")

    @app.get("/documents/{doc_id}", response_model=DocumentStatusResponse, tags=["documents"])
    async def get_document(doc_id: str) -> DocumentStatusResponse:
        """Return metadata and ingestion status for a document."""
        eng = get_engine()
        if doc_id not in _doc_meta and doc_id not in eng._status:
            raise HTTPException(status_code=404, detail=f"Document {doc_id!r} not found.")
        meta = _doc_meta.get(doc_id, {})
        return DocumentStatusResponse(
            doc_id=doc_id,
            filename=meta.get("filename"),
            doc_type=meta.get("doc_type"),
            ingestion_status=eng.get_status(doc_id),
        )

    @app.post("/documents/{doc_id}/ask", response_model=AskResponse, tags=["documents"])
    async def ask_document(doc_id: str, body: AskRequest) -> AskResponse:
        """Ask a free-text question about an ingested document."""
        eng = get_engine()
        status = eng.get_status(doc_id)
        if status in ("pending", "error"):
            raise HTTPException(
                status_code=409,
                detail=f"Document {doc_id!r} is not ready for querying (status: {status}).",
            )
        try:
            result = eng.ask(doc_id, body.question)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return AskResponse(answer=result.answer, citations=result.citations)

    return app


# ---------------------------------------------------------------------------
# Production entry point
# ---------------------------------------------------------------------------

app = create_app()
