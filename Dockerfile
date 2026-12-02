# ── DocBones — production image ──────────────────────────────────────────────
# Base: python:3.11-slim (~130 MB)
# Final image estimate: ~350–450 MB (PyMuPDF + Tesseract + Gradio + FastAPI)
# No torch, no sentence-transformers, no ChromaDB, no Ollama.
# All ML heavy-lifting is done by the Gemini API.
# ─────────────────────────────────────────────────────────────────────────────
FROM python:3.11-slim

# --- system packages ---------------------------------------------------------
# tesseract-ocr: OCR fallback for image-only PDF pages
# tesseract-ocr-fra: French language pack (fra+eng used in pdf loader)
# libglib2.0-0 / libgl1: required by PyMuPDF at runtime
RUN apt-get update && apt-get install -y --no-install-recommends \
        tesseract-ocr \
        tesseract-ocr-fra \
        libglib2.0-0 \
        libgl1 \
    && rm -rf /var/lib/apt/lists/*

# --- Python dependencies -----------------------------------------------------
WORKDIR /app
COPY pyproject.toml ./

# Install only the declared dependencies (no dev extras, no editable install).
# uv is the fastest resolver/installer; we install it via pip once then remove pip.
RUN pip install --no-cache-dir uv \
    && uv pip install --no-cache --system \
        "pymupdf<2" \
        pytesseract \
        Pillow \
        python-docx \
        "pandas>=2.0" \
        openpyxl \
        fastapi \
        "uvicorn[standard]" \
        fastmcp \
        gradio \
        "pydantic>=2.0" \
        pyyaml \
        python-dotenv \
        httpx

# --- application source ------------------------------------------------------
COPY core/   ./core/
COPY api/    ./api/
COPY apps/   ./apps/
COPY mcp_server.py ./
COPY ui_gradio.py ./

# --- runtime configuration ---------------------------------------------------
# PORT is read by the entrypoint; cloud platforms inject it automatically.
ENV PORT=8000
EXPOSE 8000

# Run as an unprivileged user for defence-in-depth.
RUN useradd --no-create-home --shell /bin/false appuser
USER appuser

# Start the FastAPI server. Uvicorn reads $PORT at runtime.
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
