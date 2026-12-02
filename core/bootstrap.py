"""Builds the single Engine shared by the API, the MCP server and the Gradio UI.

Storage is intentionally ephemeral: uploaded files land in /tmp (or a system temp
directory) and the vector store lives in process memory. Container restarts start
fresh — which is correct for a stateless cloud deployment.
"""

from __future__ import annotations

import logging
import os
import tempfile
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

from core.engine import Engine
from core.llm.client import LLMClient
from core.packs import load_packs
from core.processing.embedder import TextEmbedder
from core.rag.retriever import Retriever
from core.store.memory_store import MemoryStore

ROOT = Path(__file__).resolve().parent.parent
APPS_DIR = ROOT / "apps"

# Uploads land in the OS temp directory so they survive for the lifetime of the
# request but do not accumulate across container restarts.
UPLOAD_DIR = Path(tempfile.gettempdir()) / "docbones_uploads"

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")


@lru_cache(maxsize=1)
def build_engine() -> Engine:
    """Create the process-wide Engine: Gemini embedder, in-memory store, packs, LLM.

    Returns:
        A fully wired Engine instance. Called once per process (lru_cache).
    """
    load_dotenv(ROOT / ".env")
    embedder = TextEmbedder()
    store = MemoryStore(embedder)
    return Engine(
        store=store,
        retriever=Retriever(store),
        packs=load_packs(APPS_DIR),
        llm=LLMClient(),
        # No persistent metadata path — metadata lives in memory only.
        metadata_path=None,
    )
