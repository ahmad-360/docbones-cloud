"""Exception hierarchy for the DocBones engine."""

from __future__ import annotations


class DocBonesError(Exception):
    """Base class for all DocBones engine errors."""


class DocumentLoadError(DocBonesError):
    """PDF file corrupt or OCR failure."""


class LoaderError(DocBonesError):
    """DOCX, XLSX, or CSV parse failure."""


class StoreError(DocBonesError):
    """Chroma collection unavailable."""
