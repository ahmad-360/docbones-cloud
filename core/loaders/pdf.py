"""PDF loader using PyMuPDF with pytesseract OCR fallback.

Pages with fewer than ``OCR_CHAR_THRESHOLD`` stripped characters are rendered
at ``OCR_DPI`` dpi and OCR'd with ``OCR_LANGS``.
"""

from __future__ import annotations

import hashlib
import io
import os
import shutil
from pathlib import Path

import fitz  # PyMuPDF
import pytesseract
from PIL import Image

from core.exceptions import DocumentLoadError
from core.models import DocType, Document, Page
from core.registry import BaseLoader, register_loader

OCR_CHAR_THRESHOLD: int = 50  # pages with fewer stripped chars trigger OCR
OCR_DPI: int = 300
OCR_LANGS: str = "fra+eng"
WINDOWS_TESSERACT: Path = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")


def find_tesseract() -> str | None:
    """Return the Tesseract executable to use, or None if it cannot be found.

    Order: the ``TESSERACT_CMD`` env var, the ``tesseract`` binary on PATH, then the
    default Windows install location.
    """
    explicit = os.environ.get("TESSERACT_CMD")
    if explicit:
        return explicit
    on_path = shutil.which("tesseract")
    if on_path:
        return on_path
    if WINDOWS_TESSERACT.exists():
        return str(WINDOWS_TESSERACT)
    return None


_TESSERACT = find_tesseract()
if _TESSERACT:
    pytesseract.pytesseract.tesseract_cmd = _TESSERACT


@register_loader
class PDFLoader(BaseLoader):
    """Load a PDF file using PyMuPDF with pytesseract OCR fallback.

    Pages with fewer than ``OCR_CHAR_THRESHOLD`` characters (after stripping)
    are rendered at ``OCR_DPI`` dpi and OCR'd with languages ``OCR_LANGS``.
    """

    extensions = [".pdf"]

    def load(self, path: Path) -> Document:
        """Load a PDF and return a Document with one Page per PDF page.

        Args:
            path: Path to the PDF file.

        Returns:
            Document with pages in order, doc_type=DocType.pdf.

        Raises:
            DocumentLoadError: If the file cannot be opened or OCR fails.
        """
        raw_bytes = path.read_bytes()
        doc_id = hashlib.sha256(raw_bytes).hexdigest()

        try:
            pdf = fitz.open(str(path))
        except Exception as exc:
            raise DocumentLoadError(f"Cannot open PDF {path}: {exc}") from exc

        pages: list[Page] = []
        try:
            for page_index in range(len(pdf)):
                fitz_page = pdf[page_index]
                page_number = page_index + 1
                raw_text = fitz_page.get_text()

                if self._needs_ocr(raw_text):
                    text, confidence = self._ocr_page(fitz_page, page_number)
                    pages.append(
                        Page(
                            number=page_number,
                            text=text,
                            ocr_used=True,
                            confidence=confidence,
                        )
                    )
                else:
                    pages.append(
                        Page(
                            number=page_number,
                            text=raw_text,
                            ocr_used=False,
                            confidence=1.0,
                        )
                    )
        finally:
            pdf.close()

        return Document(
            id=doc_id,
            filename=path.name,
            doc_type=DocType.pdf,
            pages=pages,
            metadata={},
        )

    def _needs_ocr(self, raw_text: str) -> bool:
        """Return True if stripped text length is below OCR_CHAR_THRESHOLD.

        Args:
            raw_text: Raw text extracted by PyMuPDF.

        Returns:
            True if fewer than OCR_CHAR_THRESHOLD characters after strip.
        """
        return len(raw_text.strip()) < OCR_CHAR_THRESHOLD

    def _ocr_page(self, page: fitz.Page, page_number: int) -> tuple[str, float]:
        """Render page at OCR_DPI and run pytesseract.

        Args:
            page: PyMuPDF page object.
            page_number: 1-based page number (for error messages).

        Returns:
            Tuple of (extracted_text, confidence_0_to_1).

        Raises:
            DocumentLoadError: If pytesseract fails.
        """
        try:
            mat = fitz.Matrix(OCR_DPI / 72, OCR_DPI / 72)
            clip = page.rect
            pix = page.get_pixmap(matrix=mat, clip=clip)
            img_bytes = pix.tobytes("png")
            img = Image.open(io.BytesIO(img_bytes))

            text: str = pytesseract.image_to_string(img, lang=OCR_LANGS)

            # Mean of word-level confidences (0–100) normalised to 0.0–1.0
            data: dict = pytesseract.image_to_data(
                img, lang=OCR_LANGS, output_type=pytesseract.Output.DICT
            )
            confidences = [c for c in data["conf"] if isinstance(c, (int, float)) and c >= 0]
            confidence = (sum(confidences) / len(confidences) / 100.0) if confidences else 0.0
            confidence = max(0.0, min(1.0, confidence))

            return text, confidence
        except Exception as exc:
            raise DocumentLoadError(f"OCR failed on page {page_number}: {exc}") from exc
