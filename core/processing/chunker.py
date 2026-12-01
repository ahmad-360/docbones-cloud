"""Text chunker that splits cleaned page text into overlapping word-bounded chunks.

Heading lines (ATX or Setext) always start a new chunk.
"""

from __future__ import annotations

import re
import uuid

from core.models import Chunk, Page

ATX_HEADING_RE = re.compile(r"^#{1,6}\s+\S")
SETEXT_HEADING_RE = re.compile(r"^[=\-]+$")


class TextChunker:
    """Split cleaned page text into overlapping word-bounded chunks.

    Heading lines (ATX or Setext) always start a new chunk.

    Attributes:
        MAX_WORDS: Default maximum words per chunk.
        OVERLAP_WORDS: Default overlap words between consecutive chunks.
    """

    MAX_WORDS: int = 600
    OVERLAP_WORDS: int = 100

    def __init__(
        self,
        max_words: int = MAX_WORDS,
        overlap_words: int = OVERLAP_WORDS,
    ) -> None:
        """Args:
        max_words: Maximum words per chunk (default 600).
        overlap_words: Words of overlap between consecutive chunks (default 100).
        """
        self.max_words = max_words
        self.overlap_words = overlap_words

    def chunk(self, doc_id: str, doc_type: str, pages: list[Page]) -> list[Chunk]:
        """Split all pages into Chunks with correct provenance metadata.

        Args:
            doc_id: SHA-256 doc id propagated to every chunk's metadata.
            doc_type: DocType string propagated to every chunk's metadata.
            pages: Pages to chunk in order.

        Returns:
            Flat list of Chunk objects with UUIDs, doc_id, page, metadata.
        """
        result: list[Chunk] = []
        for page in pages:
            result.extend(self._split_page(doc_id, doc_type, page))
        return result

    def _split_page(self, doc_id: str, doc_type: str, page: Page) -> list[Chunk]:
        """Split one page into chunks, forcing breaks at headings.

        Returns [] for empty/whitespace-only text.
        """
        text = page.text
        if not text or not text.strip():
            return []

        lines = text.splitlines()
        chunks: list[Chunk] = []
        current_words: list[str] = []

        def flush(words: list[str]) -> None:
            """Emit a chunk from the given words list."""
            if not words:
                return
            chunk_text = " ".join(words)
            chunks.append(
                Chunk(
                    id=str(uuid.uuid4()),
                    doc_id=doc_id,
                    page=page.number,
                    text=chunk_text,
                    metadata={
                        "doc_id": doc_id,
                        "page": str(page.number),
                        "doc_type": doc_type,
                    },
                )
            )

        for line in lines:
            line_words = line.split()
            is_heading = bool(ATX_HEADING_RE.match(line)) or bool(
                SETEXT_HEADING_RE.match(line) and line.strip()
            )

            if is_heading and current_words:
                # Force flush before heading
                flush(current_words)
                # Start new chunk with overlap from previous
                current_words = current_words[-self.overlap_words :] + line_words
            else:
                current_words.extend(line_words)

            # Flush if over word limit
            while len(current_words) > self.max_words:
                flush(current_words[: self.max_words])
                current_words = current_words[self.max_words - self.overlap_words :]

        flush(current_words)
        return chunks

    def _is_heading(self, line: str) -> bool:
        """Return True if line is an ATX or Setext heading.

        Args:
            line: A single line of text.

        Returns:
            True if the line matches ATX (^#{1,6}\\s+\\S) or Setext heading pattern.
        """
        if ATX_HEADING_RE.match(line):
            return True
        stripped = line.strip()
        return bool(stripped) and bool(SETEXT_HEADING_RE.match(stripped))

    def _words(self, text: str) -> list[str]:
        """Tokenize text into words by splitting on whitespace.

        Args:
            text: Input text.

        Returns:
            List of non-empty word tokens.
        """
        return text.split()
