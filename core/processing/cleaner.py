from __future__ import annotations

import re

from core.models import Page  # noqa: F401  — only for type hints in clean_pages signature


class TextCleaner:
    """Normalise raw page text before chunking.

    Cleaning is applied in this fixed order:
      1. Header/footer stripping (across consecutive pages — only in clean_pages)
      2. Soft/hard-hyphen line-break joining
      3. Whitespace normalisation
      4. Paragraph boundary preservation
    """

    def __init__(self, compound_words: set[str] | None = None) -> None:
        """Args:
        compound_words: Known hyphenated compounds to preserve (e.g. {"well-known"}).
                        When None, all hard-hyphen line breaks are joined.
        """
        self._compound_words: set[str] = compound_words or set()

    def clean_pages(self, pages: list[tuple[int, str]]) -> list[tuple[int, str]]:
        """Clean a sequence of (page_number, text) pairs as a unit.

        Header/footer detection compares first/last non-empty lines across consecutive
        pages. A line is stripped when it appears in the same position on 3 or more
        consecutive pages (case-sensitive exact match after strip).

        Returns cleaned pairs in original order.
        """
        # Step 1: detect repeated headers/footers
        texts = self._strip_repeated_headers_footers(pages)
        # Steps 2-4 on each individual page text
        return [(num, self._clean_single(txt)) for num, txt in texts]

    def clean(self, text: str) -> str:
        """Clean a single text string (skips header/footer detection).

        Returns empty string for empty/whitespace-only input.
        """
        if not text or not text.strip():
            return ""
        return self._clean_single(text)

    # ------------------------------------------------------------------
    # Private helpers — applied in fixed order
    # ------------------------------------------------------------------

    def _clean_single(self, text: str) -> str:
        """Apply steps 2-4 to a single string."""
        text = self._join_hyphens(text)
        text = self._normalise_whitespace(text)
        text = self._preserve_paragraphs(text)
        return text

    def _strip_repeated_headers_footers(
        self, pages: list[tuple[int, str]]
    ) -> list[tuple[int, str]]:
        """Detect and remove lines that appear in the same position on 3+ consecutive pages.

        A "header" is the first non-empty line; a "footer" is the last non-empty line.
        Matching is case-sensitive exact string comparison after leading/trailing whitespace trim.
        Only removes when the same string appears on 3+ consecutive pages.
        """
        if len(pages) < 3:
            return pages

        def first_nonempty(text: str) -> str | None:
            for line in text.splitlines():
                if line.strip():
                    return line.strip()
            return None

        def last_nonempty(text: str) -> str | None:
            for line in reversed(text.splitlines()):
                if line.strip():
                    return line.strip()
            return None

        # Identify repeated headers and footers
        # A header/footer is "repeated" if it appears on 3+ consecutive pages
        headers_to_strip: set[str] = set()
        footers_to_strip: set[str] = set()

        # Build sequences of (header, footer) per page
        page_markers = [(first_nonempty(t), last_nonempty(t)) for _, t in pages]

        # Scan for runs of 3+ identical headers or footers
        n = len(page_markers)
        for i in range(n):
            # Check headers: does pages[i..i+2] all share the same header?
            if i + 2 < n:
                h = page_markers[i][0]
                if h and all(page_markers[j][0] == h for j in range(i, min(i + 3, n))):
                    # Confirm it runs for at least 3 consecutive pages
                    run = 1
                    j = i + 1
                    while j < n and page_markers[j][0] == h:
                        run += 1
                        j += 1
                    if run >= 3:
                        headers_to_strip.add(h)
            if i + 2 < n:
                f = page_markers[i][1]
                if f and all(page_markers[j][1] == f for j in range(i, min(i + 3, n))):
                    run = 1
                    j = i + 1
                    while j < n and page_markers[j][1] == f:
                        run += 1
                        j += 1
                    if run >= 3:
                        footers_to_strip.add(f)

        # Remove headers and footers from pages
        result = []
        for num, text in pages:
            lines = text.splitlines()
            # Remove first non-empty line if it's a repeated header
            new_lines = list(lines)
            for idx, line in enumerate(new_lines):
                if line.strip() in headers_to_strip:
                    new_lines[idx] = ""
                    break
            # Remove last non-empty line if it's a repeated footer
            for idx in range(len(new_lines) - 1, -1, -1):
                if new_lines[idx].strip() in footers_to_strip:
                    new_lines[idx] = ""
                    break
            result.append((num, "\n".join(new_lines)))
        return result

    def _join_hyphens(self, text: str) -> str:
        """Join hyphenated line breaks into single words.

        - Soft hyphen (U+00AD) + newline: always joined (hyphen removed).
        - Hard hyphen (U+002D) + newline: joined unless the resulting token is in
          self._compound_words (in which case the hyphen is preserved and newline removed).
        """
        # Soft hyphen + newline → remove both
        text = re.sub(r"\u00ad\n", "", text)

        # Hard hyphen + newline
        def _replace_hard(m: re.Match[str]) -> str:
            before = m.group(1)
            after = m.group(2)
            joined = before + after
            compound = before + "-" + after
            if compound in self._compound_words:
                # Keep hyphen, remove newline
                return before + "-" + after
            return joined

        text = re.sub(r"(\S+)-\n(\S+)", _replace_hard, text)
        return text

    def _normalise_whitespace(self, text: str) -> str:
        """Replace runs of spaces/tabs/NBSP/CR with a single ASCII space.

        Preserves newlines (they are handled by _preserve_paragraphs).
        """
        # Replace non-newline whitespace runs with single space
        text = re.sub(r"[^\S\n]+", " ", text)
        return text

    def _preserve_paragraphs(self, text: str) -> str:
        """Collapse 2+ consecutive newlines to exactly two newlines."""
        text = re.sub(r"\n{2,}", "\n\n", text)
        # Strip leading/trailing whitespace per line, but keep structure
        return text.strip()
