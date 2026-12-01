"""Unit tests for core/processing/cleaner.py."""

from __future__ import annotations

from core.processing.cleaner import TextCleaner


class TestHeaderFooterStripping:
    def test_header_stripped_on_3_consecutive_pages(self) -> None:
        pages = [
            (1, "HEADER\nBody text page one here.\nFOOTER"),
            (2, "HEADER\nBody text page two here.\nFOOTER"),
            (3, "HEADER\nBody text page three here.\nFOOTER"),
        ]
        result = TextCleaner().clean_pages(pages)
        for _, text in result:
            assert "HEADER" not in text
            assert "FOOTER" not in text

    def test_header_not_stripped_on_only_2_consecutive_pages(self) -> None:
        pages = [
            (1, "HEADER\nBody text page one.\nFOOTER"),
            (2, "HEADER\nBody text page two.\nFOOTER"),
        ]
        result = TextCleaner().clean_pages(pages)
        # Only 2 pages — below threshold, header stays
        assert "HEADER" in result[0][1] or "HEADER" in result[1][1]

    def test_different_headers_not_stripped(self) -> None:
        pages = [
            (1, "HEADER_A\nBody text page one."),
            (2, "HEADER_B\nBody text page two."),
            (3, "HEADER_C\nBody text page three."),
        ]
        result = TextCleaner().clean_pages(pages)
        # All different — none stripped
        assert "HEADER_A" in result[0][1]


class TestHyphenJoining:
    def test_soft_hyphen_newline_joined(self) -> None:
        cleaner = TextCleaner()
        result = cleaner.clean("re\u00ad\nprésente")
        assert "représente" in result
        assert "\u00ad" not in result
        assert "\n" not in result.strip()

    def test_hard_hyphen_newline_joined_by_default(self) -> None:
        cleaner = TextCleaner()
        result = cleaner.clean("auto-\nmatic")
        assert "automatic" in result

    def test_hard_hyphen_preserved_for_compound_word(self) -> None:
        cleaner = TextCleaner(compound_words={"well-known"})
        result = cleaner.clean("well-\nknown")
        assert "well-known" in result


class TestWhitespaceNormalisation:
    def test_tabs_replaced_with_space(self) -> None:
        cleaner = TextCleaner()
        result = cleaner.clean("hello\tworld")
        assert "\t" not in result
        assert "hello world" in result

    def test_nbsp_replaced(self) -> None:
        cleaner = TextCleaner()
        result = cleaner.clean("hello\u00a0world")
        assert "\u00a0" not in result

    def test_multiple_spaces_collapsed(self) -> None:
        cleaner = TextCleaner()
        result = cleaner.clean("a    b")
        assert "a b" in result


class TestParagraphBoundary:
    def test_triple_newline_collapsed_to_double(self) -> None:
        cleaner = TextCleaner()
        result = cleaner.clean("para one\n\n\npara two")
        assert "\n\n\n" not in result
        assert "\n\n" in result

    def test_double_newline_preserved(self) -> None:
        cleaner = TextCleaner()
        result = cleaner.clean("para one\n\npara two")
        assert "\n\n" in result


class TestEdgeCases:
    def test_empty_string_returns_empty(self) -> None:
        assert TextCleaner().clean("") == ""

    def test_whitespace_only_returns_empty(self) -> None:
        assert TextCleaner().clean("   \n\t  ") == ""

    def test_cleaning_order_header_before_whitespace(self) -> None:
        # Header line contains extra spaces — stripping happens before whitespace norm
        pages = [
            (1, "   MY HEADER   \nContent one."),
            (2, "   MY HEADER   \nContent two."),
            (3, "   MY HEADER   \nContent three."),
        ]
        result = TextCleaner().clean_pages(pages)
        for _, text in result:
            assert "MY HEADER" not in text
