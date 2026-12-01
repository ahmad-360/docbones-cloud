import uuid

from core.models import Page
from core.processing.chunker import TextChunker


def make_page(number: int, text: str) -> Page:
    return Page(number=number, text=text, ocr_used=False, confidence=1.0)


class TestChunkerEdgeCases:
    def test_empty_text_returns_empty_list(self):
        c = TextChunker()
        assert c.chunk("doc1", "pdf", [make_page(1, "")]) == []

    def test_whitespace_only_returns_empty_list(self):
        c = TextChunker()
        assert c.chunk("doc1", "pdf", [make_page(1, "   \n\t  ")]) == []

    def test_no_pages_returns_empty_list(self):
        c = TextChunker()
        assert c.chunk("doc1", "pdf", []) == []


class TestChunkerSplitting:
    def test_short_text_produces_one_chunk(self):
        c = TextChunker()
        chunks = c.chunk("doc1", "pdf", [make_page(1, "hello world")])
        assert len(chunks) == 1
        assert "hello world" in chunks[0].text

    def test_long_text_splits_at_max_words(self):
        # 700 words → must produce at least 2 chunks with default 600/100
        c = TextChunker(max_words=10, overlap_words=2)
        words = " ".join(f"word{i}" for i in range(25))
        chunks = c.chunk("doc1", "pdf", [make_page(1, words)])
        assert len(chunks) >= 2
        for ch in chunks:
            assert len(ch.text.split()) <= 10

    def test_overlap_shared_words(self):
        c = TextChunker(max_words=5, overlap_words=2)
        words = " ".join(f"w{i}" for i in range(12))
        chunks = c.chunk("doc1", "pdf", [make_page(1, words)])
        assert len(chunks) >= 2
        # Last 2 words of chunk[0] should appear at start of chunk[1]
        end_of_first = chunks[0].text.split()[-2:]
        start_of_second = chunks[1].text.split()[:2]
        assert end_of_first == start_of_second


class TestChunkerHeadings:
    def test_atx_heading_forces_new_chunk(self):
        c = TextChunker(max_words=100, overlap_words=5)
        text = "Some intro text here.\n## Section Two\nSection two content."
        chunks = c.chunk("doc1", "pdf", [make_page(1, text)])
        assert len(chunks) >= 2
        # The heading must start a chunk
        heading_chunk = next((ch for ch in chunks if "Section Two" in ch.text), None)
        assert heading_chunk is not None

    def test_setext_heading_forces_new_chunk(self):
        c = TextChunker(max_words=100, overlap_words=5)
        text = "Intro text.\nSection Two\n===========\nContent here."
        chunks = c.chunk("doc1", "pdf", [make_page(1, text)])
        assert len(chunks) >= 2


class TestChunkerMetadata:
    def test_chunk_carries_doc_id(self):
        c = TextChunker()
        chunks = c.chunk("mysha256doc", "pdf", [make_page(1, "hello world")])
        assert chunks[0].doc_id == "mysha256doc"
        assert chunks[0].metadata["doc_id"] == "mysha256doc"

    def test_chunk_carries_page_number(self):
        c = TextChunker()
        chunks = c.chunk("doc1", "pdf", [make_page(3, "text on page three")])
        assert chunks[0].page == 3
        assert chunks[0].metadata["page"] == "3"

    def test_chunk_carries_doc_type(self):
        c = TextChunker()
        chunks = c.chunk("doc1", "docx", [make_page(1, "hello")])
        assert chunks[0].metadata["doc_type"] == "docx"

    def test_chunk_has_uuid_id(self):
        c = TextChunker()
        chunks = c.chunk("doc1", "pdf", [make_page(1, "hello world")])
        # Must parse as a valid UUID
        uuid.UUID(chunks[0].id)

    def test_multiple_pages_all_chunked(self):
        c = TextChunker()
        pages = [make_page(1, "page one content"), make_page(2, "page two content")]
        chunks = c.chunk("doc1", "pdf", pages)
        pages_seen = {ch.page for ch in chunks}
        assert 1 in pages_seen
        assert 2 in pages_seen
