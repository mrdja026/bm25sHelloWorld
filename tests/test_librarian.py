"""Tests for the librarian module."""

import pytest

from librarian import (
    create_search_index,
    create_sliding_windows,
    extract_text_from_pdf,
    search,
)


class TestCreateSlidingWindows:
    """Tests for create_sliding_windows function."""

    def test_basic_sliding_window(self) -> None:
        """Test basic 3-sentence sliding window."""
        text = "First sentence. Second sentence. Third sentence. Fourth sentence."
        windows = create_sliding_windows(text, window_size=3)

        assert len(windows) == 2
        assert "First sentence." in windows[0]
        assert "Second sentence." in windows[0]
        assert "Third sentence." in windows[0]
        assert "Fourth sentence." in windows[1]

    def test_window_size_equals_sentences(self) -> None:
        """Test when window size equals number of sentences."""
        text = "One. Two. Three."
        windows = create_sliding_windows(text, window_size=3)

        assert len(windows) == 1
        assert "One." in windows[0]

    def test_fewer_sentences_than_window(self) -> None:
        """Test when fewer sentences than window size."""
        text = "Just one sentence."
        windows = create_sliding_windows(text, window_size=3)

        assert len(windows) == 1
        assert windows[0] == "Just one sentence."

    def test_empty_text(self) -> None:
        """Test empty text returns empty list."""
        windows = create_sliding_windows("", window_size=3)
        assert windows == []

    def test_custom_window_size(self) -> None:
        """Test with custom window size."""
        text = "Alpha here. Beta there. Charlie now. Delta then. Echo last."
        windows = create_sliding_windows(text, window_size=2)

        assert len(windows) == 4


class TestSearchIndex:
    """Tests for create_search_index and search functions."""

    def test_create_index_and_search(self) -> None:
        """Test creating index and searching."""
        chunks = [
            "The quick brown fox jumps over the lazy dog.",
            "Python is a programming language.",
            "Machine learning uses statistical methods.",
        ]

        index = create_search_index(chunks)
        results = search(index, chunks, "programming language", top_k=2)

        assert len(results) == 2
        assert "Python is a programming language." in results[0]

    def test_search_returns_verbatim(self) -> None:
        """Test that search returns exact verbatim chunks."""
        original = "The revenue in Q3 was $5 million dollars."
        chunks = [original, "Other unrelated text here."]

        index = create_search_index(chunks)
        results = search(index, chunks, "revenue Q3", top_k=1)

        assert results[0] == original


class TestExtractTextFromPdf:
    """Tests for extract_text_from_pdf function."""

    def test_file_not_found(self) -> None:
        """Test FileNotFoundError for missing PDF."""
        with pytest.raises(FileNotFoundError):
            extract_text_from_pdf("/nonexistent/path/file.pdf")


class TestIntegration:
    """Integration tests for the full pipeline."""

    def test_full_pipeline_with_mock_text(self) -> None:
        """Test the full pipeline: text -> windows -> index -> search."""
        text = """
        The company reported strong Q3 earnings. Revenue increased by 15% year over year.
        Net income reached $2.5 billion. The CEO highlighted growth in cloud services.
        Operating margins improved significantly. Cash flow remained positive throughout.
        """

        chunks = create_sliding_windows(text, window_size=3)
        assert len(chunks) > 0

        index = create_search_index(chunks)
        results = search(index, chunks, "Q3 earnings revenue", top_k=3)

        assert len(results) > 0
        assert any("Q3" in r or "Revenue" in r for r in results)
