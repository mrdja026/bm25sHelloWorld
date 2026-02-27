"""Librarian module for PDF text extraction, chunking, and BM25s search.

This module handles:
- PDF parsing with pdfplumber
- NLTK sentence tokenization with sliding windows
- BM25s sparse matrix indexing and search
"""

from pathlib import Path

import bm25s
import nltk
import pdfplumber

# Ensure NLTK punkt tokenizer is available
try:
    nltk.data.find("tokenizers/punkt_tab")
except LookupError:
    nltk.download("punkt_tab", quiet=True)


def extract_text_from_pdf(pdf_path: str) -> str:
    """Extract all text content from a PDF file.

    Args:
        pdf_path: Path to the PDF file.

    Returns:
        Concatenated text from all pages.

    Raises:
        FileNotFoundError: If the PDF file does not exist.
        ValueError: If no text could be extracted.
    """
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    text_parts: list[str] = []

    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text_parts.append(page_text)

    if not text_parts:
        raise ValueError(f"No text extracted from PDF: {pdf_path}")

    return "\n".join(text_parts)


def create_sliding_windows(text: str, window_size: int = 3) -> list[str]:
    """Split text into overlapping windows of N sentences.

    Uses NLTK sent_tokenize for accurate sentence boundary detection.
    Windows slide by 1 sentence, creating overlap for better context.

    Args:
        text: The input text to split.
        window_size: Number of sentences per window (default: 3).

    Returns:
        List of text chunks, each containing window_size sentences.
    """
    sentences = nltk.sent_tokenize(text)

    if len(sentences) <= window_size:
        return [" ".join(sentences)] if sentences else []

    windows: list[str] = []
    for i in range(len(sentences) - window_size + 1):
        window = " ".join(sentences[i : i + window_size])
        windows.append(window)

    return windows


def create_search_index(chunks: list[str]) -> bm25s.BM25:
    """Build a BM25s sparse matrix index from text chunks.

    Tokenizes chunks and builds index ahead-of-time (AOT) for efficient querying.

    Args:
        chunks: List of text chunks to index.

    Returns:
        BM25 index object ready for searching.
    """
    tokenized_chunks = bm25s.tokenize(chunks, stopwords="en")
    index = bm25s.BM25()
    index.index(tokenized_chunks)
    return index


def search(
    index: bm25s.BM25,
    chunks: list[str],
    query: str,
    top_k: int = 5,
) -> list[str]:
    """Search the index and return verbatim matching chunks.

    Args:
        index: The BM25 index to search.
        chunks: Original text chunks (for retrieving verbatim text).
        query: The search query string.
        top_k: Number of top results to return (default: 5).

    Returns:
        List of verbatim text chunks ranked by relevance.
    """
    tokenized_query = bm25s.tokenize(query, stopwords="en")
    results, scores = index.retrieve(tokenized_query, corpus=chunks, k=top_k)

    # results shape is (num_queries, top_k), we have 1 query
    return list(results[0])
