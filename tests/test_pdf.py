#!/usr/bin/env python3
"""CLI tool to test the librarian with a custom PDF file."""

import argparse
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

import bm25s
import nltk

from librarian import extract_text_from_pdf

# Ensure NLTK punkt tokenizer is available
try:
    nltk.data.find("tokenizers/punkt_tab")
except LookupError:
    nltk.download("punkt_tab", quiet=True)


def index_sentences(sentences: list[str]) -> bm25s.BM25:
    """Create a BM25 index from sentences."""
    tokenized = bm25s.tokenize(sentences, stopwords="en")
    index = bm25s.BM25()
    index.index(tokenized)
    return index


def search_sentences(
    index: bm25s.BM25,
    sentences: list[str],
    query: str,
    top_k: int = 5,
) -> list[tuple[str, float]]:
    """Search and return sentences with scores."""
    tokenized_query = bm25s.tokenize(query, stopwords="en")
    results, scores = index.retrieve(tokenized_query, corpus=sentences, k=top_k)
    return list(zip(results[0], scores[0]))


def main() -> None:
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Test the librarian with a custom PDF file.",
        usage="%(prog)s --pdf PDF [QUERY] [--top_k N]",
    )
    parser.add_argument("--pdf", required=True, help="Path to the PDF file")
    parser.add_argument(
        "query", nargs="?", default=None, help="Search query (interactive if omitted)"
    )
    parser.add_argument(
        "--top_k", type=int, default=5, help="Number of results (default: 5)"
    )
    args = parser.parse_args()

    # Extract text from PDF
    print(f"Loading PDF: {args.pdf}")
    try:
        text = extract_text_from_pdf(args.pdf)
    except FileNotFoundError as e:
        print(f"Error: {e}")
        sys.exit(1)
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)

    # Split into sentences
    sentences = nltk.sent_tokenize(text)
    print(f"Indexed {len(sentences)} sentences.\n")

    # Build index
    index = index_sentences(sentences)

    # Get query
    query = args.query
    if not query:
        query = input("Enter query: ").strip()
        if not query:
            print("No query provided.")
            sys.exit(0)

    # Search
    results = search_sentences(index, sentences, query, top_k=args.top_k)

    # Print results
    print(f'\nQuery: "{query}"\n')
    print(f"Results (top {args.top_k}):")
    print("-" * 60)

    for i, (sentence, score) in enumerate(results, 1):
        print(f'{i}. "{sentence}"')
        print(f"   [score: {score:.4f}]")
        print()


if __name__ == "__main__":
    main()
