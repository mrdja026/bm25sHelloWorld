# BM25s Hello World

A minimalist PDF question-answering tool using lexical search (BM25s) - no RAG, no vector databases, no embeddings.

## Setup

### Using Pixi (Recommended)

```bash
# Install dependencies
pixi install

# Activate dev environment (includes ruff, pytest)
pixi shell -e dev
```

### Using pip

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Usage

### Quick Test

```python
from librarian import (
    extract_text_from_pdf,
    create_sliding_windows,
    create_search_index,
    search,
)

# 1. Extract text from PDF
text = extract_text_from_pdf("./data/sample.pdf")

# 2. Create 3-sentence sliding windows
chunks = create_sliding_windows(text, window_size=3)

# 3. Build BM25 search index
index = create_search_index(chunks)

# 4. Search for relevant chunks
results = search(index, chunks, "What was the revenue in Q3?", top_k=5)

for result in results:
    print(result)
    print("---")
```

### CLI (Coming Soon)

```bash
python main.py --pdf ./data/sample.pdf --question "What was the total revenue in Q3?"
```

## Project Structure

```
bm25sHelloWorld/
├── librarian.py      # PDF parsing, NLTK chunking, BM25s search
├── llm.py            # vLLM client (coming soon)
├── main.py           # CLI entry point (coming soon)
├── tests/
│   └── test_librarian.py
├── pixi.toml         # Pixi project config
└── requirements.txt  # pip dependencies
```

## Pixi Tasks

```bash
# Run the CLI
pixi run start

# Lint code (requires dev environment)
pixi run -e dev lint

# Run tests (requires dev environment)
pixi run -e dev test
```

## Core Principles

- **No RAG** - Pure lexical BM25 search
- **No Vector DBs** - No embeddings or semantic search
- **No LangChain** - Minimal dependencies
- **Verbatim Quotes** - Returns exact text from PDF, never summarizes

## Dependencies

| Package | Purpose |
|---------|---------|
| `bm25s` | Lexical search with sparse matrices |
| `pdfplumber` | PDF text extraction |
| `nltk` | Sentence tokenization |
| `openai` | vLLM client SDK |

## License

MIT
