


Here is the scaled-down, foundational `agent.md` (or `.cursorrules`). 

It strips away the complex multi-agent "Courtroom" loop for now and focuses strictly on getting the core mechanics working: **CLI -> Read PDF -> Exact Search (`bm25s`) -> Local LLM (`vLLM`) -> Answer.**

Once you get this small foundation working flawlessly, scaling it up to the multi-agent courtroom will be much easier.

***

### `agent.md`

```markdown
# Project Overview
This project is a minimalist, local AI Command Line Interface (CLI) application. It allows a user to provide a path to a PDF and ask questions about it. 

The core philosophy is **NO RAG, NO Vector Databases, and NO bloated frameworks (like LangChain)**. Instead, it uses purely mathematical lexical search (`bm25s`) to extract exact, verbatim sentences from the PDF, and feeds those quotes to a local LLM (`vLLM`) to answer the user's question.

# Technology Stack
- **Language**: Python 3.10+
- **CLI Framework**: `argparse` (or `typer`)
- **LLM Provider**: `vLLM` running locally. We communicate with it strictly using the `openai` Python SDK pointing to a local base URL.
- **Retrieval Engine**: `bm25s` (Strictly mathematical/lexical. **NO embeddings**).
- **PDF Processing**: `pdfplumber` or `pymupdf` (fitz).
- **Text Chunking**: `nltk` (for mathematically accurate sentence tokenization).

# Core Development Principles (KISS & DRY)
1. **Keep It Simple, Stupid (KISS)**: Start small. Focus on a single question-and-answer flow first. Do not over-engineer.
2. **Don't Repeat Yourself (DRY)**: Abstract API calls and file reading into reusable functions.
3. **Separation of Concerns**: Keep files strictly separated by their domain:
   - `main.py`: The CLI entry point. Handles terminal inputs/outputs.
   - `librarian.py`: Handles PDF parsing, `nltk` sentence chunking (sliding windows), and the `bm25s` search index.
   - `llm.py`: Handles the `openai` SDK client setup, prompt construction, and calling the local vLLM server.

# Coding Standards & Linting
- **Formatter & Linter**: Use `ruff`. All code must pass `ruff check` and `ruff format`.
- **Type Checking**: Use strict type hints. Every function signature must have explicit input and return types.
- **Error Handling**: Use early returns and guard clauses. Handle missing PDFs or vLLM connection errors gracefully.
- **Dependencies**: Manage using a standard `requirements.txt`.

# AI & LLM Specific Rules
- **The vLLM Connection**: When writing the LLM caller utility in `llm.py`, strictly configure the client like this: 
  `client = OpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")`.
- **The Ad-Verbatim Rule**: The `librarian.py` module must *never* summarize text. It must use `nltk.sent_tokenize()`, create sliding windows of $N$ sentences, score them with `bm25s`, and return the exact strings of the top matches.
- **System Prompt**: The LLM must be strictly instructed to base its answer *only* on the verbatim quotes provided by the Librarian, and to say "I don't know" if the answer isn't in the exact quotes.

# CLI Execution Example
The tool must be runnable exactly like this:
`python main.py --pdf ./data/sample.pdf --question "What was the total revenue in Q3?"`

# AI Assistant Instructions (Cursor Rules)
- ALWAYS write the boilerplate with type hints and docstrings.
- Keep responses concise. Only generate code for the specific file or function requested.
- If asked to implement the `bm25s` search, ensure you build a sparse matrix index ahead of time (AOT) and then query it, rather than looping manually.
- Prioritize writing clean, readable Python over "clever" one-liners.
```

***

### How to use this to start fast:
1. Save that exact text as `agent.md` in your new project folder.
2. Open Cursor chat and give it this exact prompt:
   *"Read agent.md. Then, generate the `requirements.txt` and the `librarian.py` file. Keep the librarian focused solely on extracting text from a PDF, splitting it into 3-sentence sliding windows using NLTK, and creating a bm25s search function."*