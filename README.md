# RAG — Retrieval-Augmented Generation

A minimal local RAG pipeline that indexes `.txt` documents into a Chroma vector store and answers questions using an OpenAI-compatible LLM.

## Project Structure

```text
RAG/
├── docs/           # Place your .txt source documents here
├── chroma_db/      # Generated vector database (gitignored)
├── ingest.py       # Build / rebuild the vector index
├── rag.py          # Query the index with a question
├── Pipfile         # Dependency declarations
├── Pipfile.lock    # Locked exact versions
├── .env            # API keys & config (gitignored)
├── .gitignore
└── README.md
```

## How It Works

1. **`ingest.py`**
   - Reads every `*.txt` file in `docs/`.
   - Splits each document with `RecursiveCharacterTextSplitter` (chunk size `1000`, overlap `200`).
   - Generates deterministic SHA-256 IDs from `source + index + content` so re-ingesting doesn't create duplicates.
   - Embeds chunks using `sentence-transformers/all-MiniLM-L6-v2`.
   - Stores them in a persistent Chroma collection named `knowledge-data` at `./chroma_db`.

2. **`rag.py`**
   - Loads the existing Chroma store and creates a retriever (top `k=3` chunks).
   - Formats retrieved chunks as context and sends context + question to the LLM.
   - Runs an interactive loop: type a question, get an answer, type `exit` to quit.

## Requirements

- Python 3.14 (matches `[requires]` in `Pipfile`)
- [Pipenv](https://pipenv.pypa.io/)
- An OpenAI-compatible API endpoint and key

## Setup

```bash
# 1. Install dependencies (creates the virtual environment)
pipenv install

# 2. Activate the environment
pipenv shell
```

Create a `.env` file in the project root:

```env
MODEL_NAME=your-model-name
BASE_URL=https://api.groq.com/openai/v1
GROQ_API_KEY=your-api-key
```

> `BASE_URL` can be any OpenAI-compatible endpoint (Groq, OpenAI, OpenRouter, local server, etc.).
> `dotenv.load_dotenv()` at the top of `rag.py` loads these values.

## Usage

### 1. Add documents

Place `.txt` files inside `docs/`:

```text
docs/
├── article1.txt
└── article2.txt
```

### 2. Build the index

```bash
python ingest.py
```

Expected output: `Indexed <N>` (number of chunks stored).

### 3. Ask questions

```bash
python rag.py
```

Example:

```text
Ask something(or type exit): What does the document say about X?

Answer: ...
```

### Running without activating the shell

If the prompt does not show the virtual environment, use `pipenv run`:

```bash
pipenv run python ingest.py
pipenv run python rag.py
```

## Configuration Reference

| Variable | Used by | Purpose |
|---|---|---|
| `MODEL_NAME` | `rag.py` | Chat model name |
| `BASE_URL` | `rag.py` | OpenAI-compatible API base URL |
| `GROQ_API_KEY` | `rag.py` | API key passed to `ChatOpenAI` |

## Key Details

- **Embedding model:** `sentence-transformers/all-MiniLM-L6-v2` (downloaded on first run).
- **Vector store:** Chroma with cosine distance (`hnsw:space: cosine`).
- **Retrieval:** Top 3 chunks (`search_kwargs={"k": 3}`).
- **Chunking:** 1000 chars / 200 overlap, splits on paragraphs → lines → sentences → words.
- **Re-ingestion:** Safe to re-run `ingest.py`; deterministic IDs prevent duplicates.
- **Regenerating the index:** Delete `chroma_db/` and run `ingest.py` again.

## .gitignore

```gitignore
# Secrets
.env
.env.*

# Vector store (regenerate with ingest.py)
chroma_db/

# Virtual environments
.venv/
venv/

# Python cache
__pycache__/
*.py[cod]
*.egg-info/
.pytest_cache/

# OS / editor
.DS_Store
Thumbs.db
```

`Pipfile` and `Pipfile.lock` **must be committed** — the lock file pins exact versions and package hashes.
