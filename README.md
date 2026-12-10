# SAU Regulation RAG-AI Platform

A fully local, source-grounded **Retrieval-Augmented Generation (RAG)** Q&A platform built over Sakarya University's *Associate and Undergraduate Education and Examination Regulation Implementation Principles* (`data/SAU-EğitimÖğretimYönetmeliği.pdf`, 17 pages / 44 articles).

> Runs 100% locally with no external API keys or cloud dependencies — PDF parsing, semantic chunking, embedding, vector search, and LLM generation all execute on-device.

## Interface Preview

| Light Theme (Welcome View) | Dark Theme (Live Answer, Citation & Retrieved Sources) |
|---|---|
| ![Light Theme UI](docs/ui-light.png) | ![Dark Theme Q&A View](docs/ui-dark.png) |

## Architecture

```mermaid
flowchart LR
    PDF["Regulation PDF<br/>(44 Articles)"] --> Docling["1_convert_pdf.py<br/>IBM Docling"]
    Docling --> MD["Structured Markdown"]
    MD --> Chunk["2_ingest_chroma.py<br/>Article-Aware + LangChain"]
    Chunk --> EmbDoc["Ollama<br/>qwen3-embedding:0.6b"]
    EmbDoc --> Chroma[("ChromaDB<br/>70 Vectors · Cosine")]

    Query["User Question"] --> EmbQ["QwenQueryEmbeddings<br/>Instruct + Query Prefix"]
    EmbQ --> Chroma
    Chroma --> Gate{"Nearest Cosine<br/>Distance ≤ 0.50?"}
    Gate -- "No" --> Reject["Out-of-Scope Refusal<br/>(Skips LLM)"]
    Gate -- "Yes" --> LLM["Ollama · llama3.2<br/>num_ctx=8192 · Stream"]
    LLM --> UI["FastAPI NDJSON API<br/>Web UI / CLI"]
```

## Key Engineering Decisions

- **Article- and table-aware chunking (`2_ingest_chroma.py`):** Instead of naive fixed-size splitting, the document is parsed along `MADDE` (article) boundaries. Articles under `CHUNK_SIZE * 1.3` (1,950 chars) remain intact; longer articles are split on clause/paragraph boundaries with LangChain `RecursiveCharacterTextSplitter`. Markdown tables are never split and always stay paired with their introductory paragraph.
- **Structural context headers:** Every chunk is prefixed with `[MADDE n – title | SECTION]` (plus `(bölüm i/N)` for multi-part articles), improving retrieval discrimination and enabling deterministic citation rendering.
- **Asymmetric query embeddings (`rag_engine.py`):** `QwenQueryEmbeddings` prepends Qwen3-Embedding's required `Instruct: ...\nQuery: ...` prefix only at query time while indexing document chunks unprefixed.
- **Out-of-scope distance gate:** Queries whose nearest vector exceeds `RELEVANCE_THRESHOLD = 0.50` (cosine distance) are immediately rejected as out of scope without invoking the LLM.
- **Small-LLM (3B) context & prompting strategy:**
  - `LLM_NUM_CTX = 8192` prevents default context truncation (`truncated = 0`).
  - Context chunks are unnumbered (avoiding confusion between source numbers and article numbers) and ordered in **reverse relevance** so the most relevant passage sits closest to the question.
  - `FEW_SHOT` examples are passed as real `human` / `ai` turns rather than inline prompt text.
- **Deterministic citations & zero-dependency UI (`server.py`, `static/index.html`):** Citations ("Dayanak") are derived deterministically from the top retrieved chunk's header tag—not LLM output—and are hidden on out-of-scope or refusal responses. The single-page UI requires no external CDN/framework and supports NDJSON streaming, `AbortController` cancellation, Markdown table rendering, and a Light/Dark theme switch.

## Project Structure

```text
.
├── config.py              # Paths, model names, chunking & retrieval constants
├── 1_convert_pdf.py       # PDF -> Markdown conversion with IBM Docling
├── 2_ingest_chroma.py     # Markdown cleanup, article-aware chunking, ChromaDB ingest
├── rag_engine.py          # QwenQueryEmbeddings, retrieval, threshold gate, Llama 3.2 stream
├── server.py              # FastAPI REST & NDJSON streaming API (/, /api/status, /api/ask, /api/ask/stream)
├── 3_query_cli.py         # Interactive / single-shot terminal CLI fallback
├── static/
│   └── index.html         # Offline vanilla HTML/CSS/JS web interface
├── tests/
│   ├── test_chunking.py   # Chunking, heading recovery & table preservation unit tests
│   └── test_rag_and_api.py# RAG helpers & FastAPI endpoint tests (mocked, no Ollama required)
├── data/
│   └── SAU-EğitimÖğretimYönetmeliği.pdf
├── docs/                  # Web UI screenshots
├── requirements.txt       # Pinned runtime dependencies
└── requirements-dev.txt   # Test dependencies (pytest, httpx)
```

## Measured Performance & Known Limitations

- **Retrieval accuracy:** **10/11** top-1 article hit rate across the evaluation query set (44 articles → 70 vectors).
- **Latency (CPU, 16 threads, `num_ctx=8192`):** ~33s cold first query (~3.9s retrieval + ~7.7s model load + ~18.5s prompt eval over 2,065 tokens + ~3.1s generation); **~22–25s** warm.
- **Known limitations:**
  - `llama3.2` (3B) can occasionally omit sub-conditions on dense multi-clause articles or slip an English word into Turkish output.
  - Pure dense search can miss terminology mismatches (e.g., *Erasmus* only appears in the Article 4 student-ID table, whereas Article 38 refers to *"değişim programları"*).

## Setup & Usage (WSL2 / Linux)

```bash
# 1) Create virtual environment and install dependencies (Python 3.12)
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt

# 2) Pull required Ollama models
ollama pull qwen3-embedding:0.6b
ollama pull llama3.2
```

Start the Ollama server in the foreground in a separate terminal:

```bash
# Terminal 1
ollama serve
```

In a second terminal (with `.venv` activated):

```bash
# Terminal 2
source .venv/bin/activate

# Convert PDF -> Markdown (Docling)
python 1_convert_pdf.py

# Chunk, embed, and persist to ChromaDB
python 2_ingest_chroma.py

# Start Web UI + REST API (FastAPI)
uvicorn server:app --port 8000
#   Web UI  : http://localhost:8000
#   Swagger : http://localhost:8000/docs

# Optional: Terminal CLI
python 3_query_cli.py --show-sources
```

> **Note:** Stop any running `uvicorn` server before re-running `2_ingest_chroma.py`, then restart `uvicorn` once ingest completes.

## Running Tests

The unit and API test suite runs completely offline without Ollama:

```bash
source .venv/bin/activate
uv pip install -r requirements-dev.txt   # first time only
pytest -v
```
