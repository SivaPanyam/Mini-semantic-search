# Mini Semantic Search — Production Hybrid RAG & Knowledge Intelligence Engine

A local-first, production-grade **Hybrid Retrieval-Augmented Generation (RAG)** and **Knowledge Intelligence Engine** built from first principles in Python. It combines dense vector search (**ChromaDB** + `all-MiniLM-L6-v2`), sparse lexical search (**BM25**), **Reciprocal Rank Fusion (RRF)** & **Weighted Score Fusion**, a **Semantic Query Cache**, grounded **Google Gemini** synthesis (`gemini-2.5-flash`), an async **FastAPI** service, an automated **Retrieval Evaluation Harness**, and an interactive **Streamlit** UI.

---

## Architecture

```
                         ┌───────────────────────────┐
                         │   Streamlit UI (app.py)   │
                         │   FastAPI REST (src/api)  │
                         └─────────────┬─────────────┘
                                       │
                                       ▼
                         ┌───────────────────────────┐
                         │  KnowledgeService         │
                         │  (src/service.py)         │
                         └──────┬────────────┬───────┘
                                │            │
               ┌────────────────┘            └────────────────┐
               ▼                                              ▼
┌─────────────────────────────┐                ┌─────────────────────────────┐
│  Ingestion & Chunking       │                │  SemanticCache (src/cache)  │
│  src/ingestion.py           │                │  Cosine >= 0.95 (LRU + TTL) │
│  src/embeddings.py (384-d)  │                └──────────────┬──────────────┘
└──────────────┬──────────────┘                               │ miss
               │                                              ▼
               ├──────────────────┐            ┌─────────────────────────────┐
               ▼                  ▼            │  HybridRetriever            │
┌────────────────────┐  ┌───────────────────┐  │  src/hybrid_search.py       │
│  VectorStore       │  │  BM25Retriever    │◄─┤  RRF / Weighted Fusion      │
│  (ChromaDB HNSW)   │  │  (src/bm25.py)    │  │  + Metadata Filtering       │
└────────────────────┘  └───────────────────┘  └──────────────┬──────────────┘
                                                              │
                                                              ▼
                                               ┌─────────────────────────────┐
                                               │  RAGEngine (src/rag_engine) │
                                               │  Gemini 2.5 Flash Grounding │
                                               │  + Retrieval-Only Fallback  │
                                               └─────────────────────────────┘
```

---

## Key Features

- **Hybrid Retrieval (`src/bm25.py`, `src/rrf.py`, `src/hybrid_search.py`):**
  - Dense semantic retrieval via `sentence-transformers/all-MiniLM-L6-v2` (384-dim) and persistent ChromaDB (`hnsw:space = cosine`).
  - Sparse lexical retrieval via `BM25Okapi` preserving technical identifiers (`API-500`, `HTTP_404`, `auth_service`).
  - **Reciprocal Rank Fusion (RRF)** and **Min-Max Weighted Score Fusion** (`alpha` slider), plus `filter_metadata` support.
- **Semantic Query Caching (`src/cache.py`):**
  - Thread-safe LRU/TTL cache matching near-duplicate queries at cosine similarity $\ge 0.95$, keyed by retrieval parameters.
- **Grounded RAG Engine (`src/rag_engine.py`):**
  - Uses `google-genai` (`gemini-2.5-flash`) with strict context-only system instructions and inline `[chunk_id]` citations.
  - **Zero-config fallback:** Automatically runs in `retrieval_only` mode if `GEMINI_API_KEY` is unset, and returns a `low_confidence_fallback` when retrieval confidence is below threshold.
- **Async FastAPI Service (`src/api.py`):**
  - `GET /health` — Index counts, model info, LLM readiness, and cache stats.
  - `POST /ingest` — Chunk, embed, and index new text dynamically into ChromaDB + BM25.
  - `POST /search` — Run `hybrid`, `dense`, or `sparse` search with `rrf` or `weighted` fusion and metadata filters.
  - `POST /ask` — Full Hybrid RAG pipeline with citations, cache hit status, and per-stage latency breakdown.
- **Interactive Streamlit Dashboard (`app.py`):**
  - Document ingestion form, Grounded Q&A with expandable citation cards, and side-by-side Dense vs. BM25 vs. Hybrid score inspection.
- **Automated Evaluation Harness (`src/eval.py`):**
  - Measures **Hit Rate @ K** (`@1`, `@3`, `@5`), **Mean Reciprocal Rank (MRR)**, and **Hybrid vs. Dense-only uplift**.

For a deep dive into the internal data flow, fusion math, and extension points, see [ARCHITECTURE.md](ARCHITECTURE.md). To contribute, see [CONTRIBUTING.md](CONTRIBUTING.md).

---

## Quickstart

### 1. Setup Environment
```bash
python -m venv venv
# Windows PowerShell:
.\venv\Scripts\Activate.ps1
# Linux/macOS:
# source venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure Environment Variables (Optional)
Copy `.env.example` to `.env` and add your Gemini API key if you want LLM-synthesized answers (otherwise the engine runs in retrieval-only mode out of the box):
```bash
cp .env.example .env
```

### 3. Index Sample Data
```bash
python index_real_data.py
```

### 4. Run the FastAPI Backend
```bash
uvicorn src.api:app --reload --port 8000
```
Interactive API docs are available at `http://localhost:8000/docs`.

### 5. Run the Streamlit UI
```bash
streamlit run app.py
```

---

## API Examples

### Ingest a Document
```bash
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{
    "doc_id": "doc_11",
    "title": "Transformer Architecture",
    "content": "Self-attention allows transformers to weigh token relationships in parallel.",
    "chunk_size": 100,
    "overlap": 20
  }'
```

### Hybrid Search
```bash
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{
    "query": "ACID properties SQL",
    "top_k": 3,
    "mode": "hybrid",
    "fusion_method": "rrf"
  }'
```

### Grounded Q&A
```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{
    "query": "How does backpropagation optimize neural networks?",
    "top_k": 3,
    "use_cache": true,
    "use_llm": true
  }'
```

---

## Testing & Evaluation

Run all unit and integration tests:
```bash
python -m pytest -v
```

Run only fast unit tests (no disk/ChromaDB I/O):
```bash
python -m pytest -m unit -v
```

Run the retrieval evaluation benchmark:
```bash
python -m src.eval
```

Observed benchmark output on `data/chunked_documents.json` (10 chunks, 12 curated queries):
```text
Retriever          Hit@1      Hit@3      Hit@5      MRR
Dense Only         1.0000     1.0000     1.0000     1.0000
BM25 Only          1.0000     1.0000     1.0000     1.0000
Hybrid (RRF)       1.0000     1.0000     1.0000     1.0000
```

---

## Project Structure

```
mini-semantic-search/
├── app.py                     # Streamlit interactive UI
├── index_real_data.py         # Script to index data/chunked_documents.json into ChromaDB
├── pyproject.toml             # Pytest configuration and markers (unit / integration)
├── requirements.txt           # Project dependencies
├── .env.example               # Environment variable template
├── data/
│   ├── documents.json
│   └── chunked_documents.json
├── src/
│   ├── api.py                 # FastAPI REST service (/health, /ingest, /search, /ask)
│   ├── bm25.py                # BM25Okapi sparse retriever with metadata filtering
│   ├── cache.py               # Cosine-similarity semantic cache (LRU + TTL)
│   ├── embeddings.py          # SentenceTransformer (all-MiniLM-L6-v2) wrapper
│   ├── eval.py                # Hit Rate @ K, MRR, and Hybrid vs. Dense benchmark
│   ├── hybrid_search.py       # HybridRetriever combining dense + sparse search
│   ├── ingestion.py           # Sliding-window word chunker with overlap
│   ├── rag_engine.py          # Grounded Gemini RAG engine + retrieval-only fallback
│   ├── rrf.py                 # Reciprocal Rank Fusion & weighted score fusion
│   ├── search.py              # Pure Python top-k vector search (Day 1)
│   ├── service.py             # Unified KnowledgeService facade
│   ├── similarity.py          # Pure Python dot product, magnitude, cosine similarity
│   ├── vectors.py             # JSON document loader & validator
│   └── vectorstore.py         # Persistent ChromaDB wrapper
└── tests/
    ├── test_api.py            # FastAPI TestClient integration tests
    ├── test_bm25_unit.py      # BM25 unit tests
    ├── test_cache.py          # SemanticCache unit tests
    ├── test_hybrid_search.py  # HybridRetriever unit tests
    ├── test_ingestion.py      # Chunking unit tests
    ├── test_rag_engine.py     # RAGEngine, weighted fusion, and eval metric unit tests
    ├── test_rrf.py            # RRF unit tests
    ├── test_similarity.py     # Similarity unit tests
    └── test_vectorstore.py    # ChromaDB integration tests (Windows-safe teardown)
```
