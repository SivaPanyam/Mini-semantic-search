# System Architecture

This document details the internal design, data flow, ranking mathematics, caching strategy, and failure-handling guarantees of the **Mini Semantic Search — Hybrid RAG & Knowledge Intelligence Engine**.

---

## 1. End-to-End Request Lifecycle

### Ingestion Flow (`POST /ingest` & `KnowledgeService.ingest_document`)
1. **Sliding-Window Chunking (`src/ingestion.py`):**
   - Splits raw text by word boundaries using configurable `chunk_size` (default `100` words) and `overlap` (default `20` words).
   - Generates deterministic chunk IDs (`{doc_id}_chunk_{chunk_index}`) and attaches parent metadata (`parent_id`, `title`, `chunk_index`, `word_count`).
2. **Idempotent Deduplication:**
   - Queries existing IDs in ChromaDB (`collection.get(include=[])`) and skips already-indexed chunks.
3. **Dense Embedding (`src/embeddings.py`):**
   - Encodes new chunks in a single batch using `all-MiniLM-L6-v2` (384-dimensional normalized vectors).
4. **Dual-Index Commit & Cache Invalidation:**
   - Persists vectors, text, and metadata to **ChromaDB** (`src/vectorstore.py`, HNSW cosine space).
   - Appends `BM25Document` entries (indexing `title + content`) to the in-memory **BM25Retriever** (`src/bm25.py`) and rebuilds the BM25 IDF table.
   - Clears **SemanticCache** (`src/cache.py`) so stale answers are never served after corpus updates.

### Query & Grounded RAG Flow (`POST /ask` & `RAGEngine.ask`)
1. **Query Embedding:** Encodes the user query into a 384-d vector (`embed_ms`).
2. **Semantic Cache Lookup:**
   - Computes cosine similarity against cached query vectors sharing the exact `filter_key` (`top_k`, `filter_metadata`, `fusion_method`, `alpha`, `use_llm`).
   - If $\cos(\mathbf{q}, \mathbf{q}_{\text{cached}}) \ge 0.95$, returns the cached response immediately (`retrieval_ms = 0`, `llm_ms = 0`, `cache_hit = true`).
3. **Hybrid Retrieval (`src/hybrid_search.py`):**
   - Fetches `retrieval_k = max(top_k * 3, 10)` candidates from both **ChromaDB** (dense ANN) and **BM25Okapi** (sparse lexical), applying optional `filter_metadata`.
   - Merges candidate lists using either **Reciprocal Rank Fusion (RRF)** or **Weighted Score Fusion** (`src/rrf.py`).
4. **Confidence Gate & Grounded Synthesis (`src/rag_engine.py`):**
   - **Low-Confidence Gate:** If no chunk meets `min_confidence` (dense similarity $\ge 0.20$ or BM25 score $> 0$), returns `mode = "low_confidence_fallback"` without invoking the LLM.
   - **Gemini Synthesis:** When `GEMINI_API_KEY` is configured and `use_llm = true`, sends the retrieved chunks to `gemini-2.5-flash` with strict context-only instructions and extracts `[chunk_id]` citations (`mode = "llm_synthesized"`).
   - **Retrieval-Only Fallback:** If `GEMINI_API_KEY` is unset, `use_llm = false`, or the upstream API fails, returns an extractive summary of top chunks with `[chunk_id]` citations (`mode = "retrieval_only"`).

---

## 2. Fusion Mathematics (`src/rrf.py`)

### Reciprocal Rank Fusion (RRF)
RRF is rank-based and scale-invariant, making it robust when dense cosine similarities ($[-1, 1]$) and unbounded BM25 scores ($[0, \infty)$) have incompatible distributions:

$$\text{RRF}(d) = \sum_{r \in \{\text{dense}, \text{bm25}\}} \frac{1}{k + \text{rank}_r(d)}, \quad k = 60$$

### Weighted Score Fusion
When callers explicitly want to tune semantic vs. lexical emphasis via `alpha` ($\alpha \in [0, 1]$), `weighted_score_fusion` min-max normalizes each retriever's scores independently across its candidate set:

$$\text{Score}(d) = \alpha \cdot \tilde{s}_{\text{dense}}(d) + (1 - \alpha) \cdot \tilde{s}_{\text{bm25}}(d)$$

---

## 3. Semantic Cache Design (`src/cache.py`)

- **Thread Safety:** All reads, writes, LRU updates, and evictions are guarded by `threading.Lock`.
- **Deterministic LRU Eviction:** Uses a monotonic integer access counter (`_access_counter`) rather than wall-clock timestamps, preventing tie-breaking collisions on platforms with coarse timer resolution (e.g., Windows ~15.6ms `time.monotonic()`).
- **Filter Isolation:** Cache entries are partitioned by `filter_key` so filtered or parameter-distinct queries never collide.

---

## 4. Extension Points

- **Swap Embedding Model:** Set `EMBEDDING_MODEL` in `.env` or pass `embedding_model` to `KnowledgeService`.
- **Swap LLM Provider:** Inject a custom `generate_fn(system_instruction, prompt) -> str` into `RAGEngine` for local/custom models (e.g., Ollama, vLLM, Vertex AI).
- **Add Reranking:** Insert a cross-encoder reranker stage after `rrf_merge` in `HybridRetriever.search`.
