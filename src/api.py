from __future__ import annotations

from contextlib import asynccontextmanager
import os
from typing import Any, Literal

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.service import KnowledgeService

load_dotenv()


# ---------------------------------------------------------------------------
# Pydantic Schemas
# ---------------------------------------------------------------------------


class IngestRequest(BaseModel):
    title: str = Field(default="Untitled", min_length=1, max_length=300)
    content: str = Field(..., min_length=1)
    doc_id: str | None = Field(default=None)
    chunk_size: int = Field(default=100, ge=10, le=2000)
    overlap: int = Field(default=20, ge=0, le=500)


class IngestResponse(BaseModel):
    doc_id: str
    chunks_created: int
    chunks_skipped: int
    chunk_ids: list[str]
    total_index_count: int


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=50)
    mode: Literal["hybrid", "dense", "sparse"] = "hybrid"
    fusion_method: Literal["rrf", "weighted"] = "rrf"
    alpha: float = Field(default=0.5, ge=0.0, le=1.0)
    filter_metadata: dict[str, Any] | None = None


class SearchResultItem(BaseModel):
    chunk_id: str
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    rank: int
    rrf_score: float | None = None
    fused_score: float | None = None
    dense_score: float | None = None
    bm25_score: float | None = None
    similarity_score: float | None = None
    score: float | None = None


class SearchResponse(BaseModel):
    query: str
    mode: str
    fusion_method: str
    count: int
    results: list[SearchResultItem]


class AskRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)
    fusion_method: Literal["rrf", "weighted"] = "rrf"
    alpha: float = Field(default=0.5, ge=0.0, le=1.0)
    filter_metadata: dict[str, Any] | None = None
    use_cache: bool = True
    use_llm: bool = True


class CitationItem(BaseModel):
    chunk_id: str
    title: str = ""
    parent_id: str = ""
    text: str = ""
    rrf_score: float = 0.0
    dense_score: float = 0.0
    bm25_score: float = 0.0


class LatencyBreakdown(BaseModel):
    embed_ms: float
    retrieval_ms: float
    llm_ms: float
    total_ms: float


class AskResponse(BaseModel):
    query: str
    answer: str
    mode: str
    model: str | None = None
    citations: list[CitationItem]
    retrieved_count: int
    cache_hit: bool
    cache_similarity: float | None = None
    latency_ms: LatencyBreakdown


class HealthResponse(BaseModel):
    status: str
    index_count: int
    bm25_count: int
    embedding_model: str
    embedding_dimension: int
    llm_available: bool
    llm_model: str
    cache: dict[str, Any]


# ---------------------------------------------------------------------------
# App Factory
# ---------------------------------------------------------------------------


def create_app(service: KnowledgeService | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if not hasattr(app.state, "service") or app.state.service is None:
            app.state.service = KnowledgeService(
                collection_name=os.getenv("CHROMA_COLLECTION", "documents_collection"),
                persist_directory=os.getenv("CHROMA_PERSIST_DIR", "data/chroma_db"),
                embedding_model=os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2"),
                llm_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
            )
        yield

    app = FastAPI(
        title="Mini Semantic Search — Hybrid RAG & Knowledge Engine",
        version="1.0.0",
        description="Hybrid (ChromaDB Dense + BM25) Retrieval & Grounded Gemini RAG API.",
        lifespan=lifespan,
    )
    app.state.service = service

    def _get_service() -> KnowledgeService:
        svc: KnowledgeService | None = getattr(app.state, "service", None)
        if svc is None:
            raise HTTPException(status_code=503, detail="KnowledgeService is not initialized.")
        return svc

    @app.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        return HealthResponse(**_get_service().health())

    @app.post("/ingest", response_model=IngestResponse)
    async def ingest(payload: IngestRequest) -> IngestResponse:
        try:
            result = _get_service().ingest_document(
                content=payload.content,
                title=payload.title,
                doc_id=payload.doc_id,
                chunk_size=payload.chunk_size,
                overlap=payload.overlap,
            )
            return IngestResponse(**result)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/search", response_model=SearchResponse)
    async def search(payload: SearchRequest) -> SearchResponse:
        try:
            results = _get_service().search(
                query=payload.query,
                top_k=payload.top_k,
                mode=payload.mode,
                fusion_method=payload.fusion_method,
                alpha=payload.alpha,
                filter_metadata=payload.filter_metadata,
            )
            return SearchResponse(
                query=payload.query,
                mode=payload.mode,
                fusion_method=payload.fusion_method,
                count=len(results),
                results=[SearchResultItem(**item) for item in results],
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/ask", response_model=AskResponse)
    async def ask(payload: AskRequest) -> AskResponse:
        try:
            result = _get_service().ask(
                query=payload.query,
                top_k=payload.top_k,
                filter_metadata=payload.filter_metadata,
                fusion_method=payload.fusion_method,
                alpha=payload.alpha,
                use_cache=payload.use_cache,
                use_llm=payload.use_llm,
            )
            return AskResponse(**result)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return app


app = create_app()
