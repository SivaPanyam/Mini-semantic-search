from __future__ import annotations

import json
import os
import re
import time
from typing import TYPE_CHECKING, Any, Callable

from src.cache import SemanticCache
from src.hybrid_search import HybridRetriever

if TYPE_CHECKING:
    from src.embeddings import Embedder

SYSTEM_INSTRUCTION = (
    "You are a precise, grounded knowledge assistant. "
    "Answer the user's question ONLY using the provided context passages. "
    "Do NOT use outside knowledge or invent facts. "
    "Cite supporting passages inline using their exact chunk IDs in square brackets, "
    "for example [doc_1_chunk_0]. "
    "If the provided context does not contain enough information to answer the question, "
    "explicitly state that the indexed knowledge base does not contain sufficient information."
)


class RAGEngine:
    """
    Hybrid Retrieval-Augmented Generation (RAG) engine combining:
    - Dense + BM25 hybrid retrieval (RRF or weighted fusion)
    - Semantic query caching (cosine similarity >= threshold)
    - Grounded LLM synthesis via Google Gemini (`google-genai`)
    - Automatic retrieval-only fallback when GEMINI_API_KEY is unset
    """

    def __init__(
        self,
        embedder: Embedder,
        retriever: HybridRetriever,
        cache: SemanticCache | None = None,
        model_name: str = "gemini-2.5-flash",
        api_key: str | None = None,
        min_confidence: float = 0.20,
        generate_fn: Callable[[str, str], str] | None = None,
    ) -> None:
        self.embedder = embedder
        self.retriever = retriever
        self.cache = cache or SemanticCache(similarity_threshold=0.95)
        self.model_name = model_name
        self.api_key = api_key if api_key is not None else os.getenv("GEMINI_API_KEY", "").strip()
        self.min_confidence = min_confidence
        self._generate_fn = generate_fn
        self._genai_client: Any = None

        if self._generate_fn is None and self.api_key:
            try:
                from google import genai

                self._genai_client = genai.Client(api_key=self.api_key)
            except Exception:
                self._genai_client = None

    @property
    def llm_available(self) -> bool:
        """Return True if an LLM generator or Gemini client is configured."""
        return self._generate_fn is not None or self._genai_client is not None

    def _call_llm(self, prompt: str) -> str:
        if self._generate_fn is not None:
            return self._generate_fn(SYSTEM_INSTRUCTION, prompt)

        if self._genai_client is None:
            raise RuntimeError("Gemini client is not configured.")

        from google.genai import types

        response = self._genai_client.models.generate_content(
            model=self.model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                temperature=0.2,
            ),
        )
        return (response.text or "").strip()

    @staticmethod
    def _build_context_prompt(query: str, results: list[dict[str, Any]]) -> str:
        passages = []
        for item in results:
            chunk_id = item["chunk_id"]
            title = item.get("metadata", {}).get("title", "")
            text = item.get("text", "")
            header = f"[{chunk_id}]" + (f" ({title})" if title else "")
            passages.append(f"{header}\n{text}")

        context_block = "\n\n---\n\n".join(passages)
        return (
            f"Context Passages:\n{context_block}\n\n"
            f"Question: {query}\n\n"
            "Provide a concise, grounded answer with inline [chunk_id] citations:"
        )

    @staticmethod
    def _build_retrieval_only_answer(results: list[dict[str, Any]]) -> str:
        if not results:
            return (
                "No relevant passages were found in the indexed knowledge base "
                "for your query."
            )

        lines = [
            "Retrieval-only mode (LLM synthesis unavailable or disabled). "
            "Top grounded passages:"
        ]
        for item in results[:3]:
            chunk_id = item["chunk_id"]
            snippet = item.get("text", "").strip()
            if len(snippet) > 220:
                snippet = snippet[:217].rstrip() + "..."
            lines.append(f"- [{chunk_id}] {snippet}")
        return "\n".join(lines)

    @staticmethod
    def _extract_citations(
        answer: str,
        results: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        valid_ids = {item["chunk_id"]: item for item in results}
        cited_ids = []
        for match in re.findall(r"\[([^\[\]]+)\]", answer):
            if match in valid_ids and match not in cited_ids:
                cited_ids.append(match)

        # If the LLM didn't emit explicit brackets, still surface top retrieved sources
        if not cited_ids:
            cited_ids = [item["chunk_id"] for item in results]

        citations = []
        for cid in cited_ids:
            item = valid_ids[cid]
            citations.append(
                {
                    "chunk_id": cid,
                    "title": item.get("metadata", {}).get("title", ""),
                    "parent_id": item.get("metadata", {}).get("parent_id", ""),
                    "text": item.get("text", ""),
                    "rrf_score": round(float(item.get("rrf_score", 0.0)), 6),
                    "dense_score": round(float(item.get("dense_score", item.get("similarity_score", 0.0))), 4),
                    "bm25_score": round(float(item.get("bm25_score", item.get("score", 0.0))), 4),
                }
            )
        return citations

    def _has_sufficient_confidence(self, results: list[dict[str, Any]]) -> bool:
        if not results:
            return False
        max_dense = max(
            float(r.get("dense_score", r.get("similarity_score", 0.0)))
            for r in results
        )
        max_bm25 = max(
            float(r.get("bm25_score", r.get("score", 0.0)))
            for r in results
        )
        return max_dense >= self.min_confidence or max_bm25 > 0.0

    def ask(
        self,
        query: str,
        top_k: int = 5,
        filter_metadata: dict[str, Any] | None = None,
        fusion_method: str = "rrf",
        alpha: float = 0.5,
        use_cache: bool = True,
        use_llm: bool = True,
    ) -> dict[str, Any]:
        """
        Execute the full Hybrid RAG pipeline for `query`.
        """
        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        total_start = time.perf_counter()

        # 1. Embed query
        embed_start = time.perf_counter()
        query_vector = self.embedder.embed_text(query)
        embed_ms = (time.perf_counter() - embed_start) * 1000.0

        filter_key = json.dumps(
            {
                "top_k": top_k,
                "filter_metadata": filter_metadata or {},
                "fusion_method": fusion_method,
                "alpha": alpha if fusion_method == "weighted" else None,
                "use_llm": use_llm and self.llm_available,
            },
            sort_keys=True,
        )

        # 2. Check semantic cache
        if use_cache and self.cache is not None:
            cached = self.cache.get(query_vector, filter_key=filter_key)
            if cached is not None:
                cached_payload, cache_sim = cached
                total_ms = (time.perf_counter() - total_start) * 1000.0
                cached_payload["cache_hit"] = True
                cached_payload["cache_similarity"] = cache_sim
                cached_payload["latency_ms"] = {
                    "embed_ms": round(embed_ms, 2),
                    "retrieval_ms": 0.0,
                    "llm_ms": 0.0,
                    "total_ms": round(total_ms, 2),
                }
                return cached_payload

        # 3. Hybrid retrieval
        retrieval_start = time.perf_counter()
        results = self.retriever.search(
            query=query,
            top_k=top_k,
            query_vector=query_vector,
            filter_metadata=filter_metadata,
            fusion_method=fusion_method,
            alpha=alpha,
        )
        retrieval_ms = (time.perf_counter() - retrieval_start) * 1000.0

        # 4. Confidence gate + Grounded synthesis
        llm_ms = 0.0
        if not self._has_sufficient_confidence(results):
            mode = "low_confidence_fallback"
            answer = (
                "The indexed knowledge base does not contain sufficiently relevant "
                "passages to answer this question confidently."
            )
            citations = self._extract_citations("", results)
        elif use_llm and self.llm_available:
            llm_start = time.perf_counter()
            prompt = self._build_context_prompt(query, results)
            try:
                answer = self._call_llm(prompt)
                mode = "llm_synthesized"
            except Exception as exc:
                answer = (
                    f"{self._build_retrieval_only_answer(results)}\n\n"
                    f"(LLM synthesis fallback reason: {exc})"
                )
                mode = "retrieval_only"
            llm_ms = (time.perf_counter() - llm_start) * 1000.0
            citations = self._extract_citations(answer, results)
        else:
            mode = "retrieval_only"
            answer = self._build_retrieval_only_answer(results)
            citations = self._extract_citations(answer, results)

        total_ms = (time.perf_counter() - total_start) * 1000.0

        response_payload: dict[str, Any] = {
            "query": query,
            "answer": answer,
            "mode": mode,
            "model": self.model_name if mode == "llm_synthesized" else None,
            "citations": citations,
            "retrieved_count": len(results),
            "cache_hit": False,
            "cache_similarity": None,
            "latency_ms": {
                "embed_ms": round(embed_ms, 2),
                "retrieval_ms": round(retrieval_ms, 2),
                "llm_ms": round(llm_ms, 2),
                "total_ms": round(total_ms, 2),
            },
        }

        if use_cache and self.cache is not None and mode != "low_confidence_fallback":
            self.cache.set(
                query=query,
                query_vector=query_vector,
                response=response_payload,
                filter_key=filter_key,
            )

        return response_payload
