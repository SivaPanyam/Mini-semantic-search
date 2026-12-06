from __future__ import annotations

import os
from dotenv import load_dotenv
import streamlit as st

from src.service import KnowledgeService

load_dotenv()

st.set_page_config(
    page_title="Mini Semantic Search — Hybrid RAG Engine",
    page_icon="🔎",
    layout="wide",
)


@st.cache_resource
def get_service() -> KnowledgeService:
    return KnowledgeService(
        collection_name=os.getenv("CHROMA_COLLECTION", "documents_collection"),
        persist_directory=os.getenv("CHROMA_PERSIST_DIR", "data/chroma_db"),
        embedding_model=os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2"),
        llm_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
    )


def main() -> None:
    service = get_service()
    health = service.health()

    st.title("Hybrid RAG & Knowledge Intelligence Engine")
    st.caption(
        "Local-first Hybrid Retrieval (ChromaDB Dense + BM25 Sparse + RRF/Weighted Fusion), "
        "Semantic Caching, and Grounded Gemini Synthesis."
    )

    # ------------------------------------------------------------------
    # Sidebar: Status, Controls, and Document Ingestion
    # ------------------------------------------------------------------
    with st.sidebar:
        st.header("System Status")
        col1, col2 = st.columns(2)
        col1.metric("Chroma Vectors", health["index_count"])
        col2.metric("BM25 Chunks", health["bm25_count"])

        cache_stats = health["cache"]
        col3, col4 = st.columns(2)
        col3.metric("Cache Entries", cache_stats["size"])
        col4.metric("Cache Hit Rate", f"{cache_stats['hit_rate'] * 100:.1f}%")

        st.caption(
            f"Embedding: `{health['embedding_model']}` ({health['embedding_dimension']}d) | "
            f"LLM: `{health['llm_model']}` ({'ready' if health['llm_available'] else 'retrieval-only'})"
        )
        if st.button("Clear Semantic Cache", use_container_width=True):
            service.cache.clear()
            st.success("Semantic cache cleared.")

        st.divider()
        st.header("Retrieval Settings")
        search_mode = st.selectbox("Search Mode", ["hybrid", "dense", "sparse"], index=0)
        fusion_method = st.selectbox("Fusion Method", ["rrf", "weighted"], index=0)
        alpha = 0.5
        if fusion_method == "weighted":
            alpha = st.slider("Dense Weight (alpha)", 0.0, 1.0, 0.5, 0.05)
        top_k = st.slider("Top-K Results", 1, 15, 5)
        parent_filter = st.text_input("Filter by parent_id (optional)", value="").strip()
        filter_metadata = {"parent_id": parent_filter} if parent_filter else None

        use_cache = st.checkbox("Use Semantic Cache", value=True)
        use_llm = st.checkbox(
            "Use Gemini Synthesis",
            value=health["llm_available"],
            disabled=not health["llm_available"],
        )

        st.divider()
        st.header("Ingest New Document")
        with st.form("ingest_form", clear_on_submit=True):
            doc_title = st.text_input("Title", placeholder="e.g. Transformer Architecture")
            doc_id = st.text_input("Document ID (optional)", placeholder="e.g. doc_11")
            doc_content = st.text_area("Content", height=120, placeholder="Paste text to chunk, embed, and index...")
            c1, c2 = st.columns(2)
            chunk_size = c1.number_input("Chunk Size", min_value=10, max_value=1000, value=100)
            overlap = c2.number_input("Overlap", min_value=0, max_value=200, value=20)
            submitted = st.form_submit_button("Ingest Document", use_container_width=True)

            if submitted:
                if not doc_content.strip():
                    st.error("Document content cannot be empty.")
                else:
                    try:
                        res = service.ingest_document(
                            content=doc_content,
                            title=doc_title.strip() or "Untitled",
                            doc_id=doc_id.strip() or None,
                            chunk_size=int(chunk_size),
                            overlap=int(overlap),
                        )
                        st.success(
                            f"Indexed {res['chunks_created']} chunk(s) under `{res['doc_id']}`. "
                            f"Total chunks: {res['total_index_count']}."
                        )
                    except Exception as exc:
                        st.error(f"Ingestion failed: {exc}")

    # ------------------------------------------------------------------
    # Main Tabs
    # ------------------------------------------------------------------
    tab_qa, tab_compare = st.tabs(["Grounded Q&A", "Search & Score Inspector"])

    with tab_qa:
        query_qa = st.text_input(
            "Ask a question against the indexed knowledge base:",
            placeholder="e.g. How does backpropagation optimize deep neural networks?",
            key="qa_input",
        )
        if st.button("Ask", type="primary", key="ask_btn") and query_qa.strip():
            result = service.ask(
                query=query_qa.strip(),
                top_k=top_k,
                filter_metadata=filter_metadata,
                fusion_method=fusion_method,
                alpha=alpha,
                use_cache=use_cache,
                use_llm=use_llm,
            )

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Mode", result["mode"])
            m2.metric("Cache Hit", "Yes" if result["cache_hit"] else "No")
            m3.metric("Total Latency", f"{result['latency_ms']['total_ms']:.1f} ms")
            m4.metric("Citations", len(result["citations"]))

            st.subheader("Answer")
            st.markdown(result["answer"])

            with st.expander("Latency Breakdown", expanded=False):
                st.json(result["latency_ms"])

            st.subheader("Grounded Citations")
            if not result["citations"]:
                st.info("No citations returned.")
            for cit in result["citations"]:
                with st.expander(
                    f"[{cit['chunk_id']}] {cit.get('title', '')} — "
                    f"RRF: {cit['rrf_score']:.4f} | Dense: {cit['dense_score']:.4f} | BM25: {cit['bm25_score']:.4f}"
                ):
                    st.write(cit["text"])

    with tab_compare:
        query_search = st.text_input(
            "Search query to inspect Dense, BM25, and Hybrid rankings:",
            placeholder="e.g. ACID properties SQL indexing",
            key="search_input",
        )
        if st.button("Run Search Comparison", type="primary", key="search_btn") and query_search.strip():
            q = query_search.strip()
            active_results = service.search(
                query=q,
                top_k=top_k,
                mode=search_mode,
                fusion_method=fusion_method,
                alpha=alpha,
                filter_metadata=filter_metadata,
            )

            st.subheader(f"Active Mode Results ({search_mode.upper()} / {fusion_method.upper()})")
            if not active_results:
                st.warning("No matching chunks found.")
            else:
                rows = []
                for item in active_results:
                    rows.append(
                        {
                            "Rank": item.get("rank"),
                            "Chunk ID": item.get("chunk_id"),
                            "Title": (item.get("metadata") or {}).get("title", ""),
                            "RRF / Fused": round(float(item.get("rrf_score", item.get("fused_score", 0.0))), 6),
                            "Dense": round(float(item.get("dense_score", item.get("similarity_score", 0.0))), 4),
                            "BM25": round(float(item.get("bm25_score", item.get("score", 0.0))), 4),
                            "Snippet": (item.get("text", "")[:140] + "...") if len(item.get("text", "")) > 140 else item.get("text", ""),
                        }
                    )
                st.dataframe(rows, use_container_width=True, hide_index=True)

            st.subheader("Side-by-Side: Dense vs. BM25 vs. Hybrid (RRF)")
            c_dense, c_bm25, c_hyb = st.columns(3)
            with c_dense:
                st.markdown("**Dense Only (ChromaDB)**")
                for r in service.search(q, top_k=top_k, mode="dense", filter_metadata=filter_metadata):
                    st.markdown(f"`#{r['rank']}` **{r['chunk_id']}** (sim: `{r.get('similarity_score', 0.0):.4f}`)")
            with c_bm25:
                st.markdown("**Sparse Only (BM25)**")
                for r in service.search(q, top_k=top_k, mode="sparse", filter_metadata=filter_metadata):
                    st.markdown(f"`#{r['rank']}` **{r['chunk_id']}** (bm25: `{r.get('score', 0.0):.4f}`)")
            with c_hyb:
                st.markdown("**Hybrid (RRF)**")
                for r in service.search(q, top_k=top_k, mode="hybrid", fusion_method="rrf", filter_metadata=filter_metadata):
                    st.markdown(f"`#{r['rank']}` **{r['chunk_id']}** (rrf: `{r.get('rrf_score', 0.0):.6f}`)")


if __name__ == "__main__":
    main()
