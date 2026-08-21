import re
from typing import List, Dict, Any

def chunk_text(
    text: str,
    chunk_size: int = 200,
    overlap: int = 50
) -> List[Dict[str, Any]]:
    """
    Splits text into chunks by word count with a sliding window overlap.
    
    Args:
        text (str): Source text content.
        chunk_size (int): Target maximum words per chunk.
        overlap (int): Number of overlapping words between consecutive chunks.
        
    Returns:
        List[Dict[str, Any]]: Chunks containing text, index, and word counts.
    """
    if not text or not text.strip():
        return []

    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and less than chunk_size.")

    # Split text by whitespace into words
    words = text.strip().split()
    if len(words) <= chunk_size:
        return [{"chunk_index": 0, "content": text.strip(), "word_count": len(words)}]

    chunks = []
    start = 0
    chunk_idx = 0
    step = chunk_size - overlap

    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk_words = words[start:end]
        chunk_str = " ".join(chunk_words)

        chunks.append({
            "chunk_index": chunk_idx,
            "content": chunk_str,
            "word_count": len(chunk_words)
        })

        chunk_idx += 1
        start += step

        # Break if end of text reached
        if end == len(words):
            break

    return chunks

def process_document(
    doc: Dict[str, Any],
    chunk_size: int = 200,
    overlap: int = 50
) -> List[Dict[str, Any]]:
    """
    Processes a single document and expands it into chunked documents.
    """
    doc_id = doc.get("id", "doc_unknown")
    title = doc.get("title", "Untitled")
    raw_content = doc.get("content", "")

    chunks = chunk_text(raw_content, chunk_size=chunk_size, overlap=overlap)
    chunked_docs = []

    for c in chunks:
        chunked_docs.append({
            "id": f"{doc_id}_chunk_{c['chunk_index']}",
            "parent_id": doc_id,
            "title": f"{title} (Part {c['chunk_index'] + 1})",
            "content": c["content"],
            "chunk_index": c["chunk_index"],
            "word_count": c["word_count"]
        })

    return chunked_docs