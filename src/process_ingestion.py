import sys
import json
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.ingestion import process_document
from src.embeddings import Embedder

def run_ingestion_pipeline():
    data_path = Path("data/documents.json")
    output_path = Path("data/chunked_documents.json")

    with open(data_path, "r", encoding="utf-8") as f:
        raw_documents = json.load(f)

    all_chunks = []
    print("Chunking documents...")
    for doc in raw_documents:
        # Use small chunk size to demonstrate chunking on short text
        doc_chunks = process_document(doc, chunk_size=15, overlap=5)
        all_chunks.extend(doc_chunks)

    print(f"Generated {len(all_chunks)} total chunks from {len(raw_documents)} source documents.")

    embedder = Embedder()
    texts_to_embed = [f"{c['title']}: {c['content']}" for c in all_chunks]

    print("Embedding document chunks...")
    vectors = embedder.embed_batch(texts_to_embed)

    for chunk, vec in zip(all_chunks, vectors):
        chunk["vector"] = vec

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, indent=2)

    print(f"Saved {len(all_chunks)} embedded chunks to {output_path}")

if __name__ == "__main__":
    run_ingestion_pipeline()