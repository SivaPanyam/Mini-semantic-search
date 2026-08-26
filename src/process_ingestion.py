import sys
import json
from pathlib import Path

# Ensure project root is on Python path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.ingestion import process_document
from src.embeddings import Embedder

def run_ingestion_pipeline():
    data_path = Path("data/documents.json")
    output_path = Path("data/chunked_documents.json")

    if not data_path.exists():
        raise FileNotFoundError(f"Input file not found: {data_path}")

    with open(data_path, "r", encoding="utf-8") as f:
        raw_documents = json.load(f)

    all_chunks = []
    print("Chunking documents into overlapping passages...")
    for doc in raw_documents:
        # Using a small chunk size (15 words, 5 word overlap) for demo data
        doc_chunks = process_document(doc, chunk_size=15, overlap=5)
        all_chunks.extend(doc_chunks)

    print(f"Generated {len(all_chunks)} chunks from {len(raw_documents)} raw documents.")

    embedder = Embedder()
    texts_to_embed = [f"{c['title']}: {c['content']}" for c in all_chunks]

    print("Generating dense vector embeddings for chunks...")
    vectors = embedder.embed_batch(texts_to_embed)

    for chunk, vec in zip(all_chunks, vectors):
        chunk["vector"] = vec

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, indent=2)

    print(f"Successfully saved {len(all_chunks)} embedded chunks to {output_path}")

if __name__ == "__main__":
    run_ingestion_pipeline()