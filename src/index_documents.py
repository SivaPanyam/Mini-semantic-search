import sys
import json
from pathlib import Path

# Ensure project root is on Python path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.embeddings import Embedder

def generate_embeddings_for_documents():
    data_path = Path("data/documents.json")
    output_path = Path("data/embedded_documents.json")

    with open(data_path, "r", encoding="utf-8") as f:
        documents = json.load(f)

    # Combine title and content for rich semantic representations
    texts_to_embed = [f"{doc['title']}: {doc['content']}" for doc in documents]

    embedder = Embedder()
    print("Generating embeddings for documents...")
    vectors = embedder.embed_batch(texts_to_embed)

    for doc, vec in zip(documents, vectors):
        doc["vector"] = vec

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(documents, f, indent=2)

    print(f"Saved {len(documents)} embedded documents to {output_path}")

if __name__ == "__main__":
    generate_embeddings_for_documents()
