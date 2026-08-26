import sys
import json
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.vectorstore import VectorStore

def index_to_chromadb():
    input_path = Path("data/chunked_documents.json")
    if not input_path.exists():
        raise FileNotFoundError(f"Input chunk file not found at {input_path}. Please run Day 3 ingestion first.")

    with open(input_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    print(f"Loaded {len(chunks)} embedded chunks. Initializing ChromaDB vector store...")
    store = VectorStore(collection_name="knowledge_chunks")
    
    # Clean old collection if re-indexing
    if store.get_count() > 0:
        print("Clearing existing collection records for fresh indexing...")
        store.client.delete_collection("knowledge_chunks")
        store = VectorStore(collection_name="knowledge_chunks")

    store.add_documents(chunks)
    print(f"Indexing complete! Total records in ChromaDB: {store.get_count()}")

if __name__ == "__main__":
    index_to_chromadb()