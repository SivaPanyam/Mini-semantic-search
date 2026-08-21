import sys
from pathlib import Path

# Ensure project root is on Python path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.embeddings import Embedder
from src.vectors import load_documents
from src.search import search

def main():
    query_text = "How do neural networks optimize weights during training?"
    data_path = "data/chunked_documents.json"
    top_k = 3

    print("=================================")
    print("Day 3: Chunk-Level Vector Search")
    print("=================================")
    print()
    print(f"Query Text: \"{query_text}\"")
    print()

    try:
        # 1. Embed query text
        embedder = Embedder()
        query_vector = embedder.embed_text(query_text)

        # 2. Load chunked documents
        documents = load_documents(data_path)

        # 3. Search over chunks
        results = search(query_vector, documents, top_k=top_k)

        print(f"Top {len(results)} Relevant Passages:")
        print("---------------------------------")

        for idx, doc in enumerate(results, start=1):
            title = doc.get("title", "Untitled")
            score = doc.get("similarity_score", 0.0)
            content = doc.get("content", "")
            parent_id = doc.get("parent_id", "N/A")
            
            print(f"{idx}. {title} [Parent ID: {parent_id}]")
            print(f"   Similarity: {score:.4f}")
            print(f"   Passage: \"{content}\"")
            print()

    except Exception as e:
        print(f"Error executing search: {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()