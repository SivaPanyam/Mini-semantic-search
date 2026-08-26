import os
from typing import List, Dict, Any, Optional
import chromadb
from chromadb.config import Settings

class VectorStore:
    def __init__(self, collection_name: str = "documents_collection", persist_directory: str = "data/chroma_db"):
        """
        Initializes a persistent ChromaDB client and collection.
        
        Args:
            collection_name (str): Name of the collection in ChromaDB.
            persist_directory (str): Local path where vector database files are stored.
        """
        self.persist_directory = persist_directory
        self.client = chromadb.PersistentClient(path=self.persist_directory)
        
        # Get or create collection with cosine similarity metric
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        print(f"ChromaDB initialized. Collection '{collection_name}' ready with {self.collection.count()} items.")

    def add_documents(self, documents: List[Dict[str, Any]]) -> None:
        """
        Inserts document chunks into ChromaDB with embeddings and metadata.
        """
        if not documents:
            return

        ids = [doc["id"] for doc in documents]
        embeddings = [doc["vector"] for doc in documents]
        documents_text = [doc["content"] for doc in documents]
        
        # Build metadata payload excluding heavy content and vectors
        metadatas = [
            {
                "title": doc.get("title", "Untitled"),
                "parent_id": doc.get("parent_id", ""),
                "chunk_index": doc.get("chunk_index", 0),
                "word_count": doc.get("word_count", 0)
            }
            for doc in documents
        ]

        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=documents_text,
            metadatas= metadatas
        )
        print(f"Successfully indexed {len(documents)} document chunks into ChromaDB.")

    def search(
        self,
        query_vector: List[float],
        top_k: int = 3,
        filter_metadata: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Performs Approximate Nearest Neighbor (ANN) search against ChromaDB.
        """
        query_params = {
            "query_embeddings": [query_vector],
            "n_results": top_k,
            "include": ["documents", "metadatas", "distances"]
        }
        
        if filter_metadata:
            query_params["where"] = filter_metadata

        results = self.collection.query(**query_params)

        formatted_results = []
        if results and results.get("ids") and results["ids"][0]:
            ids = results["ids"][0]
            docs = results["documents"][0]
            metadatas = results["metadatas"][0]
            distances = results["distances"][0]

            for doc_id, doc_text, meta, dist in zip(ids, docs, metadatas, distances):
                # Convert cosine distance to similarity score
                similarity = 1.0 - dist
                formatted_results.append({
                    "id": doc_id,
                    "content": doc_text,
                    "title": meta.get("title", ""),
                    "parent_id": meta.get("parent_id", ""),
                    "chunk_index": meta.get("chunk_index", 0),
                    "similarity_score": round(similarity, 4)
                })

        return formatted_results

    def get_count(self) -> int:
        """Returns total vectors stored in the collection."""
        return self.collection.count()