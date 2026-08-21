from typing import List, Dict, Any
from src.similarity import cosine_similarity

def search(
    query_vector: List[float],
    documents: List[Dict[str, Any]],
    top_k: int = 3
) -> List[Dict[str, Any]]:
    """
    Searches documents using vector similarity and returns top-k results.
    """
    if not query_vector:
        raise ValueError("Query vector cannot be empty.")
        
    if not documents:
        return []

    if top_k <= 0:
        raise ValueError("top_k must be a positive integer greater than zero.")

    results = []
    
    for doc in documents:
        # Calculate similarity score against query vector
        score = cosine_similarity(query_vector, doc["vector"])
        
        # Create a shallow copy to preserve original doc data and attach score
        result_doc = doc.copy()
        result_doc["similarity_score"] = round(score, 4)
        results.append(result_doc)

    # Sort results by similarity score in descending order
    results.sort(key=lambda item: item["similarity_score"], reverse=True)

    # Clamp top_k to total document count if top_k exceeds dataset size
    return results[:top_k]