from typing import List
from sentence_transformers import SentenceTransformer

class Embedder:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        print(f"Loading embedding model '{model_name}'...")
        self.model = SentenceTransformer(model_name)
        # Updated method name to remove FutureWarning
        self.dimension = self.model.get_embedding_dimension()
        print(f"Model loaded successfully. Vector dimension: {self.dimension}")

    def embed_text(self, text: str) -> List[float]:
        if not text or not text.strip():
            raise ValueError("Text string cannot be empty.")
            
        embedding = self.model.encode(text, convert_to_numpy=True)
        return embedding.tolist()

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
            
        embeddings = self.model.encode(texts, convert_to_numpy=True, show_progress_bar=True)
        return embeddings.tolist()