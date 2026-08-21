import math
from typing import List

def dot_product(vec1: List[float], vec2: List[float]) -> float:
    """Calculates the dot product of two vectors."""
    if len(vec1) != len(vec2):
        raise ValueError("Vectors must have the same dimension.")
    return sum(a * b for a, b in zip(vec1, vec2))

def magnitude(vec: List[float]) -> float:
    """Calculates the Euclidean norm (magnitude) of a vector."""
    return math.sqrt(sum(x ** 2 for x in vec))

def cosine_similarity(vec1: List[float], vec2: List[float]) -> float:
    """
    Calculates cosine similarity between two vectors.
    """
    if not vec1 or not vec2:
        raise ValueError("Vectors must not be empty.")
    
    if len(vec1) != len(vec2):
        raise ValueError(
            f"Dimension mismatch: Vector 1 has dimension {len(vec1)}, "
            f"but Vector 2 has dimension {len(vec2)}."
        )

    mag1 = magnitude(vec1)
    mag2 = magnitude(vec2)

    if mag1 == 0.0 or mag2 == 0.0:
        raise ValueError("Cosine similarity is undefined for zero vectors (magnitude is 0).")

    score = dot_product(vec1, vec2) / (mag1 * mag2)
    
    # Precision guard to keep score within range [-1.0, 1.0]
    return max(-1.0, min(1.0, score))