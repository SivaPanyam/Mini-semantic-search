import pytest
from src.similarity import cosine_similarity, dot_product, magnitude
from src.search import search

def test_identical_vectors():
    vec = [0.2, 0.5, 0.3, 0.8]
    assert pytest.approx(cosine_similarity(vec, vec), abs=1e-5) == 1.0

def test_orthogonal_vectors():
    vec1 = [1.0, 0.0]
    vec2 = [0.0, 1.0]
    assert pytest.approx(cosine_similarity(vec1, vec2), abs=1e-5) == 0.0

def test_opposite_vectors():
    vec1 = [1.0, 2.0, 3.0]
    vec2 = [-1.0, -2.0, -3.0]
    assert pytest.approx(cosine_similarity(vec1, vec2), abs=1e-5) == -1.0

def test_zero_vector():
    vec1 = [0.0, 0.0, 0.0]
    vec2 = [1.0, 2.0, 3.0]
    with pytest.raises(ValueError, match="zero vectors"):
        cosine_similarity(vec1, vec2)

def test_dimension_mismatch():
    vec1 = [0.1, 0.2]
    vec2 = [0.1, 0.2, 0.3]
    with pytest.raises(ValueError, match="Dimension mismatch"):
        cosine_similarity(vec1, vec2)

def test_empty_vectors():
    with pytest.raises(ValueError, match="Vectors must not be empty"):
        cosine_similarity([], [1.0, 2.0])

def test_top_k_larger_than_dataset():
    query_vec = [0.2, 0.5, 0.3, 0.8]
    docs = [
        {"id": "d1", "title": "Doc 1", "content": "c1", "vector": [0.2, 0.5, 0.3, 0.8]},
        {"id": "d2", "title": "Doc 2", "content": "c2", "vector": [0.1, 0.1, 0.1, 0.1]}
    ]
    # Request k=5 on a dataset of size 2
    results = search(query_vec, docs, top_k=5)
    assert len(results) == 2