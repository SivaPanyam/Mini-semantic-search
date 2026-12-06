import time
import pytest

from src.cache import SemanticCache

pytestmark = pytest.mark.unit


def test_semantic_cache_hit_and_miss():
    cache = SemanticCache(similarity_threshold=0.95, max_size=10)
    vec1 = [1.0, 0.0, 0.0]
    cache.set("what is ml?", vec1, {"answer": "Machine learning."})

    # Exact hit
    hit = cache.get(vec1)
    assert hit is not None
    payload, sim = hit
    assert payload["answer"] == "Machine learning."
    assert sim == 1.0

    # Near-duplicate vector (cos sim > 0.95)
    near_vec = [0.99, 0.1, 0.0]
    near_hit = cache.get(near_vec)
    assert near_hit is not None
    assert near_hit[1] >= 0.95

    # Orthogonal miss
    miss = cache.get([0.0, 1.0, 0.0])
    assert miss is None

    stats = cache.stats()
    assert stats["hits"] == 2
    assert stats["misses"] == 1
    assert stats["size"] == 1


def test_semantic_cache_filter_key_isolation():
    cache = SemanticCache(similarity_threshold=0.95)
    vec = [0.5, 0.5, 0.0]
    cache.set("query", vec, {"answer": "filtered"}, filter_key="parent=doc_1")

    assert cache.get(vec, filter_key="parent=doc_1") is not None
    assert cache.get(vec, filter_key="parent=doc_2") is None


def test_semantic_cache_lru_eviction_and_ttl():
    cache = SemanticCache(similarity_threshold=0.95, max_size=2)
    cache.set("q1", [1.0, 0.0], {"answer": "a1"})
    cache.set("q2", [0.0, 1.0], {"answer": "a2"})
    # Access q1 so q2 becomes LRU
    assert cache.get([1.0, 0.0]) is not None
    cache.set("q3", [0.7, 0.7], {"answer": "a3"})

    assert cache.get([0.0, 1.0]) is None
    assert cache.get([1.0, 0.0]) is not None

    ttl_cache = SemanticCache(similarity_threshold=0.95, ttl_seconds=0.05)
    ttl_cache.set("q", [1.0, 0.0], {"answer": "temp"})
    time.sleep(0.08)
    assert ttl_cache.get([1.0, 0.0]) is None
