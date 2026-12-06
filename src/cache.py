from __future__ import annotations

from dataclasses import dataclass, field
import threading
import time
from typing import Any

from src.similarity import cosine_similarity


@dataclass
class CacheEntry:
    """Single cached query-response entry."""

    query: str
    query_vector: list[float]
    response: dict[str, Any]
    filter_key: str = ""
    created_at: float = field(default_factory=time.monotonic)
    last_accessed_at: float = field(default_factory=time.monotonic)


class SemanticCache:
    """
    Lightweight in-memory semantic response cache using cosine similarity.

    Returns cached responses when a new query's embedding has cosine
    similarity >= `similarity_threshold` (default 0.95) and shares the
    same `filter_key`.
    """

    def __init__(
        self,
        similarity_threshold: float = 0.95,
        max_size: int = 256,
        ttl_seconds: float | None = None,
    ) -> None:
        if not 0.0 < similarity_threshold <= 1.0:
            raise ValueError("similarity_threshold must be in (0.0, 1.0].")
        if max_size <= 0:
            raise ValueError("max_size must be a positive integer.")
        if ttl_seconds is not None and ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive when set.")

        self.similarity_threshold = similarity_threshold
        self.max_size = max_size
        self.ttl_seconds = ttl_seconds

        self._entries: list[CacheEntry] = []
        self._lock = threading.Lock()
        self._hits = 0
        self._misses = 0
        self._access_counter = 0

    def _prune_expired(self, now: float) -> None:
        if self.ttl_seconds is None:
            return
        self._entries = [
            entry
            for entry in self._entries
            if (now - entry.created_at) < self.ttl_seconds
        ]

    def get(
        self,
        query_vector: list[float],
        filter_key: str = "",
    ) -> tuple[dict[str, Any], float] | None:
        """
        Look up a cached response matching `query_vector` and `filter_key`.

        Returns
        -------
        tuple[dict[str, Any], float] | None
            (cached_response_copy, best_similarity) on hit, else None.
        """
        if not query_vector:
            return None

        now = time.monotonic()
        with self._lock:
            self._prune_expired(now)

            best_entry: CacheEntry | None = None
            best_score = -1.0

            for entry in self._entries:
                if entry.filter_key != filter_key:
                    continue
                if len(entry.query_vector) != len(query_vector):
                    continue
                try:
                    score = cosine_similarity(query_vector, entry.query_vector)
                except ValueError:
                    continue

                if score >= self.similarity_threshold and score > best_score:
                    best_score = score
                    best_entry = entry

            if best_entry is not None:
                self._access_counter += 1
                best_entry.last_accessed_at = float(self._access_counter)
                self._hits += 1
                return dict(best_entry.response), round(best_score, 4)

            self._misses += 1
            return None

    def set(
        self,
        query: str,
        query_vector: list[float],
        response: dict[str, Any],
        filter_key: str = "",
    ) -> None:
        """Store a query embedding and response payload in the cache."""
        if not query_vector:
            return

        now = time.monotonic()
        with self._lock:
            self._prune_expired(now)

            # Evict least-recently-accessed entry when at capacity.
            if len(self._entries) >= self.max_size:
                lru_idx = min(
                    range(len(self._entries)),
                    key=lambda idx: self._entries[idx].last_accessed_at,
                )
                self._entries.pop(lru_idx)

            self._access_counter += 1
            self._entries.append(
                CacheEntry(
                    query=query,
                    query_vector=list(query_vector),
                    response=dict(response),
                    filter_key=filter_key,
                    created_at=now,
                    last_accessed_at=float(self._access_counter),
                )
            )

    def clear(self) -> None:
        """Remove all cached entries and reset hit/miss counters."""
        with self._lock:
            self._entries.clear()
            self._hits = 0
            self._misses = 0

    def stats(self) -> dict[str, Any]:
        """Return cache size and hit/miss metrics."""
        with self._lock:
            self._prune_expired(time.monotonic())
            total = self._hits + self._misses
            hit_rate = round(self._hits / total, 4) if total > 0 else 0.0
            return {
                "size": len(self._entries),
                "max_size": self.max_size,
                "similarity_threshold": self.similarity_threshold,
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate": hit_rate,
            }
