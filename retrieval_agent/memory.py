"""
retrieval_agent.memory
~~~~~~~~~~~~~~~~~~~~~~
SearchMemory — stores and retrieves past search results to avoid redundant
network calls across multiple agent runs or within a single session.
"""

from __future__ import annotations

import hashlib
import re
import time
from typing import Any

from pydantic import BaseModel, Field


class MemoryEntry(BaseModel):
    """One cached search result set."""

    query: str
    normalized_key: str
    results: list[Any]
    timestamp: float = Field(default_factory=time.time)
    hit_count: int = 0


class SearchMemory:
    """
    In-memory cache mapping normalized query strings to their search results.

    The cache is keyed on a normalized, lower-cased, punctuation-stripped
    version of the query so that minor phrasing differences ("python async",
    "Python  Async") resolve to the same entry.

    Parameters
    ----------
    ttl:
        Time-to-live in seconds.  Entries older than this are treated as
        cache misses.  Pass ``None`` to disable expiry (default).
    max_entries:
        Maximum number of entries to hold.  When the limit is reached the
        oldest entry is evicted before inserting a new one.  Pass ``None``
        for unlimited (default).
    """

    def __init__(self, ttl: float | None = None, max_entries: int | None = None) -> None:
        self._ttl = ttl
        self._max_entries = max_entries
        self._store: dict[str, MemoryEntry] = {}
        self._order: list[str] = []  # insertion order for LRU eviction

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize(query: str) -> str:
        """Lower-case, collapse whitespace, strip punctuation."""
        q = query.lower().strip()
        q = re.sub(r"[^\w\s]", "", q)
        q = re.sub(r"\s+", " ", q)
        return q

    @staticmethod
    def _make_key(normalized: str) -> str:
        return hashlib.sha256(normalized.encode()).hexdigest()[:16]

    def _is_expired(self, entry: MemoryEntry) -> bool:
        if self._ttl is None:
            return False
        return (time.time() - entry.timestamp) > self._ttl

    def _evict_oldest(self) -> None:
        if self._order:
            oldest_key = self._order.pop(0)
            self._store.pop(oldest_key, None)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def remember(self, query: str, results: list[Any]) -> None:
        """
        Store *results* under *query*.

        If *query* is already cached the entry is refreshed with the new
        results and its timestamp is reset.

        Parameters
        ----------
        query:
            The original search query string.
        results:
            Any list of objects (typically ``SearchResult`` or
            ``FetchedDocument`` instances).
        """
        normalized = self._normalize(query)
        key = self._make_key(normalized)

        if key in self._store:
            self._order.remove(key)

        if self._max_entries is not None and len(self._store) >= self._max_entries:
            self._evict_oldest()

        self._store[key] = MemoryEntry(
            query=query,
            normalized_key=key,
            results=results,
        )
        self._order.append(key)

    def recall(self, query: str) -> list[Any] | None:
        """
        Return cached results for *query*, or ``None`` on a cache miss.

        A miss is returned when:

        * the query has never been seen, or
        * the cached entry has expired (TTL exceeded).

        Parameters
        ----------
        query:
            The search query to look up.

        Returns
        -------
        list or None
            The cached list of results, or ``None`` if not found / expired.
        """
        normalized = self._normalize(query)
        key = self._make_key(normalized)
        entry = self._store.get(key)

        if entry is None:
            return None

        if self._is_expired(entry):
            self._store.pop(key)
            if key in self._order:
                self._order.remove(key)
            return None

        entry.hit_count += 1
        return entry.results

    def get_history(self) -> list[str]:
        """
        Return all cached query strings in insertion order.

        Returns
        -------
        list[str]
            Original (un-normalized) query strings, oldest first.
        """
        return [self._store[k].query for k in self._order if k in self._store]

    def clear(self) -> None:
        """Wipe the entire cache."""
        self._store.clear()
        self._order.clear()

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._store)

    def __contains__(self, query: str) -> bool:
        return self.recall(query) is not None

    def stats(self) -> dict[str, Any]:
        """Return a summary dict with cache size and total hits."""
        total_hits = sum(e.hit_count for e in self._store.values())
        return {
            "entries": len(self._store),
            "total_hits": total_hits,
            "ttl": self._ttl,
            "max_entries": self._max_entries,
        }
