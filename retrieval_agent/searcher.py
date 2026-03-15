"""
retrieval_agent.searcher
~~~~~~~~~~~~~~~~~~~~~~~~
WebSearcher — query execution, result parsing, relevance filtering, and
deduplication.

The default implementation uses the DuckDuckGo HTML interface so that no
API key is required out of the box.  You can subclass ``WebSearcher`` and
override ``_raw_search`` to plug in any other search backend (Google Custom
Search, Bing, SerpAPI, etc.).
"""

from __future__ import annotations

import hashlib
import re
import time
from urllib.parse import urlencode, urlparse

import httpx
from pydantic import BaseModel, Field, HttpUrl


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


class SearchResult(BaseModel):
    """A single result returned by a web search."""

    title: str
    url: str
    snippet: str
    rank: int = 0
    relevance_score: float = 0.0
    source: str = "web"


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------


class WebSearcher:
    """
    Execute web searches and post-process the results.

    Parameters
    ----------
    timeout:
        HTTP request timeout in seconds (default 15).
    user_agent:
        User-Agent header sent with every request.
    min_snippet_length:
        Snippets shorter than this (in characters) are considered low-quality
        and are discarded during filtering.
    """

    _DDG_URL = "https://html.duckduckgo.com/html/"

    def __init__(
        self,
        timeout: float = 15.0,
        user_agent: str = "retrieval-agent/1.0 (educational/research)",
        min_snippet_length: int = 40,
    ) -> None:
        self._timeout = timeout
        self._user_agent = user_agent
        self._min_snippet_length = min_snippet_length
        self._client: httpx.Client | None = None

    # ------------------------------------------------------------------
    # HTTP helpers
    # ------------------------------------------------------------------

    def _get_client(self) -> httpx.Client:
        if self._client is None or self._client.is_closed:
            self._client = httpx.Client(
                timeout=self._timeout,
                headers={"User-Agent": self._user_agent},
                follow_redirects=True,
            )
        return self._client

    def close(self) -> None:
        """Close the underlying HTTP client."""
        if self._client and not self._client.is_closed:
            self._client.close()

    # ------------------------------------------------------------------
    # Raw search
    # ------------------------------------------------------------------

    def _raw_search(self, query: str, n: int) -> str:
        """
        Hit the DuckDuckGo HTML endpoint and return raw HTML.

        Override this method to swap in a different search backend.
        """
        client = self._get_client()
        params = {"q": query, "kl": "us-en"}
        try:
            resp = client.post(self._DDG_URL, data=params)
            resp.raise_for_status()
            return resp.text
        except httpx.HTTPError as exc:
            raise RuntimeError(f"Search request failed: {exc}") from exc

    # ------------------------------------------------------------------
    # Parsing
    # ------------------------------------------------------------------

    def parse_results(self, raw: str) -> list[SearchResult]:
        """
        Parse raw HTML from DuckDuckGo into a list of ``SearchResult`` objects.

        Parameters
        ----------
        raw:
            Raw HTML string returned by ``_raw_search``.

        Returns
        -------
        list[SearchResult]
            Parsed results, preserving original order.
        """
        results: list[SearchResult] = []

        # Extract result blocks — DuckDuckGo wraps each result in a <div
        # class="result__body"> or similar structure.  We use a lightweight
        # regex approach to avoid adding a heavy HTML-parser dependency.
        blocks = re.findall(
            r'<a[^>]+class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>.*?'
            r'<a[^>]+class="result__snippet"[^>]*>(.*?)</a>',
            raw,
            re.DOTALL,
        )

        for rank, (url, title_html, snippet_html) in enumerate(blocks, start=1):
            title = re.sub(r"<[^>]+>", "", title_html).strip()
            snippet = re.sub(r"<[^>]+>", "", snippet_html).strip()
            # DuckDuckGo sometimes wraps URLs in redirect URLs — unwrap them.
            url = self._unwrap_ddg_url(url)
            if not url or not title:
                continue
            results.append(
                SearchResult(
                    title=title,
                    url=url,
                    snippet=snippet,
                    rank=rank,
                )
            )

        return results

    @staticmethod
    def _unwrap_ddg_url(url: str) -> str:
        """Strip DuckDuckGo redirect wrapper if present."""
        # DDG sometimes uses //duckduckgo.com/l/?uddg=<encoded_url>
        match = re.search(r"uddg=([^&]+)", url)
        if match:
            from urllib.parse import unquote
            return unquote(match.group(1))
        return url

    # ------------------------------------------------------------------
    # Filtering and deduplication
    # ------------------------------------------------------------------

    def filter_relevant(
        self, results: list[SearchResult], query: str
    ) -> list[SearchResult]:
        """
        Remove results that are unlikely to be relevant to *query*.

        Filtering criteria:

        * Snippet shorter than ``min_snippet_length`` characters.
        * None of the significant query terms appear in title or snippet.
        * URL points to a binary file (pdf, zip, exe, …).

        Parameters
        ----------
        results:
            Candidate results to filter.
        query:
            The original search query used to judge relevance.

        Returns
        -------
        list[SearchResult]
            Filtered subset, preserving original order.
        """
        _BINARY_EXT = re.compile(
            r"\.(pdf|zip|tar|gz|rar|7z|exe|dmg|pkg|deb|rpm|iso|bin|apk|ipa)$",
            re.IGNORECASE,
        )
        stop_words = {
            "a", "an", "the", "and", "or", "but", "in", "on", "at", "to",
            "for", "of", "with", "by", "from", "is", "are", "was", "were",
            "be", "been", "being", "have", "has", "had", "do", "does", "did",
            "will", "would", "could", "should", "may", "might", "can",
        }
        query_terms = [
            w.lower() for w in re.findall(r"\w+", query) if w.lower() not in stop_words
        ]

        filtered: list[SearchResult] = []
        for result in results:
            # Drop binary files
            path = urlparse(result.url).path
            if _BINARY_EXT.search(path):
                continue
            # Drop empty snippets
            if len(result.snippet) < self._min_snippet_length:
                continue
            # Require at least one query term present
            haystack = (result.title + " " + result.snippet).lower()
            if query_terms and not any(t in haystack for t in query_terms):
                continue
            filtered.append(result)

        return filtered

    def deduplicate(self, results: list[SearchResult]) -> list[SearchResult]:
        """
        Remove results with duplicate URLs or near-identical snippets.

        Two snippets are considered near-identical when the first 120
        characters are the same after whitespace normalization.

        Parameters
        ----------
        results:
            Results that may contain duplicates.

        Returns
        -------
        list[SearchResult]
            Deduplicated list, preserving order of first occurrence.
        """
        seen_urls: set[str] = set()
        seen_snippet_hashes: set[str] = set()
        unique: list[SearchResult] = []

        for result in results:
            # Normalize URL (strip trailing slash, lowercase scheme+host)
            parsed = urlparse(result.url)
            norm_url = (
                parsed.scheme.lower()
                + "://"
                + parsed.netloc.lower()
                + parsed.path.rstrip("/")
            )
            if norm_url in seen_urls:
                continue

            # Snippet fingerprint
            snippet_head = re.sub(r"\s+", " ", result.snippet)[:120]
            snippet_hash = hashlib.md5(snippet_head.encode()).hexdigest()
            if snippet_hash in seen_snippet_hashes:
                continue

            seen_urls.add(norm_url)
            seen_snippet_hashes.add(snippet_hash)
            unique.append(result)

        return unique

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def search(self, query: str, n: int = 10) -> list[SearchResult]:
        """
        Execute a web search and return up to *n* filtered, deduplicated results.

        Parameters
        ----------
        query:
            The search query string.
        n:
            Maximum number of results to return (default 10).

        Returns
        -------
        list[SearchResult]
            Results ranked by their original search-engine position, with
            low-quality and duplicate entries removed.
        """
        raw = self._raw_search(query, n)
        results = self.parse_results(raw)
        results = self.filter_relevant(results, query)
        results = self.deduplicate(results)
        return results[:n]

    def __enter__(self) -> "WebSearcher":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
