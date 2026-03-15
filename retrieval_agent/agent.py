"""
retrieval_agent.agent
~~~~~~~~~~~~~~~~~~~~~
RetrievalAgent — the top-level orchestrator that wires together
WebSearcher, ContentFetcher, ResultRanker, Synthesizer, and SearchMemory
into a single autonomous pipeline.

Typical usage::

    agent = RetrievalAgent()
    result = agent.run("What are the latest advances in quantum computing?")
    print(result.formatted())
"""

from __future__ import annotations

import re
import time
from typing import Any

from retrieval_agent.fetcher import ContentFetcher, FetchedDocument
from retrieval_agent.memory import SearchMemory
from retrieval_agent.ranker import ResultRanker
from retrieval_agent.searcher import SearchResult, WebSearcher
from retrieval_agent.synthesizer import SynthesisResult, Synthesizer


# ---------------------------------------------------------------------------
# Default configuration
# ---------------------------------------------------------------------------

_DEFAULT_CONFIG: dict[str, Any] = {
    # Number of search results to request per query
    "max_results": 10,
    # Number of documents to keep after re-ranking
    "top_k": 5,
    # HTTP timeout in seconds for both search and fetch
    "fetch_timeout": 15,
    # Maximum characters to retain from each page
    "max_content_length": 50_000,
    # User-Agent header sent with every request
    "user_agent": "retrieval-agent/1.0 (educational/research)",
    # Number of sub-queries to generate from the goal (used by run())
    "num_queries": 3,
    # Whether to use the memory cache
    "use_memory": True,
    # Memory TTL in seconds (None = no expiry)
    "memory_ttl": None,
}


# ---------------------------------------------------------------------------
# RetrievalAgent
# ---------------------------------------------------------------------------


class RetrievalAgent:
    """
    Autonomous agent that searches, fetches, ranks, and synthesizes
    information from the web.

    Parameters
    ----------
    config:
        Optional dict of configuration values that override the defaults.
        See ``_DEFAULT_CONFIG`` for all available keys.

    Examples
    --------
    Simple single-query run:

    >>> agent = RetrievalAgent()
    >>> result = agent.run("benefits of intermittent fasting")
    >>> print(result.answer)

    Custom configuration:

    >>> agent = RetrievalAgent(config={"top_k": 3, "max_results": 5})
    >>> result = agent.search("python async programming")
    """

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        cfg = {**_DEFAULT_CONFIG, **(config or {})}

        self._max_results: int = cfg["max_results"]
        self._top_k: int = cfg["top_k"]
        self._num_queries: int = cfg["num_queries"]
        self._use_memory: bool = cfg["use_memory"]

        self._searcher = WebSearcher(
            timeout=cfg["fetch_timeout"],
            user_agent=cfg["user_agent"],
        )
        self._fetcher = ContentFetcher(
            timeout=cfg["fetch_timeout"],
            max_content_length=cfg["max_content_length"],
            user_agent=cfg["user_agent"],
        )
        self._ranker = ResultRanker()
        self._synthesizer = Synthesizer()
        self._memory = SearchMemory(ttl=cfg["memory_ttl"])

    # ------------------------------------------------------------------
    # Public API — individual steps
    # ------------------------------------------------------------------

    def search(self, query: str) -> list[SearchResult]:
        """
        Run a web search for *query* and return ranked, deduplicated results.

        Results are cached in ``SearchMemory`` so repeated calls with the
        same query are served from cache.

        Parameters
        ----------
        query:
            The search query string.

        Returns
        -------
        list[SearchResult]
            Up to ``max_results`` results, filtered and deduplicated.
        """
        if self._use_memory:
            cached = self._memory.recall(query)
            if cached is not None:
                print(f"[memory] Cache hit for: {query!r}")
                return cached  # type: ignore[return-value]

        print(f"[search] Querying: {query!r}")
        results = self._searcher.search(query, n=self._max_results)
        print(f"[search] Got {len(results)} results")

        if self._use_memory:
            self._memory.remember(query, results)

        return results

    def fetch_url(self, url: str) -> FetchedDocument:
        """
        Fetch *url* and return a ``FetchedDocument`` with extracted text and
        metadata.

        Parameters
        ----------
        url:
            The URL to download and parse.

        Returns
        -------
        FetchedDocument
            Always returned even on error; check ``doc.ok`` before use.
        """
        print(f"[fetch] {url}")
        doc = self._fetcher.fetch(url)
        if doc.ok:
            print(f"[fetch] OK  {doc.status_code}  {doc.word_count} words  ({doc.elapsed_seconds:.2f}s)")
        else:
            print(f"[fetch] ERR {url} — {doc.error}")
        return doc

    def synthesize(self, query: str, documents: list[FetchedDocument]) -> SynthesisResult:
        """
        Synthesize *documents* into a coherent answer about *query*.

        Parameters
        ----------
        query:
            The research goal or question.
        documents:
            Pre-fetched documents to synthesize.

        Returns
        -------
        SynthesisResult
        """
        ok_docs = [d for d in documents if d.ok]
        print(f"[synthesize] Synthesizing from {len(ok_docs)} usable documents")
        return self._synthesizer.synthesize(query, ok_docs)

    # ------------------------------------------------------------------
    # Public API — full autonomous pipeline
    # ------------------------------------------------------------------

    def run(self, goal: str) -> SynthesisResult:
        """
        Full autonomous retrieval pipeline: plan queries → search → fetch →
        rank → synthesize.

        Steps
        -----
        1. **Plan** — derive up to ``num_queries`` search queries from *goal*.
        2. **Search** — execute each query and collect unique result URLs.
        3. **Fetch** — download each unique URL.
        4. **Rank** — re-rank fetched documents by relevance to *goal*.
        5. **Synthesize** — merge the top-k documents into an answer.

        Parameters
        ----------
        goal:
            The high-level research goal or question.

        Returns
        -------
        SynthesisResult
            Final answer with key points and citations.
        """
        start = time.monotonic()
        print(f"\n{'='*60}")
        print(f"[agent] Goal: {goal!r}")
        print(f"{'='*60}")

        # Step 1: plan queries
        queries = self._plan_queries(goal)
        print(f"[agent] Planned {len(queries)} queries: {queries}")

        # Step 2: search all queries and collect unique URLs
        all_results: list[SearchResult] = []
        seen_urls: set[str] = set()
        for q in queries:
            results = self.search(q)
            for r in results:
                if r.url not in seen_urls:
                    seen_urls.add(r.url)
                    all_results.append(r)

        print(f"[agent] Total unique URLs to fetch: {len(all_results)}")

        # Step 3: fetch documents (up to 2 * top_k to give ranker headroom)
        fetch_limit = min(len(all_results), self._top_k * 2)
        urls_to_fetch = [r.url for r in all_results[:fetch_limit]]
        documents = [self.fetch_url(url) for url in urls_to_fetch]

        # Step 4: re-rank
        ranked_docs = self._ranker.rerank(goal, documents, top_k=self._top_k)
        print(f"[agent] Kept {len(ranked_docs)} documents after re-ranking")

        # Step 5: synthesize
        result = self.synthesize(goal, ranked_docs)
        elapsed = time.monotonic() - start
        print(f"[agent] Done in {elapsed:.2f}s — {result.source_count} sources cited")
        print(f"{'='*60}\n")

        return result

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _plan_queries(self, goal: str) -> list[str]:
        """
        Derive multiple search queries from a research goal.

        For a short goal (≤ 5 words) the goal itself is used as the primary
        query and two reformulations are added.  For longer goals the goal
        is first and reformulations cover narrower facets.

        Parameters
        ----------
        goal:
            The high-level goal string.

        Returns
        -------
        list[str]
            Between 1 and ``num_queries`` distinct query strings.
        """
        queries: list[str] = [goal]

        # Strip question marks, leading wh-words for a cleaner keyword query
        keyword_query = re.sub(
            r"^(what|how|why|when|where|who|which|is|are|was|were|does|do|can)\s+",
            "",
            goal.lower().strip("?. "),
            flags=re.IGNORECASE,
        ).strip()
        if keyword_query and keyword_query.lower() != goal.lower():
            queries.append(keyword_query)

        # Add a "latest" / "overview" reformulation
        if len(queries) < self._num_queries:
            queries.append(f"{keyword_query} overview")
        if len(queries) < self._num_queries:
            queries.append(f"{keyword_query} explained")

        # Deduplicate while preserving order
        seen: set[str] = set()
        unique: list[str] = []
        for q in queries:
            if q.lower() not in seen:
                seen.add(q.lower())
                unique.append(q)

        return unique[: self._num_queries]

    # ------------------------------------------------------------------
    # Resource management
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Release underlying HTTP clients."""
        self._searcher.close()
        self._fetcher.close()

    @property
    def memory(self) -> SearchMemory:
        """Direct access to the agent's SearchMemory instance."""
        return self._memory

    def __enter__(self) -> "RetrievalAgent":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
