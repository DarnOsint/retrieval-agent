"""
retrieval_agent.ranker
~~~~~~~~~~~~~~~~~~~~~~
ResultRanker — score and re-rank fetched documents by relevance to a query.

The ranker uses a multi-signal TF-IDF-inspired heuristic that requires no
external model or API key.  Signals considered:

* Term frequency of query terms in title, headings, and body text.
* Positional bias — terms appearing in the first 500 characters score higher.
* Title match bonus — each query term found in the page title adds weight.
* Author/publication date presence (quality signal).
* Content length score — longer pages (up to a ceiling) score slightly higher.
* Exact phrase match bonus.
"""

from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING

from pydantic import BaseModel

if TYPE_CHECKING:
    from retrieval_agent.fetcher import FetchedDocument


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


class ScoredDocument(BaseModel):
    """A document paired with its relevance score."""

    document: "FetchedDocument"
    score: float
    signals: dict[str, float] = {}


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------


class ResultRanker:
    """
    Rank a list of ``FetchedDocument`` objects against a query.

    Parameters
    ----------
    title_weight:
        Multiplier applied to term-frequency scores derived from the page
        title (default 3.0).
    position_weight:
        Multiplier applied to term occurrences in the first 500 characters
        of the main content (default 2.0).
    length_cap:
        Content-length ceiling used when computing the length score.
        Documents at or above this length receive the maximum length bonus
        (default 10 000 characters).
    """

    def __init__(
        self,
        title_weight: float = 3.0,
        position_weight: float = 2.0,
        length_cap: int = 10_000,
    ) -> None:
        self._title_weight = title_weight
        self._position_weight = position_weight
        self._length_cap = length_cap

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """Lower-case and split into word tokens."""
        return re.findall(r"\b[a-z][a-z0-9]*\b", text.lower())

    @staticmethod
    def _query_terms(query: str) -> list[str]:
        """Extract meaningful terms from the query (stop-words removed)."""
        stop = {
            "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for",
            "of", "with", "by", "from", "is", "are", "was", "were", "be", "been",
            "being", "have", "has", "had", "do", "does", "did", "will", "would",
            "could", "should", "may", "might", "can", "what", "how", "why", "when",
            "where", "who", "which", "that", "this", "these", "those",
        }
        raw = re.findall(r"\b[a-z][a-z0-9]*\b", query.lower())
        return [t for t in raw if t not in stop] or raw

    @staticmethod
    def _tf(term: str, tokens: list[str]) -> float:
        """Term frequency: count / total tokens, log-scaled."""
        if not tokens:
            return 0.0
        count = tokens.count(term)
        if count == 0:
            return 0.0
        return math.log(1 + count) / math.log(1 + len(tokens))

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def score_relevance(self, query: str, doc: "FetchedDocument") -> float:
        """
        Compute a relevance score for *doc* with respect to *query*.

        The score is a non-negative float; higher means more relevant.
        It is not normalized to [0, 1] because relative ordering is all
        that matters.

        Parameters
        ----------
        query:
            The search query or research goal.
        doc:
            The fetched document to score.

        Returns
        -------
        float
            Relevance score.
        """
        if not doc.ok or not doc.main_content:
            return 0.0

        terms = self._query_terms(query)
        if not terms:
            return 0.0

        body_tokens = self._tokenize(doc.main_content)
        title_tokens = self._tokenize(doc.metadata.title)
        head_tokens = self._tokenize(doc.main_content[:500])

        total = 0.0
        signals: dict[str, float] = {}

        for term in terms:
            # Body TF
            body_tf = self._tf(term, body_tokens)
            signals[f"body_tf_{term}"] = body_tf
            total += body_tf

            # Title bonus
            title_tf = self._tf(term, title_tokens) * self._title_weight
            signals[f"title_tf_{term}"] = title_tf
            total += title_tf

            # Position bonus — terms in the first 500 chars
            pos_tf = self._tf(term, head_tokens) * self._position_weight
            signals[f"pos_tf_{term}"] = pos_tf
            total += pos_tf

        # Exact phrase match bonus
        phrase = " ".join(terms)
        if phrase in doc.main_content.lower():
            phrase_bonus = 2.0
            signals["phrase_bonus"] = phrase_bonus
            total += phrase_bonus

        # Content-length score (longer = marginally better, up to a cap)
        length_score = min(len(doc.main_content), self._length_cap) / self._length_cap * 0.5
        signals["length_score"] = length_score
        total += length_score

        # Quality signals
        if doc.metadata.author:
            total += 0.1
        if doc.metadata.published_date:
            total += 0.1

        return round(total, 6)

    def rank(
        self, query: str, documents: list["FetchedDocument"]
    ) -> list[ScoredDocument]:
        """
        Score every document in *documents* and return them sorted by score
        descending.

        Parameters
        ----------
        query:
            The search query or research goal.
        documents:
            Documents to rank.

        Returns
        -------
        list[ScoredDocument]
            All documents paired with their scores, highest score first.
        """
        scored = [
            ScoredDocument(document=doc, score=self.score_relevance(query, doc))
            for doc in documents
        ]
        scored.sort(key=lambda s: s.score, reverse=True)
        return scored

    def rerank(
        self,
        query: str,
        docs: list["FetchedDocument"],
        top_k: int = 5,
    ) -> list["FetchedDocument"]:
        """
        Score, sort, and return only the *top_k* most relevant documents.

        Parameters
        ----------
        query:
            The search query or research goal.
        docs:
            Candidate documents.
        top_k:
            Maximum number of documents to return (default 5).

        Returns
        -------
        list[FetchedDocument]
            Top-k documents, highest relevance first.
        """
        ranked = self.rank(query, docs)
        return [sd.document for sd in ranked[:top_k]]
