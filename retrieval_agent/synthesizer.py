"""
retrieval_agent.synthesizer
~~~~~~~~~~~~~~~~~~~~~~~~~~~
Synthesizer — merge information from multiple sources into a coherent
answer with citations.

The synthesis pipeline is intentionally model-agnostic: it works without
any LLM or external API by applying a set of extractive NLP heuristics
(sentence scoring, key-point selection, de-duplication, citation
formatting).  When an LLM is available you can subclass ``Synthesizer``
and override ``synthesize`` to call your preferred API, using
``extract_key_points`` and ``generate_citations`` as helpers.
"""

from __future__ import annotations

import re
import textwrap
import time
from collections import defaultdict
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from retrieval_agent.fetcher import FetchedDocument


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


class Citation(BaseModel):
    """A formatted reference to one source document."""

    index: int          # 1-based citation number used in the answer text
    title: str
    url: str
    author: str = ""
    published_date: str = ""
    snippet: str = ""   # representative sentence from the document


class SynthesisResult(BaseModel):
    """The output of a synthesis run."""

    query: str
    answer: str
    key_points: list[str]
    citations: list[Citation]
    source_count: int
    synthesis_time: float = Field(default_factory=time.time)

    def formatted(self) -> str:
        """Return a human-readable string combining answer and citations."""
        lines = [self.answer, "", "Sources:"]
        for c in self.citations:
            author_part = f" — {c.author}" if c.author else ""
            date_part = f" ({c.published_date})" if c.published_date else ""
            lines.append(f"  [{c.index}] {c.title}{author_part}{date_part}")
            lines.append(f"       {c.url}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------


class Synthesizer:
    """
    Extract key points from multiple documents and merge them into a
    coherent answer with citations.

    Parameters
    ----------
    max_key_points:
        Maximum number of key-point sentences to include in the answer
        (default 8).
    min_sentence_length:
        Sentences shorter than this (characters) are ignored (default 40).
    wrap_width:
        Column width used when wrapping the final answer text (default 88).
    """

    def __init__(
        self,
        max_key_points: int = 8,
        min_sentence_length: int = 40,
        wrap_width: int = 88,
    ) -> None:
        self._max_key_points = max_key_points
        self._min_sentence_length = min_sentence_length
        self._wrap_width = wrap_width

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _sentences(text: str) -> list[str]:
        """Split text into individual sentences."""
        # Split on ". ", "? ", "! " followed by an uppercase letter,
        # or on explicit newlines.
        parts = re.split(r"(?<=[.!?])\s+(?=[A-Z])|(?<=\n)\s*(?=\S)", text)
        return [p.strip() for p in parts if p.strip()]

    @staticmethod
    def _query_terms(query: str) -> list[str]:
        stop = {
            "a", "an", "the", "and", "or", "in", "on", "at", "to", "for",
            "of", "with", "by", "from", "is", "are", "was", "were",
            "what", "how", "why", "when", "where", "who", "which",
        }
        return [t for t in re.findall(r"\b[a-z]+\b", query.lower()) if t not in stop]

    def _score_sentence(self, sentence: str, query_terms: list[str]) -> float:
        """
        Score a sentence for informativeness relative to query terms.

        Signals
        -------
        * Number of distinct query terms found.
        * Sentence starts with a capital letter (structural quality).
        * Contains a number or percentage (specific data).
        * Optimal length range (80–250 chars scores highest).
        """
        s_lower = sentence.lower()
        term_hits = sum(1 for t in query_terms if t in s_lower)
        score = term_hits * 2.0

        if sentence and sentence[0].isupper():
            score += 0.5

        if re.search(r"\d", sentence):
            score += 0.5

        length = len(sentence)
        if 80 <= length <= 250:
            score += 1.0
        elif 40 <= length < 80 or 250 < length <= 400:
            score += 0.3

        return score

    @staticmethod
    def _near_duplicate(a: str, b: str) -> bool:
        """Return True if two sentences share > 70 % of their words."""
        wa = set(re.findall(r"\w+", a.lower()))
        wb = set(re.findall(r"\w+", b.lower()))
        if not wa or not wb:
            return False
        overlap = len(wa & wb) / min(len(wa), len(wb))
        return overlap > 0.70

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def extract_key_points(
        self, sources: list["FetchedDocument"]
    ) -> list[str]:
        """
        Pull the most informative sentences from a list of documents.

        Strategy
        --------
        1. Split every document's main content into sentences.
        2. Score each sentence using ``_score_sentence``.
        3. Keep only sentences above a quality threshold.
        4. Remove near-duplicates.
        5. Return the top ``max_key_points`` sentences.

        Parameters
        ----------
        sources:
            Fetched documents to extract from.

        Returns
        -------
        list[str]
            Up to ``max_key_points`` high-quality, unique sentences.
        """
        # Build a combined query from all available page titles for context
        combined_query = " ".join(s.metadata.title for s in sources if s.metadata.title)
        query_terms = self._query_terms(combined_query) or ["information"]

        candidates: list[tuple[float, str, int]] = []  # (score, sentence, doc_idx)

        for doc_idx, doc in enumerate(sources):
            if not doc.ok or not doc.main_content:
                continue
            for sentence in self._sentences(doc.main_content):
                if len(sentence) < self._min_sentence_length:
                    continue
                score = self._score_sentence(sentence, query_terms)
                if score > 0:
                    candidates.append((score, sentence, doc_idx))

        # Sort by score descending
        candidates.sort(key=lambda x: x[0], reverse=True)

        selected: list[str] = []
        for _, sentence, _ in candidates:
            if len(selected) >= self._max_key_points:
                break
            # Near-duplicate check against already-selected sentences
            if any(self._near_duplicate(sentence, s) for s in selected):
                continue
            selected.append(sentence)

        return selected

    def generate_citations(self, sources: list["FetchedDocument"]) -> list[Citation]:
        """
        Build a numbered citation list from the source documents.

        Each citation includes the document title, URL, author (if present),
        publication date (if present), and a representative snippet (the
        first clean sentence from the main content).

        Parameters
        ----------
        sources:
            Documents to cite.

        Returns
        -------
        list[Citation]
        """
        citations: list[Citation] = []
        for idx, doc in enumerate(sources, start=1):
            if not doc.ok:
                continue

            # Representative snippet: first sentence >= 40 chars
            snippet = ""
            for sentence in self._sentences(doc.main_content):
                if len(sentence) >= 40:
                    snippet = sentence[:200]
                    break

            title = (
                doc.metadata.og_title
                or doc.metadata.title
                or doc.final_url
            )

            citations.append(
                Citation(
                    index=idx,
                    title=title,
                    url=doc.final_url,
                    author=doc.metadata.author,
                    published_date=doc.metadata.published_date,
                    snippet=snippet,
                )
            )
        return citations

    def synthesize(
        self, query: str, sources: list["FetchedDocument"]
    ) -> SynthesisResult:
        """
        Merge *sources* into a coherent answer and return a
        ``SynthesisResult`` with key points and citations.

        The answer is constructed by:

        1. Extracting the best sentences across all sources.
        2. Grouping them into a short introductory paragraph followed by
           bullet points.
        3. Appending inline citation markers ``[n]`` that map to the
           full citation list.

        Parameters
        ----------
        query:
            The original research goal or question.
        sources:
            Fetched and ranked documents to synthesize.

        Returns
        -------
        SynthesisResult
        """
        ok_sources = [s for s in sources if s.ok]
        citations = self.generate_citations(ok_sources)

        if not ok_sources:
            return SynthesisResult(
                query=query,
                answer="No usable sources were retrieved. Please check your query or network connection.",
                key_points=[],
                citations=[],
                source_count=0,
            )

        # Re-run key-point extraction with the actual query for better scoring
        query_terms = self._query_terms(query) or ["information"]

        candidates: list[tuple[float, str, int]] = []
        for doc_idx, doc in enumerate(ok_sources):
            for sentence in self._sentences(doc.main_content):
                if len(sentence) < self._min_sentence_length:
                    continue
                score = self._score_sentence(sentence, query_terms)
                if score > 0:
                    candidates.append((score, sentence, doc_idx))

        candidates.sort(key=lambda x: x[0], reverse=True)

        # Build citation index map: doc_idx -> citation index (1-based)
        doc_to_citation: dict[int, int] = {
            i: c.index for i, c in enumerate(citations)
        }

        key_points: list[str] = []
        answer_parts: list[str] = []

        for _, sentence, doc_idx in candidates:
            if len(key_points) >= self._max_key_points:
                break
            if any(self._near_duplicate(sentence, kp) for kp in key_points):
                continue
            key_points.append(sentence)
            cit_num = doc_to_citation.get(doc_idx, doc_idx + 1)
            answer_parts.append(f"- {sentence} [{cit_num}]")

        # Compose the answer
        intro = (
            f"Based on {len(ok_sources)} source(s), here is a synthesis of the "
            f"available information on: {query}"
        )
        body = "\n".join(answer_parts) if answer_parts else "(No key points extracted.)"
        answer = intro + "\n\n" + body

        return SynthesisResult(
            query=query,
            answer=answer,
            key_points=key_points,
            citations=citations,
            source_count=len(ok_sources),
        )
