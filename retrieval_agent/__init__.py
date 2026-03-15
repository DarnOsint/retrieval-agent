"""
retrieval-agent
~~~~~~~~~~~~~~~
Autonomously searches, fetches, and synthesizes information from multiple sources.
"""

from retrieval_agent.agent import RetrievalAgent
from retrieval_agent.fetcher import ContentFetcher, FetchedDocument
from retrieval_agent.memory import SearchMemory
from retrieval_agent.ranker import ResultRanker
from retrieval_agent.searcher import SearchResult, WebSearcher
from retrieval_agent.synthesizer import SynthesisResult, Synthesizer

__all__ = [
    "RetrievalAgent",
    "ContentFetcher",
    "FetchedDocument",
    "SearchMemory",
    "ResultRanker",
    "SearchResult",
    "WebSearcher",
    "SynthesisResult",
    "Synthesizer",
]

__version__ = "1.0.0"
__author__ = "DarnOsint"
__license__ = "MIT"
