## 💖 Support This Project — Donations Keep It Free!

Built for the developer and AI agent community. If this saved you hours of work, please consider donating:

- **Bitcoin (BTC):** `bc1pzwa89e05x3ym25729tdduc0t77ktpe2xf24mwlw6ryamx3dz6v9q478eul`
- **Solana (SOL):** `DScse4Skd1JpW3sc7RrdMeJdZVkUpXw6X98B28Uv9Gmp`

Every contribution keeps this project free and actively maintained. Thank you! 🙏

---

# retrieval-agent

A Python retrieval agent that autonomously searches, fetches, and synthesizes information from multiple sources. Give it a goal and it plans queries, crawls the web, ranks results, deduplicates content, and returns a cited synthesis — all without manual intervention.

---

## Features

- **Autonomous search** — plans and executes multiple queries from a single goal
- **Content fetching** — downloads pages, strips boilerplate, extracts main text and metadata
- **Relevance ranking** — scores and re-ranks documents against the original query
- **Synthesis** — merges key points from multiple sources into a coherent answer with citations
- **Search memory** — caches past queries so repeated runs skip redundant network calls
- **Async-first** — built on `httpx` with full `async`/`await` support; sync wrappers included

---

## Installation

```bash
git clone https://github.com/DarnOsint/retrieval-agent.git
cd retrieval-agent
pip install -r requirements.txt
```

Python 3.10+ is required.

---

## Quick Start

```python
from retrieval_agent import RetrievalAgent

agent = RetrievalAgent()
result = agent.run("What are the latest advances in quantum error correction?")
print(result.answer)
for citation in result.citations:
    print(citation)
```

---

## Project Structure

```
retrieval-agent/
├── retrieval_agent/
│   ├── __init__.py          # Public API
│   ├── agent.py             # RetrievalAgent — orchestrator
│   ├── searcher.py          # WebSearcher — query execution and filtering
│   ├── fetcher.py           # ContentFetcher — URL fetching and text extraction
│   ├── ranker.py            # ResultRanker — relevance scoring and re-ranking
│   ├── synthesizer.py       # Synthesizer — key-point extraction and citation generation
│   └── memory.py            # SearchMemory — query/result caching
├── examples/
│   ├── basic_retrieval.py   # Single-query example
│   └── research_agent.py    # Multi-source deep research example
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Module Reference

### `RetrievalAgent`

The top-level orchestrator.

| Method | Signature | Description |
|---|---|---|
| `search` | `search(query: str) -> list[SearchResult]` | Run a web search and return ranked results |
| `fetch_url` | `fetch_url(url: str) -> FetchedDocument` | Fetch and parse a single URL |
| `synthesize` | `synthesize(query: str, documents: list[FetchedDocument]) -> SynthesisResult` | Synthesize documents into an answer |
| `run` | `run(goal: str) -> SynthesisResult` | Full autonomous pipeline from goal to answer |

### `WebSearcher`

| Method | Description |
|---|---|
| `search(query, n)` | Execute search and return up to `n` raw results |
| `parse_results(raw)` | Parse raw API/HTML response into `SearchResult` objects |
| `filter_relevant(results, query)` | Remove results with low relevance to query |
| `deduplicate(results)` | Remove duplicate URLs and near-identical snippets |

### `ContentFetcher`

| Method | Description |
|---|---|
| `fetch(url)` | Download page and return a `FetchedDocument` |
| `extract_text(html)` | Strip all HTML tags, return plain text |
| `extract_main_content(html)` | Heuristically extract the article body |
| `get_metadata(html)` | Return title, description, og tags, canonical URL |

### `ResultRanker`

| Method | Description |
|---|---|
| `rank(query, documents)` | Sort documents by relevance score descending |
| `score_relevance(query, doc)` | Return a float score for a single document |
| `rerank(query, docs, top_k)` | Return only the top-k most relevant documents |

### `Synthesizer`

| Method | Description |
|---|---|
| `synthesize(query, sources)` | Merge sources into a `SynthesisResult` with answer + citations |
| `extract_key_points(sources)` | Pull the most informative sentences from each source |
| `generate_citations(sources)` | Build formatted citation strings for all sources |

### `SearchMemory`

| Method | Description |
|---|---|
| `remember(query, results)` | Store results under a normalized query key |
| `recall(query)` | Return cached results or `None` if not found |
| `get_history()` | Return all past queries in order |
| `clear()` | Wipe the cache |

---

## Configuration

`RetrievalAgent` accepts a `config` dict at construction:

```python
agent = RetrievalAgent(config={
    "max_results": 10,        # Search results to fetch per query
    "top_k": 5,               # Documents to keep after re-ranking
    "fetch_timeout": 15,      # HTTP timeout in seconds
    "max_content_length": 50000,  # Characters to keep per page
    "user_agent": "retrieval-agent/1.0",
})
```

---

## Examples

### Basic retrieval

```bash
python examples/basic_retrieval.py
```

### Deep research agent

```bash
python examples/research_agent.py
```

---

## License

MIT License — see [LICENSE](LICENSE).

---

## Disclaimer

This tool makes outbound HTTP requests to third-party websites. Respect `robots.txt`, rate limits, and the terms of service of any site you query. The authors are not responsible for misuse.
