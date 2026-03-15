"""
examples/basic_retrieval.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~
Minimal example: perform a single search, fetch the top results, and
print a synthesis.

Run:
    python examples/basic_retrieval.py
"""

from __future__ import annotations

from retrieval_agent import RetrievalAgent


def main() -> None:
    query = "Python async programming best practices 2024"

    print(f"Query: {query}\n")

    with RetrievalAgent() as agent:
        # -- Option A: full autonomous pipeline --
        result = agent.run(query)

        print("=" * 60)
        print("ANSWER")
        print("=" * 60)
        print(result.answer)

        print()
        print("=" * 60)
        print("KEY POINTS")
        print("=" * 60)
        for i, point in enumerate(result.key_points, start=1):
            print(f"  {i}. {point}")

        print()
        print("=" * 60)
        print("CITATIONS")
        print("=" * 60)
        for citation in result.citations:
            print(f"  [{citation.index}] {citation.title}")
            print(f"       {citation.url}")
            if citation.author:
                print(f"       Author: {citation.author}")
            if citation.published_date:
                print(f"       Published: {citation.published_date}")
            print()

        # -- Option B: step-by-step (search → fetch → synthesize) --
        print("=" * 60)
        print("STEP-BY-STEP EXAMPLE")
        print("=" * 60)

        search_results = agent.search("asyncio python tutorial")
        print(f"Found {len(search_results)} search results\n")

        if search_results:
            top_url = search_results[0].url
            doc = agent.fetch_url(top_url)
            if doc.ok:
                print(f"Title: {doc.metadata.title}")
                print(f"Words: {doc.word_count}")
                print(f"Preview: {doc.main_content[:300]}...")
            else:
                print(f"Fetch failed: {doc.error}")

        # Memory stats
        print()
        print("Memory cache stats:", agent.memory.stats())
        print("History:", agent.memory.get_history())


if __name__ == "__main__":
    main()
