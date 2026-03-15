"""
examples/research_agent.py
~~~~~~~~~~~~~~~~~~~~~~~~~~
Deep, multi-source research example.

The agent is configured to be more thorough (more results, more sub-queries)
and produces a report-style output complete with citations and key points
organized by topic.

Run:
    python examples/research_agent.py
"""

from __future__ import annotations

import sys
import textwrap
from datetime import datetime

from retrieval_agent import RetrievalAgent
from retrieval_agent.synthesizer import Synthesizer


# ---------------------------------------------------------------------------
# Topics to research — edit as needed
# ---------------------------------------------------------------------------

RESEARCH_GOALS = [
    "What are the latest advances in large language model reasoning?",
    "How does retrieval-augmented generation work?",
]


def run_research(goal: str, agent: RetrievalAgent) -> None:
    """Run a single research goal and print a formatted report section."""
    print(f"\n{'#' * 70}")
    print(f"  RESEARCH GOAL")
    print(f"  {goal}")
    print(f"{'#' * 70}\n")

    result = agent.run(goal)

    # ---- Answer ----
    print("ANSWER")
    print("-" * 60)
    # Word-wrap for readability
    for line in result.answer.splitlines():
        if line.startswith("-"):
            # Bullet point — indent wrapped continuation lines
            wrapped = textwrap.fill(line, width=80, subsequent_indent="  ")
        else:
            wrapped = textwrap.fill(line, width=80) if line.strip() else ""
        print(wrapped)

    # ---- Key points ----
    if result.key_points:
        print()
        print("KEY POINTS")
        print("-" * 60)
        for i, point in enumerate(result.key_points, start=1):
            wrapped = textwrap.fill(
                f"{i}. {point}", width=80, subsequent_indent="   "
            )
            print(wrapped)

    # ---- Citations ----
    if result.citations:
        print()
        print("REFERENCES")
        print("-" * 60)
        for c in result.citations:
            parts = [f"[{c.index}] {c.title}"]
            if c.author:
                parts.append(f"    Author: {c.author}")
            if c.published_date:
                parts.append(f"    Date: {c.published_date}")
            parts.append(f"    URL: {c.url}")
            if c.snippet:
                snippet = textwrap.fill(
                    f'    "{c.snippet}"', width=80, subsequent_indent="    "
                )
                parts.append(snippet)
            print("\n".join(parts))
            print()

    print(f"Sources synthesized: {result.source_count}")


def main() -> None:
    # Configure the agent for deeper research
    agent = RetrievalAgent(
        config={
            "max_results": 10,
            "top_k": 5,
            "num_queries": 3,
            "fetch_timeout": 20,
            "max_content_length": 60_000,
            "use_memory": True,   # Cache queries within this session
        }
    )

    print("=" * 70)
    print("  MULTI-SOURCE RESEARCH AGENT")
    print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)

    with agent:
        for goal in RESEARCH_GOALS:
            run_research(goal, agent)

        # Session summary
        print("\n" + "=" * 70)
        print("SESSION SUMMARY")
        print("=" * 70)
        history = agent.memory.get_history()
        stats = agent.memory.stats()
        print(f"Total queries executed : {stats['entries']}")
        print(f"Cache hits             : {stats['total_hits']}")
        print(f"Queries in history     : {len(history)}")
        print()
        for i, q in enumerate(history, start=1):
            print(f"  {i:2d}. {q}")

    print(f"\nFinished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()
