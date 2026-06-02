"""Prompts for each agent.

Every request carries a ``TASK:`` header so any model — including the offline
mock — can tell which role is calling and respond in the right shape.
"""

from __future__ import annotations

from .llm import Message
from .tools import SearchResult
from .state import Note

PLANNER_SYSTEM = "You are a research planner who breaks a topic into focused subtopics."
RESEARCHER_SYSTEM = "You are a researcher who writes concise, cited summaries from provided sources only."
WRITER_SYSTEM = "You are a technical writer who composes clear, well-structured markdown reports."
CRITIC_SYSTEM = "You are an editor who checks a report for completeness and grounding."


def planner_messages(topic: str, n: int) -> list[Message]:
    user = (
        f"TASK: PLAN\nTopic: {topic}\n"
        f"Return a JSON array of {n} focused subtopics (strings) that together give "
        f"thorough coverage of the topic. Return only the JSON array."
    )
    return [Message("system", PLANNER_SYSTEM), Message("user", user)]


def researcher_messages(subtopic: str, results: list[SearchResult]) -> list[Message]:
    sources = "\n".join(f"[{i}] (source: {r.source})\n{r.snippet}" for i, r in enumerate(results, 1))
    user = (
        f"TASK: RESEARCH\nSubtopic: {subtopic}\n"
        f"Write a concise summary (2-4 sentences) answering the subtopic using ONLY the "
        f"sources below. Cite them like [1].\n\nSources:\n{sources}"
    )
    return [Message("system", RESEARCHER_SYSTEM), Message("user", user)]


def writer_messages(topic: str, notes: list[Note], critique: str = "") -> list[Message]:
    blocks = []
    for note in notes:
        cites = f"  \n_Sources: {', '.join(note['sources'])}_" if note["sources"] else ""
        blocks.append(f"### {note['subtopic']}\n{note['content']}{cites}")
    notes_block = "\n\n".join(blocks)
    revision = f"\nRevise to address this feedback: {critique}\n" if critique else ""
    user = (
        f"TASK: WRITE\nTopic: {topic}\n"
        f"Write a markdown research report using ONLY the notes below. Include a short "
        f"introduction, keep one section per note (preserve the citations), and end with a "
        f"brief conclusion.{revision}\n\nNOTES:\n{notes_block}"
    )
    return [Message("system", WRITER_SYSTEM), Message("user", user)]


def critic_messages(topic: str, report: str) -> list[Message]:
    user = (
        f"TASK: CRITIQUE\nTopic: {topic}\n"
        f'Evaluate the report. Return JSON: {{"approved": bool, "critique": str}}. '
        f"Approve if it covers the topic and is grounded in cited notes.\n\nReport:\n{report}"
    )
    return [Message("system", CRITIC_SYSTEM), Message("user", user)]
