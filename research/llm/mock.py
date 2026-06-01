"""Deterministic, offline "model" for the research workflow.

Each agent (planner, researcher, writer, critic) tags its request with a
``TASK:`` header, and this mock returns a sensible, deterministic response for
each so the whole graph runs end-to-end with **zero API keys** and produces a
real, readable report. Point ``LLM_PROVIDER`` at OpenAI/Anthropic/Ollama for
genuine prose; the graph and agents are unchanged.
"""

from __future__ import annotations

import json
import re

from .base import ChatModel, Message

_SENTENCE = re.compile(r"(?<=[.!?])\s+")


class MockChatModel(ChatModel):
    name = "mock"

    def complete(self, messages: list[Message], *, temperature: float = 0.0, max_tokens: int = 1024) -> str:
        user = next((m.content for m in reversed(messages) if m.role == "user"), "")
        if "TASK: PLAN" in user:
            return self._plan(user)
        if "TASK: RESEARCH" in user:
            return self._research(user)
        if "TASK: WRITE" in user:
            return self._write(user)
        if "TASK: CRITIQUE" in user:
            return json.dumps({"approved": True, "critique": "Complete and well-grounded."})
        return "(mock) no task recognized"

    def _plan(self, user: str) -> str:
        topic = _field(user, "Topic")
        subtopics = [
            f"Overview and definition of {topic}",
            f"Key components and how {topic} works",
            f"Benefits, limitations, and tradeoffs of {topic}",
            f"Real-world applications of {topic}",
        ]
        return json.dumps(subtopics)

    def _research(self, user: str) -> str:
        match = re.search(r"Sources:\n(.*)", user, re.DOTALL)
        if not match or not match.group(1).strip():
            return "No sources were found for this subtopic."
        first = re.split(r"\n(?=\[\d+\])", match.group(1).strip())[0]
        body = re.sub(r"^\[\d+\][^\n]*\n?", "", first).strip()
        return f"{_first_sentences(body, 2)} [1]"

    def _write(self, user: str) -> str:
        topic = _field(user, "Topic")
        notes = ""
        match = re.search(r"NOTES:\n(.*)", user, re.DOTALL)
        if match:
            notes = match.group(1).strip()
        return (
            f"# {topic}\n\n"
            "## Introduction\n"
            f"This report summarizes findings on {topic}, organized by subtopic.\n\n"
            f"{notes}\n\n"
            "## Conclusion\n"
            f"The sections above cover the key aspects of {topic} drawn from the cited sources.\n"
        )


def _field(text: str, name: str) -> str:
    match = re.search(rf"{name}:\s*(.+)", text)
    return match.group(1).strip() if match else "the topic"


def _first_sentences(text: str, n: int) -> str:
    text = " ".join(text.split())
    return " ".join(_SENTENCE.split(text)[:n]).strip()
