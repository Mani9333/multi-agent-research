"""The four agents as plain functions over the shared state.

Each takes the current :class:`ResearchState` and returns the fields it updates —
exactly the shape LangGraph nodes expect. Keeping them free of graph wiring makes
them trivial to unit-test in isolation.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from .llm import ChatModel
from .prompts import critic_messages, planner_messages, researcher_messages, writer_messages
from .state import Note, ResearchState
from .tools import CorpusSearch

_JSON_ARRAY = re.compile(r"\[.*\]", re.DOTALL)
_JSON_OBJECT = re.compile(r"\{.*\}", re.DOTALL)


@dataclass
class Agents:
    model: ChatModel
    searcher: CorpusSearch
    num_subtopics: int = 4
    results_per_subtopic: int = 3

    def planner(self, state: ResearchState) -> dict:
        raw = self.model.complete(planner_messages(state["topic"], self.num_subtopics))
        plan = _parse_array(raw) or [line.strip("-* ") for line in raw.splitlines() if line.strip()]
        plan = [str(p) for p in plan][: self.num_subtopics] or [state["topic"]]
        return {"plan": plan, "cursor": 0}

    def researcher(self, state: ResearchState) -> dict:
        idx = state["cursor"]
        subtopic = state["plan"][idx]
        results = self.searcher.search(subtopic, self.results_per_subtopic)
        content = self.model.complete(researcher_messages(subtopic, results))
        note: Note = {
            "subtopic": subtopic,
            "content": content.strip(),
            "sources": sorted({r.source for r in results}),
        }
        return {"notes": [note], "cursor": idx + 1}

    def writer(self, state: ResearchState) -> dict:
        report = self.model.complete(
            writer_messages(state["topic"], state.get("notes", []), state.get("critique", ""))
        )
        return {"report": report.strip()}

    def critic(self, state: ResearchState) -> dict:
        raw = self.model.complete(critic_messages(state["topic"], state.get("report", "")))
        verdict = _parse_object(raw)
        return {
            "approved": bool(verdict.get("approved", True)),
            "critique": str(verdict.get("critique", "")),
            "revisions": state.get("revisions", 0) + 1,
        }


def _parse_array(raw: str) -> list | None:
    match = _JSON_ARRAY.search(raw)
    if not match:
        return None
    try:
        value = json.loads(match.group())
        return value if isinstance(value, list) else None
    except json.JSONDecodeError:
        return None


def _parse_object(raw: str) -> dict:
    match = _JSON_OBJECT.search(raw)
    if match:
        try:
            value = json.loads(match.group())
            if isinstance(value, dict):
                return value
        except json.JSONDecodeError:
            pass
    return {"approved": True, "critique": ""}
