"""Shared state passed between the research agents."""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict


class Note(TypedDict):
    subtopic: str
    content: str
    sources: list[str]


class ResearchState(TypedDict, total=False):
    topic: str
    plan: list[str]                              # subtopics decided by the planner
    cursor: int                                  # which subtopic the researcher is on
    notes: Annotated[list[Note], operator.add]   # accumulated research (append, not replace)
    report: str                                  # drafted by the writer
    critique: str                                # feedback from the critic
    approved: bool
    revisions: int
    max_revisions: int
