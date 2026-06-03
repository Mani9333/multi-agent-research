"""The research team as a LangGraph state machine.

    START → planner → researcher ──(more subtopics)──┐
                          ▲                           │
                          └───────────────────────────┘
                                     │ (plan done)
                                     ▼
                         writer → critic ──(approved / budget)──▶ END
                            ▲                │
                            └──── revise ◀───┘

The planner decomposes the topic; the researcher loops over the plan gathering
cited notes; the writer drafts a report; the critic either approves it or sends
it back for one more revision. Each edge is explicit, so the collaboration is
readable and easy to extend (add a fact-checker, parallelise research, …).
"""

from __future__ import annotations

from dataclasses import dataclass

from langgraph.graph import END, START, StateGraph

from .agents import Agents
from .llm import get_chat_model
from .llm.base import ChatModel
from .state import ResearchState
from .tools import CorpusSearch


def build_workflow(
    corpus_dir: str,
    model: ChatModel | None = None,
    *,
    num_subtopics: int = 4,
    results_per_subtopic: int = 3,
):
    """Compile the research workflow. Inject a model/corpus for tests."""
    agents = Agents(
        model=model or get_chat_model(),
        searcher=CorpusSearch(corpus_dir),
        num_subtopics=num_subtopics,
        results_per_subtopic=results_per_subtopic,
    )

    def route_research(state: ResearchState) -> str:
        return "researcher" if state["cursor"] < len(state["plan"]) else "writer"

    def route_critic(state: ResearchState) -> str:
        if state.get("approved") or state.get("revisions", 0) >= state.get("max_revisions", 1):
            return END
        return "writer"

    graph = StateGraph(ResearchState)
    graph.add_node("planner", agents.planner)
    graph.add_node("researcher", agents.researcher)
    graph.add_node("writer", agents.writer)
    graph.add_node("critic", agents.critic)

    graph.add_edge(START, "planner")
    graph.add_edge("planner", "researcher")
    graph.add_conditional_edges("researcher", route_research, {"researcher": "researcher", "writer": "writer"})
    graph.add_edge("writer", "critic")
    graph.add_conditional_edges("critic", route_critic, {"writer": "writer", END: END})
    return graph.compile()


@dataclass
class ResearchOutput:
    report: str
    plan: list[str]
    notes: list[dict]
    revisions: int


def run_research(
    topic: str,
    corpus_dir: str,
    *,
    model: ChatModel | None = None,
    num_subtopics: int = 4,
    max_revisions: int = 1,
) -> ResearchOutput:
    """Run the full workflow for a topic and return the report + trace."""
    app = build_workflow(corpus_dir, model, num_subtopics=num_subtopics)
    initial: ResearchState = {
        "topic": topic,
        "plan": [],
        "cursor": 0,
        "notes": [],
        "report": "",
        "critique": "",
        "approved": False,
        "revisions": 0,
        "max_revisions": max_revisions,
    }
    final = app.invoke(initial, config={"recursion_limit": 50})
    return ResearchOutput(
        report=final.get("report", ""),
        plan=final.get("plan", []),
        notes=final.get("notes", []),
        revisions=final.get("revisions", 0),
    )
