from research.agents import Agents
from research.llm.mock import MockChatModel
from research.tools import CorpusSearch


def _agents():
    return Agents(model=MockChatModel(), searcher=CorpusSearch("corpus"), num_subtopics=4)


def test_planner_produces_subtopics():
    out = _agents().planner({"topic": "Retrieval-Augmented Generation"})
    assert out["cursor"] == 0
    assert len(out["plan"]) == 4
    assert all(isinstance(s, str) and s for s in out["plan"])


def test_researcher_returns_note_with_sources():
    agents = _agents()
    plan = agents.planner({"topic": "Retrieval-Augmented Generation"})["plan"]
    out = agents.researcher({"plan": plan, "cursor": 0})
    assert out["cursor"] == 1
    note = out["notes"][0]
    assert note["subtopic"] == plan[0]
    assert note["content"]
    assert note["sources"]  # retrieved from the local corpus


def test_writer_and_critic():
    agents = _agents()
    notes = [{"subtopic": "Overview", "content": "RAG grounds answers. [1]", "sources": ["rag.md"]}]
    report = agents.writer({"topic": "RAG", "notes": notes})["report"]
    assert report.startswith("# RAG")
    assert "## Introduction" in report and "## Conclusion" in report
    assert "Overview" in report

    verdict = agents.critic({"topic": "RAG", "report": report})
    assert verdict["approved"] is True
    assert verdict["revisions"] == 1
