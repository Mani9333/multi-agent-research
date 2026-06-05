from research.graph import run_research
from research.llm.base import Message
from research.llm.mock import MockChatModel


def test_end_to_end_report():
    out = run_research("Retrieval-Augmented Generation", "corpus", model=MockChatModel(), num_subtopics=4)
    assert len(out.plan) == 4
    assert len(out.notes) == 4  # one per subtopic (researcher loop ran fully)
    assert out.report.startswith("# Retrieval-Augmented Generation")
    assert "## Introduction" in out.report
    assert "## Conclusion" in out.report
    assert out.report.count("### ") >= 4  # one section per note
    assert out.revisions == 1  # mock critic approves on the first pass


class _AlwaysReviseModel(MockChatModel):
    """Disapproves every critique, to exercise the writer↔critic revision loop."""

    def complete(self, messages, *, temperature=0.0, max_tokens=1024):
        user = next((m.content for m in reversed(messages) if m.role == "user"), "")
        if "TASK: CRITIQUE" in user:
            return '{"approved": false, "critique": "add more detail"}'
        return super().complete(messages, temperature=temperature, max_tokens=max_tokens)


def test_revision_loop_respects_budget():
    out = run_research(
        "Retrieval-Augmented Generation",
        "corpus",
        model=_AlwaysReviseModel(),
        num_subtopics=2,
        max_revisions=2,
    )
    assert out.revisions == 2  # stops at the budget even though never approved
    assert out.report
