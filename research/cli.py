"""Command-line entrypoint: ``python -m research "your topic"``.

Runs the planner → researcher → writer → critic workflow and writes a markdown
report to disk.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

from .graph import run_research
from .llm import get_chat_model

DEFAULT_TOPIC = "Retrieval-Augmented Generation"

BOLD, DIM, CYAN, GREEN, RESET = "\033[1m", "\033[2m", "\033[36m", "\033[32m", "\033[0m"


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description="A multi-agent research workflow (LangGraph).")
    parser.add_argument("topic", nargs="?", default=DEFAULT_TOPIC, help="what to research")
    parser.add_argument("--corpus", default="./corpus", help="folder of source documents (default: ./corpus)")
    parser.add_argument("--out", default="report.md", help="output markdown file (default: report.md)")
    parser.add_argument("--subtopics", type=int, default=4, help="how many subtopics to plan (default: 4)")
    parser.add_argument("--max-revisions", type=int, default=1, help="writer↔critic revision budget (default: 1)")
    args = parser.parse_args(argv)

    model = get_chat_model()
    print(f"{BOLD}Multi-agent research{RESET} {DIM}(model: {model.name}, corpus: {args.corpus}){RESET}")
    print(f"{BOLD}Topic:{RESET} {args.topic}\n")

    out = run_research(
        args.topic,
        args.corpus,
        model=model,
        num_subtopics=args.subtopics,
        max_revisions=args.max_revisions,
    )

    print(f"{CYAN}Plan ({len(out.plan)} subtopics):{RESET}")
    for i, sub in enumerate(out.plan, 1):
        print(f"  {i}. {sub}")
    print(f"\n{CYAN}Researched {len(out.notes)} notes{RESET} {DIM}(revisions: {out.revisions}){RESET}")
    for note in out.notes:
        srcs = ", ".join(note["sources"]) or "no local sources"
        print(f"  • {note['subtopic']} {DIM}[{srcs}]{RESET}")

    Path(args.out).write_text(out.report, encoding="utf-8")
    print(f"\n{GREEN}{BOLD}✓ Report written to {args.out}{RESET} ({len(out.report)} chars)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
