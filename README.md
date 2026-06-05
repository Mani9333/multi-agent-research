# multi-agent-research — a research team as a LangGraph workflow

Give it a topic; a small team of agents plans the research, gathers **cited**
evidence from a corpus, writes a structured markdown report, and reviews it. It's
a compact, readable example of **multi-agent orchestration** — the pattern
interviewers ask about — with the collaboration modelled explicitly as a
**LangGraph** state machine.

It runs **offline with zero API keys** (a deterministic mock model + a local
document corpus) and switches to **OpenAI, Anthropic, or Ollama** with one
environment variable.

```console
$ python -m research "Retrieval-Augmented Generation"
Multi-agent research (model: mock, corpus: ./corpus)
Topic: Retrieval-Augmented Generation

Plan (4 subtopics):
  1. Overview and definition of Retrieval-Augmented Generation
  2. Key components and how Retrieval-Augmented Generation works
  3. Benefits, limitations, and tradeoffs of Retrieval-Augmented Generation
  4. Real-world applications of Retrieval-Augmented Generation

Researched 4 notes (revisions: 1)
  • Overview and definition of … [retrieval-augmented-generation.md]
  • Key components and how …     [retrieval-augmented-generation.md, vector-databases.md]
  ...
✓ Report written to report.md (1.8k chars)
```

## Architecture

The team is a **LangGraph** graph. The researcher **loops** over the plan; the
writer and critic form a **revision loop** bounded by a budget.

```
   START ─▶ planner ─▶ researcher ──(more subtopics)──┐
                           ▲                            │
                           └────────────────────────────┘
                                      │ (plan complete)
                                      ▼
                          writer ─▶ critic ──(approved / budget spent)──▶ END
                             ▲          │
                             └── revise ┘
```

- **planner** decomposes the topic into focused subtopics.
- **researcher** runs once per subtopic: it calls the **search tool**, then asks
  the model to write a short, cited summary — appended to shared state as a note.
- **writer** composes a markdown report from all notes.
- **critic** approves the report or sends it back with feedback for one revision
  (bounded by `--max-revisions`).

State flows through a single typed `ResearchState`; `notes` uses an append
reducer so each researcher pass adds to the list instead of overwriting it.

## Repository layout

```
research/
├── graph.py     # LangGraph wiring + run_research()  ← the orchestration
├── agents.py    # planner / researcher / writer / critic (plain functions)
├── tools.py     # CorpusSearch (local, offline) behind a swappable interface
├── prompts.py   # per-agent prompts (TASK-tagged)
├── state.py     # ResearchState + Note (TypedDict)
├── cli.py       # `python -m research "topic"`
└── llm/         # tiny text-in/text-out model layer (shared design)
corpus/          # local documents the researcher searches
tests/           # hermetic pytest suite (mock model + local corpus)
```

## Quick start (local, no keys)

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt

python -m research                              # default topic → report.md
python -m research "AI agents" --subtopics 3    # your own topic
python -m research "Vector databases" --corpus ./corpus --out vdb.md
```

Put your own `.md`/`.txt` files in `corpus/` (or point `--corpus` elsewhere) and
the researcher will ground its notes in them.

## Local setup (all options)

No database and no Docker are required: research is grounded in the local
`corpus/` folder (a web-search API would drop in behind the same interface). The
only choice is which model powers the agents, set by environment variables (all
in [`.env.example`](.env.example), loaded automatically from a `.env`). No keys
are ever committed.

```bash
# a) Offline (default): deterministic mock + local corpus, zero setup
export LLM_PROVIDER=mock
python -m research "Retrieval-Augmented Generation"

# b) Ollama — local & free. Install from https://ollama.com, then:
ollama pull llama3.1
export LLM_PROVIDER=ollama OLLAMA_MODEL=llama3.1
python -m research "How LLM agents use tools"
#   ...or run Ollama in Docker instead of installing it:
#   docker run -d --name ollama -p 11434:11434 ollama/ollama
#   docker exec -it ollama ollama pull llama3.1
#   export LLM_PROVIDER=ollama OLLAMA_HOST=http://localhost:11434

# c) Hosted API (needs a key)
export LLM_PROVIDER=openai    OPENAI_API_KEY=sk-...          # or:
export LLM_PROVIDER=anthropic ANTHROPIC_API_KEY=sk-ant-...
python -m research "Vector databases"
```

Only the *prose* changes with a real model — the plan/research/write/critique
structure and the citations are produced by the graph either way.

## Testing

```bash
pip install -r requirements-dev.txt
pytest
```

Hermetic and offline: unit tests for the search tool and each agent, an
end-to-end workflow test, and a test that drives the writer↔critic **revision
loop** to its budget with a stub model. Deterministic, no network.

## Design decisions & tradeoffs

- **LangGraph with explicit edges.** The researcher loop and the writer/critic
  revision loop are visible in the graph, not buried in `while` loops — easy to
  review and to extend (a fact-checker node, parallel research, human approval
  before publishing are all local additions).
- **Search behind a tiny interface.** `CorpusSearch` is local and deterministic
  so the project runs offline; a web-search API (Tavily/Bing/SerpAPI) drops in
  behind the same `search(query, k)` signature.
- **TASK-tagged prompts + capable mock.** One model interface serves four roles;
  the mock returns deterministic, role-appropriate output so the whole pipeline
  produces a real report and the tests are hermetic. A real model writes the
  prose; the structure and citations come from the code.
- **Bounded revision loop.** The critic can request changes, but a
  `max_revisions` budget guarantees termination — the same safety principle as a
  step budget in a single agent.

## Notes

A focused iteration to demonstrate multi-agent orchestration and tool use.
Deliberately out of scope: real web search, parallel/concurrent researchers,
long-term memory, and streaming output.
