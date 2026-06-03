"""Search tool the researcher agent uses to gather evidence.

The default :class:`CorpusSearch` retrieves passages from a local folder of
documents using token-overlap scoring — no network, no API keys, deterministic.
A real deployment would swap in a web-search API (Tavily, Bing, SerpAPI) behind
the same ``search(query, k) -> list[SearchResult]`` interface; the researcher
agent doesn't care where results come from.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

_TOKEN = re.compile(r"[a-z0-9]+")
_PARA = re.compile(r"\n\s*\n")
TEXT_EXTENSIONS = {".md", ".txt", ".rst", ".markdown"}


@dataclass
class SearchResult:
    source: str
    snippet: str
    score: float


def _tokens(text: str) -> set[str]:
    return set(_TOKEN.findall(text.lower()))


class CorpusSearch:
    def __init__(self, corpus_dir: str | Path) -> None:
        self.corpus_dir = Path(corpus_dir)
        self._passages: list[tuple[str, str, set[str]]] = []  # (source, text, tokens)
        self._doc_freq: dict[str, int] = {}
        self._load()

    def _load(self) -> None:
        if not self.corpus_dir.exists():
            return
        for path in sorted(self.corpus_dir.rglob("*")):
            if path.is_file() and path.suffix.lower() in TEXT_EXTENSIONS:
                self._load_file(path)

    def _load_file(self, path: Path) -> None:
        text = path.read_text(encoding="utf-8", errors="replace")
        heading = ""
        for block in _PARA.split(text):
            block = block.strip()
            if not block:
                continue
            if block.lstrip().startswith("#"):
                # Carry the section heading into its body: headings are the
                # strongest topical signal, so scoring should see those words.
                heading = block.lstrip("#").strip()
                continue
            if len(block) > 40:
                tokens = _tokens(f"{heading} {block}")
                self._passages.append((path.name, block, tokens))
                for token in tokens:
                    self._doc_freq[token] = self._doc_freq.get(token, 0) + 1

    def _idf(self, token: str) -> float:
        # Smoothed inverse document frequency: words that appear in many passages
        # (e.g. "retrieval") carry little signal; distinctive words carry more.
        n = len(self._passages)
        return math.log((n + 1) / (self._doc_freq.get(token, 0) + 1)) + 1.0

    def search(self, query: str, k: int = 3) -> list[SearchResult]:
        q = _tokens(query)
        if not q or not self._passages:
            return []
        scored: list[SearchResult] = []
        for source, text, toks in self._passages:
            shared = q & toks
            if shared:
                score = sum(self._idf(t) for t in shared)
                scored.append(SearchResult(source=source, snippet=_clip(text), score=round(score, 4)))
        scored.sort(key=lambda r: r.score, reverse=True)
        return scored[:k]

    def __len__(self) -> int:
        return len(self._passages)


def _clip(text: str, limit: int = 320) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit] + "…"
