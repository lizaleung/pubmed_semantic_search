"""Sparse keyword retrieval over abstracts using Okapi BM25.

This is the "lexical" half of hybrid search: it matches exact tokens (gene
symbols, acronyms, identifiers) that dense embeddings tend to blur away.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from pathlib import Path

from rank_bm25 import BM25Okapi

# Match alphanumeric runs that may contain internal . _ / - so identifiers like
# "off-target", "BRCA1", "c.68_69del", or "COVID-19" survive as single tokens.
_WORD_RE = re.compile(r"[a-z0-9]+(?:[._/-][a-z0-9]+)*")
_SPLIT_RE = re.compile(r"[._/-]")


def _tokenize(text: str) -> list[str]:
    """Tokenize for BM25.

    Each compound identifier is emitted *both* whole and split into its parts,
    so a query for ``off-target`` matches the compound token and a query for
    ``off target`` still matches via the sub-tokens. This keeps exact identifier
    matching without sacrificing recall on hyphenated words.
    """
    tokens: list[str] = []
    for match in _WORD_RE.findall(text.lower()):
        tokens.append(match)
        if _SPLIT_RE.search(match):
            tokens.extend(part for part in _SPLIT_RE.split(match) if part)
    return tokens


class BM25Index:
    """In-memory BM25 index keyed by PMID.

    Adds are cheap (append only); the BM25 model is (re)built lazily on the next
    search, so building a corpus with many ``add`` calls stays linear instead of
    rebuilding on every call.
    """

    def __init__(self) -> None:
        self.pmids: list[str] = []
        self.corpus: list[list[str]] = []
        self._bm25: BM25Okapi | None = None
        self._dirty: bool = True

    def add(self, ids: Sequence[str], texts: Sequence[str]) -> None:
        if len(ids) != len(texts):
            raise ValueError("number of ids must match number of texts")
        self.pmids.extend(str(i) for i in ids)
        self.corpus.extend(_tokenize(t) for t in texts)
        self._dirty = True

    def build(self) -> None:
        """Materialize the BM25 model from the current corpus."""
        self._bm25 = BM25Okapi(self.corpus) if self.corpus else None
        self._dirty = False

    def _ensure_built(self) -> None:
        if self._dirty:
            self.build()

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        self._ensure_built()
        if self._bm25 is None:
            return []
        scores = self._bm25.get_scores(_tokenize(query))
        ranked = sorted(
            zip(self.pmids, scores, strict=False),
            key=lambda pair: (-pair[1], pair[0]),
        )
        return [(pmid, float(score)) for pmid, score in ranked[:k]]

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(
            json.dumps({"pmids": self.pmids, "corpus": self.corpus})
        )

    @classmethod
    def load(cls, path: str) -> BM25Index:
        payload = json.loads(Path(path).read_text())
        index = cls()
        index.pmids = list(payload["pmids"])
        index.corpus = [list(doc) for doc in payload["corpus"]]
        index._dirty = True
        return index
