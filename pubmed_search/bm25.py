"""Sparse keyword retrieval over abstracts using Okapi BM25.

This is the "lexical" half of hybrid search: it matches exact tokens (gene
symbols, acronyms, identifiers) that dense embeddings tend to blur away.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Sequence

from rank_bm25 import BM25Okapi

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class BM25Index:
    """In-memory BM25 index keyed by PMID."""

    def __init__(self) -> None:
        self.pmids: list[str] = []
        self.corpus: list[list[str]] = []
        self._bm25: BM25Okapi | None = None

    def add(self, ids: Sequence[str], texts: Sequence[str]) -> None:
        if len(ids) != len(texts):
            raise ValueError("number of ids must match number of texts")
        self.pmids.extend(str(i) for i in ids)
        self.corpus.extend(_tokenize(t) for t in texts)
        self._rebuild()

    def _rebuild(self) -> None:
        self._bm25 = BM25Okapi(self.corpus) if self.corpus else None

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        if self._bm25 is None:
            return []
        scores = self._bm25.get_scores(_tokenize(query))
        ranked = sorted(
            zip(self.pmids, scores), key=lambda pair: (-pair[1], pair[0])
        )
        return [(pmid, float(score)) for pmid, score in ranked[:k]]

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(
            json.dumps({"pmids": self.pmids, "corpus": self.corpus})
        )

    @classmethod
    def load(cls, path: str) -> "BM25Index":
        payload = json.loads(Path(path).read_text())
        index = cls()
        index.pmids = list(payload["pmids"])
        index.corpus = [list(doc) for doc in payload["corpus"]]
        index._rebuild()
        return index
