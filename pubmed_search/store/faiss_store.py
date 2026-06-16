"""FAISS-backed vector store using inner product over normalized vectors.

Because vectors are L2-normalized (by :class:`~pubmed_search.embed.BiomedEmbedder`
and again defensively here), inner product == cosine similarity. We keep a
sidecar JSON mapping each FAISS row to its PMID and metadata so results can be
joined back to article records, and persist both files together.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import faiss
import numpy as np

from .base import VectorStore

_INDEX_FILE = "index.faiss"
_SIDECAR_FILE = "mapping.json"


def _to_2d_float32(vectors: np.ndarray) -> np.ndarray:
    # Always copy: we normalize in place below, and must never mutate the
    # caller's array (np.asarray would alias an already-float32 input).
    arr = np.array(vectors, dtype="float32", copy=True)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return np.ascontiguousarray(arr)


class FAISSStore(VectorStore):
    def __init__(self, dim: int) -> None:
        self.dim = dim
        self.index = faiss.IndexFlatIP(dim)
        self.pmids: list[str] = []  # FAISS row -> pmid
        self.metadata: dict[str, dict] = {}  # pmid -> metadata

    def add(
        self,
        ids: Sequence[str],
        vectors: np.ndarray,
        metadata: Sequence[dict] | None = None,
    ) -> None:
        arr = _to_2d_float32(vectors)
        if arr.shape[1] != self.dim:
            raise ValueError(f"expected dim {self.dim}, got {arr.shape[1]}")
        if arr.shape[0] != len(ids):
            raise ValueError("number of ids must match number of vectors")
        faiss.normalize_L2(arr)  # idempotent for already-unit vectors
        self.index.add(arr)
        self.pmids.extend(str(i) for i in ids)
        if metadata is not None:
            for pmid, meta in zip(ids, metadata, strict=False):
                self.metadata[str(pmid)] = dict(meta)

    def search(self, query_vec: np.ndarray, k: int) -> list[tuple[str, float]]:
        if self.index.ntotal == 0:
            return []
        q = _to_2d_float32(query_vec)
        faiss.normalize_L2(q)
        k = min(k, self.index.ntotal)
        scores, idx = self.index.search(q, k)
        out: list[tuple[str, float]] = []
        for score, row in zip(scores[0], idx[0], strict=False):
            if row == -1:
                continue
            out.append((self.pmids[int(row)], float(score)))
        return out

    def save(self, path: str) -> None:
        directory = Path(path)
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(directory / _INDEX_FILE))
        (directory / _SIDECAR_FILE).write_text(
            json.dumps(
                {"dim": self.dim, "pmids": self.pmids, "metadata": self.metadata},
                indent=2,
            )
        )

    @classmethod
    def load(cls, path: str) -> FAISSStore:
        directory = Path(path)
        sidecar = json.loads((directory / _SIDECAR_FILE).read_text())
        store = cls(dim=sidecar["dim"])
        store.index = faiss.read_index(str(directory / _INDEX_FILE))
        store.pmids = list(sidecar["pmids"])
        store.metadata = dict(sidecar.get("metadata", {}))
        return store
