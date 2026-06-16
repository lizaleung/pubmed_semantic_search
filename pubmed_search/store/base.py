"""Abstract interface for vector stores."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np


class VectorStore(ABC):
    """Minimal vector index contract used by the search layer."""

    @abstractmethod
    def add(
        self,
        ids: Sequence[str],
        vectors: np.ndarray,
        metadata: Sequence[dict] | None = None,
    ) -> None:
        """Add ``vectors`` with their ``ids`` (and optional per-id metadata)."""

    @abstractmethod
    def search(self, query_vec: np.ndarray, k: int) -> list[tuple[str, float]]:
        """Return up to ``k`` ``(id, score)`` pairs, best score first."""

    @abstractmethod
    def save(self, path: str) -> None:
        """Persist the index (and its id/metadata sidecar) to ``path``."""

    @classmethod
    @abstractmethod
    def load(cls, path: str) -> VectorStore:
        """Load an index previously written by :meth:`save`."""
