"""Dense, sparse, and hybrid (RRF) search over an indexed PubMed corpus."""

from __future__ import annotations

from collections.abc import Iterable

from .bm25 import BM25Index
from .embed import BiomedEmbedder
from .models import Article
from .store.base import VectorStore

#: Standard RRF constant; damps the influence of very high ranks.
DEFAULT_RRF_K = 60


def reciprocal_rank_fusion(
    dense: list[tuple[str, float]],
    sparse: list[tuple[str, float]],
    alpha: float = 0.7,
    k_rrf: int = DEFAULT_RRF_K,
) -> list[tuple[str, float]]:
    """Fuse two ranked ``(pmid, score)`` lists via reciprocal rank fusion.

    Only the *rank* of each item is used, not its raw score, which makes the two
    very differently-scaled signals (cosine similarity vs. BM25) comparable.

    ``alpha`` weights the two signals:

    * ``alpha == 1.0`` -> pure dense (sparse list is ignored entirely)
    * ``alpha == 0.0`` -> pure sparse (dense list is ignored entirely)
    * in between -> weighted blend (default ``0.7`` favors semantics)
    """
    fused: dict[str, float] = {}

    if alpha > 0.0:
        for rank, (pmid, _) in enumerate(dense, start=1):
            fused[pmid] = fused.get(pmid, 0.0) + alpha * (1.0 / (k_rrf + rank))

    if alpha < 1.0:
        for rank, (pmid, _) in enumerate(sparse, start=1):
            fused[pmid] = fused.get(pmid, 0.0) + (1.0 - alpha) * (1.0 / (k_rrf + rank))

    # Deterministic ordering: score desc, then pmid asc to break ties.
    return sorted(fused.items(), key=lambda pair: (-pair[1], pair[0]))


class SemanticSearch:
    """Tie an embedder, a vector store, and an optional BM25 index together."""

    def __init__(
        self,
        store: VectorStore,
        embedder: BiomedEmbedder,
        bm25: BM25Index | None = None,
        articles: Iterable[Article] | None = None,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.bm25 = bm25
        self.articles: dict[str, Article] = {}
        if articles:
            self.articles = {a.pmid: a for a in articles}

    def semantic_search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        """Dense-only retrieval."""
        qvec = self.embedder.encode([query], show_progress_bar=False)[0]
        return self.store.search(qvec, k)

    def hybrid_search(
        self,
        query: str,
        k: int = 10,
        alpha: float = 0.7,
        candidate_k: int | None = None,
    ) -> list[tuple[str, float]]:
        """Dense + sparse retrieval fused with RRF.

        Each retriever first returns ``candidate_k`` results (a larger pool than
        ``k``) so fusion has room to promote items strong in both signals.
        """
        if self.bm25 is None:
            return self.semantic_search(query, k)
        candidate_k = candidate_k or max(k * 5, k)
        qvec = self.embedder.encode([query], show_progress_bar=False)[0]
        dense = self.store.search(qvec, candidate_k)
        sparse = self.bm25.search(query, candidate_k)
        fused = reciprocal_rank_fusion(dense, sparse, alpha=alpha)
        return fused[:k]

    def search(
        self, query: str, k: int = 10, alpha: float = 0.7
    ) -> list[tuple[str, float]]:
        """Unified entry point: hybrid if BM25 is present, else dense-only."""
        if self.bm25 is None:
            return self.semantic_search(query, k)
        return self.hybrid_search(query, k, alpha=alpha)

    def article_for(self, pmid: str) -> Article | None:
        return self.articles.get(pmid)
