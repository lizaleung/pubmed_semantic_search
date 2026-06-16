"""Tests for hybrid reciprocal-rank-fusion search."""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest

pytest.importorskip("sentence_transformers")
pytest.importorskip("faiss")

from pubmed_search.search import SemanticSearch, reciprocal_rank_fusion  # noqa: E402


def test_rrf_promotes_items_strong_in_both_lists():
    # B is rank 2 in BOTH lists; A and D are rank 1 in only one list each.
    dense = [("A", 0.9), ("B", 0.8), ("C", 0.7)]
    sparse = [("D", 5.0), ("B", 4.0), ("E", 3.0)]

    fused = reciprocal_rank_fusion(dense, sparse, alpha=0.5)
    order = [pmid for pmid, _ in fused]
    scores = dict(fused)

    # The doc present in both beats docs that top only one list.
    assert order[0] == "B"
    assert scores["B"] > scores["A"]
    assert scores["B"] > scores["D"]


def test_alpha_one_is_pure_dense():
    dense = [("A", 0.9), ("B", 0.8), ("C", 0.7)]
    sparse = [("C", 9.0), ("B", 8.0), ("A", 7.0)]  # reverse order

    fused = reciprocal_rank_fusion(dense, sparse, alpha=1.0)
    assert [pmid for pmid, _ in fused] == ["A", "B", "C"]  # dense order wins


def test_alpha_zero_is_pure_sparse():
    dense = [("A", 0.9), ("B", 0.8), ("C", 0.7)]
    sparse = [("C", 9.0), ("B", 8.0), ("A", 7.0)]

    fused = reciprocal_rank_fusion(dense, sparse, alpha=0.0)
    assert [pmid for pmid, _ in fused] == ["C", "B", "A"]  # sparse order wins


def _engine(dense, sparse):
    store = MagicMock()
    store.search.return_value = dense
    embedder = MagicMock()
    embedder.encode.return_value = np.zeros((1, 4), dtype="float32")
    bm25 = MagicMock()
    bm25.search.return_value = sparse
    return SemanticSearch(store, embedder, bm25)


def test_hybrid_search_alpha_one_ignores_sparse():
    dense = [("A", 0.9), ("B", 0.8), ("C", 0.7)]
    sparse = [("C", 9.0), ("B", 8.0), ("A", 7.0)]
    engine = _engine(dense, sparse)

    results = engine.hybrid_search("q", k=3, alpha=1.0)
    assert [pmid for pmid, _ in results] == ["A", "B", "C"]


def test_hybrid_search_alpha_zero_ignores_dense():
    dense = [("A", 0.9), ("B", 0.8), ("C", 0.7)]
    sparse = [("C", 9.0), ("B", 8.0), ("A", 7.0)]
    engine = _engine(dense, sparse)

    results = engine.hybrid_search("q", k=3, alpha=0.0)
    assert [pmid for pmid, _ in results] == ["C", "B", "A"]


def test_search_without_bm25_is_dense_only():
    store = MagicMock()
    store.search.return_value = [("A", 0.9), ("B", 0.8)]
    embedder = MagicMock()
    embedder.encode.return_value = np.zeros((1, 4), dtype="float32")
    engine = SemanticSearch(store, embedder, bm25=None)

    results = engine.search("q", k=2, alpha=0.5)
    assert [pmid for pmid, _ in results] == ["A", "B"]
    store.search.assert_called_once()
