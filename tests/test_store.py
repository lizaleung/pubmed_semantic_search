"""Tests for the FAISS vector store: nearest-neighbor + save/reload round-trip."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("faiss")

from pubmed_search.store import FAISSStore  # noqa: E402


def _unit(vec) -> np.ndarray:
    arr = np.asarray(vec, dtype="float32")
    return arr / np.linalg.norm(arr)


def _build_store() -> FAISSStore:
    store = FAISSStore(dim=4)
    vectors = np.vstack([
        _unit([1, 0, 0, 0]),
        _unit([0, 1, 0, 0]),
        _unit([0, 0, 1, 0]),
    ])
    store.add(
        ["a", "b", "c"],
        vectors,
        metadata=[{"title": "A"}, {"title": "B"}, {"title": "C"}],
    )
    return store


def test_search_returns_nearest_first():
    store = _build_store()
    query = _unit([0.9, 0.1, 0, 0])  # closest to "a"
    results = store.search(query, k=3)

    assert results[0][0] == "a"
    assert [pmid for pmid, _ in results] == ["a", "b", "c"][: len(results)]
    # cosine similarity in [-1, 1], best result strongest
    assert results[0][1] >= results[1][1]


def test_search_k_caps_at_index_size():
    store = _build_store()
    results = store.search(_unit([1, 0, 0, 0]), k=99)
    assert len(results) == 3


def test_save_and_reload_round_trips(tmp_path):
    store = _build_store()
    query = _unit([0, 0.95, 0.05, 0])
    before = store.search(query, k=3)

    path = tmp_path / "index"
    store.save(str(path))
    reloaded = FAISSStore.load(str(path))

    after = reloaded.search(query, k=3)
    assert before == after
    assert reloaded.dim == store.dim
    assert reloaded.pmids == store.pmids
    assert reloaded.metadata["b"]["title"] == "B"


def test_empty_store_returns_no_results():
    store = FAISSStore(dim=4)
    assert store.search(_unit([1, 0, 0, 0]), k=5) == []
