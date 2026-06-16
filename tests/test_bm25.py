"""Tests for BM25 sparse retrieval: tokenizer, ranking, lazy build, persistence."""

from __future__ import annotations

import pytest

pytest.importorskip("rank_bm25")

from pubmed_search.bm25 import BM25Index, _tokenize  # noqa: E402


def test_tokenizer_keeps_identifiers_whole_and_split():
    tokens = _tokenize("Off-target CRISPR at c.68_69del")
    # Compound identifiers survive whole...
    assert "off-target" in tokens
    assert "c.68_69del" in tokens
    # ...and are also split so "off target" style queries still match.
    assert "off" in tokens and "target" in tokens
    assert "68" in tokens and "69del" in tokens


def test_search_ranks_keyword_match_first():
    index = BM25Index()
    index.add(
        ["a", "b", "c"],
        [
            "BRCA1 mutation in breast cancer",
            "general notes about cell biology",
            "CRISPR Cas9 genome editing",
        ],
    )
    results = index.search("BRCA1 breast cancer", k=3)
    assert results[0][0] == "a"
    assert results[0][1] > 0


def test_hyphen_query_matches_compound_document():
    index = BM25Index()
    index.add(["x", "y"], ["off-target cleavage observed", "on target binding"])
    # Query without the hyphen still hits the hyphenated doc via sub-tokens.
    assert index.search("off target", k=1)[0][0] == "x"


def test_add_defers_build_until_search():
    index = BM25Index()
    index.add(["a"], ["alpha document"])
    assert index._bm25 is None and index._dirty  # not built yet
    index.search("alpha", k=1)
    assert index._bm25 is not None and not index._dirty  # built on demand
    index.add(["b"], ["beta document"])
    assert index._dirty  # new data marks it stale again


def test_save_and_reload(tmp_path):
    index = BM25Index()
    index.add(["a", "b"], ["tumor suppressor", "viral infection"])
    before = index.search("tumor", k=2)

    path = tmp_path / "bm25.json"
    index.save(str(path))
    reloaded = BM25Index.load(str(path))

    assert reloaded.search("tumor", k=2) == before
    assert reloaded.pmids == index.pmids


def test_empty_index_returns_no_results():
    assert BM25Index().search("anything", k=5) == []
