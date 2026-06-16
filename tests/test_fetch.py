"""Tests for NCBI Entrez integration. No real network calls are made."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from pubmed_search import fetch
from pubmed_search.fetch import (
    EntrezConfigError,
    fetch_articles,
    search_pubmed,
)


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    """Never actually sleep, and reset the rate-limit clock between tests."""
    monkeypatch.setattr(fetch.time, "sleep", lambda *_: None)
    monkeypatch.setattr(fetch, "_last_request_time", 0.0)


@pytest.fixture(autouse=True)
def _no_api_key(monkeypatch):
    monkeypatch.delenv("NCBI_API_KEY", raising=False)


def _make_record(pmid: str, title: str, abstract: str):
    """Build a dict shaped like one Entrez.read PubmedArticle record."""
    return {
        "MedlineCitation": {
            "PMID": pmid,
            "Article": {
                "ArticleTitle": title,
                "Abstract": {"AbstractText": [abstract]},
                "AuthorList": [
                    {"LastName": "Doe", "ForeName": "Jane"},
                    {"LastName": "Smith", "Initials": "J"},
                ],
                "Journal": {
                    "Title": "Journal of Testing",
                    "JournalIssue": {"PubDate": {"Year": "2021"}},
                },
            },
        }
    }


def test_email_is_required(monkeypatch):
    monkeypatch.delenv("NCBI_EMAIL", raising=False)
    with pytest.raises(EntrezConfigError):
        search_pubmed("cancer")


def test_search_sets_email_and_parses_ids(monkeypatch):
    monkeypatch.setenv("NCBI_EMAIL", "test@example.com")
    handle = MagicMock()
    esearch = MagicMock(return_value=handle)
    monkeypatch.setattr(fetch.Entrez, "esearch", esearch)
    monkeypatch.setattr(fetch.Entrez, "read", lambda h: {"IdList": ["111", "222", "333"]})

    pmids = search_pubmed("CRISPR", max_results=3)

    assert pmids == ["111", "222", "333"]
    assert fetch.Entrez.email == "test@example.com"
    esearch.assert_called_once()
    handle.close.assert_called_once()


def test_fetch_batches_and_parses(monkeypatch):
    monkeypatch.setenv("NCBI_EMAIL", "test@example.com")

    # 5 pmids with batch_size=2 -> 3 efetch calls (2 + 2 + 1).
    pmids = ["1", "2", "3", "4", "5"]
    batches: list[list[str]] = []

    def fake_efetch(db, id, **kwargs):
        batches.append(id.split(","))
        return MagicMock()

    def fake_read(_handle):
        ids = batches[-1]
        return {"PubmedArticle": [_make_record(p, f"Title {p}", f"Abstract {p}") for p in ids]}

    monkeypatch.setattr(fetch.Entrez, "efetch", MagicMock(side_effect=fake_efetch))
    monkeypatch.setattr(fetch.Entrez, "read", fake_read)

    articles = fetch_articles(pmids, batch_size=2)

    assert [len(b) for b in batches] == [2, 2, 1]  # batching is correct
    assert fetch.Entrez.efetch.call_count == 3
    assert [a.pmid for a in articles] == pmids

    first = articles[0]
    assert first.title == "Title 1"
    assert first.abstract == "Abstract 1"
    assert first.authors == ["Jane Doe", "J Smith"]
    assert first.year == 2021
    assert first.journal == "Journal of Testing"


def test_fetch_empty_pmids_skips_network(monkeypatch):
    monkeypatch.setenv("NCBI_EMAIL", "test@example.com")
    efetch = MagicMock()
    monkeypatch.setattr(fetch.Entrez, "efetch", efetch)
    assert fetch_articles([]) == []
    efetch.assert_not_called()
