"""Tests for NCBI Entrez integration. No real network calls are made."""

from __future__ import annotations

from unittest.mock import MagicMock
from urllib.error import HTTPError, URLError

import pytest

from pubmed_search import fetch
from pubmed_search.fetch import (
    EntrezConfigError,
    EntrezNetworkError,
    fetch_articles,
    search_and_fetch,
    search_pubmed,
)
from pubmed_search.models import Article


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


# --- caching (#4) -----------------------------------------------------------


def test_search_and_fetch_caches_and_avoids_refetch(monkeypatch, tmp_path):
    monkeypatch.setenv("NCBI_EMAIL", "test@example.com")
    search_calls = {"n": 0}
    fetch_calls = {"n": 0}

    def fake_search(query, max_results=100):
        search_calls["n"] += 1
        return ["1", "2"]

    def fake_fetch(pmids, batch_size=200):
        fetch_calls["n"] += 1
        return [Article(pmid=p, title=f"Title {p}", abstract=f"Body {p}") for p in pmids]

    monkeypatch.setattr(fetch, "search_pubmed", fake_search)
    monkeypatch.setattr(fetch, "fetch_articles", fake_fetch)

    first = search_and_fetch("cancer", max_results=2, cache_dir=tmp_path)
    second = search_and_fetch("cancer", max_results=2, cache_dir=tmp_path)

    # Network functions are hit exactly once; the second call reads the cache.
    assert search_calls["n"] == 1
    assert fetch_calls["n"] == 1
    assert [a.pmid for a in first] == [a.pmid for a in second] == ["1", "2"]
    assert first[0].abstract == second[0].abstract
    assert list(tmp_path.glob("articles_*.json"))  # cache file written


def test_search_and_fetch_no_cache_always_refetches(monkeypatch, tmp_path):
    monkeypatch.setenv("NCBI_EMAIL", "test@example.com")
    search_calls = {"n": 0}

    def fake_search(query, max_results=100):
        search_calls["n"] += 1
        return ["1"]

    monkeypatch.setattr(fetch, "search_pubmed", fake_search)
    monkeypatch.setattr(
        fetch, "fetch_articles",
        lambda pmids, batch_size=200: [Article(pmid=p, title="t") for p in pmids],
    )

    search_and_fetch("x", max_results=1, cache_dir=tmp_path, use_cache=False)
    search_and_fetch("x", max_results=1, cache_dir=tmp_path, use_cache=False)
    assert search_calls["n"] == 2


# --- parser branches (#5) ---------------------------------------------------


def test_parse_structured_abstract_and_medline_date():
    rec = {
        "MedlineCitation": {
            "PMID": "9",
            "Article": {
                "ArticleTitle": "A structured study",
                # Structured abstracts arrive as multiple AbstractText segments.
                "Abstract": {"AbstractText": ["Background: x.", "Results: y."]},
                "Journal": {
                    "Title": "J Test",
                    # No Year -> must fall back to free-text MedlineDate.
                    "JournalIssue": {"PubDate": {"MedlineDate": "2019 Jan-Feb"}},
                },
            },
        }
    }
    article = fetch._parse_article(rec)
    assert article.abstract == "Background: x. Results: y."
    assert article.year == 2019


def test_parse_missing_abstract_and_collective_author():
    rec = {
        "MedlineCitation": {
            "PMID": "10",
            "Article": {
                "ArticleTitle": "No abstract here",
                "AuthorList": [{"CollectiveName": "The Genome Consortium"}],
                "Journal": {"JournalIssue": {"PubDate": {"Year": "2020"}}},
            },
        }
    }
    article = fetch._parse_article(rec)
    assert article.abstract == ""
    assert article.authors == ["The Genome Consortium"]
    assert article.year == 2020
    assert article.journal is None


def test_parse_returns_none_for_malformed_record():
    assert fetch._parse_article({"MedlineCitation": {}}) is None
    assert fetch._parse_article({}) is None


# --- retry/backoff (#2) -----------------------------------------------------


def test_retries_transient_error_then_succeeds(monkeypatch):
    monkeypatch.setenv("NCBI_EMAIL", "test@example.com")
    attempts = {"n": 0}

    def flaky_esearch(**kwargs):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise URLError("temporary network glitch")
        return MagicMock()

    monkeypatch.setattr(fetch.Entrez, "esearch", flaky_esearch)
    monkeypatch.setattr(fetch.Entrez, "read", lambda h: {"IdList": ["1"]})

    assert search_pubmed("q") == ["1"]
    assert attempts["n"] == 2  # one failure, one success


def test_non_retryable_http_error_raises_immediately(monkeypatch):
    monkeypatch.setenv("NCBI_EMAIL", "test@example.com")
    attempts = {"n": 0}

    def bad_request(**kwargs):
        attempts["n"] += 1
        raise HTTPError("url", 400, "Bad Request", hdrs=None, fp=None)

    monkeypatch.setattr(fetch.Entrez, "esearch", bad_request)

    with pytest.raises(EntrezNetworkError):
        search_pubmed("q")
    assert attempts["n"] == 1  # 400 is not retried


def test_gives_up_after_max_retries(monkeypatch):
    monkeypatch.setenv("NCBI_EMAIL", "test@example.com")
    attempts = {"n": 0}

    def always_503(**kwargs):
        attempts["n"] += 1
        raise HTTPError("url", 503, "Service Unavailable", hdrs=None, fp=None)

    monkeypatch.setattr(fetch.Entrez, "esearch", always_503)

    with pytest.raises(EntrezNetworkError):
        search_pubmed("q")
    assert attempts["n"] == fetch._MAX_RETRIES + 1


# --- pagination (#10) -------------------------------------------------------


def test_search_paginates_across_pages(monkeypatch):
    monkeypatch.setenv("NCBI_EMAIL", "test@example.com")
    monkeypatch.setattr(fetch, "_ESEARCH_PAGE", 2)  # tiny pages for the test

    available = [str(i) for i in range(1, 8)]  # 7 PMIDs available
    calls: list[tuple[int, int]] = []

    def fake_esearch(**kwargs):
        calls.append((kwargs["retstart"], kwargs["retmax"]))
        return MagicMock()

    def fake_read(_handle):
        retstart, retmax = calls[-1]
        page = available[retstart : retstart + retmax]
        return {"IdList": page, "Count": str(len(available))}

    monkeypatch.setattr(fetch.Entrez, "esearch", fake_esearch)
    monkeypatch.setattr(fetch.Entrez, "read", fake_read)

    pmids = search_pubmed("q", max_results=5)

    assert pmids == ["1", "2", "3", "4", "5"]   # capped at max_results
    assert calls == [(0, 2), (2, 2), (4, 1)]     # three paged requests


def test_search_stops_when_results_exhausted(monkeypatch):
    monkeypatch.setenv("NCBI_EMAIL", "test@example.com")
    monkeypatch.setattr(fetch, "_ESEARCH_PAGE", 100)

    monkeypatch.setattr(fetch.Entrez, "esearch", lambda **k: MagicMock())
    monkeypatch.setattr(
        fetch.Entrez, "read", lambda h: {"IdList": ["1", "2"], "Count": "2"}
    )

    # Asked for 50 but only 2 exist -> stops after one page, no infinite loop.
    assert search_pubmed("q", max_results=50) == ["1", "2"]
