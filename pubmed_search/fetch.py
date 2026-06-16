"""NCBI Entrez integration: search PubMed and fetch/parse article records.

NCBI compliance is treated as a first-class concern:

* ``Entrez.email`` is **required** and read from ``NCBI_EMAIL``. NCBI uses it to
  contact you before blocking abusive traffic; running without it is against
  their usage policy.
* An optional ``NCBI_API_KEY`` (env var) raises the rate limit from 3 to 10
  requests/second.
* All requests are rate-limited client-side and ``efetch`` is batched.
* Results are cached to ``data/`` keyed by a hash of the query so re-runs do not
  re-hit NCBI.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

from Bio import Entrez

from .models import Article

# Conservative client-side spacing between requests. NCBI allows 3 req/s without
# an API key and 10 req/s with one; we add a small margin under each ceiling.
_INTERVAL_NO_KEY = 0.34
_INTERVAL_WITH_KEY = 0.11

_last_request_time = 0.0


class EntrezConfigError(RuntimeError):
    """Raised when required NCBI configuration is missing."""


def _configure_entrez() -> tuple[str, str | None]:
    """Set ``Entrez.email`` / ``Entrez.api_key`` from the environment.

    Returns ``(email, api_key)``. Raises :class:`EntrezConfigError` if the
    email is not set, because NCBI requires it.
    """
    email = os.environ.get("NCBI_EMAIL")
    if not email:
        raise EntrezConfigError(
            "NCBI_EMAIL is required by NCBI's usage policy. "
            "Set it, e.g. `export NCBI_EMAIL=you@example.com`."
        )
    Entrez.email = email

    api_key = os.environ.get("NCBI_API_KEY")
    Entrez.api_key = api_key or None
    return email, api_key


def _rate_limit() -> None:
    """Sleep just enough to stay under NCBI's request-rate ceiling."""
    global _last_request_time
    interval = _INTERVAL_WITH_KEY if Entrez.api_key else _INTERVAL_NO_KEY
    elapsed = time.monotonic() - _last_request_time
    wait = interval - elapsed
    if wait > 0:
        time.sleep(wait)
    _last_request_time = time.monotonic()


def search_pubmed(query: str, max_results: int = 100) -> list[str]:
    """Return a list of PMIDs matching ``query`` (most relevant first)."""
    _configure_entrez()
    _rate_limit()
    handle = Entrez.esearch(db="pubmed", term=query, retmax=max_results, sort="relevance")
    try:
        record = Entrez.read(handle)
    finally:
        handle.close()
    return [str(pmid) for pmid in record.get("IdList", [])]


def _as_text(value) -> str:
    """Coerce Entrez StringElement / list fragments into a plain string."""
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return " ".join(_as_text(v) for v in value).strip()
    return str(value).strip()


def _extract_year(journal_info: dict) -> int | None:
    pub_date = journal_info.get("JournalIssue", {}).get("PubDate", {})
    year = pub_date.get("Year")
    if year:
        try:
            return int(str(year)[:4])
        except (TypeError, ValueError):
            pass
    # MedlineDate is a free-text fallback like "2019 Jan-Feb".
    medline = _as_text(pub_date.get("MedlineDate", ""))
    for token in medline.replace("-", " ").split():
        if token.isdigit() and len(token) == 4:
            return int(token)
    return None


def _parse_article(rec: dict) -> Article | None:
    """Parse one ``PubmedArticle`` record (as returned by ``Entrez.read``)."""
    try:
        citation = rec["MedlineCitation"]
        article = citation["Article"]
    except (KeyError, TypeError):
        return None

    pmid = _as_text(citation.get("PMID"))
    if not pmid:
        return None

    title = _as_text(article.get("ArticleTitle", ""))

    abstract = ""
    abstract_block = article.get("Abstract")
    if abstract_block:
        abstract = _as_text(abstract_block.get("AbstractText", ""))

    authors: list[str] = []
    for author in article.get("AuthorList", []) or []:
        last = _as_text(author.get("LastName"))
        fore = _as_text(author.get("ForeName")) or _as_text(author.get("Initials"))
        collective = _as_text(author.get("CollectiveName"))
        if last and fore:
            authors.append(f"{fore} {last}")
        elif last:
            authors.append(last)
        elif collective:
            authors.append(collective)

    journal_info = article.get("Journal", {}) or {}
    journal = _as_text(journal_info.get("Title")) or None
    year = _extract_year(journal_info)

    return Article(
        pmid=pmid,
        title=title,
        abstract=abstract,
        authors=authors,
        year=year,
        journal=journal,
    )


def fetch_articles(pmids: list[str], batch_size: int = 200) -> list[Article]:
    """Fetch and parse full records for ``pmids`` in rate-limited batches."""
    if not pmids:
        return []
    _configure_entrez()

    articles: list[Article] = []
    for start in range(0, len(pmids), batch_size):
        batch = pmids[start : start + batch_size]
        _rate_limit()
        handle = Entrez.efetch(
            db="pubmed", id=",".join(batch), rettype="abstract", retmode="xml"
        )
        try:
            records = Entrez.read(handle)
        finally:
            handle.close()
        for rec in records.get("PubmedArticle", []):
            parsed = _parse_article(rec)
            if parsed is not None:
                articles.append(parsed)
    return articles


def _cache_key(query: str, max_results: int) -> str:
    raw = f"{query.strip().lower()}|{max_results}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def search_and_fetch(
    query: str,
    max_results: int = 100,
    cache_dir: str | os.PathLike = "data",
    *,
    use_cache: bool = True,
    batch_size: int = 200,
) -> list[Article]:
    """High-level: search PubMed, fetch articles, and cache the result.

    Re-running with the same ``query``/``max_results`` reads the JSON cache in
    ``cache_dir`` instead of re-hitting NCBI.
    """
    cache_path = Path(cache_dir) / f"articles_{_cache_key(query, max_results)}.json"
    if use_cache and cache_path.exists():
        payload = json.loads(cache_path.read_text())
        return [Article(**item) for item in payload["articles"]]

    pmids = search_pubmed(query, max_results=max_results)
    articles = fetch_articles(pmids, batch_size=batch_size)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(
        json.dumps(
            {"query": query, "max_results": max_results,
             "articles": [a.model_dump() for a in articles]},
            indent=2,
        )
    )
    return articles
