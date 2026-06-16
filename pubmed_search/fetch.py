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
from urllib.error import HTTPError, URLError

from Bio import Entrez

from .models import Article

# Conservative client-side spacing between requests. NCBI allows 3 req/s without
# an API key and 10 req/s with one; we add a small margin under each ceiling.
_INTERVAL_NO_KEY = 0.34
_INTERVAL_WITH_KEY = 0.11

# Retry policy for transient NCBI failures (rate limiting, 5xx, network blips).
_MAX_RETRIES = 3
_BACKOFF_BASE = 0.5  # seconds; doubled each attempt
_RETRYABLE_STATUS = {429, 500, 502, 503, 504}

# Max PMIDs returned per esearch call; larger requests are paginated.
_ESEARCH_PAGE = 9999

_last_request_time = 0.0


class EntrezConfigError(RuntimeError):
    """Raised when required NCBI configuration is missing."""


class EntrezNetworkError(RuntimeError):
    """Raised when an Entrez request keeps failing after all retries."""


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


def _is_retryable(exc: Exception) -> bool:
    if isinstance(exc, HTTPError):
        return exc.code in _RETRYABLE_STATUS
    return isinstance(exc, URLError)


def _entrez_call(func, **kwargs):
    """Run an Entrez function with rate limiting, retries, and parse the result.

    Opens the handle, reads/parses it with ``Entrez.read``, and closes it.
    Transient failures (HTTP 429/5xx, network errors) are retried with
    exponential backoff; persistent ones raise :class:`EntrezNetworkError`.
    """
    last_exc: Exception | None = None
    for attempt in range(_MAX_RETRIES + 1):
        _rate_limit()
        try:
            handle = func(**kwargs)
            try:
                return Entrez.read(handle)
            finally:
                handle.close()
        except (HTTPError, URLError) as exc:
            last_exc = exc
            if attempt < _MAX_RETRIES and _is_retryable(exc):
                time.sleep(_BACKOFF_BASE * (2**attempt))
                continue
            raise EntrezNetworkError(
                f"Entrez request failed after {attempt + 1} attempt(s): {exc}"
            ) from exc
    raise EntrezNetworkError(  # pragma: no cover - loop always returns/raises
        f"Entrez request failed: {last_exc}"
    )


def search_pubmed(query: str, max_results: int = 100) -> list[str]:
    """Return up to ``max_results`` PMIDs matching ``query`` (most relevant first).

    Requests larger than a single esearch page are paginated with ``retstart``.
    """
    _configure_entrez()
    pmids: list[str] = []
    retstart = 0
    while len(pmids) < max_results:
        want = min(_ESEARCH_PAGE, max_results - len(pmids))
        record = _entrez_call(
            Entrez.esearch,
            db="pubmed",
            term=query,
            retmax=want,
            retstart=retstart,
            sort="relevance",
        )
        ids = [str(pmid) for pmid in record.get("IdList", [])]
        if not ids:
            break
        pmids.extend(ids)
        retstart += len(ids)
        total = int(record.get("Count", 0) or 0)
        if len(ids) < want or retstart >= total:
            break
    return pmids[:max_results]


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
        records = _entrez_call(
            Entrez.efetch,
            db="pubmed",
            id=",".join(batch),
            rettype="abstract",
            retmode="xml",
        )
        for rec in records.get("PubmedArticle", []):
            parsed = _parse_article(rec)
            if parsed is not None:
                articles.append(parsed)
    return articles


def _cache_key(query: str, max_results: int) -> str:
    raw = f"{query.strip().lower()}|{max_results}".encode()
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
