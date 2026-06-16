"""Command-line interface: build-index, search, stats."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import click

from .bm25 import BM25Index
from .embed import DEFAULT_MODEL, BiomedEmbedder
from .fetch import search_and_fetch
from .models import Article
from .search import SemanticSearch
from .store import FAISSStore

DATA_DIR = Path("data")
INDEX_DIR = DATA_DIR / "index"
BM25_FILE = INDEX_DIR / "bm25.json"
ARTICLES_FILE = INDEX_DIR / "articles.json"
MANIFEST_FILE = INDEX_DIR / "manifest.json"


def _load_articles() -> dict[str, Article]:
    payload = json.loads(ARTICLES_FILE.read_text())
    return {item["pmid"]: Article(**item) for item in payload}


def _load_search(model_name: str | None = None) -> SemanticSearch:
    if not MANIFEST_FILE.exists():
        raise click.ClickException(
            "No index found. Run `pubmed-search build-index --query ...` first."
        )
    manifest = json.loads(MANIFEST_FILE.read_text())
    store = FAISSStore.load(str(INDEX_DIR))
    bm25 = BM25Index.load(str(BM25_FILE)) if BM25_FILE.exists() else None
    embedder = BiomedEmbedder(model_name=model_name or manifest["model"])
    articles = list(_load_articles().values())
    return SemanticSearch(store, embedder, bm25, articles=articles)


@click.group()
@click.version_option(package_name="pubmed-semantic-search")
def cli() -> None:
    """Semantic + hybrid search over PubMed abstracts."""


@cli.command("build-index")
@click.option("--query", required=True, help="PubMed query to build the corpus from.")
@click.option("--max", "max_results", default=200, show_default=True,
              help="Maximum number of articles to fetch.")
@click.option("--model", default=DEFAULT_MODEL, show_default=True,
              help="sentence-transformers model name.")
@click.option("--no-cache", is_flag=True, help="Ignore the local NCBI cache.")
def build_index(query: str, max_results: int, model: str, no_cache: bool) -> None:
    """Fetch -> embed -> index (FAISS + BM25), persisting to data/."""
    click.echo(f"Fetching up to {max_results} articles for: {query!r}")
    articles = search_and_fetch(query, max_results=max_results, use_cache=not no_cache)
    articles = [a for a in articles if a.text()]
    if not articles:
        raise click.ClickException("No articles with text were fetched.")
    click.echo(f"Fetched {len(articles)} articles.")

    click.echo(f"Embedding with {model} ...")
    embedder = BiomedEmbedder(model_name=model)
    vectors = embedder.encode([a.text() for a in articles], show_progress_bar=True)

    store = FAISSStore(dim=embedder.dim)
    pmids = [a.pmid for a in articles]
    store.add(pmids, vectors)

    bm25 = BM25Index()
    bm25.add(pmids, [a.text() for a in articles])

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    store.save(str(INDEX_DIR))
    bm25.save(str(BM25_FILE))
    ARTICLES_FILE.write_text(json.dumps([a.model_dump() for a in articles], indent=2))
    MANIFEST_FILE.write_text(json.dumps({
        "query": query,
        "model": model,
        "dim": embedder.dim,
        "count": len(articles),
        "built_at": datetime.now(timezone.utc).isoformat(),
    }, indent=2))

    click.echo(f"Indexed {len(articles)} articles -> {INDEX_DIR}/")


@cli.command("search")
@click.argument("query")
@click.option("-k", default=10, show_default=True, help="Number of results.")
@click.option("--alpha", default=0.7, show_default=True,
              help="1.0=pure semantic, 0.0=pure keyword (hybrid blend).")
def search_cmd(query: str, k: int, alpha: float) -> None:
    """Search the built index. Hybrid (RRF) when a BM25 index is present."""
    engine = _load_search()
    results = engine.search(query, k=k, alpha=alpha)
    if not results:
        click.echo("No results.")
        return
    for rank, (pmid, score) in enumerate(results, start=1):
        article = engine.article_for(pmid)
        title = article.title if article else "(unknown)"
        year = f" ({article.year})" if article and article.year else ""
        click.echo(f"{rank:2d}. [{score:.4f}] PMID:{pmid}{year} {title}")


@cli.command("stats")
def stats_cmd() -> None:
    """Show information about the currently built index."""
    if not MANIFEST_FILE.exists():
        raise click.ClickException("No index found. Run `build-index` first.")
    manifest = json.loads(MANIFEST_FILE.read_text())
    click.echo("Index stats:")
    for key in ("query", "model", "dim", "count", "built_at"):
        click.echo(f"  {key:10s}: {manifest.get(key)}")
    click.echo(f"  bm25      : {'yes' if BM25_FILE.exists() else 'no'}")


def main() -> None:
    cli()


if __name__ == "__main__":
    main()
