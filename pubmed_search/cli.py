"""Command-line interface: build-index, search, stats."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import click

from .bm25 import BM25Index
from .embed import DEFAULT_MODEL, BiomedEmbedder
from .fetch import search_and_fetch
from .models import Article
from .search import SemanticSearch
from .store import FAISSStore


class _Paths:
    """Resolve all on-disk locations relative to a data directory."""

    def __init__(self, data_dir: str | os.PathLike) -> None:
        self.data_dir = Path(data_dir)
        self.index_dir = self.data_dir / "index"
        self.bm25_file = self.index_dir / "bm25.json"
        self.articles_file = self.index_dir / "articles.json"
        self.manifest_file = self.index_dir / "manifest.json"


def _resolve_data_dir(data_dir: str | None) -> str:
    return data_dir or os.environ.get("PUBMED_SEARCH_DATA", "data")


def _load_articles(paths: _Paths) -> list[Article]:
    payload = json.loads(paths.articles_file.read_text())
    return [Article(**item) for item in payload]


def _load_search(paths: _Paths, model_name: str | None = None) -> SemanticSearch:
    if not paths.manifest_file.exists():
        raise click.ClickException(
            f"No index found in {paths.data_dir}/. "
            "Run `pubmed-search build-index --query ...` first."
        )
    manifest = json.loads(paths.manifest_file.read_text())
    store = FAISSStore.load(str(paths.index_dir))
    bm25 = BM25Index.load(str(paths.bm25_file)) if paths.bm25_file.exists() else None
    embedder = BiomedEmbedder(model_name=model_name or manifest["model"])
    articles = _load_articles(paths)
    return SemanticSearch(store, embedder, bm25, articles=articles)


@click.group()
@click.option(
    "--data-dir",
    default=None,
    help="Where to read/write the cache and index "
    "(default: $PUBMED_SEARCH_DATA or ./data).",
)
@click.version_option(package_name="pubmed-semantic-search")
@click.pass_context
def cli(ctx: click.Context, data_dir: str | None) -> None:
    """Semantic + hybrid search over PubMed abstracts."""
    ctx.obj = _Paths(_resolve_data_dir(data_dir))


@cli.command("build-index")
@click.option("--query", required=True, help="PubMed query to build the corpus from.")
@click.option("--max", "max_results", default=200, show_default=True,
              help="Maximum number of articles to fetch.")
@click.option("--model", default=DEFAULT_MODEL, show_default=True,
              help="sentence-transformers model name.")
@click.option("--no-cache", is_flag=True, help="Ignore the local NCBI cache.")
@click.pass_obj
def build_index(paths: _Paths, query: str, max_results: int, model: str,
                no_cache: bool) -> None:
    """Fetch -> embed -> index (FAISS + BM25), persisting to the data dir."""
    click.echo(f"Fetching up to {max_results} articles for: {query!r}")
    articles = search_and_fetch(
        query, max_results=max_results, cache_dir=paths.data_dir, use_cache=not no_cache
    )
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

    paths.index_dir.mkdir(parents=True, exist_ok=True)
    store.save(str(paths.index_dir))
    bm25.save(str(paths.bm25_file))
    paths.articles_file.write_text(
        json.dumps([a.model_dump() for a in articles], indent=2)
    )
    paths.manifest_file.write_text(json.dumps({
        "query": query,
        "model": model,
        "dim": embedder.dim,
        "count": len(articles),
        "built_at": datetime.now(timezone.utc).isoformat(),
    }, indent=2))

    click.echo(f"Indexed {len(articles)} articles -> {paths.index_dir}/")


@cli.command("search")
@click.argument("query")
@click.option("-k", default=10, show_default=True, help="Number of results.")
@click.option("--alpha", default=0.7, show_default=True,
              help="1.0=pure semantic, 0.0=pure keyword (hybrid blend).")
@click.pass_obj
def search_cmd(paths: _Paths, query: str, k: int, alpha: float) -> None:
    """Search the built index. Hybrid (RRF) when a BM25 index is present."""
    engine = _load_search(paths)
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
@click.pass_obj
def stats_cmd(paths: _Paths) -> None:
    """Show information about the currently built index."""
    if not paths.manifest_file.exists():
        raise click.ClickException(
            f"No index found in {paths.data_dir}/. Run `build-index` first."
        )
    manifest = json.loads(paths.manifest_file.read_text())
    click.echo("Index stats:")
    for key in ("query", "model", "dim", "count", "built_at"):
        click.echo(f"  {key:10s}: {manifest.get(key)}")
    click.echo(f"  bm25      : {'yes' if paths.bm25_file.exists() else 'no'}")


def main() -> None:
    cli()


if __name__ == "__main__":
    main()
