"""End-to-end example: build a small index and run two contrasting queries.

This *does* hit NCBI and download the embedding model on first run, so it is not
part of the test suite. Set your email first:

    export NCBI_EMAIL=you@example.com
    python examples/build_and_search.py
"""

from __future__ import annotations

from pubmed_search import BM25Index, BiomedEmbedder, FAISSStore, SemanticSearch
from pubmed_search.fetch import search_and_fetch


def build(query: str, max_results: int = 60) -> SemanticSearch:
    print(f"Fetching up to {max_results} articles for {query!r} ...")
    articles = [a for a in search_and_fetch(query, max_results=max_results) if a.text()]
    print(f"Fetched {len(articles)} articles.")

    embedder = BiomedEmbedder()
    pmids = [a.pmid for a in articles]
    vectors = embedder.encode([a.text() for a in articles])

    store = FAISSStore(dim=embedder.dim)
    store.add(pmids, vectors)

    bm25 = BM25Index()
    bm25.add(pmids, [a.text() for a in articles])

    return SemanticSearch(store, embedder, bm25, articles=articles)


def show(engine: SemanticSearch, query: str, *, alpha: float, k: int = 5) -> None:
    print(f"\n=== {query!r}  (alpha={alpha}) ===")
    for rank, (pmid, score) in enumerate(engine.search(query, k=k, alpha=alpha), 1):
        art = engine.article_for(pmid)
        title = art.title if art else "(unknown)"
        year = f" ({art.year})" if art and art.year else ""
        print(f"{rank}. [{score:.4f}] PMID:{pmid}{year} {title}")


def main() -> None:
    engine = build("CRISPR off-target effects")

    # 1) Conceptual query -> lean on semantics (high alpha).
    show(engine, "unintended genome edits at non-target sites", alpha=0.9)

    # 2) Gene-symbol query -> exact tokens matter -> lower alpha favors keyword.
    show(engine, "Cas9 SpCas9 specificity", alpha=0.3)


if __name__ == "__main__":
    main()
