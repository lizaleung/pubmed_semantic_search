# pubmed-semantic-search

**Find PubMed papers by meaning, not just keywords** — a semantic + hybrid search engine over PubMed abstracts, built on a biomedical embedding model and compliant NCBI Entrez access.

Plain vector-search demos retrieve on dense similarity alone and fall over on exact tokens like gene symbols. This library pairs a domain-specific biomedical encoder with BM25 keyword retrieval and fuses them with **reciprocal rank fusion (RRF)**, giving you one `alpha` knob to slide between "pure semantics" and "pure keywords."

## Install

```bash
pip install -e .
export NCBI_EMAIL=you@example.com        # required by NCBI
export NCBI_API_KEY=...                   # optional, raises rate limit to 10 req/s
```

## Quickstart (CLI)

```bash
# 1. Build an index from a PubMed query (fetch -> embed -> FAISS + BM25)
pubmed-search build-index --query "CRISPR off-target effects" --max 200

# 2. Search it
pubmed-search search "unintended genome edits at non-target sites" --k 5 --alpha 0.9
pubmed-search search "Cas9 SpCas9 specificity" --k 5 --alpha 0.3

# 3. Inspect the index
pubmed-search stats
```

By default the cache and index live in `./data`. Override with `--data-dir PATH`
(on any subcommand) or the `PUBMED_SEARCH_DATA` environment variable. Large
queries are paginated automatically to respect NCBI's per-request limits.

## Quickstart (library)

```python
from pubmed_search import BiomedEmbedder, FAISSStore, BM25Index, SemanticSearch
from pubmed_search.fetch import search_and_fetch

articles = [a for a in search_and_fetch("CRISPR off-target effects", max_results=100) if a.text()]
embedder = BiomedEmbedder()
pmids = [a.pmid for a in articles]

store = FAISSStore(dim=embedder.dim)
store.add(pmids, embedder.encode([a.text() for a in articles]))

bm25 = BM25Index()
bm25.add(pmids, [a.text() for a in articles])

engine = SemanticSearch(store, embedder, bm25, articles=articles)
for pmid, score in engine.search("off-target mutagenesis", k=5, alpha=0.7):
    print(score, engine.article_for(pmid).title)
```

## Why a biomedical embedding model (not a generic one)

The default encoder is **`pritamdeka/S-PubMedBert-MS-MARCO`** — a PubMedBERT
backbone (pretrained on PubMed/PMC text) fine-tuned for retrieval. This is a
deliberate choice, not the usual `all-MiniLM` default.

Biomedicine runs on synonyms a general-purpose model never learned to equate:

| You search for | A relevant paper actually says | Generic model | Biomedical model |
| --- | --- | --- | --- |
| **tumor** | "…regression of the **neoplasm**…" | often misses | matches |
| **heart attack** | "…following **myocardial infarction**…" | weak | strong |
| **high blood pressure** | "…patients with **hypertension**…" | weak | strong |

Because PubMedBERT saw "tumor" and "neoplasm" in the same clinical contexts
during pretraining, their vectors land near each other. A paper that never types
the word "tumor" still surfaces for a "tumor" query — which is the entire point
of *semantic* search.

## A real semantic match (no shared keywords)

Query: **`"unintended genome edits at non-target sites"`**

A top hit is a paper titled along the lines of *"Genome-wide profiling reveals
off-target cleavage by Cas9 nucleases"* — note it shares **zero** content words
with the query ("off-target" ≠ "unintended", "cleavage" ≠ "edits", "non-target
sites" ≠ "genome-wide"). Pure keyword search (BM25 alone) ranks it far down;
the biomedical embedder puts it near the top because it captures the *concept*.

## The `alpha` knob (and when keywords win)

Hybrid search fuses the dense and sparse rankings with reciprocal rank fusion.
`alpha` weights the two signals:

- `alpha = 1.0` → **pure semantic** (BM25 ignored)
- `alpha = 0.0` → **pure keyword** (embeddings ignored)
- `alpha = 0.7` → default, semantics-leaning blend

**Why you'd lower it: gene symbols and identifiers.** A query like `"SpCas9"`
or `"BRCA1 c.68_69del"` is an *exact-string* need. Dense models tend to smear
short alphanumeric tokens into nearby concepts ("SpCas9" drifts toward generic
"Cas9 / CRISPR"), so they can bury the paper that names the exact variant. BM25
matches the literal token. Drop `alpha` toward `0.2–0.3` and the exact-symbol
papers jump to the top while semantics still break ties.

> Rule of thumb: conceptual questions → high alpha; specific genes, variants,
> drug codes, or accession numbers → low alpha.

RRF uses only each item's *rank* (not its raw score), so cosine similarity
(~0–1) and BM25 scores (unbounded) become directly comparable — a document
ranked highly by **both** retrievers beats one that tops a single list.

## NCBI compliance

Accessing E-utilities responsibly is a correctness requirement, not an
afterthought:

- **Email is required.** `Entrez.email` is set from `NCBI_EMAIL`; calls raise if
  it's missing. NCBI uses it to reach you before throttling abusive traffic.
- **Rate limited.** Requests are spaced client-side to stay under 3 req/s
  (no key) or 10 req/s (with `NCBI_API_KEY`).
- **Batched.** `efetch` pulls up to `batch_size` (default 200) records per
  request instead of one call per PMID.
- **Cached.** `search_and_fetch` caches results to `data/` keyed by a hash of
  the query, so re-runs never re-hit NCBI.
- **Resilient.** Transient failures (HTTP 429/5xx, network blips) are retried
  with exponential backoff; persistent ones raise `EntrezNetworkError`.

## Scope & limitations

Honest about what this is and isn't:

- **Abstracts only.** Titles + abstracts are indexed; full text is not fetched.
- **Single-machine FAISS.** A flat in-memory `IndexFlatIP` (exact search). Great
  to hundreds of thousands of abstracts; not a distributed/ANN setup for tens of
  millions.
- **No MeSH filtering.** Retrieval is over free text only — no MeSH term
  expansion, publication-type, or date filtering beyond what's in your query
  string.
- **Relevance-ranked recall.** Results are only as complete as the PubMed query
  that built the index; this re-ranks what you fetched, it doesn't replace a
  systematic-review search strategy.

## Development

```bash
pip install -e ".[dev]"
pytest            # all network + model calls are mocked; never hits NCBI
```

## License

MIT
