"""pubmed-semantic-search: semantic + hybrid search over PubMed abstracts."""

from .bm25 import BM25Index
from .embed import DEFAULT_MODEL, BiomedEmbedder
from .fetch import fetch_articles, search_and_fetch, search_pubmed
from .models import Article
from .search import SemanticSearch, reciprocal_rank_fusion
from .store import FAISSStore, VectorStore

__version__ = "0.1.0"

__all__ = [
    "Article",
    "BiomedEmbedder",
    "DEFAULT_MODEL",
    "BM25Index",
    "FAISSStore",
    "VectorStore",
    "SemanticSearch",
    "reciprocal_rank_fusion",
    "search_pubmed",
    "fetch_articles",
    "search_and_fetch",
    "__version__",
]
