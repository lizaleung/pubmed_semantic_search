"""Tests for BiomedEmbedder. The transformer model is faked (no download)."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

pytest.importorskip("sentence_transformers")

from pubmed_search import embed  # noqa: E402
from pubmed_search.embed import BiomedEmbedder  # noqa: E402

_DIM = 8


class _FakeSentenceTransformer:
    """Deterministic stand-in: same text -> same unit vector."""

    def __init__(self, model_name, device=None):
        self.model_name = model_name

    def get_sentence_embedding_dimension(self):
        return _DIM

    def encode(self, texts, normalize_embeddings=True, convert_to_numpy=True,
               batch_size=64, show_progress_bar=False):
        rows = []
        for text in texts:
            # hashlib (not built-in hash()) -> stable across processes/runs.
            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
            seed = int(digest, 16) % (2**32)
            vec = np.random.RandomState(seed).rand(_DIM).astype("float32")
            if normalize_embeddings:
                vec = vec / np.linalg.norm(vec)
            rows.append(vec)
        return np.vstack(rows)


def _embedder(monkeypatch):
    monkeypatch.setattr(embed, "SentenceTransformer", _FakeSentenceTransformer)
    return BiomedEmbedder()


def test_dim_property(monkeypatch):
    embedder = _embedder(monkeypatch)
    assert embedder.dim == _DIM


def test_encode_shape(monkeypatch):
    embedder = _embedder(monkeypatch)
    texts = ["tumor suppressor gene", "myocardial infarction", "CRISPR Cas9"]
    out = embedder.encode(texts, show_progress_bar=False)
    assert out.shape == (len(texts), embedder.dim)
    assert out.dtype == np.float32
    # normalized -> unit norm
    norms = np.linalg.norm(out, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)


def test_encode_is_deterministic(monkeypatch):
    embedder = _embedder(monkeypatch)
    texts = ["BRCA1 mutation", "p53 pathway"]
    a = embedder.encode(texts, show_progress_bar=False)
    b = embedder.encode(texts, show_progress_bar=False)
    assert np.array_equal(a, b)


def test_encode_accepts_single_string(monkeypatch):
    embedder = _embedder(monkeypatch)
    out = embedder.encode("a single abstract", show_progress_bar=False)
    assert out.shape == (1, embedder.dim)
