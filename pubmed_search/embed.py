"""Biomedical sentence embeddings via sentence-transformers.

The default model is a *deliberate* choice (see README): a domain-adapted
PubMedBERT fine-tuned for retrieval. It understands biomedical synonymy
("tumor" ~ "neoplasm", "heart attack" ~ "myocardial infarction") that generic
sentence encoders miss.
"""

from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer

#: Domain-specific default. NOT a generic model like all-MiniLM.
DEFAULT_MODEL = "pritamdeka/S-PubMedBert-MS-MARCO"


class BiomedEmbedder:
    """Wraps a SentenceTransformer with L2-normalized output for cosine search."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        device: str | None = None,
        batch_size: int = 64,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self._model: SentenceTransformer | None = None

    @property
    def model(self) -> SentenceTransformer:
        """Lazily load the underlying model (downloaded on first use)."""
        if self._model is None:
            self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    @property
    def dim(self) -> int:
        """Embedding dimensionality."""
        return int(self.model.get_sentence_embedding_dimension())

    def encode(
        self,
        texts: str | list[str],
        batch_size: int | None = None,
        show_progress_bar: bool = True,
    ) -> np.ndarray:
        """Encode text(s) into an ``(n, dim)`` float32 array of unit vectors."""
        if isinstance(texts, str):
            texts = [texts]
        vectors = self.model.encode(
            texts,
            batch_size=batch_size or self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=show_progress_bar,
            convert_to_numpy=True,
        )
        return np.asarray(vectors, dtype="float32")
