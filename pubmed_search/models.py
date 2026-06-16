"""Core data model for a PubMed article."""

from __future__ import annotations

from pydantic import BaseModel, Field


class Article(BaseModel):
    """A single PubMed record, normalized to the fields we index and display."""

    pmid: str
    title: str
    abstract: str = ""
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    journal: str | None = None

    def text(self) -> str:
        """The text we embed / index: title and abstract concatenated.

        Title is repeated implicitly via its prominence; we keep it simple and
        deterministic so dense and sparse indexes see the same surface form.
        """
        return f"{self.title}\n\n{self.abstract}".strip()
