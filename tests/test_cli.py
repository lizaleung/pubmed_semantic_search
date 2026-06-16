"""CLI tests: build-index -> search -> stats, with network + model mocked."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("faiss")
pytest.importorskip("rank_bm25")
pytest.importorskip("sentence_transformers")

from click.testing import CliRunner  # noqa: E402

from pubmed_search import cli as cli_module  # noqa: E402
from pubmed_search.cli import cli  # noqa: E402
from pubmed_search.models import Article  # noqa: E402

_DIM = 4


class _FakeEmbedder:
    def __init__(self, *args, **kwargs):
        pass

    @property
    def dim(self):
        return _DIM

    def encode(self, texts, show_progress_bar=True, batch_size=None):
        rows = []
        for i, _ in enumerate(texts):
            vec = np.zeros(_DIM, dtype="float32")
            vec[i % _DIM] = 1.0  # distinct unit vector per doc
            rows.append(vec)
        return np.vstack(rows)


_ARTICLES = [
    Article(pmid="1", title="CRISPR off-target effects", abstract="genome editing",
            year=2021),
    Article(pmid="2", title="BRCA1 in breast cancer", abstract="tumor suppressor",
            year=2019),
    Article(pmid="3", title="Cell biology notes", abstract="mitochondria", year=2020),
]


@pytest.fixture
def _mocked(monkeypatch):
    monkeypatch.setattr(cli_module, "BiomedEmbedder", _FakeEmbedder)
    monkeypatch.setattr(
        cli_module,
        "search_and_fetch",
        lambda query, max_results, cache_dir, use_cache: list(_ARTICLES),
    )


def test_build_search_stats_roundtrip(tmp_path, _mocked):
    runner = CliRunner()
    data_dir = str(tmp_path / "store")

    built = runner.invoke(
        cli, ["--data-dir", data_dir, "build-index", "--query", "crispr", "--max", "3"]
    )
    assert built.exit_code == 0, built.output
    assert "Indexed 3 articles" in built.output

    searched = runner.invoke(
        cli, ["--data-dir", data_dir, "search", "off-target", "-k", "2"]
    )
    assert searched.exit_code == 0, searched.output
    assert "PMID:" in searched.output

    stats = runner.invoke(cli, ["--data-dir", data_dir, "stats"])
    assert stats.exit_code == 0, stats.output
    assert "count" in stats.output and "3" in stats.output


def test_data_dir_via_env_var(tmp_path, _mocked, monkeypatch):
    monkeypatch.setenv("PUBMED_SEARCH_DATA", str(tmp_path / "envstore"))
    runner = CliRunner()

    built = runner.invoke(cli, ["build-index", "--query", "x", "--max", "3"])
    assert built.exit_code == 0, built.output
    assert (tmp_path / "envstore" / "index" / "manifest.json").exists()


def test_search_without_index_errors(tmp_path):
    runner = CliRunner()
    result = runner.invoke(
        cli, ["--data-dir", str(tmp_path / "empty"), "search", "anything"]
    )
    assert result.exit_code != 0
    assert "No index found" in result.output
