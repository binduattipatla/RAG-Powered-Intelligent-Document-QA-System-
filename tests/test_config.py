from pathlib import Path

import pytest

from rag_qa.config import Settings, load_settings


def test_defaults():
    s = Settings()
    assert s.top_k == 4 and s.data_dir == Path("data")


def test_load_from_env(monkeypatch, tmp_path):
    monkeypatch.setenv("RAG_TOP_K", "7")
    monkeypatch.setenv("RAG_SIMILARITY_THRESHOLD", "0.5")
    monkeypatch.setenv("RAG_PERSIST_DIR", str(tmp_path))
    s = load_settings(env_file=tmp_path / "missing.env")
    assert s.top_k == 7
    assert s.similarity_threshold == 0.5
    assert s.persist_dir == tmp_path


@pytest.mark.parametrize(
    "kwargs",
    [{"chunk_size": 0}, {"chunk_overlap": 2000}, {"top_k": 0}, {"similarity_threshold": 1.5}],
)
def test_validation(kwargs):
    with pytest.raises(ValueError):
        Settings(**kwargs)


def test_with_overrides_ignores_none():
    s = Settings().with_overrides(top_k=None, data_dir="docs", llm_model="gpt-4o")
    assert s.top_k == 4
    assert s.data_dir == Path("docs")
    assert s.llm_model == "gpt-4o"
