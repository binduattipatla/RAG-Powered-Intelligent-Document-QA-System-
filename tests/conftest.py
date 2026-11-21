from pathlib import Path

import pytest
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.embeddings import MockEmbedding
from llama_index.core.llms import MockLLM

from rag_qa.config import Settings
from rag_qa.engine import DocumentQA


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    d = tmp_path / "data"
    d.mkdir()
    (d / "maturity.txt").write_text("Data maturity measures how well an organization uses data.")
    (d / "warehouse.md").write_text("A relational data warehouse stores structured data in tables.")
    return d


@pytest.fixture
def settings(tmp_path: Path, data_dir: Path) -> Settings:
    return Settings(data_dir=data_dir, persist_dir=tmp_path / "storage", chunk_size=128,
                    chunk_overlap=16)


class KeywordEmbedding(BaseEmbedding):
    """Deterministic bag-of-keywords embedding so similarity scores differ."""

    vocab: tuple = ("maturity", "organization", "warehouse", "tables", "zebra")

    def _vec(self, text: str) -> list[float]:
        words = text.lower()
        return [float(w in words) for w in self.vocab] + [0.01]

    def _get_text_embedding(self, text: str) -> list[float]:
        return self._vec(text)

    def _get_query_embedding(self, query: str) -> list[float]:
        return self._vec(query)

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return self._vec(query)


def make_qa(settings: Settings, embed_model=None) -> DocumentQA:
    return DocumentQA(
        settings,
        llm=MockLLM(max_tokens=8),
        embed_model=embed_model or MockEmbedding(embed_dim=8),
    )


@pytest.fixture
def qa(settings: Settings) -> DocumentQA:
    return make_qa(settings)
