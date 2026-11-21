import pytest

from rag_qa.engine import NO_ANSWER
from tests.conftest import KeywordEmbedding, make_qa


def test_build_and_list(qa, settings):
    assert qa.list_documents() == ["maturity.txt", "warehouse.md"]
    assert (settings.persist_dir / "docstore.json").exists()


def test_reload_from_disk(qa, settings):
    qa.build_index()
    reloaded = make_qa(settings)
    assert reloaded.has_persisted_index
    assert reloaded.list_documents() == ["maturity.txt", "warehouse.md"]


def test_ask_returns_sources(qa):
    answer = qa.ask("What is data maturity?")
    assert answer.text
    assert {s.file_name for s in answer.sources} <= {"maturity.txt", "warehouse.md"}
    assert all(s.score is not None for s in answer.sources)


def test_ask_rejects_empty(qa):
    with pytest.raises(ValueError):
        qa.ask("   ")


def test_threshold_filters_low_scores(settings):
    qa = make_qa(settings, embed_model=KeywordEmbedding())
    unfiltered = qa.ask("warehouse tables", top_k=2, threshold=0.0)
    assert len(unfiltered.sources) == 2
    filtered = qa.ask("warehouse tables", top_k=2, threshold=0.5)
    assert [s.file_name for s in filtered.sources] == ["warehouse.md"]


def test_threshold_can_remove_all_sources(settings):
    qa = make_qa(settings, embed_model=KeywordEmbedding())
    assert qa.ask("zebra", threshold=0.5).text == NO_ANSWER


def test_empty_index_gives_no_answer(tmp_path):
    from rag_qa.config import Settings

    empty = tmp_path / "empty"
    empty.mkdir()
    qa = make_qa(Settings(data_dir=empty, persist_dir=tmp_path / "s"))
    assert qa.list_documents() == []
    assert qa.ask("hello").text == NO_ANSWER


def test_refresh_detects_changes(qa, data_dir):
    qa.build_index()
    assert qa.refresh() == 0
    (data_dir / "maturity.txt").write_text("Updated content about maturity.")
    (data_dir / "new.txt").write_text("Brand new document.")
    assert qa.refresh() == 2
    assert "new.txt" in qa.list_documents()


def test_add_files(qa, tmp_path):
    extra = tmp_path / "extra.txt"
    extra.write_text("Extra notes on data lakes.")
    qa.build_index()
    assert qa.add_files([extra]) == 1
    assert "extra.txt" in qa.list_documents()


def test_retrieve_respects_top_k(qa):
    assert len(qa.retrieve("data", top_k=1)) == 1


def test_chat_and_reset(qa):
    first = qa.chat("What is a data warehouse?")
    assert first.text
    qa.chat("And how is it structured?")
    qa.reset_chat()
    assert qa.chat("Start over").text


def test_clear(qa, settings):
    qa.build_index()
    qa.clear()
    assert not settings.persist_dir.exists()
