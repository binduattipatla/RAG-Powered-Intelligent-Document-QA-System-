from rag_qa.cli import main, run_chat
from tests.conftest import make_qa


def run(capsys, settings, *args):
    code = main(
        ["--data-dir", str(settings.data_dir), "--persist-dir", str(settings.persist_dir), *args],
        qa_factory=make_qa,
    )
    return code, capsys.readouterr().out


def test_ingest_list_ask(capsys, settings):
    code, out = run(capsys, settings, "ingest", "--rebuild")
    assert code == 0 and "2 file(s)" in out
    _, out = run(capsys, settings, "list")
    assert "maturity.txt" in out and "warehouse.md" in out
    _, out = run(capsys, settings, "ask", "what", "is", "maturity")
    assert "Sources:" in out
    _, out = run(capsys, settings, "ask", "--no-sources", "what")
    assert "Sources:" not in out


def test_search(capsys, settings):
    _, out = run(capsys, settings, "--top-k", "1", "search", "warehouse")
    assert out.count("score") == 1


def test_invalid_threshold(capsys, settings):
    code = main(["--threshold", "5", "list"], qa_factory=make_qa)
    assert code == 2


def test_chat_loop(capsys, qa):
    inputs = iter(["hello", "/reset", "", "/exit"])
    run_chat(qa, show_sources=True, input_fn=lambda _: next(inputs))
    out = capsys.readouterr().out
    assert "Assistant:" in out and "Memory cleared." in out
