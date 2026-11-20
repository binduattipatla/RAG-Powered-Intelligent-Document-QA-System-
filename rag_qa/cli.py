"""Command-line interface: `python -m rag_qa <command>`."""

from __future__ import annotations

import argparse
import logging
import sys
import textwrap

from rag_qa.config import load_settings
from rag_qa.engine import Answer, DocumentQA


def _print_answer(answer: Answer, show_sources: bool, out=None) -> None:
    out = out or sys.stdout
    print(textwrap.fill(answer.text, width=100, replace_whitespace=False), file=out)
    if show_sources and answer.sources:
        print("\nSources:", file=out)
        for i, src in enumerate(answer.sources, 1):
            score = f" (score {src.score:.3f})" if src.score is not None else ""
            print(f"  [{i}] {src.label}{score}", file=out)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rag_qa", description="Ask questions about your documents using RAG."
    )
    parser.add_argument("--data-dir", help="Folder containing documents (default: data)")
    parser.add_argument("--persist-dir", help="Folder for the saved index (default: storage)")
    parser.add_argument("--model", dest="llm_model", help="OpenAI chat model name")
    parser.add_argument("--top-k", type=int, help="Number of chunks to retrieve")
    parser.add_argument(
        "--threshold", type=float, dest="similarity_threshold",
        help="Drop chunks below this similarity (0-1)",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose logging")

    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser("ingest", help="Index documents in the data folder")
    ingest.add_argument("files", nargs="*", help="Specific files to add (default: whole folder)")
    ingest.add_argument("--rebuild", action="store_true", help="Rebuild the index from scratch")

    ask = sub.add_parser("ask", help="Ask a single question")
    ask.add_argument("question", nargs="+")
    ask.add_argument("--no-sources", action="store_true", help="Hide source citations")

    search = sub.add_parser("search", help="Show matching chunks without calling the LLM")
    search.add_argument("query", nargs="+")

    chat = sub.add_parser("chat", help="Interactive chat with conversation memory")
    chat.add_argument("--no-sources", action="store_true", help="Hide source citations")

    sub.add_parser("list", help="List indexed documents")
    sub.add_parser("clear", help="Delete the saved index")
    return parser


def run_chat(qa: DocumentQA, show_sources: bool, input_fn=input) -> None:
    print("Chat started. Commands: /reset clears memory, /exit quits.")
    while True:
        try:
            message = input_fn("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not message:
            continue
        if message in ("/exit", "/quit"):
            break
        if message == "/reset":
            qa.reset_chat()
            print("Memory cleared.")
            continue
        print("\nAssistant: ", end="")
        _print_answer(qa.chat(message), show_sources)


def main(argv: list[str] | None = None, qa_factory=DocumentQA) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)

    try:
        settings = load_settings().with_overrides(
            data_dir=args.data_dir,
            persist_dir=args.persist_dir,
            llm_model=args.llm_model,
            top_k=args.top_k,
            similarity_threshold=args.similarity_threshold,
        )
    except ValueError as exc:
        print(f"Invalid settings: {exc}", file=sys.stderr)
        return 2

    qa = qa_factory(settings)

    if args.command == "clear":
        qa.clear()
        print(f"Removed index at {settings.persist_dir}")
    elif args.command == "ingest":
        if args.files:
            print(f"Added {qa.add_files(args.files)} document page(s).")
        elif args.rebuild:
            qa.clear()
            qa.build_index()
            print(f"Rebuilt index with {len(qa.list_documents())} file(s).")
        else:
            print(f"Indexed/updated {qa.refresh()} document page(s).")
    elif args.command == "list":
        docs = qa.list_documents()
        print("\n".join(docs) if docs else "No documents indexed.")
    elif args.command == "ask":
        _print_answer(qa.ask(" ".join(args.question)), not args.no_sources)
    elif args.command == "search":
        for i, src in enumerate(qa.retrieve(" ".join(args.query)), 1):
            score = f"{src.score:.3f}" if src.score is not None else "n/a"
            snippet = " ".join(src.text.split())[:200]
            print(f"[{i}] {src.label} (score {score})\n    {snippet}\n")
    elif args.command == "chat":
        run_chat(qa, not args.no_sources)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
