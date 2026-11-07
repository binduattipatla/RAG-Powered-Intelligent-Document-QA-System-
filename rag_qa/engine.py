"""Core RAG engine: document ingestion, persistent indexing, Q&A and chat."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

from llama_index.core import (
    PromptTemplate,
    SimpleDirectoryReader,
    StorageContext,
    VectorStoreIndex,
    load_index_from_storage,
)
from llama_index.core import Settings as LlamaSettings
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.postprocessor import SimilarityPostprocessor
from llama_index.core.schema import NodeWithScore

from rag_qa.config import Settings

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = (".pdf", ".txt", ".md", ".docx")

NO_ANSWER = "I couldn't find relevant information in the indexed documents to answer that."

QA_PROMPT = PromptTemplate(
    "You are a helpful assistant answering questions about the user's documents.\n"
    "Context information is below.\n"
    "---------------------\n"
    "{context_str}\n"
    "---------------------\n"
    "Using only the context above (not prior knowledge), answer the question. "
    "If the context does not contain the answer, say you don't know.\n"
    "Question: {query_str}\n"
    "Answer: "
)


@dataclass
class Source:
    """A retrieved chunk that supported an answer."""

    file_name: str
    page: str | None
    score: float | None
    text: str

    @property
    def label(self) -> str:
        page = f", p. {self.page}" if self.page else ""
        return f"{self.file_name}{page}"


@dataclass
class Answer:
    text: str
    sources: list[Source] = field(default_factory=list)

    def __str__(self) -> str:  # pragma: no cover - convenience
        return self.text


def _to_sources(nodes: Sequence[NodeWithScore]) -> list[Source]:
    sources = []
    for n in nodes:
        meta = n.node.metadata or {}
        sources.append(
            Source(
                file_name=meta.get("file_name", "unknown"),
                page=meta.get("page_label"),
                score=n.score,
                text=n.node.get_content(),
            )
        )
    return sources


def configure_models(settings: Settings, llm=None, embed_model=None) -> None:
    """Configure global LlamaIndex models. Defaults to OpenAI when not injected."""
    if llm is None:
        from llama_index.llms.openai import OpenAI

        llm = OpenAI(model=settings.llm_model, temperature=settings.temperature)
    if embed_model is None:
        from llama_index.embeddings.openai import OpenAIEmbedding

        embed_model = OpenAIEmbedding(model=settings.embed_model)
    LlamaSettings.llm = llm
    LlamaSettings.embed_model = embed_model
    LlamaSettings.node_parser = SentenceSplitter(
        chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap
    )


class DocumentQA:
    """High-level facade over a persisted LlamaIndex vector index."""

    def __init__(self, settings: Settings, llm=None, embed_model=None):
        self.settings = settings
        configure_models(settings, llm=llm, embed_model=embed_model)
        self._index: VectorStoreIndex | None = None
        self._chat_engine = None

    # ------------------------------------------------------------------ index
    @property
    def has_persisted_index(self) -> bool:
        return (self.settings.persist_dir / "docstore.json").exists()

    @property
    def index(self) -> VectorStoreIndex:
        if self._index is None:
            self._index = self.load_or_build()
        return self._index

    def _read_documents(self, files: Iterable[Path] | None = None):
        if files is not None:
            files = [Path(f) for f in files]
            if not files:
                return []
            reader = SimpleDirectoryReader(
                input_files=[str(f) for f in files], filename_as_id=True
            )
        else:
            data_dir = self.settings.data_dir
            if not data_dir.exists() or not any(
                p.suffix.lower() in SUPPORTED_EXTENSIONS for p in data_dir.rglob("*")
            ):
                return []
            reader = SimpleDirectoryReader(
                input_dir=str(data_dir),
                required_exts=list(SUPPORTED_EXTENSIONS),
                recursive=True,
                filename_as_id=True,
            )
        return reader.load_data(show_progress=False)

    def _persist(self) -> None:
        self.settings.persist_dir.mkdir(parents=True, exist_ok=True)
        self._index.storage_context.persist(persist_dir=str(self.settings.persist_dir))

    def build_index(self) -> VectorStoreIndex:
        """(Re)build the index from scratch using every file in data_dir."""
        documents = self._read_documents()
        logger.info("Building index from %d document pages", len(documents))
        self._index = VectorStoreIndex.from_documents(documents)
        self._chat_engine = None
        self._persist()
        return self._index

    def load_or_build(self) -> VectorStoreIndex:
        if self.has_persisted_index:
            ctx = StorageContext.from_defaults(persist_dir=str(self.settings.persist_dir))
            self._index = load_index_from_storage(ctx)
            return self._index
        return self.build_index()

    def refresh(self) -> int:
        """Index new or changed files in data_dir. Returns number of docs updated."""
        documents = self._read_documents()
        if self._index is None and not self.has_persisted_index:
            self.build_index()
            return len(documents)
        updated = self.index.refresh_ref_docs(documents)
        count = sum(bool(u) for u in updated)
        if count:
            self._chat_engine = None
            self._persist()
        return count

    def add_files(self, files: Iterable[str | Path]) -> int:
        """Insert specific files into the index (and persist). Returns pages added."""
        documents = self._read_documents(files)
        index = self.index
        for doc in documents:
            index.insert(doc)
        if documents:
            self._chat_engine = None
            self._persist()
        return len(documents)

    def list_documents(self) -> list[str]:
        """Names of the source files currently in the index."""
        names = set()
        for info in self.index.ref_doc_info.values():
            name = (info.metadata or {}).get("file_name")
            if name:
                names.add(name)
        return sorted(names)

    def clear(self) -> None:
        """Delete the persisted index from disk."""
        import shutil

        if self.settings.persist_dir.exists():
            shutil.rmtree(self.settings.persist_dir)
        self._index = None
        self._chat_engine = None

    # ---------------------------------------------------------------- querying
    def _postprocessors(self, threshold: float | None):
        threshold = self.settings.similarity_threshold if threshold is None else threshold
        return [SimilarityPostprocessor(similarity_cutoff=threshold)] if threshold > 0 else []

    def ask(
        self, question: str, top_k: int | None = None, threshold: float | None = None
    ) -> Answer:
        """Answer a single question, returning the answer plus supporting sources."""
        if not question.strip():
            raise ValueError("question must not be empty")
        engine = self.index.as_query_engine(
            similarity_top_k=top_k or self.settings.top_k,
            node_postprocessors=self._postprocessors(threshold),
            text_qa_template=QA_PROMPT,
        )
        response = engine.query(question)
        if not response.source_nodes:
            return Answer(text=NO_ANSWER)
        return Answer(text=str(response).strip(), sources=_to_sources(response.source_nodes))

    def retrieve(self, question: str, top_k: int | None = None) -> list[Source]:
        """Return the most relevant chunks without calling the LLM."""
        retriever = self.index.as_retriever(similarity_top_k=top_k or self.settings.top_k)
        return _to_sources(retriever.retrieve(question))

    def chat(self, message: str) -> Answer:
        """Conversational Q&A that remembers earlier turns."""
        if self._chat_engine is None:
            self._chat_engine = self.index.as_chat_engine(
                chat_mode="condense_plus_context",
                memory=ChatMemoryBuffer.from_defaults(token_limit=3000),
                similarity_top_k=self.settings.top_k,
                node_postprocessors=self._postprocessors(None),
            )
        response = self._chat_engine.chat(message)
        return Answer(text=str(response).strip(), sources=_to_sources(response.source_nodes))

    def reset_chat(self) -> None:
        if self._chat_engine is not None:
            self._chat_engine.reset()
