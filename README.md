# 📄 RAG-Powered Intelligent Document Q&A System

[![tests](https://github.com/binduattipatla/RAG-Powered-Intelligent-Document-QA-System-/actions/workflows/tests.yml/badge.svg)](https://github.com/binduattipatla/RAG-Powered-Intelligent-Document-QA-System-/actions/workflows/tests.yml)

A Retrieval-Augmented Generation (RAG) system for asking natural-language questions about your documents and getting answers grounded in their content, with citations. It uses **LlamaIndex** for indexing and retrieval and **OpenAI** models for embeddings and answer generation. You can use it from a **web app**, a **command line**, or **Python**.

---

## 🚀 Features

- 🔍 **Question answering over your documents:** PDF, TXT, Markdown and DOCX.
- 📌 **Source citations:** every answer lists the file, page and similarity score of the chunks it used.
- 💬 **Conversational chat:** follow-up questions keep the earlier context. Clear it with `/reset` or the *Clear chat* button.
- 💾 **Persistent index:** embeddings are saved to `storage/` and reloaded, so documents aren't re-embedded on every run.
- ♻️ **Incremental updates:** only new or changed files are re-indexed.
- 🎚️ **Tunable retrieval:** set top-k, a similarity threshold, chunk size/overlap and the model.
- 🛡️ **Grounded answers:** the prompt tells the model to answer only from the retrieved context and to say when it doesn't know.
- 🖥️ **Streamlit UI:** upload files, chat, and inspect sources in the browser.
- ✅ **Offline tests:** mock LLM and embeddings, so CI needs no API key.

---

## 🧠 How It Works

1. **Load:** documents in `data/` (or uploaded files) are read with LlamaIndex readers.
2. **Chunk & embed:** text is split into overlapping chunks and embedded with OpenAI embeddings.
3. **Persist:** the vector index is stored in `storage/`.
4. **Retrieve:** the most similar chunks to your question are fetched, then filtered by the optional threshold.
5. **Generate:** an OpenAI chat model writes the answer from those chunks and returns them as sources.

---

## 📂 Project Structure

```
.
├── app.py                 # Streamlit web UI
├── main.ipynb             # Step-by-step notebook walkthrough
├── rag_qa/
│   ├── config.py          # Settings loaded from env / .env
│   ├── engine.py          # DocumentQA: indexing, Q&A, chat, citations
│   └── cli.py             # Command-line interface (python -m rag_qa)
├── tests/                 # Offline pytest suite
├── data/                  # Put your documents here (git-ignored)
├── storage/               # Persisted index (git-ignored, created on first run)
├── requirements.txt
└── requirements-dev.txt
```

---

## 🧪 Setup

```bash
git clone https://github.com/binduattipatla/RAG-Powered-Intelligent-Document-QA-System-.git
cd RAG-Powered-Intelligent-Document-QA-System-

python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env    # then set OPENAI_API_KEY
```

Put the documents you want to query in the `data/` folder.

---

## 🖥️ Usage

### Web app

```bash
streamlit run app.py
```

Upload documents in the sidebar (or click **Sync folder** to index `data/`), choose *Chat* or *Single question* mode, and ask away.

### Command line

```bash
python -m rag_qa ingest                    # index new/changed files in data/
python -m rag_qa ingest --rebuild          # rebuild the index from scratch
python -m rag_qa ingest path/to/file.pdf   # add specific files
python -m rag_qa list                      # show indexed files
python -m rag_qa ask "What is data maturity?"
python -m rag_qa search "relational warehouse"   # retrieval only, no LLM call
python -m rag_qa chat                      # interactive chat (/reset, /exit)
python -m rag_qa clear                     # delete the saved index
```

Global options go before the command, for example `python -m rag_qa --top-k 6 --threshold 0.75 --model gpt-4o ask "..."`.

### Python

```python
from rag_qa import load_settings
from rag_qa.engine import DocumentQA

qa = DocumentQA(load_settings())
answer = qa.ask("What is a relational data warehouse?")
print(answer.text)
for src in answer.sources:
    print(src.label, src.score)
```

---

## ⚙️ Configuration

Set these in `.env` or as environment variables (CLI flags override them):

| Variable | Default | Description |
|---|---|---|
| `OPENAI_API_KEY` | — | **Required.** Your OpenAI API key |
| `RAG_LLM_MODEL` | `gpt-4o-mini` | Chat model used for answers |
| `RAG_EMBED_MODEL` | `text-embedding-3-small` | Embedding model |
| `RAG_DATA_DIR` | `data` | Folder of source documents |
| `RAG_PERSIST_DIR` | `storage` | Where the index is saved |
| `RAG_CHUNK_SIZE` / `RAG_CHUNK_OVERLAP` | `1024` / `200` | Chunking parameters (tokens) |
| `RAG_TOP_K` | `4` | Chunks retrieved per question |
| `RAG_SIMILARITY_THRESHOLD` | `0.0` | Drop chunks scoring below this (0 = off) |
| `RAG_TEMPERATURE` | `0.1` | LLM temperature |

> Changing the embedding model or chunk settings requires `python -m rag_qa ingest --rebuild`.

---

## ✅ Running Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests use mock models and need no API key or network access.

---

## 📜 License

MIT. See [LICENSE](LICENSE).
