"""Streamlit web UI. Run with: streamlit run app.py"""

from __future__ import annotations

import os

import streamlit as st

from rag_qa.config import load_settings
from rag_qa.engine import SUPPORTED_EXTENSIONS, DocumentQA

st.set_page_config(page_title="Document Q&A", page_icon="📄", layout="wide")

base_settings = load_settings()


@st.cache_resource(show_spinner="Loading index…")
def get_engine(llm_model: str, top_k: int, threshold: float) -> DocumentQA:
    settings = base_settings.with_overrides(
        llm_model=llm_model, top_k=top_k, similarity_threshold=threshold
    )
    return DocumentQA(settings)


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    if not os.getenv("OPENAI_API_KEY"):
        key = st.text_input("OpenAI API key", type="password")
        if key:
            os.environ["OPENAI_API_KEY"] = key
            st.rerun()
        st.warning("Add OPENAI_API_KEY to .env or enter it above.")
        st.stop()

    llm_model = st.selectbox(
        "Model",
        sorted({base_settings.llm_model, "gpt-4o-mini", "gpt-4o", "gpt-4.1-mini"}),
    )
    top_k = st.slider("Chunks to retrieve (top-k)", 1, 10, base_settings.top_k)
    threshold = st.slider(
        "Similarity threshold", 0.0, 1.0, base_settings.similarity_threshold, 0.05
    )
    mode = st.radio("Mode", ["Chat (remembers context)", "Single question"])
    show_sources = st.toggle("Show sources", value=True)

    qa = get_engine(llm_model, top_k, threshold)

    st.divider()
    st.header("📚 Documents")
    uploads = st.file_uploader(
        "Upload documents",
        type=[e.lstrip(".") for e in SUPPORTED_EXTENSIONS],
        accept_multiple_files=True,
    )
    if uploads and st.button("Add to index", type="primary"):
        data_dir = qa.settings.data_dir
        data_dir.mkdir(parents=True, exist_ok=True)
        saved = []
        for up in uploads:
            path = data_dir / os.path.basename(up.name)
            path.write_bytes(up.getbuffer())
            saved.append(path)
        with st.spinner("Indexing…"):
            pages = qa.add_files(saved)
        st.success(f"Indexed {len(saved)} file(s), {pages} page(s).")

    col1, col2 = st.columns(2)
    if col1.button("Sync folder"):
        with st.spinner("Scanning data folder…"):
            st.toast(f"Updated {qa.refresh()} page(s)")
    if col2.button("Clear chat"):
        st.session_state.messages = []
        qa.reset_chat()

    docs = qa.list_documents()
    if docs:
        st.caption(f"{len(docs)} indexed file(s):")
        for name in docs:
            st.markdown(f"- {name}")
    else:
        st.info(f"No documents yet. Upload files or add them to `{qa.settings.data_dir}/`.")


# --------------------------------------------------------------------- main
st.title("📄 Intelligent Document Q&A")
st.caption("Retrieval-augmented answers grounded in your documents, with citations.")


def render_sources(sources) -> None:
    if not (show_sources and sources):
        return
    with st.expander(f"Sources ({len(sources)})"):
        for i, src in enumerate(sources, 1):
            score = f" · score {src.score:.3f}" if src.score is not None else ""
            st.markdown(f"**[{i}] {src.label}**{score}")
            st.text(" ".join(src.text.split())[:600])


st.session_state.setdefault("messages", [])
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        render_sources(msg.get("sources"))

if prompt := st.chat_input("Ask a question about your documents"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        if not docs:
            answer_text, sources = "Please add some documents first.", []
        else:
            with st.spinner("Thinking…"):
                answer = qa.chat(prompt) if mode.startswith("Chat") else qa.ask(prompt)
            answer_text, sources = answer.text, answer.sources
        st.markdown(answer_text)
        render_sources(sources)
    st.session_state.messages.append(
        {"role": "assistant", "content": answer_text, "sources": sources}
    )
