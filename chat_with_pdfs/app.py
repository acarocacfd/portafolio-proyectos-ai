"""Streamlit UI for private document chat."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# Streamlit executes this file as a script, so make the repository package importable.
if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chat_with_pdfs.config import Settings
from chat_with_pdfs.ollama import OllamaClient
from chat_with_pdfs.retrieval import HybridRetriever
from chat_with_pdfs.service import ChatPDFService


st.set_page_config(page_title="Chat with your PDFs", page_icon="📚", layout="wide")
st.title("📚 Chat with your PDFs")
st.caption("Local-first hybrid RAG · embeddings + BM25 + RRF + reranking + Nemotron")


@st.cache_resource
def build_service() -> tuple[Settings, HybridRetriever, ChatPDFService]:
    settings = Settings()
    retriever = HybridRetriever(settings)
    llm = OllamaClient(settings.ollama_url, settings.llm_model)
    query_llm = (
        OllamaClient(settings.ollama_url, settings.rewrite_model)
        if settings.use_llm_rewrite
        else None
    )
    return settings, retriever, ChatPDFService(retriever, llm, query_llm)


settings, retriever, service = build_service()
if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("Documents")
    uploads = st.file_uploader(
        "PDF, Markdown, TXT or DOCX",
        type=["pdf", "md", "txt", "docx"],
        accept_multiple_files=True,
    )
    if st.button("Save and index", type="primary", use_container_width=True):
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        for upload in uploads:
            safe_name = Path(upload.name).name
            payload = upload.getvalue()
            if len(payload) > settings.max_upload_mb * 1024 * 1024:
                st.error(f"{safe_name} exceeds {settings.max_upload_mb} MB")
                continue
            (settings.data_dir / safe_name).write_bytes(payload)
        with st.spinner("Indexing locally..."):
            report = retriever.ingest_directory()
        st.success(
            f"Indexed: {report['ingested']} · unchanged: {report['skipped']} · chunks: {report['chunks']}"
        )
    st.info(f"LLM: `{settings.llm_model}`")
    rewrite_label = settings.rewrite_model if settings.use_llm_rewrite else "fast contextual"
    st.caption(f"Query rewriting: `{rewrite_label}`")
    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("Sources"):
                for source in message["sources"]:
                    page = f" · p. {source['page']}" if source["page"] else ""
                    st.markdown(f"**[{source['citation']}] {source['source']}{page}**")
                    excerpt = source["text"].replace("\n", " ")[:700]
                    st.caption(f"Excerpt: {excerpt}")

if question := st.chat_input("Ask something about your documents..."):
    prior_history = [
        {"role": item["role"], "content": item["content"]}
        for item in st.session_state.messages[-6:]
    ]
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching and reranking evidence..."):
            try:
                result = service.ask(question, prior_history)
                st.markdown(result["answer"])
                with st.expander("Sources and retrieval details"):
                    st.caption(f"Search query: {result['search_query']}")
                    for source in result["sources"]:
                        page = f" · p. {source['page']}" if source["page"] else ""
                        st.markdown(f"**[{source['citation']}] {source['source']}{page}**")
                        excerpt = source["text"].replace("\n", " ")[:700]
                        st.caption(f"Excerpt: {excerpt}")
                st.session_state.messages.append(
                    {"role": "assistant", "content": result["answer"], "sources": result["sources"]}
                )
            except Exception as exc:
                st.error(f"Could not answer: {exc}")

