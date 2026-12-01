import os
from pathlib import Path

import streamlit as st

from config import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_SCORE_THRESHOLD,
    DEFAULT_TOP_K,
    PDF_DIR,
    PROVIDERS,
    get_env_key,
)
from src.embeddings import EmbeddingManager
from src.generator import build_llm, generate_answer
from src.ingestion import load_pdf, split_documents
from src.retriever import RAGRetriever
from src.vector_store import VectorStoreManager

st.set_page_config(page_title="RAG LangChain", page_icon=":books:", layout="wide")


@st.cache_resource(show_spinner="Loading embedding model...")
def get_embedding_manager() -> EmbeddingManager:
    return EmbeddingManager()


@st.cache_resource(show_spinner="Opening vector store...")
def get_vector_store() -> VectorStoreManager:
    return VectorStoreManager()


def index_pdfs(pdf_paths, chunk_size: int, chunk_overlap: int) -> int:
    """Load -> split -> embed -> store. Returns the number of chunks indexed."""
    documents = []
    for path in pdf_paths:
        documents.extend(load_pdf(path))
    chunks = split_documents(documents, chunk_size, chunk_overlap)
    if not chunks:
        return 0
    embeddings = get_embedding_manager().encode([c.page_content for c in chunks])
    return get_vector_store().add_documents(chunks, embeddings)


#  Sidebar
with st.sidebar:
    st.header("Settings")

    st.subheader("1. Language model")
    provider = st.selectbox("Provider", list(PROVIDERS))
    model = st.selectbox("Model", PROVIDERS[provider]["models"], accept_new_options=True)
    env_key = get_env_key(provider)
    typed_key = st.text_input(
        f"{provider} API key",
        type="password",
        placeholder="Loaded from .env" if env_key else "Paste your key",
    )
    api_key = typed_key or env_key

    st.subheader("2. Documents")
    chunk_size = st.slider("Chunk size", 200, 1500, DEFAULT_CHUNK_SIZE, step=50)
    chunk_overlap = st.slider("Chunk overlap", 0, 300, DEFAULT_CHUNK_OVERLAP, step=10)
    uploads = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)

    if st.button("Process uploaded PDFs", type="primary", disabled=not uploads):
        PDF_DIR.mkdir(parents=True, exist_ok=True)
        saved = []
        for upload in uploads:
            target = PDF_DIR / Path(upload.name).name
            target.write_bytes(upload.getbuffer())
            saved.append(target)
        with st.spinner("Reading, chunking and embedding..."):
            added = index_pdfs(saved, chunk_size, chunk_overlap)
        if added:
            st.success(f"Indexed {added} chunks from {len(saved)} PDF(s).")
        else:
            st.warning("No text found. Scanned PDFs need OCR first.")

    if st.button("Index PDFs already in data/pdfs"):
        existing = sorted(PDF_DIR.glob("*.pdf"))
        if not existing:
            st.info("data/pdfs is empty.")
        else:
            with st.spinner("Indexing..."):
                added = index_pdfs(existing, chunk_size, chunk_overlap)
            st.success(f"Indexed {added} chunks from {len(existing)} PDF(s).")

    st.subheader("3. Retrieval")
    top_k = st.slider("Chunks to retrieve (top-k)", 1, 10, DEFAULT_TOP_K)
    threshold = st.slider("Minimum similarity", 0.0, 1.0, DEFAULT_SCORE_THRESHOLD, step=0.05)

    st.divider()
    st.metric("Chunks in knowledge base", get_vector_store().count())
    if st.button("Clear knowledge base"):
        get_vector_store().reset()
        st.session_state.pop("messages", None)
        st.rerun()

#  Main page 
st.title("RAG LangChain")
st.caption("Ask questions about your PDFs. Answers are grounded in the retrieved text, with sources shown.")

if get_vector_store().count() == 0:
    st.info("Upload PDFs in the sidebar and click **Process uploaded PDFs** to get started.")

if "messages" not in st.session_state:
    st.session_state.messages = []


def show_sources(sources):
    with st.expander(f"Sources ({len(sources)})"):
        for s in sources:
            meta = s["metadata"]
            name = os.path.basename(str(meta.get("source", "unknown")))
            page = meta.get("page")
            page_text = f", page {int(page) + 1}" if page is not None and str(page).isdigit() else ""
            st.markdown(f"**{name}{page_text}** | similarity {s['score']:.2f}")
            st.caption(s["document"])


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            show_sources(message["sources"])

question = st.chat_input("Ask a question about your documents")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            llm = build_llm(provider, model, api_key)
            with st.spinner("Searching documents and thinking..."):
                retriever = RAGRetriever(get_embedding_manager(), get_vector_store())
                sources = retriever.retrieve(question, top_k=top_k, score_threshold=threshold)
                answer = generate_answer(question, sources, llm)
            st.markdown(answer)
            if sources:
                show_sources(sources)
            st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})
        except Exception as error:  # show friendly message instead of a crash
            st.error(f"Something went wrong: {error}")
