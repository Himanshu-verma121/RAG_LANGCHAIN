import html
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

st.set_page_config(page_title="Chat with your documents", page_icon=":books:", layout="wide")


STYLE = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stMarkdown, button, input, textarea { font-family: 'Inter', sans-serif; }
.stApp { background: #F5F7FB; }
#MainMenu, footer { visibility: hidden; }
.block-container { padding-top: 4rem; max-width: 1000px; }

section[data-testid="stSidebar"] { background: #FFFFFF; border-right: 1px solid #E6EAF2; }
section[data-testid="stSidebar"] h2 { font-size: 1.15rem; font-weight: 700; color: #14284B; }

.hero { background: linear-gradient(135deg, #1F4E9A 0%, #3B7DDD 100%); color: #fff;
        padding: 30px 34px; border-radius: 22px; margin-bottom: 24px;
        box-shadow: 0 12px 32px rgba(31, 78, 154, .20); }
.hero h1 { color: #fff; font-size: 2.1rem; font-weight: 700; margin: 0 0 8px 0; padding: 0; letter-spacing: -.5px; }
.hero p { margin: 0; opacity: .93; font-size: 1.03rem; line-height: 1.6; max-width: 640px; }
.hero .badge { display: inline-block; background: rgba(255,255,255,.18); padding: 5px 14px;
               border-radius: 999px; font-size: .8rem; font-weight: 500; margin: 16px 8px 0 0; }

.step-card { background: #fff; border: 1px solid #E6EAF2; border-radius: 18px; padding: 22px;
             box-shadow: 0 2px 10px rgba(20, 40, 90, .05); transition: transform .15s, box-shadow .15s; height: 100%; }
.step-card:hover { transform: translateY(-3px); box-shadow: 0 12px 26px rgba(20, 40, 90, .10); }
.step-num { width: 36px; height: 36px; border-radius: 50%; background: #E8EFFC; color: #1F4E9A;
            display: flex; align-items: center; justify-content: center; font-weight: 700; margin-bottom: 14px; }
.step-card h4 { margin: 0 0 6px 0; font-size: 1.05rem; font-weight: 600; color: #14284B; }
.step-card p { margin: 0; color: #5B6B86; font-size: .93rem; line-height: 1.55; }

.doc-chip { display: flex; align-items: center; gap: 10px; background: #F1F5FD; border: 1px solid #DCE5F7;
            color: #1F3C73; padding: 8px 12px; border-radius: 12px; margin-bottom: 8px;
            font-size: .86rem; word-break: break-all; }
.doc-dot { width: 8px; height: 8px; border-radius: 50%; background: #22A06B; flex: none; }
.side-label { font-size: .8rem; font-weight: 600; letter-spacing: .04em; text-transform: uppercase;
              color: #6B7A99; margin: 18px 0 10px 0; }

[data-testid="stChatMessage"] { background: #fff; border: 1px solid #E6EAF2; border-radius: 18px;
                                padding: 14px 18px; margin-bottom: 10px; box-shadow: 0 2px 8px rgba(20, 40, 90, .04); }
[data-testid="stChatInput"] { border-radius: 18px; }

.stButton > button { border-radius: 999px; border: 1px solid #C9D6F0; background: #fff; color: #1F4E9A;
                     font-weight: 500; padding: .5rem 1.1rem; transition: all .15s; }
.stButton > button:hover { background: #1F4E9A; color: #fff; border-color: #1F4E9A; transform: translateY(-1px); }

[data-testid="stFileUploaderDropzone"] { border: 2px dashed #B9C9EA; border-radius: 16px; background: #F8FAFE; }
[data-testid="stExpander"] { border: 1px solid #E6EAF2; border-radius: 14px; background: #fff; }
.suggest-label { font-weight: 600; color: #14284B; margin: 6px 0 10px 0; }
</style>
"""
st.markdown(STYLE, unsafe_allow_html=True)

SUGGESTIONS = [
    "Summarize these documents",
    "What are the key points?",
    "List key names and dates",
]


# ---------- Behind the scenes (created once, reused) ----------
@st.cache_resource(show_spinner="Getting things ready for the first time. This can take a minute...")
def get_embedding_manager() -> EmbeddingManager:
    return EmbeddingManager()


@st.cache_resource(show_spinner=False)
def get_vector_store() -> VectorStoreManager:
    return VectorStoreManager()


def read_documents(pdf_paths, chunk_size: int, chunk_overlap: int) -> int:
    """Read PDFs and make them searchable. Returns how many pieces were stored."""
    documents = []
    for path in pdf_paths:
        documents.extend(load_pdf(path))
    chunks = split_documents(documents, chunk_size, chunk_overlap)
    if not chunks:
        return 0
    embeddings = get_embedding_manager().encode([c.page_content for c in chunks])
    return get_vector_store().add_documents(chunks, embeddings)


def match_label(score: float) -> str:
    if score >= 0.5:
        return "Strong match"
    if score >= 0.35:
        return "Good match"
    return "Possible match"


def friendly_error(error: Exception) -> str:
    text = str(error)
    if "Missing API key" in text:
        return "This app is not fully set up yet (the API key is missing). Please contact the person who runs it."
    if "401" in text or "invalid_api_key" in text.lower() or "authentication" in text.lower():
        return "The API key was not accepted. Please contact the person who runs this app."
    if "429" in text or "rate" in text.lower():
        return "The assistant is busy right now. Please wait a moment and try again."
    return f"Sorry, something went wrong. Please try again. (Details: {text})"


if "processed" not in st.session_state:
    st.session_state.processed = set()
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_question" not in st.session_state:
    st.session_state.pending_question = None


provider = next((p for p in PROVIDERS if get_env_key(p)), "Groq")
model = PROVIDERS[provider]["models"][0]
api_key = get_env_key(provider)
chunk_size = DEFAULT_CHUNK_SIZE
chunk_overlap = DEFAULT_CHUNK_OVERLAP
top_k = DEFAULT_TOP_K
threshold = DEFAULT_SCORE_THRESHOLD

#  Left panel 
with st.sidebar:
    st.header("Your documents")
    uploads = st.file_uploader(
        "Add PDF files here", type="pdf", accept_multiple_files=True,
        help="You can add several files at once. They are read automatically.",
    )

    # New uploads are read automatically.
    new_files = [u for u in (uploads or []) if (u.name, u.size) not in st.session_state.processed]
    if new_files:
        PDF_DIR.mkdir(parents=True, exist_ok=True)
        saved = []
        for upload in new_files:
            target = PDF_DIR / Path(upload.name).name
            target.write_bytes(upload.getbuffer())
            saved.append(target)
        with st.spinner("Reading your documents..."):
            stored = read_documents(saved, chunk_size, chunk_overlap)
        st.session_state.processed.update((u.name, u.size) for u in new_files)
        if not stored:
            st.warning("I could not find any text in that file. Scanned pages (photos of paper) are not supported yet.")

    ready_files = get_vector_store().list_sources()
    if ready_files:
        st.markdown('<div class="side-label">Ready to answer questions about</div>', unsafe_allow_html=True)
        for name in ready_files:
            st.markdown(
                f'<div class="doc-chip"><span class="doc-dot"></span>{html.escape(name)}</div>',
                unsafe_allow_html=True,
            )
        if st.button("Remove all documents"):
            get_vector_store().reset()
            st.session_state.processed = set()
            st.session_state.messages = []
            st.rerun()

#  Main page 
st.markdown(
    """
    <div class="hero">
      <h1>Chat with your documents</h1>
      <p>Add your PDF files, then ask questions in plain English. You get a clear answer
         and can see exactly where in your documents it came from.</p>
      <span class="badge">Works with PDFs</span><span class="badge">Shows its sources</span>
      <span class="badge">No technical skills needed</span>
    </div>
    """,
    unsafe_allow_html=True,
)


def show_sources(sources):
    with st.expander("Where this answer came from"):
        for s in sources:
            meta = s["metadata"]
            name = os.path.basename(str(meta.get("source", "unknown")))
            page = meta.get("page")
            page_text = f", page {int(page) + 1}" if page is not None and str(page).isdigit() else ""
            st.markdown(f"**{name}{page_text}**  ({match_label(s['score'])})")
            st.caption(s["document"])


has_documents = bool(ready_files)

if not api_key:
    st.warning("This app is not fully set up yet: no API key was found. "
               "Add it to the .env file (or Streamlit Secrets) and restart the app.")

if not has_documents:
    c1, c2, c3 = st.columns(3)
    for col, num, title, text in [
        (c1, "1", "Add", "Use the <b>Upload</b> box in the left panel to add one or more PDFs."),
        (c2, "2", "Ask", "Type any question, just like you would ask a person."),
        (c3, "3", "Check", "Open <b>Where this answer came from</b> to see the exact passage."),
    ]:
        col.markdown(
            f'<div class="step-card"><div class="step-num">{num}</div><h4>{title}</h4><p>{text}</p></div>',
            unsafe_allow_html=True,
        )
    st.write("")
    st.info("No documents yet. Start by adding a PDF in the left panel.")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            show_sources(message["sources"])

typed = st.chat_input(
    "Ask anything about your documents..." if has_documents else "Add a document first",
    disabled=not has_documents,
)
question = typed or st.session_state.pending_question
st.session_state.pending_question = None

# Clickable example questions, shown only until the first question is asked.
if has_documents and not st.session_state.messages and not question:
    st.markdown('<div class="suggest-label">Not sure what to ask? Try one of these</div>', unsafe_allow_html=True)
    columns = st.columns(len(SUGGESTIONS))
    for i, (col, suggestion) in enumerate(zip(columns, SUGGESTIONS)):
        if col.button(suggestion, key=f"suggestion_{i}", use_container_width=True):
            st.session_state.pending_question = suggestion
            st.rerun()

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            llm = build_llm(provider, model, api_key)
            with st.spinner("Looking through your documents..."):
                retriever = RAGRetriever(get_embedding_manager(), get_vector_store())
                sources = retriever.retrieve(question, top_k=top_k, score_threshold=threshold)
                answer = generate_answer(question, sources, llm)
            st.markdown(answer)
            if sources:
                show_sources(sources)
            st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})
        except Exception as error:
            st.error(friendly_error(error))