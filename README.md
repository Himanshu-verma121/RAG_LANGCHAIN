# RAG LangChain — Chat with Your PDFs

A Retrieval-Augmented Generation (RAG) application that lets you upload PDF documents and ask questions about their contents through a Streamlit chat interface. The app retrieves relevant passages from your PDFs and sends those passages to a language model to generate a context-based answer, with source passages and page references shown in the interface.

Repository: [Himanshu-verma121/RAG_LANGCHAIN](https://github.com/Himanshu-verma121/RAG_LANGCHAIN)

## Features

- Upload one or more PDF files through the Streamlit sidebar.
- Extract text from PDFs and split it into overlapping chunks.
- Create semantic embeddings with the Sentence Transformers model `all-MiniLM-L6-v2`.
- Store and search document embeddings in a persistent local ChromaDB collection.
- Retrieve the top matching chunks for a question using cosine similarity.
- Generate answers with either Groq or OpenAI chat models.
- Display source excerpts, PDF filenames, page numbers, and similarity match labels.
- Keep chat messages during the current Streamlit session.
- Remove all indexed documents from the app.

## How the RAG pipeline works

```text
PDF upload
   |
   v
PDF text extraction (PyPDFLoader)
   |
   v
Chunking (500 characters, 50-character overlap)
   |
   v
Embedding (all-MiniLM-L6-v2)
   |
   v
Persistent ChromaDB vector store
   |
User question
   |
   v
Question embedding
   |
   v
Cosine-similarity retrieval (top 3 chunks by default)
   |
   v
Retrieved context + question
   |
   v
Groq or OpenAI chat model
   |
   v
Answer + source excerpts and page references
```

The answer prompt instructs the language model to use the retrieved context and say when the information cannot be found in the documents. This reduces unsupported answers, but generated responses can still be incorrect; check the cited source text.

## Tech stack

| Component | Technology |
| --- | --- |
| Language | Python |
| UI | Streamlit |
| RAG / document handling | LangChain |
| PDF text extraction | PyPDF |
| Text splitting | RecursiveCharacterTextSplitter |
| Embeddings | Sentence Transformers — `all-MiniLM-L6-v2` |
| Vector database | ChromaDB (persistent local collection) |
| LLM providers | Groq and OpenAI |
| Configuration | python-dotenv |

## Project structure

```text
RAG_LANGCHAIN/
├── app.py                   # Streamlit interface and app flow
├── config.py                # Paths, model names, and default settings
├── requirements.txt          # Python dependencies
├── .gitignore               # Excludes secrets and local data
├── .streamlit/
│   └── config.toml          # Streamlit theme and 50 MB upload limit
├── src/
│   ├── __init__.py
│   ├── ingestion.py          # Load PDF pages and split text into chunks
│   ├── embeddings.py         # Sentence Transformers embedding wrapper
│   ├── vector_store.py       # Persistent ChromaDB operations
│   ├── retriever.py          # Query embedding and similarity retrieval
│   └── generator.py           # LLM initialization and answer prompt
├── data/
│   ├── pdfs/                 # Uploaded/local PDFs (ignored by Git)
│   └── vector_store/         # ChromaDB persistence files (ignored by Git)
└── notebooks/
    └── RAG_PipeLine.ipynb    # Original RAG pipeline experiment
```

## Requirements

- Python 3.10 or newer is recommended (the original notebook used Python 3.10).
- A Groq API key or an OpenAI API key.
- Internet access on first run to download the embedding model and to call the selected LLM provider.

## Installation and local setup

### 1. Clone the repository

```bash
git clone https://github.com/Himanshu-verma121/RAG_LANGCHAIN.git
cd RAG_LANGCHAIN
```

### 2. Create a virtual environment

**Windows (PowerShell):**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**Windows (Command Prompt):**

```bat
python -m venv .venv
.venv\Scripts\activate
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure an API key

Create a file named `.env` in the repository root. Add the key for the provider you want to use:

```env
GROQ_API_KEY=your_groq_api_key_here
```

Or use OpenAI:

```env
OPENAI_API_KEY=your_openai_api_key_here
```

You can add both keys. The current app automatically uses Groq when a Groq key is present; otherwise, it uses OpenAI if its key is present. The default Groq model is `openai/gpt-oss-120b`; the default OpenAI model is `gpt-4o-mini`. Available model choices are defined in `config.py`.

**Never commit your `.env` file or API keys.** The repository's `.gitignore` excludes `.env`.

### 5. Start the app

```bash
streamlit run app.py
```

Streamlit will print a local URL (usually `http://localhost:8501`). Open it in your browser.

## How to use

1. Open the app and upload one or more PDF files using **Add PDF files here** in the sidebar.
2. The app reads and indexes newly uploaded files automatically.
3. Ask a question in the chat input.
4. Expand **Where this answer came from** to inspect the retrieved excerpts, filenames, page numbers, and match labels.
5. Use **Remove all documents** in the sidebar to clear the current vector collection and chat.

The app supports text-based PDFs. Scanned PDFs or image-only pages need OCR before they can be searched.

## Configuration

The current default settings are defined in `config.py`:

| Setting | Default |
| --- | --- |
| Embedding model | `all-MiniLM-L6-v2` |
| Chunk size | `500` characters |
| Chunk overlap | `50` characters |
| Retrieved chunks | `3` |
| Chroma collection | `pdf_documents` |
| Groq model | `openai/gpt-oss-120b` |
| OpenAI model | `gpt-4o-mini` |

The Streamlit upload limit is configured as 50 MB in `.streamlit/config.toml`.

## Deployment notes

This repository contains a Streamlit app and can be used as the source for a Streamlit hosting deployment. The application currently reads API keys from environment variables using `python-dotenv` and `os.getenv`. Make sure the hosting environment provides the required environment variable. If using a platform's Streamlit-specific secrets store, update `config.py` to read from that store as well; the current code does not directly read `st.secrets`.

The ChromaDB database and uploaded PDFs are stored in local `data/` folders. These folders are ignored by Git and may be ephemeral on hosted platforms. For persistent deployment, use a persistent disk or external vector database and a suitable storage strategy for uploaded files. The current app does not include user authentication or per-user document isolation, so do not expose it publicly with confidential documents.

## Limitations

- Only PDF files are accepted by the current interface.
- Scanned/image-only PDFs are not processed with OCR.
- Vector storage is local to the running app unless configured with persistent hosting storage.
- Chat history is kept in Streamlit session state and is not saved to a user database.
- The app is a single-user/demo-style application; authentication and multi-user isolation are not implemented.
- LLM output may be inaccurate. Verify important answers against the source document.

## Security

- Keep API keys in `.env` locally or in the deployment environment; do not hard-code or commit them.
- If a key was ever committed or shared, revoke it and create a replacement.
- Do not upload sensitive or confidential PDFs to a public deployment unless appropriate access controls and provider data policies have been reviewed.

## License

No license file is currently included in this repository. Add a `LICENSE` file if you want to specify how others may use, modify, and distribute the project.
