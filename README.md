# RAG LangChain | PDF Question Answering

A Streamlit-based **Retrieval-Augmented Generation (RAG)** application for querying PDF documents using semantic search and LLM-powered responses. The app indexes PDF content in ChromaDB, retrieves relevant passages for each query, and generates context-grounded answers with source excerpts and page references.

## Live Demo

Try the deployed application here:

**[Open RAG LangChain App](https://raglangchain-dmetqp4abuuu4jdqogolqy.streamlit.app/)**

## Features

- PDF upload and text extraction
- Overlapping text chunking for document indexing
- Semantic embeddings using `all-MiniLM-L6-v2`
- Persistent local vector storage with ChromaDB
- Similarity-based retrieval of relevant document chunks
- LLM response generation with Groq or OpenAI
- Source excerpts with document names and page references
- Streamlit chat interface with document management

## Tech Stack

**Python · Streamlit · LangChain · Sentence Transformers · ChromaDB · Groq · OpenAI · PyPDF**

## Architecture

```text
PDFs → Text Extraction → Chunking → Embeddings → ChromaDB
                                                   ↑
User Query → Query Embedding → Similarity Search ──┘
                                  ↓
                      Retrieved Context + Query
                                  ↓
                           Groq / OpenAI
                                  ↓
                      Answer with Source Excerpts
```

## Project Structure

```text
RAG_LANGCHAIN/
├── app.py
├── config.py
├── requirements.txt
├── src/
│   ├── ingestion.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── retriever.py
│   └── generator.py
├── data/
│   ├── pdfs/
│   └── vector_store/
└── notebooks/
    └── RAG_PipeLine.ipynb
```

## Getting Started

```bash
git clone https://github.com/Himanshu-verma121/RAG_LANGCHAIN.git
cd RAG_LANGCHAIN

python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate

pip install -r requirements.txt
```

Add your provider key to a root-level `.env` file:

```env
GROQ_API_KEY=your_groq_api_key
# Or use:
OPENAI_API_KEY=your_openai_api_key
```

Run the application:

```bash
streamlit run app.py
```

## Implementation Details

| Component | Configuration |
| --- | --- |
| Embedding model | `all-MiniLM-L6-v2` |
| Chunk size | 500 characters |
| Chunk overlap | 50 characters |
| Retrieval | Top 3 chunks by cosine similarity |
| Vector collection | `pdf_documents` |

## Notes

- Supports text-based PDFs; scanned PDFs require OCR before indexing.
- ChromaDB and uploaded files are stored locally in `data/`.
- API keys and local document/vector data are excluded from Git.
- Hosted deployments need persistent storage to retain indexed documents.
- The current app does not include authentication or per-user document isolation.

## Repository

[GitHub Repository](https://github.com/Himanshu-verma121/RAG_LANGCHAIN)

## Demo & Screenshots

The live application is available above. Screenshots can be added to `docs/images/` using the filenames below.

| Screen | Screenshot file |
|---|---|
| Pdf Upload | `docs/images/pdf-upload.png` |
| Document Processing | `docs/images/document-processing.png` |
| Chat Answer With Sources | `docs/images/chat-answer-with-sources.png` |
| Retrieved Context | `docs/images/retrieved-context.png` |

> **Screenshot setup:** Create the `docs/images/` folder if it does not exist, add the screenshots using these exact filenames, and then embed them here with Markdown image links. No screenshot image files are currently present in this repository's tracked image assets for this demo section.

