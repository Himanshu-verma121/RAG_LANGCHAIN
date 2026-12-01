# RAG LangChain

A Retrieval-Augmented Generation (RAG) app that answers questions from your PDF documents.
It splits PDFs into chunks, stores their embeddings in ChromaDB, retrieves the most relevant
chunks for each question, and asks an LLM (Groq or OpenAI) to answer using only that context.
A Streamlit interface shows the answer together with its sources.

## How it works

```
PDFs -> split into chunks -> embeddings (all-MiniLM-L6-v2) -> ChromaDB
Question -> embedding -> top-k similar chunks -> LLM (Groq / OpenAI) -> answer + sources
```

## Tech stack

Python, LangChain, Sentence Transformers, ChromaDB, Groq, OpenAI, Streamlit

## Project structure

```
RAG_LANGCHAIN/
├── app.py                 # Streamlit user interface
├── config.py              # Settings (paths, models, defaults)
├── requirements.txt       # Dependencies
├── .env.example           # Template for API keys (copy to .env)
├── .gitignore             # Keeps secrets and local data out of Git
├── .streamlit/config.toml # UI theme and upload limit
├── src/
│   ├── ingestion.py       # Load PDFs and split into chunks
│   ├── embeddings.py      # Sentence Transformers embeddings
│   ├── vector_store.py    # ChromaDB storage and search
│   ├── retriever.py       # Similarity search with score threshold
│   └── generator.py       # Prompt + LLM answer generation
├── data/
│   ├── pdfs/              # Your PDFs (ignored by Git)
│   └── vector_store/      # ChromaDB files (ignored by Git)
└── notebooks/             # Original experiments (add your .ipynb here)
```

## Setup

```bash
# 1. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Add your API keys
copy .env.example .env         # Windows  (use cp on macOS / Linux)
# then open .env and paste your keys

# 4. Run the app
streamlit run app.py
```

## Using the app

1. Choose a provider and model in the sidebar (keys load from `.env`, or paste one).
2. Upload one or more PDFs and click **Process uploaded PDFs**.
3. Ask questions in the chat box. Expand **Sources** to see which pages were used.

## Notes

- Re-uploading the same PDF does not create duplicates.
- Scanned PDFs without selectable text need OCR first.
- Never commit your `.env` file. Rotate any key that was ever shared publicly.
