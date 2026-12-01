import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv() 

BASE_DIR = Path(__file__).resolve().parent
PDF_DIR = BASE_DIR / "data" / "pdfs"
VECTOR_DIR = BASE_DIR / "data" / "vector_store"

COLLECTION_NAME = "pdf_documents"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

DEFAULT_CHUNK_SIZE = 500
DEFAULT_CHUNK_OVERLAP = 50
DEFAULT_TOP_K = 3
DEFAULT_SCORE_THRESHOLD = 0.0

PROVIDERS = {
    "Groq": {
        "env_key": "GROQ_API_KEY",
        "models": ["openai/gpt-oss-120b", "llama-3.3-70b-versatile", "llama-3.1-8b-instant"],
    },
    "OpenAI": {
        "env_key": "OPENAI_API_KEY",
        "models": ["gpt-4o-mini", "gpt-4o"],
    },
}


def get_env_key(provider: str) -> str:
    return os.getenv(PROVIDERS[provider]["env_key"], "")
