from pathlib import Path
from typing import List

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_pdf(pdf_path: str | Path) -> List[Document]:
    """Load one PDF. Returns one Document per page."""
    return PyPDFLoader(str(pdf_path)).load()


def load_all_pdfs(folder: str | Path) -> List[Document]:
    """Load every PDF inside a folder."""
    documents: List[Document] = []
    for pdf_path in sorted(Path(folder).glob("*.pdf")):
        documents.extend(load_pdf(pdf_path))
    return documents


def split_documents(
    documents: List[Document], chunk_size: int = 500, chunk_overlap: int = 50
) -> List[Document]:
    """Split pages into smaller overlapping chunks, dropping empty ones."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    chunks = splitter.split_documents(documents)
    return [c for c in chunks if c.page_content.strip()]
