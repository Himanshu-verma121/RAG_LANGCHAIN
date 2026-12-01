import hashlib
from pathlib import Path
from typing import Any, Dict, List

import chromadb
import numpy as np
from langchain_core.documents import Document

from config import COLLECTION_NAME, VECTOR_DIR


def _clean_metadata(metadata: Dict[str, Any]) -> Dict[str, Any]:
    
    clean: Dict[str, Any] = {}
    for key, value in metadata.items():
        if value is None:
            continue
        clean[key] = value if isinstance(value, (str, int, float, bool)) else str(value)
    return clean


class VectorStoreManager:
    def __init__(self, persist_directory: Path = VECTOR_DIR, collection_name: str = COLLECTION_NAME):
        self.persist_directory = Path(persist_directory)
        self.collection_name = collection_name
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(self.persist_directory))
        self.collection = self._get_collection()

    def _get_collection(self):
        return self.client.get_or_create_collection(
            name=self.collection_name, metadata={"hnsw:space": "cosine"}
        )

    def count(self) -> int:
        return self.collection.count()

    def add_documents(self, documents: List[Document], embeddings: np.ndarray) -> int:
        if len(documents) != len(embeddings):
            raise ValueError("Number of documents and embeddings must match.")
        ids, metadatas, texts = [], [], []
        for doc in documents:
            source = str(doc.metadata.get("source", ""))
            page = str(doc.metadata.get("page", ""))
            
            raw = f"{source}|{page}|{doc.page_content}"
            ids.append(hashlib.sha1(raw.encode("utf-8")).hexdigest())
            metadatas.append(_clean_metadata(doc.metadata))
            texts.append(doc.page_content)
        self.collection.upsert(
            ids=ids,
            documents=texts,
            metadatas=metadatas,
            embeddings=[np.asarray(e).tolist() for e in embeddings],
        )
        return len(ids)

    def query(self, query_embedding: np.ndarray, top_k: int = 3) -> Dict[str, Any]:
        total = self.count()
        if total == 0:
            return {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]}
        return self.collection.query(
            query_embeddings=[np.asarray(query_embedding).tolist()],
            n_results=min(top_k, total),
        )

    def list_sources(self) -> List[str]:
        if self.count() == 0:
            return []
        metadatas = self.collection.get(include=["metadatas"])["metadatas"] or []
        return sorted({Path(str(m.get("source", ""))).name for m in metadatas if m.get("source")})

    def reset(self) -> None:
        """Delete everything and start with an empty collection."""
        self.client.delete_collection(self.collection_name)
        self.collection = self._get_collection()