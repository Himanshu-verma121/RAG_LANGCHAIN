from typing import Any, Dict, List

from src.embeddings import EmbeddingManager
from src.vector_store import VectorStoreManager


class RAGRetriever:
    def __init__(self, embedding_manager: EmbeddingManager, vector_store: VectorStoreManager):
        self.embedding_manager = embedding_manager
        self.vector_store = vector_store

    def retrieve(self, query: str, top_k: int = 3, score_threshold: float = 0.0) -> List[Dict[str, Any]]:
        query_embedding = self.embedding_manager.encode([query])[0]
        results = self.vector_store.query(query_embedding, top_k=top_k)

        retrieved: List[Dict[str, Any]] = []
        for rank, (doc_id, text, meta, distance) in enumerate(
            zip(
                results["ids"][0],
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            ),
            start=1,
        ):
            score = 1 - distance  # cosine similarity (collection uses cosine space)
            if score >= score_threshold:
                retrieved.append(
                    {"id": doc_id, "document": text, "metadata": meta, "score": score, "rank": rank}
                )
        return retrieved
