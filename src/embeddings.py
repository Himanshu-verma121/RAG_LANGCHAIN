from typing import List

import numpy as np

from config import EMBEDDING_MODEL


class EmbeddingManager:
    def __init__(self, model_name: str = EMBEDDING_MODEL):
        # Imported here so the app starts fast and tests can run without torch.
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def encode(self, texts: List[str], show_progress_bar: bool = False) -> np.ndarray:
        """Return one normalized vector per text (shape: [len(texts), dim])."""
        return self.model.encode(
            texts,
            show_progress_bar=show_progress_bar,
            normalize_embeddings=True,  # makes cosine similarity = dot product
        )
