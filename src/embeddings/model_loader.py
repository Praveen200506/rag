"""Embedding model loader with CLIP + deterministic fallback."""

from __future__ import annotations

import hashlib
import logging
import math
from functools import lru_cache
from pathlib import Path
from typing import Iterable, List

LOGGER = logging.getLogger(__name__)

try:
    from sentence_transformers import SentenceTransformer
except Exception:  # pragma: no cover
    SentenceTransformer = None


class EmbeddingModel:
    def __init__(self, model_name: str = "clip-ViT-B-32", dim: int = 512) -> None:
        self.model_name = model_name
        self.dim = dim
        self._model = self._load_model(model_name)

    @staticmethod
    @lru_cache(maxsize=2)
    def _load_model(model_name: str):
        if SentenceTransformer is None:
            return None
        try:
            return SentenceTransformer(model_name)
        except Exception:
            return None

    def _normalize(self, vector: List[float]) -> List[float]:
        norm = math.sqrt(sum(v * v for v in vector))
        if norm == 0:
            return vector
        return [v / norm for v in vector]

    def _hash_embed(self, content: str) -> List[float]:
        vector = [0.0] * self.dim
        for token in content.lower().split():
            idx = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16) % self.dim
            vector[idx] += 1.0
        return self._normalize(vector)

    def embed_text(self, text: str) -> List[float]:
        if self._model is None:
            return self._hash_embed(text)
        return list(self._model.encode([text], normalize_embeddings=True)[0])

    def embed_image(self, image_path: str | Path) -> List[float]:
        if self._model is None:
            return self._hash_embed(str(image_path))
        return list(self._model.encode([str(image_path)], normalize_embeddings=True)[0])

    def embed_table(self, table_text_summary: str) -> List[float]:
        return self.embed_text(table_text_summary)

    def embed_many_text(self, texts: Iterable[str]) -> List[List[float]]:
        values = list(texts)
        if self._model is None:
            return [self._hash_embed(item) for item in values]
        return [list(x) for x in self._model.encode(values, normalize_embeddings=True)]
