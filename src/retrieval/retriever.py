"""Cross-modal retrieval module."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List

from src.embeddings.model_loader import EmbeddingModel
from src.vector_store.chroma_manager import ChromaManager


class MultimodalRetriever:
    """Retrieves and fuses text/image/table evidence for text queries."""

    def __init__(self, embedding_model: EmbeddingModel, vector_store: ChromaManager) -> None:
        self.embedding_model = embedding_model
        self.vector_store = vector_store

    def _query_modality(self, query_embedding: List[float], modality: str, top_k: int) -> List[Dict[str, Any]]:
        raw = self.vector_store.query(query_embedding, top_k=top_k, where={"content_type": modality})
        return self.vector_store.normalize_query_results(raw)

    @staticmethod
    def _normalize_scores(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not results:
            return []
        max_score = max(item["score"] for item in results) or 1.0
        for item in results:
            item["score"] /= max_score
        return results

    def retrieve(self, query: str, top_k: int = 4) -> Dict[str, Any]:
        """Retrieve and fuse multimodal context for a natural language query."""
        q_emb = self.embedding_model.embed_text(query)
        text_hits = self._normalize_scores(self._query_modality(q_emb, "text", top_k))
        image_hits = self._normalize_scores(self._query_modality(q_emb, "image", top_k))
        table_hits = self._normalize_scores(self._query_modality(q_emb, "table", top_k))

        by_id: Dict[str, Dict[str, Any]] = defaultdict(dict)
        for item in text_hits + image_hits + table_hits:
            by_id[item["id"]] = item

        reranked = sorted(by_id.values(), key=lambda x: x["score"], reverse=True)

        response = {
            "texts": [item for item in reranked if item["metadata"].get("content_type") == "text"],
            "images": [item for item in reranked if item["metadata"].get("content_type") == "image"],
            "tables": [item for item in reranked if item["metadata"].get("content_type") == "table"],
            "sources": [
                {
                    "document_id": item["metadata"].get("document_id"),
                    "page_number": int(item["metadata"].get("page_number", 1)),
                    "content_type": item["metadata"].get("content_type"),
                    "snippet": item["metadata"].get("content") or item.get("document", ""),
                    "score": item["score"],
                }
                for item in reranked
            ],
        }
        return response
