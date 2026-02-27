"""Vector store manager with ChromaDB primary backend and in-memory fallback."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    import chromadb
except Exception:  # pragma: no cover
    chromadb = None


class ChromaManager:
    def __init__(self, persist_directory: str | Path = "data/chroma", collection_name: str = "multimodal_rag") -> None:
        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        self._memory: Dict[str, Dict[str, Any]] = {}
        self._chroma = None
        if chromadb is not None:
            client = chromadb.PersistentClient(path=str(self.persist_directory))
            self._chroma = client.get_or_create_collection(collection_name)

    def upsert(self, ids: List[str], embeddings: List[List[float]], metadatas: List[Dict[str, Any]], documents: List[str]) -> None:
        if self._chroma is not None:
            self._chroma.upsert(ids=ids, embeddings=embeddings, metadatas=metadatas, documents=documents)
            return
        for i, item_id in enumerate(ids):
            self._memory[item_id] = {"embedding": embeddings[i], "metadata": metadatas[i], "document": documents[i]}

    def exists(self, item_id: str) -> bool:
        if self._chroma is not None:
            return len(self._chroma.get(ids=[item_id], include=[]).get("ids", [])) > 0
        return item_id in self._memory

    @staticmethod
    def _cosine(a: List[float], b: List[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        an = math.sqrt(sum(x * x for x in a))
        bn = math.sqrt(sum(y * y for y in b))
        if an == 0 or bn == 0:
            return 0.0
        return dot / (an * bn)

    def query(self, embedding: List[float], top_k: int = 5, where: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        if self._chroma is not None:
            return self._chroma.query(query_embeddings=[embedding], n_results=top_k, where=where, include=["metadatas", "documents", "distances"])
        rows = []
        for item_id, item in self._memory.items():
            if where and any(item["metadata"].get(k) != v for k, v in where.items()):
                continue
            sim = self._cosine(embedding, item["embedding"])
            rows.append((item_id, item, 1 - sim))
        rows.sort(key=lambda x: x[2])
        rows = rows[:top_k]
        return {
            "ids": [[r[0] for r in rows]],
            "metadatas": [[r[1]["metadata"] for r in rows]],
            "documents": [[r[1]["document"] for r in rows]],
            "distances": [[r[2] for r in rows]],
        }

    @staticmethod
    def normalize_query_results(raw: Dict[str, Any]) -> List[Dict[str, Any]]:
        ids = raw.get("ids", [[]])[0]
        metas = raw.get("metadatas", [[]])[0]
        docs = raw.get("documents", [[]])[0]
        distances = raw.get("distances", [[]])[0]
        out: List[Dict[str, Any]] = []
        for item_id, meta, doc, dist in zip(ids, metas, docs, distances):
            score = 1 / (1 + dist)
            if meta and isinstance(meta.get("bbox"), str):
                try:
                    meta["bbox"] = json.loads(meta["bbox"])
                except json.JSONDecodeError:
                    pass
            out.append({"id": item_id, "score": score, "metadata": meta or {}, "document": doc})
        return out
