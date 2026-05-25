"""Pure-Python in-memory vector store using cosine similarity.

No external dependencies — suitable for prototyping and testing.
"""

from __future__ import annotations

import math
from typing import Any, Optional, TYPE_CHECKING

from mem0.vector_stores.base import BaseVectorStore

if TYPE_CHECKING:
    from mem0.config import VectorStoreConfig
    from mem0.embeddings.base import BaseEmbedder


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(x * x for x in b)) or 1.0
    return dot / (na * nb)


class InMemoryVectorStore(BaseVectorStore):
    def __init__(self, config: "VectorStoreConfig", embedder: "BaseEmbedder") -> None:
        self._store: dict[str, dict[str, Any]] = {}  # id -> {vector, payload}
        self._embedder = embedder

    def insert(
        self,
        vectors: list[list[float]],
        payloads: list[dict[str, Any]],
        ids: list[str],
    ) -> None:
        for vid, vec, payload in zip(ids, vectors, payloads):
            self._store[vid] = {"vector": vec, "payload": payload}

    def search(
        self,
        query_vector: list[float],
        limit: int = 10,
        filters: Optional[dict[str, Any]] = None,
    ) -> list[dict[str, Any]]:
        results = []
        for vid, entry in self._store.items():
            if filters and not self._matches(entry["payload"], filters):
                continue
            score = _cosine(query_vector, entry["vector"])
            results.append({"id": vid, "payload": entry["payload"], "score": score})
        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:limit]

    def update(self, vector_id: str, vector: list[float], payload: dict[str, Any]) -> None:
        self._store[vector_id] = {"vector": vector, "payload": payload}

    def delete(self, vector_id: str) -> None:
        self._store.pop(vector_id, None)

    def get(self, vector_id: str) -> Optional[dict[str, Any]]:
        entry = self._store.get(vector_id)
        if entry is None:
            return None
        return {"id": vector_id, "payload": entry["payload"], "score": 1.0}

    def list(
        self,
        filters: Optional[dict[str, Any]] = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        items = []
        for vid, entry in self._store.items():
            if filters and not self._matches(entry["payload"], filters):
                continue
            items.append({"id": vid, "payload": entry["payload"], "score": 1.0})
            if len(items) >= limit:
                break
        return items

    def delete_collection(self) -> None:
        self._store.clear()

    @staticmethod
    def _matches(payload: dict[str, Any], filters: dict[str, Any]) -> bool:
        for k, v in filters.items():
            if payload.get(k) != v:
                return False
        return True
