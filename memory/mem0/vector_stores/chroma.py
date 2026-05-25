"""ChromaDB vector store backend."""

from __future__ import annotations

from typing import Any, Optional, TYPE_CHECKING

from mem0.vector_stores.base import BaseVectorStore

if TYPE_CHECKING:
    from mem0.config import VectorStoreConfig
    from mem0.embeddings.base import BaseEmbedder


class ChromaVectorStore(BaseVectorStore):
    def __init__(self, config: "VectorStoreConfig", embedder: "BaseEmbedder") -> None:
        try:
            import chromadb
        except ImportError as e:
            raise ImportError("pip install chromadb") from e

        self._embedder = embedder

        if config.path:
            client = chromadb.PersistentClient(path=config.path)
        else:
            client = chromadb.EphemeralClient()

        self._col = client.get_or_create_collection(
            name=config.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def insert(
        self,
        vectors: list[list[float]],
        payloads: list[dict[str, Any]],
        ids: list[str],
    ) -> None:
        documents = [p.get("data", "") for p in payloads]
        self._col.add(embeddings=vectors, documents=documents, metadatas=payloads, ids=ids)

    def search(
        self,
        query_vector: list[float],
        limit: int = 10,
        filters: Optional[dict[str, Any]] = None,
    ) -> list[dict[str, Any]]:
        where = {k: {"$eq": v} for k, v in filters.items()} if filters else None
        res = self._col.query(
            query_embeddings=[query_vector],
            n_results=min(limit, self._col.count() or 1),
            where=where,
            include=["metadatas", "distances", "documents"],
        )
        results = []
        for i, vid in enumerate(res["ids"][0]):
            results.append({
                "id": vid,
                "payload": res["metadatas"][0][i],
                "score": 1.0 - res["distances"][0][i],
            })
        return results

    def update(self, vector_id: str, vector: list[float], payload: dict[str, Any]) -> None:
        self._col.update(
            ids=[vector_id],
            embeddings=[vector],
            documents=[payload.get("data", "")],
            metadatas=[payload],
        )

    def delete(self, vector_id: str) -> None:
        self._col.delete(ids=[vector_id])

    def get(self, vector_id: str) -> Optional[dict[str, Any]]:
        res = self._col.get(ids=[vector_id], include=["metadatas"])
        if not res["ids"]:
            return None
        return {"id": vector_id, "payload": res["metadatas"][0], "score": 1.0}

    def list(
        self,
        filters: Optional[dict[str, Any]] = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        where = {k: {"$eq": v} for k, v in filters.items()} if filters else None
        res = self._col.get(where=where, limit=limit, include=["metadatas"])
        return [
            {"id": vid, "payload": meta, "score": 1.0}
            for vid, meta in zip(res["ids"], res["metadatas"])
        ]

    def delete_collection(self) -> None:
        self._col.delete(where={})
