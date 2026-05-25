"""Qdrant vector store backend."""

from __future__ import annotations

from typing import Any, Optional, TYPE_CHECKING

from mem0.vector_stores.base import BaseVectorStore

if TYPE_CHECKING:
    from mem0.config import VectorStoreConfig
    from mem0.embeddings.base import BaseEmbedder


class QdrantVectorStore(BaseVectorStore):
    def __init__(self, config: "VectorStoreConfig", embedder: "BaseEmbedder") -> None:
        try:
            from qdrant_client import QdrantClient
            from qdrant_client.models import Distance, VectorParams
        except ImportError as e:
            raise ImportError("pip install qdrant-client") from e

        self._embedder = embedder
        self._collection = config.collection_name
        self._dims = config.dims

        if config.url:
            self._client = QdrantClient(url=config.url, api_key=config.api_key)
        else:
            self._client = QdrantClient(":memory:")

        # Create collection if it does not exist
        existing = [c.name for c in self._client.get_collections().collections]
        if self._collection not in existing:
            self._client.create_collection(
                collection_name=self._collection,
                vectors_config=VectorParams(size=self._dims, distance=Distance.COSINE),
            )

    def insert(
        self,
        vectors: list[list[float]],
        payloads: list[dict[str, Any]],
        ids: list[str],
    ) -> None:
        from qdrant_client.models import PointStruct
        points = [
            PointStruct(id=vid, vector=vec, payload=payload)
            for vid, vec, payload in zip(ids, vectors, payloads)
        ]
        self._client.upsert(collection_name=self._collection, points=points)

    def search(
        self,
        query_vector: list[float],
        limit: int = 10,
        filters: Optional[dict[str, Any]] = None,
    ) -> list[dict[str, Any]]:
        from qdrant_client.models import Filter, FieldCondition, MatchValue

        qdrant_filter = None
        if filters:
            conditions = [
                FieldCondition(key=k, match=MatchValue(value=v))
                for k, v in filters.items()
            ]
            qdrant_filter = Filter(must=conditions)

        hits = self._client.search(
            collection_name=self._collection,
            query_vector=query_vector,
            limit=limit,
            query_filter=qdrant_filter,
            with_payload=True,
        )
        return [{"id": str(h.id), "payload": h.payload, "score": h.score} for h in hits]

    def update(self, vector_id: str, vector: list[float], payload: dict[str, Any]) -> None:
        from qdrant_client.models import PointStruct
        self._client.upsert(
            collection_name=self._collection,
            points=[PointStruct(id=vector_id, vector=vector, payload=payload)],
        )

    def delete(self, vector_id: str) -> None:
        from qdrant_client.models import PointIdsList
        self._client.delete(
            collection_name=self._collection,
            points_selector=PointIdsList(points=[vector_id]),
        )

    def get(self, vector_id: str) -> Optional[dict[str, Any]]:
        results = self._client.retrieve(
            collection_name=self._collection,
            ids=[vector_id],
            with_payload=True,
        )
        if not results:
            return None
        r = results[0]
        return {"id": str(r.id), "payload": r.payload, "score": 1.0}

    def list(
        self,
        filters: Optional[dict[str, Any]] = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        from qdrant_client.models import Filter, FieldCondition, MatchValue

        qdrant_filter = None
        if filters:
            conditions = [
                FieldCondition(key=k, match=MatchValue(value=v))
                for k, v in filters.items()
            ]
            qdrant_filter = Filter(must=conditions)

        records, _ = self._client.scroll(
            collection_name=self._collection,
            scroll_filter=qdrant_filter,
            limit=limit,
            with_payload=True,
        )
        return [{"id": str(r.id), "payload": r.payload, "score": 1.0} for r in records]

    def delete_collection(self) -> None:
        self._client.delete_collection(self._collection)
