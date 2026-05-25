"""Abstract interface for vector stores."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Optional


class BaseVectorStore(ABC):

    @abstractmethod
    def insert(self, vectors: list[list[float]], payloads: list[dict[str, Any]], ids: list[str]) -> None:
        """Insert vectors with associated metadata."""

    @abstractmethod
    def search(
        self,
        query_vector: list[float],
        limit: int = 10,
        filters: Optional[dict[str, Any]] = None,
    ) -> list[dict[str, Any]]:
        """Return top-k most similar items, each dict has 'id', 'payload', 'score'."""

    @abstractmethod
    def update(self, vector_id: str, vector: list[float], payload: dict[str, Any]) -> None:
        """Replace the vector and payload for an existing id."""

    @abstractmethod
    def delete(self, vector_id: str) -> None:
        """Remove a vector by id."""

    @abstractmethod
    def get(self, vector_id: str) -> Optional[dict[str, Any]]:
        """Retrieve a single item by id."""

    @abstractmethod
    def list(self, filters: Optional[dict[str, Any]] = None, limit: int = 100) -> list[dict[str, Any]]:
        """List stored items, optionally filtered by payload fields."""

    @abstractmethod
    def delete_collection(self) -> None:
        """Drop the entire collection."""

    def list_cols(self) -> list[str]:
        return []

    def create_col(self, name: str, **kwargs) -> None:
        pass
