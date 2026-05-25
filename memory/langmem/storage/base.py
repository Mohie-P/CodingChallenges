"""Abstract storage backend for LangMem."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Optional

from langmem.schemas import Memory, MemoryNamespace


class BaseStorage(ABC):

    @abstractmethod
    def put(self, memory: Memory) -> None:
        """Store or overwrite a memory."""

    @abstractmethod
    def get(self, memory_id: str) -> Optional[Memory]:
        """Retrieve by ID."""

    @abstractmethod
    def delete(self, memory_id: str) -> bool:
        """Delete a memory. Returns True if it existed."""

    @abstractmethod
    def list(
        self,
        namespace: Optional[MemoryNamespace] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[Memory]:
        """List memories, optionally scoped to a namespace."""

    @abstractmethod
    def search_by_vector(
        self,
        vector: list[float],
        namespace: Optional[MemoryNamespace] = None,
        limit: int = 10,
    ) -> list[tuple[Memory, float]]:
        """Return (memory, score) pairs sorted by descending similarity."""

    @abstractmethod
    def count(self, namespace: Optional[MemoryNamespace] = None) -> int:
        """Count stored memories."""

    @abstractmethod
    def clear(self, namespace: Optional[MemoryNamespace] = None) -> int:
        """Delete all memories (optionally scoped). Returns count."""
