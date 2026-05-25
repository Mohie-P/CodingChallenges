"""Pure-Python in-memory storage for LangMem."""

from __future__ import annotations

import math
from typing import Optional

from langmem.schemas import Memory, MemoryNamespace
from langmem.storage.base import BaseStorage


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(x * x for x in b)) or 1.0
    return dot / (na * nb)


class InMemoryStorage(BaseStorage):
    def __init__(self) -> None:
        self._memories: dict[str, Memory] = {}
        self._vectors: dict[str, list[float]] = {}

    def put(self, memory: Memory, vector: Optional[list[float]] = None) -> None:
        self._memories[memory.id] = memory
        if vector is not None:
            self._vectors[memory.id] = vector

    def get(self, memory_id: str) -> Optional[Memory]:
        return self._memories.get(memory_id)

    def delete(self, memory_id: str) -> bool:
        existed = memory_id in self._memories
        self._memories.pop(memory_id, None)
        self._vectors.pop(memory_id, None)
        return existed

    def list(
        self,
        namespace: Optional[MemoryNamespace] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[Memory]:
        items = [m for m in self._memories.values() if self._ns_match(m, namespace)]
        items.sort(key=lambda m: m.created_at, reverse=True)
        return items[offset: offset + limit]

    def search_by_vector(
        self,
        vector: list[float],
        namespace: Optional[MemoryNamespace] = None,
        limit: int = 10,
    ) -> list[tuple[Memory, float]]:
        results = []
        for mid, mem in self._memories.items():
            if namespace and not self._ns_match(mem, namespace):
                continue
            if mid not in self._vectors:
                continue
            score = _cosine(vector, self._vectors[mid])
            results.append((mem, score))
        results.sort(key=lambda x: x[1], reverse=True)
        return results[:limit]

    def count(self, namespace: Optional[MemoryNamespace] = None) -> int:
        return sum(1 for m in self._memories.values() if self._ns_match(m, namespace))

    def clear(self, namespace: Optional[MemoryNamespace] = None) -> int:
        if namespace is None:
            count = len(self._memories)
            self._memories.clear()
            self._vectors.clear()
            return count

        to_del = [mid for mid, m in self._memories.items() if self._ns_match(m, namespace)]
        for mid in to_del:
            del self._memories[mid]
            self._vectors.pop(mid, None)
        return len(to_del)

    @staticmethod
    def _ns_match(memory: Memory, namespace: Optional[MemoryNamespace]) -> bool:
        if namespace is None:
            return True
        ns = memory.namespace
        if namespace.user_id and ns.user_id != namespace.user_id:
            return False
        if namespace.thread_id and ns.thread_id != namespace.thread_id:
            return False
        if namespace.agent_id and ns.agent_id != namespace.agent_id:
            return False
        return True
