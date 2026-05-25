"""
LangMem MemoryStore — central access point for semantic memory.

Wraps any BaseStorage backend and exposes a clean CRUD + search API
that agents use to read and write long-term memories.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Callable, Optional

from langmem.schemas import Memory, MemoryNamespace, MemorySearchResult
from langmem.storage.in_memory import InMemoryStorage
from langmem.storage.base import BaseStorage


class MemoryStore:
    """
    Persistent memory store with semantic search.

    Example::

        store = MemoryStore(embedder=my_embed_fn)
        store.put("Alice loves hiking", namespace=MemoryNamespace(user_id="alice"))
        results = store.search("outdoor activities", namespace=MemoryNamespace(user_id="alice"))
    """

    def __init__(
        self,
        storage: Optional[BaseStorage] = None,
        embedder: Optional[Callable[[str], list[float]]] = None,
    ) -> None:
        self._storage = storage or InMemoryStorage()
        self._embedder = embedder  # if None, search is text-only

    # ------------------------------------------------------------------
    # Write operations
    # ------------------------------------------------------------------

    def put(
        self,
        content: str,
        *,
        namespace: Optional[MemoryNamespace] = None,
        memory_id: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
        importance: float = 0.5,
    ) -> Memory:
        """Store a new memory (or overwrite if memory_id already exists)."""
        memory = Memory(
            id=memory_id or str(uuid.uuid4()),
            content=content,
            namespace=namespace or MemoryNamespace(),
            metadata=metadata or {},
            importance=importance,
        )
        vector = self._embed(content)
        if isinstance(self._storage, InMemoryStorage):
            self._storage.put(memory, vector)
        else:
            self._storage.put(memory)
        return memory

    def update(
        self,
        memory_id: str,
        content: str,
        metadata: Optional[dict[str, Any]] = None,
    ) -> Optional[Memory]:
        """Update the content of an existing memory."""
        existing = self._storage.get(memory_id)
        if not existing:
            return None
        existing.content = content
        existing.last_accessed = datetime.utcnow()
        if metadata:
            existing.metadata.update(metadata)
        vector = self._embed(content)
        if isinstance(self._storage, InMemoryStorage):
            self._storage.put(existing, vector)
        else:
            self._storage.put(existing)
        return existing

    def delete(self, memory_id: str) -> bool:
        """Delete a memory by ID."""
        return self._storage.delete(memory_id)

    def clear(self, namespace: Optional[MemoryNamespace] = None) -> int:
        """Delete all memories (optionally scoped to a namespace)."""
        return self._storage.clear(namespace)

    # ------------------------------------------------------------------
    # Read operations
    # ------------------------------------------------------------------

    def get(self, memory_id: str) -> Optional[Memory]:
        """Retrieve a single memory by ID."""
        mem = self._storage.get(memory_id)
        if mem:
            mem.access_count += 1
            mem.last_accessed = datetime.utcnow()
        return mem

    def list(
        self,
        namespace: Optional[MemoryNamespace] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[Memory]:
        """List memories, newest first."""
        return self._storage.list(namespace=namespace, limit=limit, offset=offset)

    def search(
        self,
        query: str,
        *,
        namespace: Optional[MemoryNamespace] = None,
        limit: int = 10,
        min_score: float = 0.0,
    ) -> MemorySearchResult:
        """Semantic search — returns memories ranked by similarity to query."""
        if self._embedder is None:
            # Fallback: keyword substring match
            all_mems = self._storage.list(namespace=namespace, limit=10_000)
            q = query.lower()
            matched = [m for m in all_mems if q in m.content.lower()][:limit]
            scores = [1.0] * len(matched)
            return MemorySearchResult(memories=matched, scores=scores, query=query)

        vector = self._embed(query)
        pairs = self._storage.search_by_vector(vector, namespace=namespace, limit=limit)
        memories, scores = [], []
        for mem, score in pairs:
            if score >= min_score:
                mem.access_count += 1
                mem.last_accessed = datetime.utcnow()
                memories.append(mem)
                scores.append(score)
        return MemorySearchResult(memories=memories, scores=scores, query=query)

    def count(self, namespace: Optional[MemoryNamespace] = None) -> int:
        return self._storage.count(namespace)

    # ------------------------------------------------------------------
    # Context injection helpers
    # ------------------------------------------------------------------

    def as_context(
        self,
        query: str,
        *,
        namespace: Optional[MemoryNamespace] = None,
        limit: int = 5,
        header: str = "Relevant memories:",
    ) -> str:
        """
        Build a formatted memory block ready to inject into a system prompt.

        Example output::

            Relevant memories:
            - User prefers Python over JavaScript
            - User is building a FastAPI app
        """
        result = self.search(query, namespace=namespace, limit=limit)
        if not result.memories:
            return ""
        lines = [header]
        for mem in result.memories:
            lines.append(f"- {mem.content}")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _embed(self, text: str) -> Optional[list[float]]:
        if self._embedder is None:
            return None
        return self._embedder(text)
