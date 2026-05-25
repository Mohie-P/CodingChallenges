"""
Mem0 core Memory class.

Provides add / search / get / update / delete / reset operations backed by
a vector store and an LLM for automatic fact extraction.
"""

from __future__ import annotations

import asyncio
import uuid
from datetime import datetime
from typing import Any, Optional, Union

from mem0.config import MemoryConfig
from mem0.embeddings import get_embedder
from mem0.llms import get_llm
from mem0.schemas import MemoryItem, MemoryType, MemoryUpdateResult, SearchResult
from mem0.utils.extraction import FactExtractor
from mem0.utils.history import MemoryHistory
from mem0.vector_stores import get_vector_store


class Memory:
    """
    Persistent memory store for AI applications.

    Usage::

        mem = Memory()
        mem.add("I love hiking in the mountains", user_id="alice")
        results = mem.search("outdoor activities", user_id="alice")
    """

    def __init__(self, config: Optional[MemoryConfig] = None) -> None:
        self.config = config or MemoryConfig()
        self._llm = get_llm(self.config.llm)
        self._embedder = get_embedder(self.config.embedder)
        self._store = get_vector_store(self.config.vector_store, self._embedder)
        self._extractor = FactExtractor(self._llm, self.config.max_facts_per_turn)
        self._history = MemoryHistory()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add(
        self,
        messages: Union[str, list[dict[str, str]]],
        *,
        user_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        run_id: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
        filters: Optional[dict[str, Any]] = None,
        infer: bool = True,
    ) -> MemoryUpdateResult:
        """
        Add messages to memory.

        If *infer* is True, runs the LLM extraction pipeline to extract
        discrete facts. Otherwise stores the raw text directly.
        """
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]

        result = MemoryUpdateResult()

        if infer:
            facts = self._extractor.extract(messages)
            if not facts:
                return result

            # Fetch existing memories for deduplication decision
            query_text = " ".join(f.get("memory", "") for f in facts)
            existing = self._fetch_related(query_text, user_id=user_id, agent_id=agent_id, limit=20)

            decisions = self._extractor.decide_updates(facts, existing)

            for decision in decisions:
                action = decision.get("action", "NONE").upper()
                mem_text = decision.get("memory", "")
                mem_type = MemoryType(decision.get("memory_type", "semantic"))
                existing_id = decision.get("existing_id")

                if action == "ADD":
                    item = self._add_single(mem_text, mem_type, user_id, agent_id, run_id, metadata or {})
                    result.added.append(item)

                elif action == "UPDATE" and existing_id:
                    item = self._update_single(existing_id, mem_text, mem_type, metadata or {})
                    if item:
                        result.updated.append(item)

                # NONE → skip
        else:
            # Store raw messages verbatim
            for msg in messages:
                if msg["role"] in ("user", "assistant"):
                    item = self._add_single(
                        msg["content"],
                        MemoryType.EPISODIC,
                        user_id, agent_id, run_id, metadata or {},
                    )
                    result.added.append(item)

        return result

    def search(
        self,
        query: str,
        *,
        user_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        run_id: Optional[str] = None,
        limit: int = 10,
        filters: Optional[dict[str, Any]] = None,
    ) -> SearchResult:
        """Semantic search over stored memories."""
        vector = self._embedder.embed(query)
        combined_filters = self._build_filters(user_id, agent_id, run_id, filters)

        hits = self._store.search(vector, limit=limit, filters=combined_filters or None)
        items = [self._hit_to_item(h) for h in hits]
        return SearchResult(results=items, total=len(items), query=query)

    def get(self, memory_id: str) -> Optional[MemoryItem]:
        """Retrieve a single memory by ID."""
        hit = self._store.get(memory_id)
        return self._hit_to_item(hit) if hit else None

    def get_all(
        self,
        *,
        user_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        run_id: Optional[str] = None,
        limit: int = 100,
    ) -> list[MemoryItem]:
        """Return all memories, optionally scoped to a user / agent / run."""
        filters = self._build_filters(user_id, agent_id, run_id, None)
        hits = self._store.list(filters=filters or None, limit=limit)
        return [self._hit_to_item(h) for h in hits]

    def update(self, memory_id: str, data: str) -> Optional[MemoryItem]:
        """Update the text of an existing memory."""
        existing = self._store.get(memory_id)
        if not existing:
            return None
        return self._update_single(memory_id, data, None, {})

    def delete(self, memory_id: str) -> bool:
        """Delete a single memory by ID."""
        existing = self._store.get(memory_id)
        if not existing:
            return False
        old_text = existing["payload"].get("data", "")
        self._store.delete(memory_id)
        self._history.record(memory_id, "DELETE", old_memory=old_text)
        return True

    def delete_all(
        self,
        *,
        user_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        run_id: Optional[str] = None,
    ) -> int:
        """Delete all memories matching the given scope. Returns count deleted."""
        filters = self._build_filters(user_id, agent_id, run_id, None)
        hits = self._store.list(filters=filters or None, limit=10_000)
        for h in hits:
            self._store.delete(h["id"])
            self._history.record(h["id"], "DELETE", old_memory=h["payload"].get("data", ""))
        return len(hits)

    def reset(self) -> None:
        """Wipe the entire memory store."""
        self._store.delete_collection()
        self._history.reset()

    def history(self, memory_id: str) -> list[dict[str, Any]]:
        """Return the change history for a specific memory."""
        return [e.to_dict() for e in self._history.get(memory_id)]

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _add_single(
        self,
        text: str,
        mem_type: MemoryType,
        user_id: Optional[str],
        agent_id: Optional[str],
        run_id: Optional[str],
        metadata: dict[str, Any],
    ) -> MemoryItem:
        memory_id = str(uuid.uuid4())
        now = datetime.utcnow().isoformat()
        payload: dict[str, Any] = {
            "data": text,
            "memory_type": mem_type.value,
            "created_at": now,
            "updated_at": now,
            **metadata,
        }
        if user_id:
            payload["user_id"] = user_id
        if agent_id:
            payload["agent_id"] = agent_id
        if run_id:
            payload["run_id"] = run_id

        vector = self._embedder.embed(text)
        self._store.insert([vector], [payload], [memory_id])
        self._history.record(memory_id, "ADD", new_memory=text, user_id=user_id)

        return MemoryItem(
            id=memory_id,
            memory=text,
            user_id=user_id,
            agent_id=agent_id,
            run_id=run_id,
            metadata=metadata,
            memory_type=mem_type,
        )

    def _update_single(
        self,
        memory_id: str,
        text: str,
        mem_type: Optional[MemoryType],
        metadata: dict[str, Any],
    ) -> Optional[MemoryItem]:
        existing = self._store.get(memory_id)
        if not existing:
            return None

        old_text = existing["payload"].get("data", "")
        payload = {**existing["payload"]}
        payload["data"] = text
        payload["updated_at"] = datetime.utcnow().isoformat()
        if mem_type:
            payload["memory_type"] = mem_type.value
        payload.update(metadata)

        vector = self._embedder.embed(text)
        self._store.update(memory_id, vector, payload)
        self._history.record(memory_id, "UPDATE", old_memory=old_text, new_memory=text)

        return MemoryItem(
            id=memory_id,
            memory=text,
            user_id=payload.get("user_id"),
            agent_id=payload.get("agent_id"),
            run_id=payload.get("run_id"),
            metadata={k: v for k, v in payload.items() if k not in ("data", "memory_type", "created_at", "updated_at", "user_id", "agent_id", "run_id")},
            memory_type=MemoryType(payload.get("memory_type", "semantic")),
        )

    def _fetch_related(
        self,
        query: str,
        user_id: Optional[str],
        agent_id: Optional[str],
        limit: int,
    ) -> list[MemoryItem]:
        vector = self._embedder.embed(query)
        filters = self._build_filters(user_id, agent_id, None, None)
        hits = self._store.search(vector, limit=limit, filters=filters or None)
        return [self._hit_to_item(h) for h in hits]

    @staticmethod
    def _build_filters(
        user_id: Optional[str],
        agent_id: Optional[str],
        run_id: Optional[str],
        extra: Optional[dict[str, Any]],
    ) -> dict[str, Any]:
        f: dict[str, Any] = {}
        if user_id:
            f["user_id"] = user_id
        if agent_id:
            f["agent_id"] = agent_id
        if run_id:
            f["run_id"] = run_id
        if extra:
            f.update(extra)
        return f

    @staticmethod
    def _hit_to_item(hit: dict[str, Any]) -> MemoryItem:
        payload = hit["payload"]
        return MemoryItem(
            id=hit["id"],
            memory=payload.get("data", ""),
            user_id=payload.get("user_id"),
            agent_id=payload.get("agent_id"),
            run_id=payload.get("run_id"),
            metadata={k: v for k, v in payload.items() if k not in ("data", "memory_type", "created_at", "updated_at", "user_id", "agent_id", "run_id")},
            memory_type=MemoryType(payload.get("memory_type", "semantic")),
            score=hit.get("score", 0.0),
        )


class AsyncMemory:
    """Async wrapper around Memory using a thread-pool executor."""

    def __init__(self, config: Optional[MemoryConfig] = None) -> None:
        self._mem = Memory(config)

    async def add(self, *args, **kwargs) -> MemoryUpdateResult:
        return await asyncio.to_thread(self._mem.add, *args, **kwargs)

    async def search(self, *args, **kwargs) -> SearchResult:
        return await asyncio.to_thread(self._mem.search, *args, **kwargs)

    async def get(self, memory_id: str) -> Optional[MemoryItem]:
        return await asyncio.to_thread(self._mem.get, memory_id)

    async def get_all(self, **kwargs) -> list[MemoryItem]:
        return await asyncio.to_thread(self._mem.get_all, **kwargs)

    async def update(self, memory_id: str, data: str) -> Optional[MemoryItem]:
        return await asyncio.to_thread(self._mem.update, memory_id, data)

    async def delete(self, memory_id: str) -> bool:
        return await asyncio.to_thread(self._mem.delete, memory_id)

    async def delete_all(self, **kwargs) -> int:
        return await asyncio.to_thread(self._mem.delete_all, **kwargs)

    async def reset(self) -> None:
        return await asyncio.to_thread(self._mem.reset)

    async def history(self, memory_id: str) -> list[dict[str, Any]]:
        return await asyncio.to_thread(self._mem.history, memory_id)
