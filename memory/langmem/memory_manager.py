"""
LangMem MemoryManager — high-level orchestrator for agent memory workflows.

Bridges the gap between raw conversation turns and the MemoryStore:
  - Decides what to remember from each turn
  - Maintains a rolling working-memory window
  - Injects relevant memories into prompts
  - Triggers background consolidation
"""

from __future__ import annotations

import json
from collections import deque
from typing import Any, Callable, Iterator, Optional

from langmem.memory_store import MemoryStore
from langmem.reflection import ReflectionEngine
from langmem.schemas import Memory, MemoryNamespace


WORKING_MEMORY_SYSTEM = """You are a memory selection expert.

Given the current conversation and a list of candidate long-term memories,
select which memories are relevant to the current exchange and should be
surfaced in the next assistant turn.

Respond with JSON:
{
  "relevant_ids": ["<id>", ...],
  "summary": "<one-sentence summary of what the user is asking about>"
}
"""

EXTRACTION_SYSTEM = """You are an AI assistant specialized in extracting memorable information
from conversation turns.

Given the latest assistant message and user response, identify:
1. New facts about the user worth remembering long-term
2. Corrections to previously stated facts
3. Expressed preferences and goals

Be concise. Skip pleasantries and transient state.

Respond with JSON:
{
  "memories": [
    {"content": "...", "importance": 0.0-1.0},
    ...
  ]
}
"""


class MemoryManager:
    """
    Orchestrates memory for a single agent session.

    Example::

        manager = MemoryManager(
            store=MemoryStore(embedder=embed_fn),
            llm_fn=call_llm,
            namespace=MemoryNamespace(user_id="alice"),
        )

        # Before each assistant turn
        context = manager.get_context(user_message)

        # After each assistant turn
        manager.process_turn(user_message, assistant_response)
    """

    def __init__(
        self,
        store: MemoryStore,
        llm_fn: Optional[Callable[[list[dict[str, str]]], str]] = None,
        namespace: Optional[MemoryNamespace] = None,
        working_memory_size: int = 10,
        consolidate_every: int = 20,
    ) -> None:
        self._store = store
        self._llm_fn = llm_fn
        self._namespace = namespace or MemoryNamespace()
        self._reflection = ReflectionEngine(store, llm_fn)

        self._working_memory: deque[Memory] = deque(maxlen=working_memory_size)
        self._turn_count = 0
        self._consolidate_every = consolidate_every
        self._conversation_history: list[dict[str, str]] = []

    # ------------------------------------------------------------------
    # Per-turn API
    # ------------------------------------------------------------------

    def get_context(
        self,
        user_message: str,
        limit: int = 5,
    ) -> str:
        """
        Return a formatted memory block to inject into the system prompt
        before the assistant generates its response.
        """
        # Semantic search for relevant long-term memories
        result = self._store.search(user_message, namespace=self._namespace, limit=limit)

        # Update working memory with the hits
        for mem in result.memories:
            self._working_memory.append(mem)

        if not result.memories:
            return ""

        lines = ["[Long-term memories]"]
        for mem, score in zip(result.memories, result.scores):
            lines.append(f"- {mem.content}  (relevance: {score:.2f})")
        return "\n".join(lines)

    def process_turn(
        self,
        user_message: str,
        assistant_response: str,
    ) -> list[Memory]:
        """
        After each turn, extract memorable facts and persist them.

        Returns the list of Memory objects that were stored.
        """
        self._conversation_history.append({"role": "user", "content": user_message})
        self._conversation_history.append({"role": "assistant", "content": assistant_response})
        self._turn_count += 1

        new_memories = self._extract_memories(user_message, assistant_response)

        # Trigger background consolidation periodically
        if self._turn_count % self._consolidate_every == 0:
            self._reflection.consolidate(namespace=self._namespace)

        return new_memories

    def summarize_and_reset(self) -> str:
        """
        Compress the full conversation history into a summary, persist the
        key facts, and clear the in-memory conversation buffer.

        Useful at natural session boundaries to prevent context overflow.
        """
        if not self._conversation_history:
            return ""

        summary = self._reflection.summarize_conversation(
            self._conversation_history,
            namespace=self._namespace,
        )
        self._conversation_history.clear()
        self._working_memory.clear()
        return summary.summary

    # ------------------------------------------------------------------
    # Bulk memory management
    # ------------------------------------------------------------------

    def remember(
        self,
        content: str,
        importance: float = 0.5,
        metadata: Optional[dict[str, Any]] = None,
    ) -> Memory:
        """Manually add a memory."""
        return self._store.put(
            content,
            namespace=self._namespace,
            importance=importance,
            metadata=metadata,
        )

    def forget(self, memory_id: str) -> bool:
        """Delete a specific memory."""
        return self._store.delete(memory_id)

    def forget_all(self) -> int:
        """Delete all memories for this manager's namespace."""
        return self._store.clear(self._namespace)

    def list_memories(self, limit: int = 50) -> list[Memory]:
        return self._store.list(namespace=self._namespace, limit=limit)

    def search(self, query: str, limit: int = 10):
        return self._store.search(query, namespace=self._namespace, limit=limit)

    # ------------------------------------------------------------------
    # Working-memory helpers
    # ------------------------------------------------------------------

    def working_memory(self) -> list[Memory]:
        """Current short-term working memory (most-recently-accessed memories)."""
        return list(self._working_memory)

    def working_memory_as_text(self) -> str:
        if not self._working_memory:
            return ""
        lines = ["[Active context memories]"]
        for mem in self._working_memory:
            lines.append(f"- {mem.content}")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _extract_memories(
        self,
        user_message: str,
        assistant_response: str,
    ) -> list[Memory]:
        if self._llm_fn is None:
            return []

        messages = [
            {"role": "system", "content": EXTRACTION_SYSTEM},
            {
                "role": "user",
                "content": (
                    f"USER: {user_message}\n\n"
                    f"ASSISTANT: {assistant_response}\n\n"
                    "Extract memorable facts from this exchange."
                ),
            },
        ]
        raw = self._llm_fn(messages)
        raw = raw.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]

        try:
            data = json.loads(raw.strip())
        except json.JSONDecodeError:
            return []

        stored: list[Memory] = []
        for item in data.get("memories", []):
            content = item.get("content", "").strip()
            importance = float(item.get("importance", 0.5))
            if content:
                mem = self._store.put(
                    content,
                    namespace=self._namespace,
                    importance=importance,
                )
                stored.append(mem)
        return stored
