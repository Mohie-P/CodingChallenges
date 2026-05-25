"""
LangMem ReflectionEngine — background memory consolidation.

Periodically reviews stored memories, extracts knowledge triples,
identifies contradictions, and merges redundant information to keep
the memory store clean and coherent.
"""

from __future__ import annotations

import json
from typing import Any, Callable, Optional, TYPE_CHECKING

from langmem.schemas import (
    ConversationSummary,
    KnowledgeTriple,
    Memory,
    MemoryNamespace,
)

if TYPE_CHECKING:
    from langmem.memory_store import MemoryStore


SUMMARIZE_SYSTEM = """You are an expert at summarizing conversations into concise, information-dense summaries.

Given a list of conversation messages, produce:
1. A brief paragraph summary
2. A list of key facts learned about the user

Respond with JSON:
{
  "summary": "...",
  "key_facts": ["fact1", "fact2", ...]
}
"""

CONSOLIDATE_SYSTEM = """You are a memory consolidation expert. Given a list of memory entries,
identify and merge redundant or contradictory information.

For each group of related memories, produce a single, merged, accurate statement.
Mark memories that should be deleted (superseded or contradicted).

Respond with JSON:
{
  "merged": [
    {"content": "...", "replaces": ["<id>", ...]}
  ],
  "delete": ["<id>", ...]
}
"""

TRIPLE_SYSTEM = """Extract structured knowledge triples (Subject–Predicate–Object) from the memory text.

Respond with JSON:
{
  "triples": [
    {"subject": "...", "predicate": "...", "object": "...", "confidence": 0.9},
    ...
  ]
}
"""

IMPORTANCE_SYSTEM = """Rate the long-term importance of this memory on a scale from 0.0 (trivial) to 1.0 (very important).

Consider:
- Personal details and preferences → high importance
- Transient context (current task) → low importance
- Skills and goals → high importance
- Small talk → low importance

Respond with JSON: {"importance": 0.7}
"""


class ReflectionEngine:
    """
    Analyses and consolidates memories stored in a MemoryStore.

    Usage::

        engine = ReflectionEngine(store, llm_fn=my_llm)
        engine.consolidate(namespace=MemoryNamespace(user_id="alice"))
    """

    def __init__(
        self,
        store: "MemoryStore",
        llm_fn: Optional[Callable[[list[dict[str, str]]], str]] = None,
    ) -> None:
        self._store = store
        self._llm_fn = llm_fn

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def summarize_conversation(
        self,
        messages: list[dict[str, str]],
        namespace: Optional[MemoryNamespace] = None,
    ) -> ConversationSummary:
        """Compress a conversation into a summary and extract key facts."""
        summary_data = self._call_llm_json(
            SUMMARIZE_SYSTEM,
            f"Summarize this conversation:\n\n{self._format_messages(messages)}",
        )

        summary = ConversationSummary(
            namespace=namespace or MemoryNamespace(),
            summary=summary_data.get("summary", ""),
            key_facts=summary_data.get("key_facts", []),
            message_count=len(messages),
        )

        # Persist each key fact as an individual memory
        for fact in summary.key_facts:
            self._store.put(fact, namespace=namespace, importance=0.7)

        return summary

    def extract_triples(self, memory: Memory) -> list[KnowledgeTriple]:
        """Extract SPO triples from a single memory."""
        data = self._call_llm_json(
            TRIPLE_SYSTEM,
            f"Extract knowledge triples from:\n\n{memory.content}",
        )
        triples = []
        for t in data.get("triples", []):
            triples.append(KnowledgeTriple(
                subject=t.get("subject", ""),
                predicate=t.get("predicate", ""),
                object=t.get("object", ""),
                confidence=float(t.get("confidence", 1.0)),
                source_memory_id=memory.id,
            ))
        return triples

    def rate_importance(self, memory: Memory) -> float:
        """Use the LLM to rate the importance of a memory (0–1)."""
        data = self._call_llm_json(
            IMPORTANCE_SYSTEM,
            f"Rate the importance of this memory:\n\n{memory.content}",
        )
        return float(data.get("importance", 0.5))

    def consolidate(
        self,
        namespace: Optional[MemoryNamespace] = None,
        batch_size: int = 20,
    ) -> dict[str, Any]:
        """
        Merge redundant memories and delete contradicted ones.

        Returns a summary of actions taken.
        """
        memories = self._store.list(namespace=namespace, limit=batch_size)
        if len(memories) < 2:
            return {"merged": 0, "deleted": 0}

        payload = json.dumps(
            [{"id": m.id, "content": m.content} for m in memories],
            indent=2,
        )
        data = self._call_llm_json(
            CONSOLIDATE_SYSTEM,
            f"Consolidate these memories:\n\n{payload}",
        )

        merged_count = 0
        deleted_ids: set[str] = set(data.get("delete", []))

        for group in data.get("merged", []):
            new_content = group.get("content", "")
            replaces = group.get("replaces", [])
            if new_content:
                self._store.put(new_content, namespace=namespace, importance=0.7)
                merged_count += 1
            deleted_ids.update(replaces)

        deleted_count = 0
        for mid in deleted_ids:
            if self._store.delete(mid):
                deleted_count += 1

        return {"merged": merged_count, "deleted": deleted_count}

    def prune_low_importance(
        self,
        namespace: Optional[MemoryNamespace] = None,
        threshold: float = 0.2,
        max_memories: int = 1000,
    ) -> int:
        """Delete memories below the importance threshold (eviction policy)."""
        memories = self._store.list(namespace=namespace, limit=max_memories)
        deleted = 0
        for mem in memories:
            if mem.importance < threshold:
                self._store.delete(mem.id)
                deleted += 1
        return deleted

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _call_llm_json(self, system: str, user: str) -> dict[str, Any]:
        if self._llm_fn is None:
            return {}
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        raw = self._llm_fn(messages)
        raw = raw.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        try:
            return json.loads(raw.strip())
        except json.JSONDecodeError:
            return {}

    @staticmethod
    def _format_messages(messages: list[dict[str, str]]) -> str:
        return "\n".join(f"{m['role'].upper()}: {m['content']}" for m in messages)
