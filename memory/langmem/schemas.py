"""LangMem data schemas."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional


@dataclass
class MemoryNamespace:
    """Hierarchical namespace (user_id, thread_id, …)."""
    user_id: Optional[str] = None
    thread_id: Optional[str] = None
    agent_id: Optional[str] = None

    def as_dict(self) -> dict[str, str]:
        return {k: v for k, v in vars(self).items() if v is not None}

    def __hash__(self) -> int:
        return hash((self.user_id, self.thread_id, self.agent_id))


@dataclass
class Memory:
    """A single stored memory entry."""
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    content: str = ""
    namespace: MemoryNamespace = field(default_factory=MemoryNamespace)
    metadata: dict[str, Any] = field(default_factory=dict)
    importance: float = 0.5         # 0.0–1.0; used for pruning
    access_count: int = 0
    created_at: datetime = field(default_factory=datetime.utcnow)
    last_accessed: datetime = field(default_factory=datetime.utcnow)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "content": self.content,
            "namespace": self.namespace.as_dict(),
            "metadata": self.metadata,
            "importance": self.importance,
            "access_count": self.access_count,
            "created_at": self.created_at.isoformat(),
            "last_accessed": self.last_accessed.isoformat(),
        }


@dataclass
class MemorySearchResult:
    memories: list[Memory] = field(default_factory=list)
    scores: list[float] = field(default_factory=list)
    query: str = ""

    def __iter__(self):
        return iter(zip(self.memories, self.scores))


@dataclass
class ConversationSummary:
    """Compressed representation of a past conversation."""
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    namespace: MemoryNamespace = field(default_factory=MemoryNamespace)
    summary: str = ""
    key_facts: list[str] = field(default_factory=list)
    message_count: int = 0
    created_at: datetime = field(default_factory=datetime.utcnow)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "namespace": self.namespace.as_dict(),
            "summary": self.summary,
            "key_facts": self.key_facts,
            "message_count": self.message_count,
            "created_at": self.created_at.isoformat(),
        }


@dataclass
class KnowledgeTriple:
    """Subject–Predicate–Object triple for structured knowledge."""
    subject: str = ""
    predicate: str = ""
    object: str = ""
    confidence: float = 1.0
    source_memory_id: Optional[str] = None

    def to_statement(self) -> str:
        return f"{self.subject} {self.predicate} {self.object}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "subject": self.subject,
            "predicate": self.predicate,
            "object": self.object,
            "confidence": self.confidence,
            "source_memory_id": self.source_memory_id,
        }
