"""Memory change history tracking."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional


@dataclass
class HistoryEntry:
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    memory_id: str = ""
    action: str = ""  # "ADD" | "UPDATE" | "DELETE"
    old_memory: Optional[str] = None
    new_memory: Optional[str] = None
    user_id: Optional[str] = None
    timestamp: datetime = field(default_factory=datetime.utcnow)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "memory_id": self.memory_id,
            "action": self.action,
            "old_memory": self.old_memory,
            "new_memory": self.new_memory,
            "user_id": self.user_id,
            "timestamp": self.timestamp.isoformat(),
        }


class MemoryHistory:
    """In-memory history log of all memory mutations."""

    def __init__(self) -> None:
        self._log: list[HistoryEntry] = []

    def record(
        self,
        memory_id: str,
        action: str,
        old_memory: Optional[str] = None,
        new_memory: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> HistoryEntry:
        entry = HistoryEntry(
            memory_id=memory_id,
            action=action,
            old_memory=old_memory,
            new_memory=new_memory,
            user_id=user_id,
        )
        self._log.append(entry)
        return entry

    def get(self, memory_id: str) -> list[HistoryEntry]:
        return [e for e in self._log if e.memory_id == memory_id]

    def all(self) -> list[HistoryEntry]:
        return list(self._log)

    def reset(self) -> None:
        self._log.clear()
