"""
LangMem - Long-Term Memory Management for LangChain/LangGraph Agents.

Provides semantic memory storage, retrieval, and automatic consolidation
via background reflection threads — enabling AI agents to maintain persistent
knowledge across unlimited conversation sessions.
"""

from langmem.memory_store import MemoryStore
from langmem.memory_manager import MemoryManager
from langmem.reflection import ReflectionEngine
from langmem.schemas import (
    Memory,
    MemoryNamespace,
    MemorySearchResult,
    ConversationSummary,
    KnowledgeTriple,
)

__all__ = [
    "MemoryStore",
    "MemoryManager",
    "ReflectionEngine",
    "Memory",
    "MemoryNamespace",
    "MemorySearchResult",
    "ConversationSummary",
    "KnowledgeTriple",
]

__version__ = "1.0.0"
