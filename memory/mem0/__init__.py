"""
Mem0 - Intelligent Memory Layer for AI Applications.

Provides persistent, contextual, and adaptive memory for AI agents.
Supports multiple backends: in-memory, vector stores, graph databases.
"""

from mem0.memory import Memory, AsyncMemory
from mem0.config import MemoryConfig, LLMConfig, EmbedderConfig, VectorStoreConfig
from mem0.schemas import MemoryItem, SearchResult, MemoryUpdateResult

__all__ = [
    "Memory",
    "AsyncMemory",
    "MemoryConfig",
    "LLMConfig",
    "EmbedderConfig",
    "VectorStoreConfig",
    "MemoryItem",
    "SearchResult",
    "MemoryUpdateResult",
]

__version__ = "1.0.0"
