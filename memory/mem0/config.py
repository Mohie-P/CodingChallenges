"""Configuration classes for Mem0."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Optional


@dataclass
class LLMConfig:
    provider: Literal["anthropic", "openai", "ollama"] = "anthropic"
    model: str = "claude-opus-4-7"
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    temperature: float = 0.1
    max_tokens: int = 2000
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class EmbedderConfig:
    provider: Literal["openai", "sentence_transformers", "ollama"] = "openai"
    model: str = "text-embedding-3-small"
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    dims: int = 1536
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class VectorStoreConfig:
    provider: Literal["chroma", "faiss", "qdrant", "in_memory"] = "in_memory"
    collection_name: str = "mem0"
    path: Optional[str] = None
    url: Optional[str] = None
    api_key: Optional[str] = None
    dims: int = 1536
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class HistoryConfig:
    provider: Literal["sqlite", "in_memory"] = "in_memory"
    path: Optional[str] = None


@dataclass
class MemoryConfig:
    llm: LLMConfig = field(default_factory=LLMConfig)
    embedder: EmbedderConfig = field(default_factory=EmbedderConfig)
    vector_store: VectorStoreConfig = field(default_factory=VectorStoreConfig)
    history: HistoryConfig = field(default_factory=HistoryConfig)

    # How many facts to extract per message turn
    max_facts_per_turn: int = 10
    # Whether to deduplicate similar memories
    enable_deduplication: bool = True
    # Similarity threshold above which memories are considered duplicates
    dedup_threshold: float = 0.95
    # Top-k results for semantic search
    search_limit: int = 10

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MemoryConfig":
        cfg = cls()
        if "llm" in data:
            cfg.llm = LLMConfig(**data["llm"])
        if "embedder" in data:
            cfg.embedder = EmbedderConfig(**data["embedder"])
        if "vector_store" in data:
            cfg.vector_store = VectorStoreConfig(**data["vector_store"])
        if "history" in data:
            cfg.history = HistoryConfig(**data["history"])
        for k in ("max_facts_per_turn", "enable_deduplication", "dedup_threshold", "search_limit"):
            if k in data:
                setattr(cfg, k, data[k])
        return cfg
