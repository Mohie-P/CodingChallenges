"""Abstract base for all embedding backends."""

from __future__ import annotations

from abc import ABC, abstractmethod


class BaseEmbedder(ABC):
    """Converts text into dense vector representations."""

    @abstractmethod
    def embed(self, text: str) -> list[float]:
        """Embed a single string."""

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of strings. Override for batched efficiency."""
        return [self.embed(t) for t in texts]

    @property
    @abstractmethod
    def dims(self) -> int:
        """Dimensionality of the embedding vectors."""
