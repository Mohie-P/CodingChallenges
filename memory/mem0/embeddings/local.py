"""Local / sentence-transformers embedding backend.

Falls back to a deterministic hash-based embedding when the library is
absent so that tests and demos work without GPU dependencies.
"""

from __future__ import annotations

import hashlib
import math
from typing import TYPE_CHECKING

from mem0.embeddings.base import BaseEmbedder

if TYPE_CHECKING:
    from mem0.config import EmbedderConfig


class LocalEmbedder(BaseEmbedder):
    def __init__(self, config: "EmbedderConfig") -> None:
        self._dims = config.dims
        self._model_name = config.model
        self._model = None

        try:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(config.model)
            self._dims = self._model.get_sentence_embedding_dimension()
        except ImportError:
            pass  # use hash fallback

    @property
    def dims(self) -> int:
        return self._dims

    def embed(self, text: str) -> list[float]:
        if self._model is not None:
            return self._model.encode(text, normalize_embeddings=True).tolist()
        return self._hash_embed(text)

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        if self._model is not None:
            return self._model.encode(texts, normalize_embeddings=True).tolist()
        return [self._hash_embed(t) for t in texts]

    def _hash_embed(self, text: str) -> list[float]:
        """Deterministic pseudo-embedding from SHA-256; useful for testing."""
        digest = hashlib.sha256(text.encode()).digest()
        # Expand digest to self._dims floats in [-1, 1]
        rng = []
        seed = digest
        while len(rng) < self._dims:
            seed = hashlib.sha256(seed).digest()
            for b in seed:
                rng.append((b / 127.5) - 1.0)
        vec = rng[: self._dims]
        # L2-normalise
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]
