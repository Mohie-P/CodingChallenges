"""OpenAI embedding backend."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

from mem0.embeddings.base import BaseEmbedder

if TYPE_CHECKING:
    from mem0.config import EmbedderConfig


class OpenAIEmbedder(BaseEmbedder):
    def __init__(self, config: "EmbedderConfig") -> None:
        try:
            import openai
        except ImportError as e:
            raise ImportError("pip install openai") from e

        api_key = config.api_key or os.getenv("OPENAI_API_KEY")
        self._client = openai.OpenAI(
            api_key=api_key,
            base_url=config.base_url,
        )
        self._model = config.model
        self._dims = config.dims

    @property
    def dims(self) -> int:
        return self._dims

    def embed(self, text: str) -> list[float]:
        response = self._client.embeddings.create(
            input=[text],
            model=self._model,
        )
        return response.data[0].embedding

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        response = self._client.embeddings.create(
            input=texts,
            model=self._model,
        )
        return [item.embedding for item in sorted(response.data, key=lambda x: x.index)]
