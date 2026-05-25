"""Ollama (local LLM) backend."""

from __future__ import annotations

from typing import Any, Optional, TYPE_CHECKING

from mem0.llms.base import BaseLLM

if TYPE_CHECKING:
    from mem0.config import LLMConfig


class OllamaLLM(BaseLLM):
    def __init__(self, config: "LLMConfig") -> None:
        try:
            import ollama
            self._ollama = ollama
        except ImportError as e:
            raise ImportError("pip install ollama") from e

        self._model = config.model
        self._temperature = config.temperature
        self._base_url = config.base_url or "http://localhost:11434"

    def generate(
        self,
        messages: list[dict[str, str]],
        response_format: Optional[dict[str, Any]] = None,
    ) -> str:
        response = self._ollama.chat(
            model=self._model,
            messages=messages,
            options={"temperature": self._temperature},
        )
        return response["message"]["content"]
