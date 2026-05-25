"""Anthropic (Claude) LLM backend."""

from __future__ import annotations

import os
from typing import Any, Optional, TYPE_CHECKING

from mem0.llms.base import BaseLLM

if TYPE_CHECKING:
    from mem0.config import LLMConfig


class AnthropicLLM(BaseLLM):
    def __init__(self, config: "LLMConfig") -> None:
        try:
            import anthropic
        except ImportError as e:
            raise ImportError("pip install anthropic") from e

        api_key = config.api_key or os.getenv("ANTHROPIC_API_KEY")
        self._client = anthropic.Anthropic(api_key=api_key)
        self._model = config.model
        self._temperature = config.temperature
        self._max_tokens = config.max_tokens

    def generate(
        self,
        messages: list[dict[str, str]],
        response_format: Optional[dict[str, Any]] = None,
    ) -> str:
        # Separate system prompt if present
        system = ""
        chat_messages = []
        for m in messages:
            if m["role"] == "system":
                system = m["content"]
            else:
                chat_messages.append(m)

        kwargs: dict[str, Any] = dict(
            model=self._model,
            max_tokens=self._max_tokens,
            temperature=self._temperature,
            messages=chat_messages,
        )
        if system:
            kwargs["system"] = system

        response = self._client.messages.create(**kwargs)
        return response.content[0].text
