"""OpenAI LLM backend."""

from __future__ import annotations

import os
from typing import Any, Optional, TYPE_CHECKING

from mem0.llms.base import BaseLLM

if TYPE_CHECKING:
    from mem0.config import LLMConfig


class OpenAILLM(BaseLLM):
    def __init__(self, config: "LLMConfig") -> None:
        try:
            import openai
        except ImportError as e:
            raise ImportError("pip install openai") from e

        api_key = config.api_key or os.getenv("OPENAI_API_KEY")
        self._client = openai.OpenAI(api_key=api_key, base_url=config.base_url)
        self._model = config.model
        self._temperature = config.temperature
        self._max_tokens = config.max_tokens

    def generate(
        self,
        messages: list[dict[str, str]],
        response_format: Optional[dict[str, Any]] = None,
    ) -> str:
        kwargs: dict[str, Any] = dict(
            model=self._model,
            messages=messages,
            temperature=self._temperature,
            max_tokens=self._max_tokens,
        )
        if response_format:
            kwargs["response_format"] = response_format

        response = self._client.chat.completions.create(**kwargs)
        return response.choices[0].message.content or ""

    def generate_json(self, messages: list[dict[str, str]]) -> Any:
        import json
        raw = self.generate(messages, response_format={"type": "json_object"})
        return json.loads(raw)
