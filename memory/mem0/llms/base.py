"""Abstract LLM interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Optional


class BaseLLM(ABC):

    @abstractmethod
    def generate(
        self,
        messages: list[dict[str, str]],
        response_format: Optional[dict[str, Any]] = None,
    ) -> str:
        """Generate a completion and return the text content."""

    def generate_json(self, messages: list[dict[str, str]]) -> Any:
        """Generate JSON output. Default: ask for JSON and parse."""
        import json
        messages = list(messages)
        messages[-1]["content"] += "\n\nRespond with valid JSON only, no markdown."
        raw = self.generate(messages)
        raw = raw.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        return json.loads(raw.strip())
