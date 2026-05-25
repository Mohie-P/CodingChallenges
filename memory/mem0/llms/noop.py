"""No-op LLM for testing — returns empty responses without network calls."""

from __future__ import annotations

from typing import Any, Optional

from mem0.llms.base import BaseLLM


class NoOpLLM(BaseLLM):
    """Stub LLM that always returns empty JSON, useful for unit tests."""

    def generate(
        self,
        messages: list[dict[str, str]],
        response_format: Optional[dict[str, Any]] = None,
    ) -> str:
        return "{}"

    def generate_json(self, messages: list[dict[str, str]]) -> Any:
        return {}
