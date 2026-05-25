"""LLM-based fact extraction from conversation turns."""

from __future__ import annotations

import json
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from mem0.llms.base import BaseLLM
    from mem0.schemas import MemoryItem

EXTRACTION_SYSTEM = """You are an expert at extracting long-term memories from conversations.

Given a conversation, extract discrete facts, preferences, and knowledge about the user
that would be useful to remember for future interactions.

Rules:
- Extract only specific, concrete facts (not vague impressions)
- Each memory should be a single, self-contained statement
- Focus on: personal details, preferences, goals, relationships, skills, experiences
- Ignore transient context (current date/time, what they are doing right now)
- Do not duplicate information already stored

Respond with a JSON object:
{
  "facts": [
    {"memory": "...", "memory_type": "episodic|semantic|procedural"},
    ...
  ]
}

memory_type:
  episodic   - specific personal event or experience
  semantic   - general fact or preference
  procedural - a skill or how-to the user mentioned
"""

UPDATE_SYSTEM = """You are a memory management system. You will be given:
1. A list of NEW facts extracted from a conversation
2. A list of EXISTING memories that may overlap

For each new fact decide:
- ADD    : genuinely new information
- UPDATE : updates or corrects an existing memory (provide existing memory id)
- NONE   : duplicate / already captured

Respond with JSON:
{
  "decisions": [
    {"action": "ADD|UPDATE|NONE", "memory": "...", "memory_type": "episodic|semantic|procedural", "existing_id": "<id or null>"},
    ...
  ]
}
"""


class FactExtractor:
    def __init__(self, llm: "BaseLLM", max_facts: int = 10) -> None:
        self._llm = llm
        self._max_facts = max_facts

    def extract(self, messages: list[dict[str, str]]) -> list[dict[str, Any]]:
        """Extract facts from a list of conversation messages."""
        conversation = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in messages)
        prompt_messages = [
            {"role": "system", "content": EXTRACTION_SYSTEM},
            {"role": "user", "content": f"Extract memories from this conversation:\n\n{conversation}"},
        ]
        try:
            result = self._llm.generate_json(prompt_messages)
            facts = result.get("facts", [])
            return facts[: self._max_facts]
        except (json.JSONDecodeError, KeyError, Exception):
            return []

    def decide_updates(
        self,
        new_facts: list[dict[str, Any]],
        existing: list["MemoryItem"],
    ) -> list[dict[str, Any]]:
        """Decide whether new facts should be added, update existing, or skipped."""
        if not new_facts:
            return []

        existing_text = json.dumps(
            [{"id": m.id, "memory": m.memory} for m in existing],
            indent=2,
        )
        new_text = json.dumps(new_facts, indent=2)

        prompt_messages = [
            {"role": "system", "content": UPDATE_SYSTEM},
            {
                "role": "user",
                "content": (
                    f"NEW FACTS:\n{new_text}\n\n"
                    f"EXISTING MEMORIES:\n{existing_text}"
                ),
            },
        ]
        try:
            result = self._llm.generate_json(prompt_messages)
            return result.get("decisions", [])
        except Exception:
            # Fallback: add everything as new
            return [
                {"action": "ADD", "memory": f["memory"], "memory_type": f.get("memory_type", "semantic"), "existing_id": None}
                for f in new_facts
            ]
