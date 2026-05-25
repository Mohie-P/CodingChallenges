"""Utilities for formatting memories into LLM-ready text."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from langmem.schemas import Memory


def format_memories_as_context(
    memories: list["Memory"],
    header: str = "Long-term memories:",
    bullet: str = "- ",
    max_chars: int = 4000,
) -> str:
    """
    Format a list of memories into a compact context block.

    Truncates to *max_chars* to avoid blowing up the context window.
    """
    if not memories:
        return ""

    lines = [header]
    total = len(header)
    for mem in memories:
        line = f"{bullet}{mem.content}"
        if total + len(line) + 1 > max_chars:
            lines.append(f"{bullet}... (truncated)")
            break
        lines.append(line)
        total += len(line) + 1

    return "\n".join(lines)


def truncate_memories(
    memories: list["Memory"],
    max_tokens: int = 1000,
    chars_per_token: float = 4.0,
) -> list["Memory"]:
    """
    Return the subset of memories that fits within a rough token budget.

    Memories are assumed to be already sorted by relevance (most relevant first).
    """
    budget = int(max_tokens * chars_per_token)
    used = 0
    result = []
    for mem in memories:
        if used + len(mem.content) > budget:
            break
        result.append(mem)
        used += len(mem.content)
    return result


def memories_to_numbered_list(memories: list["Memory"]) -> str:
    """Return memories as a numbered list string."""
    return "\n".join(f"{i + 1}. {m.content}" for i, m in enumerate(memories))
