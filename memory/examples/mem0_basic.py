"""
Mem0 Basic Example
==================
Demonstrates adding, searching, and managing memories without an LLM
(uses the LocalEmbedder hash fallback — no API keys needed).
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from mem0.memory import Memory
from mem0.config import MemoryConfig, LLMConfig, EmbedderConfig, VectorStoreConfig


def main():
    # Configure Mem0 to use in-memory store with local (hash) embeddings
    # and no LLM (infer=False mode) so no API keys are needed.
    config = MemoryConfig(
        embedder=EmbedderConfig(provider="sentence_transformers", model="all-MiniLM-L6-v2", dims=128),
        vector_store=VectorStoreConfig(provider="in_memory"),
    )
    mem = Memory(config)

    print("=== Mem0 Basic Demo ===\n")

    # Add raw messages (no LLM extraction)
    messages = [
        {"role": "user", "content": "I am a software engineer who loves Python."},
        {"role": "assistant", "content": "Great! Python is a fantastic language."},
        {"role": "user", "content": "I prefer FastAPI over Flask for building APIs."},
    ]

    result = mem.add(messages, user_id="alice", infer=False)
    print(f"Added {len(result.added)} memories")
    for m in result.added:
        print(f"  [{m.id[:8]}] {m.memory}")

    print()

    # Search
    query = "Python programming"
    search_result = mem.search(query, user_id="alice", limit=3)
    print(f"Search: '{query}'")
    for item in search_result.results:
        print(f"  score={item.score:.3f}  {item.memory}")

    print()

    # List all for user
    all_mems = mem.get_all(user_id="alice")
    print(f"Total memories for alice: {len(all_mems)}")

    # Update
    if all_mems:
        first_id = all_mems[0].id
        mem.update(first_id, "Alice is a senior software engineer specializing in Python APIs.")
        updated = mem.get(first_id)
        print(f"\nUpdated: {updated.memory}")

    # Delete all
    deleted = mem.delete_all(user_id="alice")
    print(f"\nDeleted {deleted} memories")
    print(f"Remaining: {mem.count() if hasattr(mem, 'count') else len(mem.get_all(user_id='alice'))}")


if __name__ == "__main__":
    main()
