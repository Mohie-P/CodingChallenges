"""
Mem0 + Anthropic Claude Example
================================
Full pipeline: Claude extracts facts from a conversation,
stores them in an in-memory vector store, and retrieves them semantically.

Requires: ANTHROPIC_API_KEY and OPENAI_API_KEY environment variables.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from mem0.memory import Memory
from mem0.config import MemoryConfig, LLMConfig, EmbedderConfig, VectorStoreConfig


def main():
    config = MemoryConfig(
        llm=LLMConfig(
            provider="anthropic",
            model="claude-opus-4-7",
        ),
        embedder=EmbedderConfig(
            provider="openai",
            model="text-embedding-3-small",
        ),
        vector_store=VectorStoreConfig(provider="in_memory"),
    )

    mem = Memory(config)

    # Simulate a multi-turn conversation
    conversation = [
        {"role": "user", "content": "Hi! I'm Bob. I'm a data scientist working on NLP projects."},
        {"role": "assistant", "content": "Nice to meet you, Bob! NLP is a fascinating field."},
        {"role": "user", "content": "I mainly use HuggingFace transformers and spaCy."},
        {"role": "assistant", "content": "Excellent choices! Are you working on anything specific?"},
        {"role": "user", "content": "Yes, I'm building a sentiment analysis system for customer reviews. I love hiking too!"},
    ]

    print("Extracting and storing memories from conversation...")
    result = mem.add(conversation, user_id="bob")
    print(f"  Added:   {len(result.added)}")
    print(f"  Updated: {len(result.updated)}")
    for m in result.added:
        print(f"    + {m.memory}")

    # Simulate a second session
    print("\n--- New session ---")
    result2 = mem.search("What does Bob work on?", user_id="bob", limit=5)
    print(f"Relevant memories for 'What does Bob work on?':")
    for item in result2.results:
        print(f"  [{item.score:.3f}] {item.memory}")

    result3 = mem.search("hobbies", user_id="bob")
    print(f"\nRelevant memories for 'hobbies':")
    for item in result3.results:
        print(f"  [{item.score:.3f}] {item.memory}")

    # Show history
    all_mems = mem.get_all(user_id="bob")
    if all_mems:
        print(f"\nHistory for memory '{all_mems[0].id[:8]}':")
        for entry in mem.history(all_mems[0].id):
            print(f"  {entry['action']} at {entry['timestamp']}")


if __name__ == "__main__":
    main()
