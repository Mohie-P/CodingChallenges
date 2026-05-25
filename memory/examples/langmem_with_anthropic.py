"""
LangMem + Anthropic Claude Example
====================================
Full pipeline: Claude-powered memory extraction, consolidation, and
context injection for an infinite-context AI assistant.

Requires: ANTHROPIC_API_KEY environment variable.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import anthropic

from langmem.memory_store import MemoryStore
from langmem.memory_manager import MemoryManager
from langmem.reflection import ReflectionEngine
from langmem.schemas import MemoryNamespace


def make_llm_fn(model: str = "claude-opus-4-7"):
    """Create a simple LLM callable backed by Claude."""
    client = anthropic.Anthropic()

    def llm_fn(messages: list[dict]) -> str:
        system = ""
        chat = []
        for m in messages:
            if m["role"] == "system":
                system = m["content"]
            else:
                chat.append(m)

        kwargs = dict(model=model, max_tokens=1024, messages=chat)
        if system:
            kwargs["system"] = system

        response = client.messages.create(**kwargs)
        return response.content[0].text

    return llm_fn


def run_session(manager: MemoryManager, client: anthropic.Anthropic, model: str):
    """Simulate a multi-turn conversation with long-term memory."""
    turns = [
        "Hi! I'm Dave. I work as a backend engineer at a fintech startup.",
        "I'm building a payment processing system using Python and FastAPI.",
        "We're also thinking about moving to Kubernetes for our deployments.",
        "By the way, I have a dog named Max who is a golden retriever.",
    ]

    for user_msg in turns:
        print(f"\nUser: {user_msg}")

        # Inject relevant memories into the system prompt
        memory_context = manager.get_context(user_msg)
        system = "You are a helpful AI assistant with perfect memory."
        if memory_context:
            system += f"\n\n{memory_context}"

        # Generate assistant response
        response = client.messages.create(
            model=model,
            max_tokens=200,
            system=system,
            messages=[{"role": "user", "content": user_msg}],
        )
        assistant_msg = response.content[0].text
        print(f"Assistant: {assistant_msg[:200]}...")

        # Extract and store memories from this turn
        new_mems = manager.process_turn(user_msg, assistant_msg)
        if new_mems:
            print(f"  [Stored {len(new_mems)} new memories]")

    return manager


def main():
    print("=== LangMem + Claude Demo ===\n")

    model = "claude-opus-4-7"
    client = anthropic.Anthropic()
    llm_fn = make_llm_fn(model)

    ns = MemoryNamespace(user_id="dave")
    store = MemoryStore()
    manager = MemoryManager(store=store, llm_fn=llm_fn, namespace=ns)

    # Session 1
    print("--- Session 1 ---")
    run_session(manager, client, model)

    # Show stored memories
    print("\n--- Stored Memories ---")
    for mem in manager.list_memories():
        print(f"  [{mem.importance:.2f}] {mem.content}")

    # Session 2: test memory recall
    print("\n--- Session 2 (memory recall) ---")
    user_q = "What was I working on last time we spoke?"
    ctx = manager.get_context(user_q)
    print(f"User: {user_q}")
    print(f"Memory context:\n{ctx}")

    response = client.messages.create(
        model=model,
        max_tokens=200,
        system=f"You are a helpful AI assistant.\n\n{ctx}",
        messages=[{"role": "user", "content": user_q}],
    )
    print(f"Assistant: {response.content[0].text}")

    # Consolidate memories
    print("\n--- Consolidation ---")
    engine = ReflectionEngine(store, llm_fn)
    stats = engine.consolidate(namespace=ns)
    print(f"Consolidation: merged={stats['merged']}, deleted={stats['deleted']}")
    print(f"Memories remaining: {store.count(ns)}")


if __name__ == "__main__":
    main()
