"""
LangMem Basic Example
=====================
Demonstrates MemoryStore and MemoryManager without an LLM
(no API keys needed — uses keyword search fallback).
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from langmem.memory_store import MemoryStore
from langmem.memory_manager import MemoryManager
from langmem.schemas import MemoryNamespace


def main():
    print("=== LangMem Basic Demo ===\n")

    # MemoryStore with no embedder → uses keyword fallback
    store = MemoryStore()
    ns = MemoryNamespace(user_id="carol")

    # Manually add memories
    m1 = store.put("Carol is a machine learning engineer", namespace=ns, importance=0.8)
    m2 = store.put("Carol prefers PyTorch over TensorFlow", namespace=ns, importance=0.7)
    m3 = store.put("Carol lives in San Francisco", namespace=ns, importance=0.6)
    m4 = store.put("Carol enjoys reading science fiction novels", namespace=ns, importance=0.4)
    print(f"Stored {store.count(ns)} memories")

    # Keyword search
    result = store.search("PyTorch", namespace=ns)
    print(f"\nSearch 'PyTorch':")
    for mem, score in result:
        print(f"  {mem.content}  (score={score:.2f})")

    # Context injection
    ctx = store.as_context("What frameworks does Carol use?", namespace=ns)
    print(f"\nContext block:\n{ctx}")

    # MemoryManager (no LLM → no auto-extraction)
    print("\n--- MemoryManager ---")
    manager = MemoryManager(store=store, namespace=ns)

    # Manual memory
    manager.remember("Carol is learning Rust programming", importance=0.6)

    # Process a turn (no LLM, so extraction is skipped)
    manager.process_turn(
        user_message="Can you help me with a Rust question?",
        assistant_response="Of course! I'd be happy to help with Rust.",
    )

    all_mems = manager.list_memories()
    print(f"Total memories for Carol: {len(all_mems)}")
    for m in all_mems:
        print(f"  [{m.importance:.1f}] {m.content}")

    # Prune low-importance (< 0.5)
    from langmem.reflection import ReflectionEngine
    engine = ReflectionEngine(store)
    pruned = engine.prune_low_importance(namespace=ns, threshold=0.5)
    print(f"\nPruned {pruned} low-importance memories")
    print(f"Remaining: {store.count(ns)}")


if __name__ == "__main__":
    main()
