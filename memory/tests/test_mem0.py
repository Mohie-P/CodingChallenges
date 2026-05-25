"""Tests for the Mem0 memory system (no external dependencies required)."""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest

from mem0.config import MemoryConfig, EmbedderConfig, VectorStoreConfig
from mem0.memory import Memory
from mem0.schemas import MemoryItem, MemoryType


def make_memory() -> Memory:
    from mem0.config import LLMConfig
    config = MemoryConfig(
        llm=LLMConfig(provider="noop"),
        embedder=EmbedderConfig(provider="sentence_transformers", model="hash", dims=64),
        vector_store=VectorStoreConfig(provider="in_memory"),
    )
    return Memory(config)


class TestInMemoryVectorStore:
    def test_insert_and_get(self):
        from mem0.vector_stores.in_memory import InMemoryVectorStore
        from mem0.config import VectorStoreConfig

        store = InMemoryVectorStore(VectorStoreConfig(), embedder=None)
        store.insert([[0.1, 0.2, 0.3]], [{"data": "hello"}], ["id-1"])
        result = store.get("id-1")
        assert result is not None
        assert result["payload"]["data"] == "hello"

    def test_cosine_search(self):
        from mem0.vector_stores.in_memory import InMemoryVectorStore
        from mem0.config import VectorStoreConfig

        store = InMemoryVectorStore(VectorStoreConfig(), embedder=None)
        store.insert(
            [[1.0, 0.0], [0.0, 1.0]],
            [{"data": "A"}, {"data": "B"}],
            ["a", "b"],
        )
        results = store.search([1.0, 0.0], limit=2)
        assert results[0]["id"] == "a"
        assert results[0]["score"] > results[1]["score"]

    def test_delete(self):
        from mem0.vector_stores.in_memory import InMemoryVectorStore
        from mem0.config import VectorStoreConfig

        store = InMemoryVectorStore(VectorStoreConfig(), embedder=None)
        store.insert([[1.0]], [{"data": "x"}], ["id-x"])
        store.delete("id-x")
        assert store.get("id-x") is None

    def test_filter(self):
        from mem0.vector_stores.in_memory import InMemoryVectorStore
        from mem0.config import VectorStoreConfig

        store = InMemoryVectorStore(VectorStoreConfig(), embedder=None)
        store.insert(
            [[1.0], [1.0]],
            [{"data": "u1", "user_id": "alice"}, {"data": "u2", "user_id": "bob"}],
            ["a", "b"],
        )
        results = store.list(filters={"user_id": "alice"})
        assert len(results) == 1
        assert results[0]["payload"]["data"] == "u1"


class TestLocalEmbedder:
    def test_hash_embed_deterministic(self):
        from mem0.embeddings.local import LocalEmbedder
        from mem0.config import EmbedderConfig

        emb = LocalEmbedder(EmbedderConfig(provider="sentence_transformers", model="hash", dims=64))
        v1 = emb.embed("hello world")
        v2 = emb.embed("hello world")
        assert v1 == v2
        assert len(v1) == 64

    def test_hash_embed_different_text(self):
        from mem0.embeddings.local import LocalEmbedder
        from mem0.config import EmbedderConfig

        emb = LocalEmbedder(EmbedderConfig(provider="sentence_transformers", model="hash", dims=64))
        v1 = emb.embed("cats")
        v2 = emb.embed("dogs")
        assert v1 != v2

    def test_l2_normalized(self):
        import math
        from mem0.embeddings.local import LocalEmbedder
        from mem0.config import EmbedderConfig

        emb = LocalEmbedder(EmbedderConfig(provider="sentence_transformers", model="hash", dims=64))
        v = emb.embed("test normalization")
        norm = math.sqrt(sum(x * x for x in v))
        assert abs(norm - 1.0) < 1e-6


class TestMemoryAddAndSearch:
    def test_add_raw_messages(self):
        mem = make_memory()
        result = mem.add(
            [{"role": "user", "content": "I love pizza"}, {"role": "assistant", "content": "Great!"}],
            user_id="alice",
            infer=False,
        )
        assert len(result.added) == 2

    def test_add_string(self):
        mem = make_memory()
        result = mem.add("I prefer cats over dogs", user_id="alice", infer=False)
        assert len(result.added) == 1
        assert result.added[0].memory == "I prefer cats over dogs"

    def test_search_returns_results(self):
        mem = make_memory()
        mem.add("I love hiking in the mountains", user_id="bob", infer=False)
        mem.add("I enjoy cooking Italian food", user_id="bob", infer=False)
        results = mem.search("outdoor activities", user_id="bob")
        assert results.total > 0

    def test_user_scoping(self):
        mem = make_memory()
        mem.add("Alice's memory", user_id="alice", infer=False)
        mem.add("Bob's memory", user_id="bob", infer=False)

        alice_mems = mem.get_all(user_id="alice")
        bob_mems = mem.get_all(user_id="bob")
        assert len(alice_mems) == 1
        assert len(bob_mems) == 1
        assert alice_mems[0].user_id == "alice"
        assert bob_mems[0].user_id == "bob"

    def test_get_existing(self):
        mem = make_memory()
        result = mem.add("I work at ACME Corp", user_id="alice", infer=False)
        mid = result.added[0].id
        fetched = mem.get(mid)
        assert fetched is not None
        assert fetched.memory == "I work at ACME Corp"

    def test_get_nonexistent(self):
        mem = make_memory()
        assert mem.get("no-such-id") is None

    def test_update(self):
        mem = make_memory()
        result = mem.add("I am 25 years old", user_id="alice", infer=False)
        mid = result.added[0].id
        mem.update(mid, "I am 26 years old")
        updated = mem.get(mid)
        assert updated.memory == "I am 26 years old"

    def test_delete(self):
        mem = make_memory()
        result = mem.add("Temporary memory", user_id="alice", infer=False)
        mid = result.added[0].id
        assert mem.delete(mid) is True
        assert mem.get(mid) is None

    def test_delete_nonexistent(self):
        mem = make_memory()
        assert mem.delete("phantom-id") is False

    def test_delete_all(self):
        mem = make_memory()
        mem.add("Mem 1", user_id="alice", infer=False)
        mem.add("Mem 2", user_id="alice", infer=False)
        mem.add("Mem 3", user_id="bob", infer=False)
        count = mem.delete_all(user_id="alice")
        assert count == 2
        assert len(mem.get_all(user_id="alice")) == 0
        assert len(mem.get_all(user_id="bob")) == 1

    def test_reset(self):
        mem = make_memory()
        mem.add("Data 1", user_id="x", infer=False)
        mem.add("Data 2", user_id="y", infer=False)
        mem.reset()
        assert len(mem.get_all()) == 0

    def test_history_recorded(self):
        mem = make_memory()
        result = mem.add("Initial text", user_id="alice", infer=False)
        mid = result.added[0].id
        mem.update(mid, "Updated text")
        history = mem.history(mid)
        actions = [e["action"] for e in history]
        assert "ADD" in actions
        assert "UPDATE" in actions


class TestMemorySchemas:
    def test_memory_item_roundtrip(self):
        item = MemoryItem(
            id="test-id",
            memory="test memory",
            user_id="user1",
            memory_type=MemoryType.EPISODIC,
        )
        d = item.to_dict()
        restored = MemoryItem.from_dict(d)
        assert restored.id == item.id
        assert restored.memory == item.memory
        assert restored.memory_type == MemoryType.EPISODIC
