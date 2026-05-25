"""Tests for the LangMem memory system (no external dependencies required)."""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest

from langmem.memory_store import MemoryStore
from langmem.memory_manager import MemoryManager
from langmem.reflection import ReflectionEngine
from langmem.schemas import Memory, MemoryNamespace, KnowledgeTriple
from langmem.storage.in_memory import InMemoryStorage
from langmem.utils.formatting import (
    format_memories_as_context,
    truncate_memories,
    memories_to_numbered_list,
)


class TestMemoryNamespace:
    def test_as_dict_excludes_none(self):
        ns = MemoryNamespace(user_id="alice")
        d = ns.as_dict()
        assert "user_id" in d
        assert "thread_id" not in d

    def test_hash(self):
        ns1 = MemoryNamespace(user_id="alice")
        ns2 = MemoryNamespace(user_id="alice")
        assert hash(ns1) == hash(ns2)


class TestInMemoryStorage:
    def _storage(self) -> InMemoryStorage:
        return InMemoryStorage()

    def test_put_and_get(self):
        storage = self._storage()
        mem = Memory(id="m1", content="hello")
        storage.put(mem)
        result = storage.get("m1")
        assert result is not None
        assert result.content == "hello"

    def test_get_missing(self):
        storage = self._storage()
        assert storage.get("nope") is None

    def test_delete(self):
        storage = self._storage()
        storage.put(Memory(id="m1", content="x"))
        assert storage.delete("m1") is True
        assert storage.get("m1") is None

    def test_delete_missing(self):
        storage = self._storage()
        assert storage.delete("ghost") is False

    def test_list_all(self):
        storage = self._storage()
        storage.put(Memory(id="a", content="A"))
        storage.put(Memory(id="b", content="B"))
        items = storage.list()
        assert len(items) == 2

    def test_namespace_filter(self):
        storage = self._storage()
        ns_alice = MemoryNamespace(user_id="alice")
        ns_bob = MemoryNamespace(user_id="bob")
        storage.put(Memory(id="a", content="Alice", namespace=ns_alice))
        storage.put(Memory(id="b", content="Bob", namespace=ns_bob))
        alice_items = storage.list(namespace=ns_alice)
        assert len(alice_items) == 1
        assert alice_items[0].content == "Alice"

    def test_vector_search(self):
        import math
        storage = self._storage()
        mem_a = Memory(id="a", content="A")
        mem_b = Memory(id="b", content="B")
        # vec_a points right, vec_b points up
        storage.put(mem_a, vector=[1.0, 0.0])
        storage.put(mem_b, vector=[0.0, 1.0])
        results = storage.search_by_vector([1.0, 0.0], limit=2)
        assert results[0][0].id == "a"
        assert results[0][1] > results[1][1]

    def test_count(self):
        storage = self._storage()
        ns = MemoryNamespace(user_id="x")
        storage.put(Memory(id="1", content="a", namespace=ns))
        storage.put(Memory(id="2", content="b", namespace=ns))
        storage.put(Memory(id="3", content="c"))
        assert storage.count(ns) == 2
        assert storage.count() == 3

    def test_clear_scoped(self):
        storage = self._storage()
        ns = MemoryNamespace(user_id="x")
        storage.put(Memory(id="1", content="a", namespace=ns))
        storage.put(Memory(id="2", content="b"))
        deleted = storage.clear(ns)
        assert deleted == 1
        assert storage.count() == 1

    def test_clear_all(self):
        storage = self._storage()
        storage.put(Memory(id="1", content="a"))
        storage.put(Memory(id="2", content="b"))
        storage.clear()
        assert storage.count() == 0


class TestMemoryStore:
    def _store(self) -> MemoryStore:
        return MemoryStore()  # no embedder → keyword search

    def test_put_and_get(self):
        store = self._store()
        mem = store.put("Alice loves Python")
        fetched = store.get(mem.id)
        assert fetched is not None
        assert fetched.content == "Alice loves Python"

    def test_access_count_increments(self):
        store = self._store()
        mem = store.put("test")
        store.get(mem.id)
        store.get(mem.id)
        fetched = store.get(mem.id)
        assert fetched.access_count >= 2

    def test_update(self):
        store = self._store()
        mem = store.put("old content")
        store.update(mem.id, "new content")
        updated = store.get(mem.id)
        assert updated.content == "new content"

    def test_delete(self):
        store = self._store()
        mem = store.put("to delete")
        assert store.delete(mem.id) is True
        assert store.get(mem.id) is None

    def test_keyword_search(self):
        store = self._store()
        ns = MemoryNamespace(user_id="carol")
        store.put("Carol loves hiking", namespace=ns)
        store.put("Carol uses Python daily", namespace=ns)
        store.put("Nothing relevant here", namespace=ns)
        result = store.search("Python", namespace=ns)
        assert any("Python" in m.content for m in result.memories)

    def test_namespace_scoping(self):
        store = self._store()
        ns_a = MemoryNamespace(user_id="alice")
        ns_b = MemoryNamespace(user_id="bob")
        store.put("Alice memory", namespace=ns_a)
        store.put("Bob memory", namespace=ns_b)
        assert store.count(ns_a) == 1
        assert store.count(ns_b) == 1

    def test_as_context_empty(self):
        store = self._store()
        assert store.as_context("anything") == ""

    def test_as_context_with_memories(self):
        store = self._store()
        ns = MemoryNamespace(user_id="dave")
        store.put("Dave is a developer", namespace=ns)
        ctx = store.as_context("developer", namespace=ns)
        assert "Dave is a developer" in ctx

    def test_clear(self):
        store = self._store()
        ns = MemoryNamespace(user_id="erin")
        store.put("mem1", namespace=ns)
        store.put("mem2", namespace=ns)
        deleted = store.clear(ns)
        assert deleted == 2
        assert store.count(ns) == 0


class TestMemoryManager:
    def _manager(self) -> MemoryManager:
        store = MemoryStore()
        return MemoryManager(
            store=store,
            namespace=MemoryNamespace(user_id="frank"),
        )

    def test_remember_and_list(self):
        mgr = self._manager()
        mgr.remember("Frank is an architect")
        mgr.remember("Frank uses Go")
        mems = mgr.list_memories()
        assert len(mems) == 2

    def test_forget(self):
        mgr = self._manager()
        mem = mgr.remember("Temporary")
        result = mgr.forget(mem.id)
        assert result is True
        assert len(mgr.list_memories()) == 0

    def test_forget_all(self):
        mgr = self._manager()
        mgr.remember("A")
        mgr.remember("B")
        count = mgr.forget_all()
        assert count == 2
        assert len(mgr.list_memories()) == 0

    def test_get_context_no_memories(self):
        mgr = self._manager()
        assert mgr.get_context("anything") == ""

    def test_get_context_with_memories(self):
        mgr = self._manager()
        mgr.remember("Frank builds microservices")
        ctx = mgr.get_context("microservices")
        assert "Frank" in ctx

    def test_process_turn_no_llm(self):
        mgr = self._manager()
        # Without LLM, no memories extracted automatically
        new_mems = mgr.process_turn("user says x", "assistant says y")
        assert new_mems == []

    def test_working_memory(self):
        mgr = self._manager()
        mgr.remember("A")
        mgr.remember("B")
        mgr.get_context("A")  # populates working memory
        wm = mgr.working_memory()
        assert len(wm) > 0


class TestReflectionEngine:
    def _engine(self) -> ReflectionEngine:
        store = MemoryStore()
        return ReflectionEngine(store)  # no LLM → empty results from JSON calls

    def test_prune_low_importance(self):
        store = MemoryStore()
        ns = MemoryNamespace(user_id="grace")
        store.put("important", namespace=ns, importance=0.9)
        store.put("trivial", namespace=ns, importance=0.1)
        engine = ReflectionEngine(store)
        pruned = engine.prune_low_importance(namespace=ns, threshold=0.5)
        assert pruned == 1
        assert store.count(ns) == 1

    def test_consolidate_no_llm(self):
        store = MemoryStore()
        engine = ReflectionEngine(store)
        # No LLM: should return zero actions without crashing
        result = engine.consolidate()
        assert result["merged"] == 0
        assert result["deleted"] == 0

    def test_summarize_no_llm(self):
        store = MemoryStore()
        engine = ReflectionEngine(store)
        messages = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there"},
        ]
        summary = engine.summarize_conversation(messages)
        assert summary.message_count == 2
        assert summary.summary == ""  # no LLM → empty


class TestFormattingUtils:
    def _make_memories(self, count: int) -> list[Memory]:
        return [Memory(id=str(i), content=f"Memory {i}" * 10) for i in range(count)]

    def test_format_empty(self):
        assert format_memories_as_context([]) == ""

    def test_format_basic(self):
        mems = [Memory(id="1", content="Alice uses Python")]
        ctx = format_memories_as_context(mems)
        assert "Alice uses Python" in ctx

    def test_format_truncation(self):
        mems = self._make_memories(100)
        ctx = format_memories_as_context(mems, max_chars=200)
        assert "truncated" in ctx

    def test_truncate_memories_by_budget(self):
        mems = [Memory(id=str(i), content="x" * 100) for i in range(10)]
        truncated = truncate_memories(mems, max_tokens=2, chars_per_token=100.0)
        assert len(truncated) <= 2

    def test_numbered_list(self):
        mems = [Memory(id="a", content="First"), Memory(id="b", content="Second")]
        result = memories_to_numbered_list(mems)
        assert "1. First" in result
        assert "2. Second" in result
