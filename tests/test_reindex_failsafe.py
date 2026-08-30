"""Failure-safety of the ChromaDB reindex path, exercised with a fake client.

These tests drive the *real* ``ChromaVectorStore`` logic (collection naming,
``needs_indexing``, ``reset``, ``add_texts``, ``prune_other_versions``) against an
injected in-memory fake ``chromadb`` + ``openai`` so we can prove the failure modes
without any live OpenAI embedding calls or a real ChromaDB install.
"""

from __future__ import annotations

import sys
import types

import pytest

from agentops_evalbench.rag.vector_store import ChromaVectorStore

F1 = "a" * 32  # corpus fingerprint "version 1"
F2 = "b" * 32  # corpus fingerprint "version 2" (corpus changed)
G1 = "c" * 32  # a second project's fingerprint


class _FakeCollection:
    def __init__(self, name: str) -> None:
        self.name = name
        self.metadata: dict = {}
        self._docs: list[str] = []

    def count(self) -> int:
        return len(self._docs)

    def add(self, ids, documents, embeddings) -> None:  # noqa: ARG002
        self._docs.extend(documents)

    def modify(self, metadata=None) -> None:
        if metadata:
            self.metadata.update(metadata)

    def query(self, *args, **kwargs):  # pragma: no cover - not exercised here
        return {"documents": [list(self._docs)], "distances": [[0.0] * len(self._docs)]}


class _FakeClient:
    def __init__(self) -> None:
        self.collections: dict[str, _FakeCollection] = {}

    def get_or_create_collection(self, name: str) -> _FakeCollection:
        return self.collections.setdefault(name, _FakeCollection(name))

    def create_collection(self, name: str) -> _FakeCollection:
        self.collections[name] = _FakeCollection(name)
        return self.collections[name]

    def delete_collection(self, name: str) -> None:
        del self.collections[name]  # raises KeyError if missing (like chromadb)

    def list_collections(self) -> list[_FakeCollection]:
        return list(self.collections.values())


class _FakeEmbeddings:
    fail = False

    def create(self, model, input):  # noqa: A002 - mirror openai signature
        if _FakeEmbeddings.fail:
            raise RuntimeError("embedding backend unavailable")
        return types.SimpleNamespace(
            data=[types.SimpleNamespace(embedding=[float(len(t) % 5), 1.0]) for t in input]
        )


class _FakeOpenAI:
    def __init__(self, api_key: str | None = None) -> None:  # noqa: ARG002
        self.embeddings = _FakeEmbeddings()


@pytest.fixture
def chroma_env(tmp_path, monkeypatch):
    """Inject a shared fake ``chromadb``/``openai`` and return the fake client."""
    shared = {}

    def _persistent_client(path):
        return shared.setdefault(path, _FakeClient())

    fake_chromadb = types.ModuleType("chromadb")
    fake_chromadb.PersistentClient = _persistent_client
    fake_openai = types.ModuleType("openai")
    fake_openai.OpenAI = _FakeOpenAI

    monkeypatch.setitem(sys.modules, "chromadb", fake_chromadb)
    monkeypatch.setitem(sys.modules, "openai", fake_openai)
    _FakeEmbeddings.fail = False

    def _store(base: str, fingerprint: str, expected_count: int) -> ChromaVectorStore:
        return ChromaVectorStore(
            collection_name=base,
            persist_dir=tmp_path,
            embedding_model="fake-embed",
            api_key="",
            corpus_fingerprint=fingerprint,
            expected_count=expected_count,
        )

    # Return both the factory and a way to inspect the shared client.
    def _client() -> _FakeClient:
        return shared[str(tmp_path)]

    return _store, _client


def _build(store: ChromaVectorStore, texts: list[str]) -> None:
    if store.needs_indexing:
        store.reset()
        store.add_texts(texts)


def test_successful_replacement_and_reuse(chroma_env):
    make_store, client = chroma_env
    store1 = make_store("proj1", F1, expected_count=2)
    assert store1.needs_indexing is True
    _build(store1, ["chunk one", "chunk two"])
    assert client().collections[f"proj1_{F1[:16]}"].count() == 2

    # Rebuilding the same corpus reuses the complete collection (no reindex).
    store1b = make_store("proj1", F1, expected_count=2)
    assert store1b.needs_indexing is False


def test_failed_replacement_preserves_previous_corpus(chroma_env):
    make_store, client = chroma_env
    _build(make_store("proj1", F1, expected_count=2), ["chunk one", "chunk two"])
    old_name = f"proj1_{F1[:16]}"

    # Corpus changed -> new fingerprint/name. Constructing the replacement must not
    # touch the still-active old collection.
    store2 = make_store("proj1", F2, expected_count=2)
    assert store2.needs_indexing is True
    assert client().collections[old_name].count() == 2  # old corpus untouched

    # Embedding fails mid-replacement.
    _FakeEmbeddings.fail = True
    store2.reset()
    with pytest.raises(RuntimeError):
        store2.add_texts(["new one", "new two"])

    # The previous corpus is fully intact and still the only complete collection.
    assert client().collections[old_name].count() == 2
    assert client().collections[f"proj1_{F2[:16]}"].count() == 0


def test_successful_replacement_then_prune_removes_old_version(chroma_env):
    make_store, client = chroma_env
    _build(make_store("proj1", F1, expected_count=2), ["chunk one", "chunk two"])
    store2 = make_store("proj1", F2, expected_count=2)
    _build(store2, ["new one", "new two"])
    assert client().collections[f"proj1_{F2[:16]}"].count() == 2

    store2.prune_other_versions()
    names = set(client().collections)
    assert f"proj1_{F2[:16]}" in names  # active kept
    assert f"proj1_{F1[:16]}" not in names  # superseded version removed


def test_prune_is_project_isolated(chroma_env):
    make_store, client = chroma_env
    _build(make_store("proj1", F1, expected_count=1), ["a-only"])
    store_b = make_store("proj2", G1, expected_count=1)
    _build(store_b, ["b-only"])

    # Pruning project 2 must never delete project 1's collection.
    store_b.prune_other_versions()
    assert f"proj1_{F1[:16]}" in client().collections
    assert f"proj2_{G1[:16]}" in client().collections
