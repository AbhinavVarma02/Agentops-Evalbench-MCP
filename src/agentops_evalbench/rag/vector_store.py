"""Vector store abstraction with two backends.

* ``ChromaVectorStore`` — ChromaDB + OpenAI embeddings (semantic retrieval).
* ``SimpleVectorStore`` — pure-Python TF-IDF cosine similarity (zero deps).

``build_vector_store()`` picks Chroma when an OpenAI key and ChromaDB are both
available, and otherwise falls back to the Simple store. Because the evaluator
computes retrieval quality from term overlap (not from the store's internal
score), both backends produce comparable, meaningful evaluations — the Simple
store keeps the whole platform runnable offline and in CI.
"""

from __future__ import annotations

import logging
import math
import re
from collections import Counter
from pathlib import Path

from ..config import get_settings

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = {
    "the",
    "a",
    "an",
    "and",
    "or",
    "of",
    "to",
    "in",
    "is",
    "are",
    "for",
    "on",
    "at",
    "by",
    "be",
    "as",
    "it",
    "that",
    "this",
    "with",
    "from",
    "was",
    "were",
    "what",
    "which",
    "who",
    "how",
    "when",
    "must",
    "will",
    "can",
    "may",
}


def _tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if len(t) > 1 and t not in _STOPWORDS]


class BaseVectorStore:
    """Common interface shared by both backends."""

    backend: str = "base"
    needs_indexing: bool = True

    def add_texts(self, texts: list[str]) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    def reset(self) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    def prune_other_versions(self) -> None:
        """Remove stale replaced corpus versions. No-op for stores without them."""

    def query(self, text: str, k: int = 4) -> list[tuple[str, float]]:  # pragma: no cover
        raise NotImplementedError


class SimpleVectorStore(BaseVectorStore):
    """TF-IDF cosine similarity retriever with no external dependencies."""

    backend = "simple"

    def __init__(self) -> None:
        self._texts: list[str] = []
        self._tfs: list[Counter] = []
        self._df: Counter = Counter()  # document frequency per term
        self._n = 0

    def reset(self) -> None:
        """Remove every text from this in-memory store."""
        self._texts.clear()
        self._tfs.clear()
        self._df.clear()
        self._n = 0

    def add_texts(self, texts: list[str]) -> None:
        for t in texts:
            tf = Counter(_tokenize(t))
            self._texts.append(t)
            self._tfs.append(tf)
            for term in tf:
                self._df[term] += 1
            self._n += 1

    def _idf(self, term: str) -> float:
        # Smoothed inverse document frequency.
        return math.log((1 + self._n) / (1 + self._df.get(term, 0))) + 1.0

    def _weighted(self, tf: Counter) -> dict[str, float]:
        return {term: freq * self._idf(term) for term, freq in tf.items()}

    def query(self, text: str, k: int = 4) -> list[tuple[str, float]]:
        if not self._texts:
            return []
        qv = self._weighted(Counter(_tokenize(text)))
        qnorm = math.sqrt(sum(v * v for v in qv.values())) or 1.0

        scored: list[tuple[str, float]] = []
        for idx, tf in enumerate(self._tfs):
            dv = self._weighted(tf)
            dnorm = math.sqrt(sum(v * v for v in dv.values())) or 1.0
            dot = sum(qv.get(term, 0.0) * val for term, val in dv.items())
            scored.append((self._texts[idx], dot / (qnorm * dnorm)))

        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:k]


class ChromaVectorStore(BaseVectorStore):
    """ChromaDB-backed store using OpenAI embeddings.

    Collections are **project- and content-scoped**: the active collection name is
    ``{base}_{fingerprint16}``. A corpus change therefore maps to a *new* collection
    name, so building (or ``reset``-ing) a replacement never touches the currently
    active collection of a *different* fingerprint. The old corpus stays intact and
    usable until the replacement is fully built and verified, and stale versions are
    removed only afterwards via :meth:`prune_other_versions`.
    """

    backend = "chromadb"

    def __init__(
        self,
        collection_name: str,
        persist_dir: Path,
        embedding_model: str,
        api_key: str,
        corpus_fingerprint: str | None = None,
        expected_count: int | None = None,
    ) -> None:
        import chromadb  # lazy import (optional dependency)
        from openai import OpenAI

        persist_dir.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(persist_dir))
        self._base_name = collection_name
        self._fingerprint = corpus_fingerprint
        self._expected_count = expected_count
        # Content-addressed collection name: a corpus change -> a new collection.
        self._active_name = (
            f"{collection_name}_{corpus_fingerprint[:16]}"
            if corpus_fingerprint
            else collection_name
        )
        self._collection = self._client.get_or_create_collection(self._active_name)
        count = self._collection.count()
        # Reuse only a fully-built collection. A partially-built (interrupted) one
        # has count != expected and is rebuilt; it was never a valid active corpus.
        self.needs_indexing = not (
            count > 0 and (expected_count is None or count == expected_count)
        )
        self._openai = OpenAI(api_key=api_key)
        self._embedding_model = embedding_model
        self._count = 0 if self.needs_indexing else count

    def reset(self) -> None:
        """Delete and recreate only the fingerprint-scoped *active* collection.

        Safe because a ``needs_indexing`` fingerprint collection is never the live
        corpus (the live corpus of a different fingerprint has a different name).
        """
        try:
            self._client.delete_collection(self._active_name)
        except Exception:  # noqa: BLE001 - collection may not exist yet
            pass
        self._collection = self._client.create_collection(self._active_name)
        self._count = 0
        self.needs_indexing = True

    def prune_other_versions(self) -> None:
        """Best-effort removal of superseded corpus versions for this project.

        Deletes ``{base}`` and ``{base}_*`` collections except the active one. Only
        call this *after* the replacement is active and any DB change is committed.
        """
        prefix = f"{self._base_name}_"
        try:
            names = [c.name for c in self._client.list_collections()]
        except Exception:  # noqa: BLE001 - never fail cleanup
            return
        for name in names:
            if name == self._active_name:
                continue
            if name == self._base_name or name.startswith(prefix):
                try:
                    self._client.delete_collection(name)
                except Exception:  # noqa: BLE001 - best effort
                    pass

    def _embed(self, texts: list[str]) -> list[list[float]]:
        resp = self._openai.embeddings.create(model=self._embedding_model, input=texts)
        return [item.embedding for item in resp.data]

    def add_texts(self, texts: list[str]) -> None:
        if not texts:
            return
        embeddings = self._embed(list(texts))
        ids = [f"chunk-{self._count + i}" for i in range(len(texts))]
        self._collection.add(ids=ids, documents=list(texts), embeddings=embeddings)
        self._count += len(texts)
        if self._fingerprint is not None:
            self._collection.modify(metadata={"corpus_fingerprint": self._fingerprint})
        self.needs_indexing = False

    def query(self, text: str, k: int = 4) -> list[tuple[str, float]]:
        q_emb = self._embed([text])[0]
        res = self._collection.query(query_embeddings=[q_emb], n_results=k)
        docs = (res.get("documents") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]
        out: list[tuple[str, float]] = []
        for doc, dist in zip(docs, dists, strict=False):
            # Convert a distance into a rough 0..1 similarity for display.
            sim = 1.0 / (1.0 + float(dist)) if dist is not None else 0.0
            out.append((doc, sim))
        return out


def build_vector_store(
    collection_name: str = "agentops_eval",
    use_openai: bool | None = None,
    corpus_fingerprint: str | None = None,
    expected_count: int | None = None,
) -> BaseVectorStore:
    """Return the best available vector store.

    Falls back to ``SimpleVectorStore`` if OpenAI/ChromaDB are unavailable or
    error out, so retrieval always works.
    """
    settings = get_settings()
    if use_openai is None:
        use_openai = settings.has_openai_key

    if use_openai:
        try:
            store = ChromaVectorStore(
                collection_name=collection_name,
                persist_dir=settings.chroma_dir,
                embedding_model=settings.default_embedding_model,
                api_key=settings.openai_api_key.get_secret_value(),
                corpus_fingerprint=corpus_fingerprint,
                expected_count=expected_count,
            )
            logger.info("Using ChromaDB vector store (OpenAI embeddings).")
            return store
        except Exception as exc:  # noqa: BLE001 - fall back on any failure
            logger.warning("ChromaDB unavailable (%s); falling back to SimpleVectorStore.", exc)

    logger.info("Using SimpleVectorStore (TF-IDF, offline).")
    return SimpleVectorStore()


def collection_name_for_project(project_id: int) -> str:
    """Return the stable, collision-safe Chroma collection for one project."""
    if project_id <= 0:
        raise ValueError("project_id must be a positive integer")
    return f"agentops_project_{project_id}"
