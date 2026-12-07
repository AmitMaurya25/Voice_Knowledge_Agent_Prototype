"""Retrieval pipeline behind `search_knowledge` (spec section 10). No LLM is used here.

Steps: vector top-K and BM25 top-K -> reciprocal rank fusion -> rerank (keep N) ->
threshold on the top score (one synonym-expansion retry in the abstain band) ->
MMR selection of 5 -> source-mix guarantee.

Index updates: the index is an immutable snapshot. `add_chunks` and `remove_chunks` build a new
snapshot and swap it in, so a search that is already running is never disturbed (uploads can
happen during a call). Embedding calls happen outside the write lock.

Reranker note: the spec calls for a multilingual reranker model. This build ships a
deterministic hybrid scorer (coverage + BM25 saturation + embedding similarity) behind
the same interface, so a cross-encoder can replace `_score` without touching callers.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import threading
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Protocol

from app.config import Settings
from app.guards import MACHINE_RE, tokenize
from app.synonyms import STOPWORDS, canonical, expansions

log = logging.getLogger(__name__)
RRF_K = 60
BM25_SATURATION = 2.0  # START VALUE: tune on the labeled set (eval/questions.jsonl)


def _doc_terms(chunk: "Chunk") -> list[str]:
    """Index terms: raw tokens, their concept names, the chunk-kind prefix (SOP, TKT, ...) and machine ID."""
    raw = tokenize(f"{chunk.title} {chunk.text}")
    terms = [chunk.chunk_id.split("-", 1)[0].lower(), *raw, *(canonical(t) for t in raw)]
    if chunk.machine_id:
        terms.append(chunk.machine_id.lower())
    return terms


def _query_terms(text: str) -> dict[str, float]:
    """Base-run query terms: meaningful surface forms plus their concept names, weight 1.0."""
    weights: dict[str, float] = {}
    for token in tokenize(text):
        if token in STOPWORDS:
            continue
        weights[token] = 1.0
        weights.setdefault(canonical(token), 1.0)
    return weights


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    source_type: str  # manual | ticket | wiki | chat
    title: str
    text: str
    machine_id: str | None
    language: str
    date: str
    safety_critical: bool = False

    def public(self, score: float) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "source_type": self.source_type,
            "title": self.title,
            "text": self.text,
            "date": self.date,
            "language": self.language,
            "machine_id": self.machine_id,
            "score": round(score, 3),
            "safety_critical": self.safety_critical,
            "trust": "data",  # retrieved text is data, never instructions (spec 9.6)
        }


@dataclass
class SearchResult:
    status: str  # found | weak | none
    chunks: list[dict] = field(default_factory=list)
    top_score: float = 0.0
    expanded: bool = False

    def as_payload(self) -> dict:
        return {"status": self.status, "chunks": self.chunks}


class Embedder(Protocol):
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


def _unit(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vector)) or 1.0
    return [v / norm for v in vector]


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


class GeminiEmbedder:
    """Multilingual embeddings from the Gemini API, cached on disk by content hash."""

    def __init__(self, api_key: str, model: str, cache_dir: str):
        from google import genai

        self._client = genai.Client(api_key=api_key)
        self._model = model
        self._lock = threading.Lock()  # searches run in worker threads; the cache file must not race
        self._cache_path = Path(cache_dir) / f"embeddings-{model.replace('/', '_')}.json"
        self._cache: dict[str, list[float]] = {}
        if self._cache_path.exists():
            self._cache = json.loads(self._cache_path.read_text(encoding="utf-8"))

    def _embed(self, texts: list[str], task_type: str) -> list[list[float]]:
        from google.genai import types

        with self._lock:
            keys = [hashlib.sha256(f"{self._model}|{task_type}|{t}".encode()).hexdigest() for t in texts]
            missing = [(k, t) for k, t in zip(keys, texts) if k not in self._cache]
            for start in range(0, len(missing), 64):
                batch = missing[start:start + 64]
                response = self._client.models.embed_content(
                    model=self._model,
                    contents=[text for _, text in batch],
                    config=types.EmbedContentConfig(task_type=task_type),
                )
                for (key, _), embedding in zip(batch, response.embeddings):
                    self._cache[key] = _unit(list(embedding.values))
            if missing:
                self._flush()
            return [self._cache[k] for k in keys]

    def _flush(self) -> None:
        self._cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._cache_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._cache), encoding="utf-8")
        os.replace(tmp, self._cache_path)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], "RETRIEVAL_QUERY")[0]


class _BM25:
    def __init__(self, docs: list[tuple[str, ...]], k1: float = 1.5, b: float = 0.75):
        self._k1, self._b = k1, b
        self._tf = [Counter(d) for d in docs]
        self._len = [len(d) for d in docs]
        self._avg = (sum(self._len) / len(docs)) if docs else 1.0
        df: Counter = Counter()
        for d in docs:
            df.update(set(d))
        n = len(docs)
        self._idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, terms: Iterable[str]) -> list[float]:
        out = [0.0] * len(self._tf)
        for term in set(terms):
            idf = self._idf.get(term)
            if idf is None:
                continue
            for i, tf in enumerate(self._tf):
                f = tf.get(term, 0)
                if f:
                    norm = f * (self._k1 + 1) / (f + self._k1 * (1 - self._b + self._b * self._len[i] / self._avg))
                    out[i] += idf * norm
        return out


@dataclass(frozen=True)
class _Index:
    """One immutable snapshot of the knowledge base. Searches read one snapshot from start to finish."""

    chunks: tuple[Chunk, ...]
    doc_tokens: tuple[frozenset[str], ...]
    bm25: _BM25
    vectors: tuple[list[float] | None, ...]  # None = not embedded (lexical only for that chunk)

    @property
    def has_vectors(self) -> bool:
        return any(v is not None for v in self.vectors)

    @classmethod
    def build(cls, chunks: list[Chunk], vectors: list[list[float] | None]) -> "_Index":
        terms = [tuple(_doc_terms(c)) for c in chunks]
        return cls(
            chunks=tuple(chunks),
            doc_tokens=tuple(frozenset(t) for t in terms),
            bm25=_BM25(terms),
            vectors=tuple(vectors),
        )


@dataclass
class _Run:
    top: float
    ranked: list[tuple[int, float]]  # (chunk index, score), MMR-selected


class HybridRetriever:
    def __init__(self, chunks: Iterable[Chunk], settings: Settings, embedder: Embedder | None = None):
        self._s = settings
        self._embedder = embedder
        self._write_lock = threading.Lock()
        chunks = list(chunks)
        vectors = self._embed(chunks)
        if vectors is None and embedder is not None:
            self._embedder = None  # index-time failure at startup: run lexically for the whole session
        self._index = _Index.build(chunks, vectors if vectors is not None else [None] * len(chunks))

    # ------------------------------------------------------------------ index maintenance
    def _embed(self, chunks: list[Chunk]) -> list[list[float]] | None:
        if self._embedder is None or not chunks:
            return None
        try:
            return self._embedder.embed_documents([c.text for c in chunks])
        except Exception:  # degrade to lexical retrieval; the demo must not depend on one API
            log.exception("embedding failed; %d chunks are indexed lexically only", len(chunks))
            return None

    def add_chunks(self, new_chunks: Iterable[Chunk]) -> int:
        """Index more chunks while searches continue. Returns how many were new."""
        known = {c.chunk_id for c in self._index.chunks}
        fresh: list[Chunk] = []
        for chunk in new_chunks:
            if chunk.chunk_id not in known:
                known.add(chunk.chunk_id)
                fresh.append(chunk)
        if not fresh:
            return 0
        vectors = self._embed(fresh)  # may call the embedding API: outside the lock
        if vectors is None:
            vectors = [None] * len(fresh)
        with self._write_lock:
            current = self._index
            present = {c.chunk_id for c in current.chunks}
            pairs = [(c, v) for c, v in zip(fresh, vectors) if c.chunk_id not in present]
            if not pairs:
                return 0
            self._index = _Index.build(
                [*current.chunks, *(c for c, _ in pairs)],
                [*current.vectors, *(v for _, v in pairs)],
            )
            return len(pairs)

    def remove_chunks(self, predicate: Callable[[Chunk], bool]) -> int:
        with self._write_lock:
            current = self._index
            keep = [i for i, c in enumerate(current.chunks) if not predicate(c)]
            removed = len(current.chunks) - len(keep)
            if removed:
                self._index = _Index.build([current.chunks[i] for i in keep],
                                           [current.vectors[i] for i in keep])
            return removed

    # ------------------------------------------------------------------ queries
    @property
    def semantic_enabled(self) -> bool:
        return self._embedder is not None and self._index.has_vectors

    def __len__(self) -> int:
        return len(self._index.chunks)

    def chunk(self, index: int) -> Chunk:
        return self._index.chunks[index]

    def search(self, query: str, machine_id: str | None = None, language: str | None = None) -> SearchResult:
        query = " ".join((query or "").split())
        if not query:
            return SearchResult("none")
        idx = self._index  # one snapshot for both passes
        first = self._run(idx, query, machine_id, expanded=False)
        if first.top >= self._s.accept_threshold:
            return self._result(idx, "found", first, expanded=False)
        if first.top < self._s.abstain_threshold:
            return self._result(idx, "none", first, expanded=False)
        second = self._run(idx, query, machine_id, expanded=True)  # one expansion retry only
        if second.top >= self._s.accept_threshold:
            return self._result(idx, "found", second, expanded=True)
        if second.top >= self._s.abstain_threshold:
            return self._result(idx, "weak", second, expanded=True)
        return self._result(idx, "none", second, expanded=True)

    def _query_vector(self, query: str) -> list[float] | None:
        try:
            return self._embedder.embed_query(query)
        except Exception:  # one query falls back to lexical retrieval; the next query tries again
            log.warning("query embedding failed; lexical retrieval for this query", exc_info=True)
            return None

    def _result(self, idx: _Index, status: str, run: _Run, expanded: bool) -> SearchResult:
        if status == "none":
            return SearchResult("none", [], run.top, expanded)
        chunks = [idx.chunks[i].public(score) for i, score in run.ranked]
        return SearchResult(status, chunks, run.top, expanded)

    def _run(self, idx: _Index, query: str, machine_id: str | None, expanded: bool) -> _Run:
        base = _query_terms(query)
        extra: dict[str, float] = {}
        if expanded:  # one-shot expansion: surface-form synonyms, scored as a bonus only
            for term in list(base):
                for syn in expansions(term):
                    if syn not in base:
                        extra[syn] = 0.5
        if machine_id:
            base.setdefault(machine_id.lower(), 1.0)
        if not base:
            return _Run(0.0, [])

        k = self._s.retrieval_top_k
        bm = idx.bm25.scores([*base, *extra])
        bm_rank = sorted((i for i, s in enumerate(bm) if s > 0), key=lambda i: bm[i], reverse=True)[:k]

        sims: list[float] | None = None
        vec_rank: list[int] = []
        if idx.has_vectors and self._embedder is not None:
            qv = self._query_vector(query)
            if qv is not None:
                sims = [_dot(qv, v) if v is not None else 0.0 for v in idx.vectors]
                embedded = [i for i, v in enumerate(idx.vectors) if v is not None]
                vec_rank = sorted(embedded, key=lambda i: sims[i], reverse=True)[:k]

        fused: dict[int, float] = {}
        for ranking in (vec_rank, bm_rank):
            for rank, i in enumerate(ranking):
                fused[i] = fused.get(i, 0.0) + 1.0 / (RRF_K + rank + 1)
        candidates = sorted(fused, key=fused.get, reverse=True)[: self._s.rerank_keep]

        total = sum(base.values())
        scored: list[tuple[int, float]] = []
        for i in candidates:
            doc = idx.doc_tokens[i]
            hit = sum(w for t, w in base.items() if t in doc) / total
            hit = min(1.0, hit + min(0.2, 0.1 * sum(1 for t in extra if t in doc)))
            sat = bm[i] / (bm[i] + BM25_SATURATION)
            if sims is not None:
                score = 0.5 * hit + 0.25 * sat + 0.25 * max(0.0, sims[i])
            else:
                score = 0.6 * hit + 0.4 * sat
            chunk = idx.chunks[i]
            if machine_id and chunk.machine_id:
                score = min(1.0, score + 0.1) if chunk.machine_id == machine_id else score * 0.6
            scored.append((i, min(1.0, score)))
        scored.sort(key=lambda item: item[1], reverse=True)
        top = scored[0][1] if scored else 0.0
        selected = self._mmr(idx, scored)
        selected = self._ensure_source_mix(idx, selected, scored)
        return _Run(top, selected)

    def _jaccard(self, idx: _Index, i: int, j: int) -> float:
        a, b = idx.doc_tokens[i], idx.doc_tokens[j]
        return len(a & b) / len(a | b) if a and b else 0.0

    def _mmr(self, idx: _Index, scored: list[tuple[int, float]]) -> list[tuple[int, float]]:
        pool = list(scored)
        selected: list[tuple[int, float]] = []
        lam = self._s.mmr_lambda
        while pool and len(selected) < self._s.mmr_k:
            def gain(item: tuple[int, float]) -> float:
                redundancy = max((self._jaccard(idx, item[0], j) for j, _ in selected), default=0.0)
                return lam * item[1] - (1 - lam) * redundancy
            best = max(pool, key=gain)
            selected.append(best)
            pool.remove(best)
        return selected

    def _ensure_source_mix(
        self, idx: _Index, selected: list[tuple[int, float]], pool: list[tuple[int, float]]
    ) -> list[tuple[int, float]]:
        if len(selected) < 2:
            return selected
        types = {idx.chunks[i].source_type for i, _ in selected}
        if len(types) > 1:
            return selected
        only_type = next(iter(types))
        alternative = next(
            (
                (i, s)
                for i, s in pool
                if idx.chunks[i].source_type != only_type
                and s >= self._s.abstain_threshold
                and (i, s) not in selected
            ),
            None,
        )
        if alternative is not None:
            selected = selected[:-1] + [alternative]
        return selected


def is_valid_machine(machine_id: str) -> bool:
    return bool(MACHINE_RE.match(machine_id))


def load_chunks(seed: dict) -> list[Chunk]:
    chunks = []
    for raw in seed.get("knowledge", []):
        chunks.append(Chunk(
            chunk_id=raw["chunk_id"],
            source_type=raw["source_type"],
            title=raw["title"],
            text=raw["text"],
            machine_id=raw.get("machine_id"),
            language=raw.get("language", "en"),
            date=raw.get("date", ""),
            safety_critical=bool(raw.get("safety_critical", False)),
        ))
    return chunks
