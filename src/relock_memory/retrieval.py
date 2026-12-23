"""Retrieval over *active* item versions only.

Superseded versions are never candidates, so a corrected instruction and the
instruction it replaced can never be retrieved together. The default retriever
is a dependency-free BM25, which finds items by the words they share with the query.
Pass ``embed=``, any embedding function, to also find them by meaning, or implement
:class:`Retriever` yourself.

Retrievers that set ``supports_candidates = True`` also accept
``rank(query, items, k, candidates=ids)``: ``items`` is the full active set (so an
index built on it stays warm) and only items whose id is in ``candidates`` are
returned. :class:`~relock_memory.memory.Memory` uses it for ``kinds`` / ``tags``
filters and falls back to passing the filtered list to other retrievers.
"""

from __future__ import annotations

import heapq
import logging
import math
import sys
import threading
import time
from array import array
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from typing import Protocol, runtime_checkable

from ._util import truncate
from ._words import search_terms
from .signals import _status_code
from .types import Item

log = logging.getLogger("relock_memory")

EmbedFn = Callable[[list[str]], list[list[float]]]


@runtime_checkable
class Retriever(Protocol):
    def rank(self, query: str, items: Sequence[Item], k: int) -> list[tuple[Item, float]]: ...


class Snapshot(tuple[Item, ...]):
    """The active items, ordered by id, and how they differ from the ``previous`` snapshot.

    An index that last saw ``previous`` applies ``changes`` (id -> new item, or ``None`` when it
    left the set) instead of comparing every item. To other retrievers it is a plain tuple.
    """

    token: object
    previous: object = None
    """The previous snapshot's ``token`` (not the snapshot: that would keep every old one alive)."""
    changes: Mapping[str, Item | None]

    @classmethod
    def of(cls, items: Iterable[Item], previous: Snapshot | None = None,
           changes: Mapping[str, Item | None] | None = None) -> Snapshot:
        snap = cls(items)
        snap.token = object()
        snap.previous = previous.token if previous is not None else None
        snap.changes = changes or {}
        return snap


class BM25Retriever:
    """Okapi BM25 over title, key, tags, tools and clause text.

    Forms of an English word match each other ("refunds" finds "refund"), ``getOrders`` finds
    ``get_orders``, and languages written without spaces are matched by pairs of characters. To split
    words your own way, pass ``tokenizer``, a function from text to a list of words.

    The index is inverted and updated incrementally: each new item version is tokenised once,
    and items that left the set are removed, so a rewrite does not rebuild the index.

    Queries read the rarest terms first. Once the terms left to read can't lift a new item into
    the top ``k``, only the items still in the running are scored on them, so a word that
    occurs everywhere costs little. The result is the same as scoring every item. A very long
    query is ranked on its ``max_query_terms`` most informative distinct words. Thread-safe.
    """

    supports_candidates = True

    def __init__(self, k1: float = 1.4, b: float = 0.75, title_boost: int = 2, *,
                 max_query_terms: int = 64, tokenizer: Callable[[str], list[str]] = search_terms) -> None:
        if max_query_terms < 1:
            raise ValueError("max_query_terms must be at least 1")
        self.k1, self.b, self.title_boost = k1, b, title_boost
        self.max_query_terms = max_query_terms
        self.tokenizer = tokenizer
        self._lock = threading.Lock()
        self._docs: dict[str, Item] = {}
        self._lengths: dict[str, int] = {}  # item id -> document length in tokens
        self._terms: dict[str, tuple[str, ...]] = {}  # item id -> its distinct terms (to remove it)
        self._postings: dict[str, dict[str, int]] = {}  # term -> {item id: term frequency}
        # Bounds for pruning. Removing items leaves them loose, which is safe: never too tight.
        self._max_tf: dict[str, int] = {}
        self._min_length = 0
        self._total = 0
        self._synced: Sequence[Item] | None = None

    def _doc_tokens(self, item: Item) -> list[str]:
        toks = list(self.tokenizer(item.search_text()))
        toks += self.tokenizer(item.title) * (self.title_boost - 1)
        return toks

    def _add(self, item: Item) -> None:
        tf = Counter(self._doc_tokens(item))
        length = sum(tf.values())
        item_id = item.id
        self._min_length = min(self._min_length, length) if self._docs else length
        self._docs[item_id] = item
        self._lengths[item_id] = length
        self._total += length
        terms = []
        for term, f in tf.items():
            # One copy of each word for the whole index, not one per item that uses it.
            term = sys.intern(term)
            terms.append(term)
            self._postings.setdefault(term, {})[item_id] = f
            if f > self._max_tf.get(term, 0):
                self._max_tf[term] = f
        self._terms[item_id] = tuple(terms)

    def _remove(self, item_id: str) -> None:
        del self._docs[item_id]
        self._total -= self._lengths.pop(item_id)
        for term in self._terms.pop(item_id):
            posting = self._postings[term]
            del posting[item_id]
            if not posting:
                del self._postings[term], self._max_tf[term]

    def _put(self, item: Item) -> None:
        known = self._docs.get(item.id)
        if known is not None and known.version == item.version:
            self._docs[item.id] = item  # same version, same text; keep the caller's copy
            return
        if known is not None:
            self._remove(item.id)
        self._add(item)

    def _sync(self, items: Sequence[Item]) -> None:
        # A tuple can't change, so the same tuple object means the same set (Memory passes its
        # cached tuple). Any other sequence is compared item by item.
        if isinstance(items, tuple) and items is self._synced:
            return
        if (isinstance(items, Snapshot) and isinstance(self._synced, Snapshot)
                and items.previous is self._synced.token):
            for item_id, item in items.changes.items():
                if item is not None:
                    self._put(item)
                elif item_id in self._docs:
                    self._remove(item_id)
        else:
            current = {i.id for i in items}
            for item_id in [i for i in self._docs if i not in current]:
                self._remove(item_id)
            for item in items:
                if self._docs.get(item.id) is not item:
                    self._put(item)
        self._synced = items if isinstance(items, tuple) else None

    def _query_terms(self, counts: Counter[str], n: int) -> list[tuple[float, str, dict[str, int]]]:
        """``(weight, term, posting)`` of the query terms some item has, in query order."""
        found = []
        for term, qf in counts.items():
            posting = self._postings.get(term)
            if posting:
                df = len(posting)
                found.append((qf * math.log(1 + (n - df + 0.5) / (df + 0.5)) * (self.k1 + 1), term, posting))
        if len(found) > self.max_query_terms:
            keep = {t for _, t, _ in heapq.nsmallest(self.max_query_terms, found, key=lambda x: (-x[0], x[1]))}
            found = [x for x in found if x[1] in keep]
        return found

    def rank(self, query: str, items: Sequence[Item], k: int, *,
             candidates: Collection[str] | None = None) -> list[tuple[Item, float]]:
        return self._search(query, items, k, candidates)[0]

    def relevance(self, query: str, items: Sequence[Item], k: int, *,
                  candidates: Collection[str] | None = None) -> list[tuple[Item, float]]:
        """Like :meth:`rank`, with scores from 0 to 1: how much of what the query says the item covers.

        Rare words say more than common ones, and a word no item has counts as not covered. So a query
        in somebody's own words, with little in common with any item, gives every item a low score.
        """
        found, most = self._search(query, items, k, candidates)
        return [(item, score / most) for item, score in found]

    def _search(self, query: str, items: Sequence[Item], k: int, candidates: Collection[str] | None,
                ) -> tuple[list[tuple[Item, float]], float]:
        """The best items, and what an item that covers the whole query would score."""
        if not items or k < 1:
            return [], 1.0
        counts = Counter(self.tokenizer(query))  # outside the lock: the query can be long
        if candidates is not None and not isinstance(candidates, (set, frozenset, dict)):
            candidates = set(candidates)
        with self._lock:
            self._sync(items)
            n = len(self._docs)
            avg = (self._total / n) if n and self._total else 1.0
            fixed, per_token = self.k1 * (1 - self.b), self.k1 * self.b / avg  # length normalisation
            terms = self._query_terms(counts, n)
            unknown = sum(qf for term, qf in counts.items() if term not in self._postings)
            most = sum(w for w, _, _ in terms) + unknown * math.log(1 + (n + 0.5) / 0.5) * (self.k1 + 1)
            lengths = self._lengths
            norm_min = fixed + per_token * self._min_length
            # The most each term can add to any item's score.
            plan = sorted(((w * self._max_tf[t] / (self._max_tf[t] + norm_min), w, posting)
                           for w, t, posting in terms), key=lambda x: -x[0])
            left = sum(x[0] for x in plan)
            done = 0.0
            scores: dict[str, float] = {}
            closed = False  # True once no item outside ``scores`` can reach the top k
            for bound, w, posting in plan:
                if closed:
                    for item_id in scores:
                        f = posting.get(item_id)
                        if f:
                            scores[item_id] += w * f / (f + fixed + per_token * lengths[item_id])
                elif candidates is not None and len(candidates) < len(posting):
                    for item_id in candidates:
                        f = posting.get(item_id)
                        if f:
                            scores[item_id] = scores.get(item_id, 0.0) + w * f / (
                                f + fixed + per_token * lengths[item_id])
                else:
                    get = scores.get
                    for item_id, f in posting.items():
                        if candidates is None or item_id in candidates:
                            scores[item_id] = get(item_id, 0.0) + w * f / (f + fixed + per_token * lengths[item_id])
                left -= bound
                done += bound
                # ``done`` caps every score so far: skip looking for the k-th best when it can't help.
                if len(scores) > 4 * k and left < done:
                    floor = heapq.nlargest(k, scores.values())[-1] - 1e-9 * (done + left)
                    if left < floor:
                        closed = True
                        scores = {i: s for i, s in scores.items() if s + left >= floor}
            # Score the finalists again, adding terms in query order: rounding, and so ties, then
            # don't depend on the order the terms were read in.
            final = []
            for item_id in scores:
                norm = fixed + per_token * lengths[item_id]
                score = 0.0
                for w, _term, posting in terms:
                    f = posting.get(item_id)
                    if f:
                        score += w * f / (f + norm)
                final.append((item_id, score))
            top = heapq.nsmallest(k, final, key=lambda x: (-x[1], x[0]))
            return [(self._docs[item_id], s) for item_id, s in top], most or 1.0


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


_dot = getattr(math, "sumprod", _dot)  # Python 3.12+: several times faster

_Vector = tuple[int, "array[float]", "float | None", float]
"""An item's version, its embedding, that vector's length (``None`` if it can't be used) and until when
this holds: a text that was refused is tried again after a while."""
_QUERY_END = 1500
_REFUSED_S = 600.0


def _about_the_text(error: BaseException) -> bool:
    """Whether an embeddings endpoint refused this very text, as too long or malformed. Anything else,
    such as an outage, a wrong key or spent credit, says nothing about it."""
    status = _status_code(error)
    if status is None and error.__cause__ is not None:
        status = _status_code(error.__cause__)
    return status in (400, 413, 422)


def _norm(vec: Sequence[float]) -> float | None:
    size = math.sqrt(_dot(vec, vec)) if all(map(math.isfinite, vec)) else math.nan
    return size if math.isfinite(size) else None


class EmbeddingRetriever:
    """Cosine similarity with any ``embed(list[str]) -> list[vector]`` function.

    The vector of each item's latest version is cached in-process, so a version is embedded once.
    Items are embedded at most ``batch_size`` at a time, and a failed request loses only its own
    batch. An item the model refuses (too long, say), or returns something unusable for, is left out
    of this search, with a warning, and doesn't stop the others. Scoring is
    pure Python, which suits up to a few thousand items: beyond that, plug in a
    :class:`Retriever` backed by a vector index (pgvector, FAISS, a vector DB).
    """

    supports_candidates = True

    def __init__(self, embed: EmbedFn, min_score: float = 0.0, *, batch_size: int = 256) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        self.embed = embed
        self.min_score = min_score
        self.batch_size = batch_size
        self._cache: dict[str, _Vector] = {}  # by item id, for the version embedded last
        self._warned = False
        self._lock = threading.Lock()

    def _vectors(self, items: Sequence[Item], *, prune: bool) -> list[_Vector]:
        with self._lock:
            # Another query can prune the shared cache while this one waits on embed().
            local = {i.id: v for i in items if (v := self._cache.get(i.id)) is not None and v[0] == i.version
                     and v[3] > time.monotonic()}
        missing = [i for i in items if i.id not in local]
        refusals = [0]
        accepted = any(v[3] == math.inf for v in local.values())
        for at in range(0, len(missing), self.batch_size):  # outside the lock: usually a network call
            batch = missing[at:at + self.batch_size]
            done: dict[str, _Vector] = {}
            try:
                self._embed_items(batch, refusals, done)
            finally:  # what was found out before a failure is kept, so that the next search gets further
                accepted = accepted or any(v[3] == math.inf for v in done.values())
                if accepted:
                    local.update(done)
                    with self._lock:
                        self._cache.update(done)
            if not accepted:  # then it isn't about any one of these texts
                raise RuntimeError("the embedding model refused the text of every item")
        with self._lock:
            if prune:
                self._cache = local
            else:
                self._cache.update(local)
        return [local[i.id] for i in items]

    def _embed_items(self, batch: Sequence[Item], refusals: list[int], done: dict[str, _Vector]) -> None:
        """Put a vector for each item in ``done``, an empty one for an item the model refuses. The refused
        item is found by halving the batch. Any other failure, such as an outage, is the caller's."""
        try:
            vecs = list(self.embed([i.search_text() for i in batch]))
        except Exception as e:
            refusals[0] += 1
            if not _about_the_text(e):
                raise
            if refusals[0] > 64:  # enough for one search. Not from e: that would read as one bad text
                raise RuntimeError(f"the embedding model refused too many items ({truncate(str(e), 200)})") from None
            if len(batch) == 1:
                self._unusable(batch[0], f"{type(e).__name__}: {truncate(str(e), 200)}")
                done[batch[0].id] = (batch[0].version, array("d"), None, time.monotonic() + _REFUSED_S)
                return
            half = len(batch) // 2
            self._embed_items(batch[:half], refusals, done)
            self._embed_items(batch[half:], refusals, done)
            return
        if len(vecs) != len(batch):
            raise ValueError(f"embed returned {len(vecs)} vectors for {len(batch)} items")
        for i, v in zip(batch, vecs):
            vec = array("d", v)  # a quarter of a list's memory
            done[i.id] = (i.version, vec, _norm(vec), math.inf)

    def _unusable(self, item: Item, why: str) -> None:
        level, self._warned = (logging.DEBUG if self._warned else logging.WARNING), True
        log.log(level, "relock: %s has no usable embedding (%s), so it is found by its words only. (Only the first "
                       "such item is logged as a warning.)", item.ref, why)

    def rank(self, query: str, items: Sequence[Item], k: int, *,
             candidates: Collection[str] | None = None) -> list[tuple[Item, float]]:
        scored = [x for x in self._similarities(query, items, candidates) if x[1] > self.min_score]
        scored.sort(key=lambda x: (-x[1], x[0].id))
        return scored[:k]

    def relevance(self, query: str, items: Sequence[Item], k: int, *,
                  candidates: Collection[str] | None = None) -> list[tuple[Item, float]]:
        """The similarity of *every* item, on a scale where 1 is the best item for this query and 0 a
        typical (median) one. Models differ in the range their similarities fall in; this removes it."""
        scored = self._similarities(query, items, candidates)
        if not scored:
            return []
        values = sorted((s for _, s in scored), reverse=True)
        typical = values[len(values) // 2]
        spread = (values[0] - typical) or 1.0
        return [(item, (s - typical) / spread) for item, s in scored if s > self.min_score]

    def _similarities(self, query: str, items: Sequence[Item],
                      candidates: Collection[str] | None) -> list[tuple[Item, float]]:
        pool = list(items) if candidates is None else [i for i in items if i.id in candidates]
        if not pool:
            return []
        query = query.strip()
        if not query:  # nothing to compare with, and most endpoints refuse it
            return []
        if len(query) > 2 * _QUERY_END:  # models have a limit; what is asked is said at one of the ends
            query = f"{query[:_QUERY_END]}\n{query[-_QUERY_END:]}"
        qv = array("d", self.embed([query])[0])
        nq = _norm(qv)
        if nq is None:
            raise ValueError("embed returned a vector for the query that isn't made of finite numbers")
        scored = []
        odd: list[tuple[Item, int]] = []
        for item, (_, vec, nv, _) in zip(pool, self._vectors(pool, prune=candidates is None)):
            if nv is None or not vec:
                continue
            if len(vec) != len(qv):
                odd.append((item, len(vec)))
                continue
            scored.append((item, _dot(qv, vec) / (nq * nv) if nq and nv else 0.0))
        if odd:
            item, size = odd[0]
            why = f"embed returned {len(qv)} dimensions for the query but {size} for {item.ref}; use one model for both"
            if not scored:
                raise ValueError(why)
            self._unusable(item, why)
        return scored


class HybridRetriever:
    """Several retrievers as one (BM25 + embeddings by default).

    Retrievers with a ``relevance`` method, which scores items on a common scale, are combined by
    adding their scores: where the words of the query say little, the embeddings decide, and the
    other way round. If any retriever has none, reciprocal-rank fusion is used, which only looks at
    positions (``rrf_k``, and the first ``depth`` of each list). Rank fusion is much worse with a good
    embedding model, because a poor keyword match counts as much as a good one.

    A retriever that raises is logged, and that recall uses the others. After an outage, such as a
    timeout of the embeddings endpoint, it is left out for ``retry_after`` seconds, so that recall
    doesn't wait for it every time. Only when all of them fail does it raise.
    """

    supports_candidates = True

    def __init__(self, *retrievers: Retriever, rrf_k: int = 60, depth: int = 50, retry_after: float = 30.0) -> None:
        if not retrievers:
            raise ValueError("HybridRetriever needs at least one retriever")
        self.retrievers = retrievers
        self.rrf_k = rrf_k
        self.depth = depth
        self.retry_after = retry_after
        self._failures: Counter[int] = Counter()
        self._resting: dict[int, float] = {}  # retriever -> when to try it again

    def _failed(self, n: int, error: Exception) -> None:
        self._failures[n] += 1
        if not _about_the_text(error):  # a query it refused says nothing about the next one
            self._resting[n] = time.monotonic() + self.retry_after
        if self._failures[n] % 100 == 1:
            log.warning("relock: %s failed (%s: %s); this recall used the other retrievers. %d failure(s) so far, "
                        "logged every 100th.", type(self.retrievers[n]).__name__, type(error).__name__, error,
                        self._failures[n])

    def rank(self, query: str, items: Sequence[Item], k: int, *,
             candidates: Collection[str] | None = None) -> list[tuple[Item, float]]:
        fused: dict[str, float] = {}
        blend = all(callable(getattr(r, "relevance", None)) for r in self.retrievers)
        by_id: dict[str, Item] = {}
        subset: list[Item] | None = None
        depth = max(self.depth, k)
        up = [n for n in range(len(self.retrievers)) if time.monotonic() >= self._resting.get(n, 0.0)]
        up = up or list(range(len(self.retrievers)))
        failed = 0
        for n in up:
            r = self.retrievers[n]
            search = r.relevance if blend else r.rank  # type: ignore[attr-defined]
            try:
                if candidates is None:
                    ranked = search(query, items, depth)
                elif getattr(r, "supports_candidates", False):
                    ranked = search(query, items, depth, candidates=candidates)
                else:
                    if subset is None:
                        subset = [i for i in items if i.id in candidates]
                    ranked = search(query, subset, depth)
            except Exception as e:
                failed += 1
                if failed == len(up):
                    raise
                self._failed(n, e)
                continue
            for rank, (item, score) in enumerate(ranked):
                fused[item.id] = fused.get(item.id, 0.0) + (score if blend else 1.0 / (self.rrf_k + rank + 1))
                by_id[item.id] = item
        top = heapq.nsmallest(k, fused.items(), key=lambda x: (-x[1], x[0]))
        return [(by_id[i], s) for i, s in top]


def rank_items(retriever: Retriever, query: str, items: Sequence[Item], k: int,
               candidates: Collection[str] | None = None) -> list[tuple[Item, float]]:
    """Rank ``items`` (optionally only ``candidates``) with any retriever."""
    if candidates is None:
        return retriever.rank(query, items, k)
    if getattr(retriever, "supports_candidates", False):
        return retriever.rank(query, items, k, candidates=candidates)  # type: ignore[call-arg]
    return retriever.rank(query, [i for i in items if i.id in candidates], k)


def default_retriever(embed: EmbedFn | None = None) -> Retriever:
    if embed is None:
        return BM25Retriever()
    return HybridRetriever(BM25Retriever(), EmbeddingRetriever(embed))
