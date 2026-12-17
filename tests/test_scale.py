"""Behaviour that keeps relock usable on large memories and busy processes.

These tests count work (rows read, postings visited, model calls) instead of timing it.
"""

from __future__ import annotations

import random

import relock_memory as rl
from relock_memory.retrieval import BM25Retriever


def _texts(n: int, seed: int = 1) -> list[str]:
    rnd = random.Random(seed)
    vocab = [f"w{i}" for i in range(400)]
    weights = [1 / (i + 1) for i in range(400)]  # like real text: a few words are everywhere
    return [" ".join(rnd.choices(vocab, weights, k=rnd.randint(3, 40))) for _ in range(n)]


def _items(texts: list[str]) -> tuple[rl.Item, ...]:
    return tuple(rl.Item(id=f"itm_{i:05d}", version=1, title=f"T{i % 7}", clauses=(rl.Clause("c1", t),))
                 for i, t in enumerate(texts))


def _score_everything(r: BM25Retriever, query: str, items, k, candidates=None):
    """Plain BM25 over every item: what the pruned search must equal."""
    import math
    from collections import Counter

    docs = {i.id: Counter(r._doc_tokens(i)) for i in items}
    avg = sum(sum(d.values()) for d in docs.values()) / len(docs)
    out = []
    for item in items:
        if candidates is not None and item.id not in candidates:
            continue
        d, score = docs[item.id], 0.0
        for term, qf in Counter(rl.retrieval.tokenize(query)).items():
            if d[term]:
                df = sum(1 for x in docs.values() if x[term])
                idf = math.log(1 + (len(docs) - df + 0.5) / (df + 0.5))
                norm = r.k1 * (1 - r.b + r.b * sum(d.values()) / avg)
                score += qf * idf * d[term] * (r.k1 + 1) / (d[term] + norm)
        if score:
            out.append((item.id, score))
    return sorted(out, key=lambda x: (-round(x[1], 9), x[0]))[:k]


# ---------------------------------------------------------------------- retrieval
def test_pruned_search_returns_what_scoring_every_item_would():
    items = _items(_texts(300))
    r, rnd = BM25Retriever(), random.Random(2)
    for i, query in enumerate(_texts(60, seed=3)):
        k = rnd.choice([1, 3, 20])
        candidates = None if i % 2 else {x.id for x in rnd.sample(items, 40)}
        got = r.rank(query, items, k, candidates=candidates)
        want = _score_everything(r, query, items, k, candidates)
        assert [(x.id, round(s, 9)) for x, s in got] == [(i, round(s, 9)) for i, s in want]


def test_a_pasted_document_as_the_query_is_bounded():
    items = _items(_texts(200))
    r = BM25Retriever(max_query_terms=8)
    long_query = " ".join(_texts(500, seed=4))
    r.rank("w1", items, 1)
    terms = r._query_terms(rl.retrieval.Counter(rl.retrieval.tokenize(long_query)), len(items))
    assert len(terms) == 8  # the most informative words, however long the text
    assert len(r.rank(long_query, items, 3)) == 3


def test_an_edit_updates_the_index_without_comparing_every_item(mem, monkeypatch):
    for i in range(30):
        mem.add(f"Item {i}", [f"alpha{i} beta"], key=f"k{i}")
    mem.search("beta")
    added = []
    real = BM25Retriever._add
    monkeypatch.setattr(BM25Retriever, "_add", lambda self, item: (added.append(item.key), real(self, item)))
    mem.edit("k7", [{"op": "replace", "id": "c1", "text": "gamma"}])
    mem.archive("k8")
    mem.add("New", ["delta"], key="new")
    assert {h.item.key for h in mem.search("gamma delta", k=5)} == {"k7", "new"}
    assert sorted(added) == ["k7", "new"]
    assert mem.search("alpha8") == []
    mem.archive("k8", archived=False)
    assert [h.item.key for h in mem.search("alpha8")] == ["k8"]
    fresh = BM25Retriever().rank("beta alpha3", mem._active_items(), 40)
    assert [(i.id, s) for i, s in mem.retriever.rank("beta alpha3", mem._active_items(), 40)] == \
        [(i.id, s) for i, s in fresh]


def test_a_refresh_reads_only_what_changed_even_right_after_a_bulk_load(mem, monkeypatch):
    """The compatibility window for old writers used to re-read every recently added item."""
    for i in range(30):
        mem.add(f"Item {i}", ["beta"], key=f"k{i}")
    mem.search("beta")
    read = []
    real = type(mem.store)._item_from
    monkeypatch.setattr(type(mem.store), "_item_from", lambda self, row: (read.append(row["key"]), real(self, row))[1])
    mem.edit("k3", [{"op": "replace", "id": "c1", "text": "gamma"}])
    read.clear()
    mem.search("beta")
    assert read == ["k3"]
    for text in ("one", "two"):  # two revisions, one stamp: falls back to the time window
        mem.edit("k4", [{"op": "replace", "id": "c1", "text": text}])
    read.clear()
    assert [h.item.key for h in mem.search("two")] == ["k4"]
    assert read == ["k4"]


def test_filters_follow_content_changes(mem):
    mem.add("A", ["beta"], key="a", tags=["x"])
    with mem.episode() as ep:
        assert [h.item.key for h in ep.recall("beta", tags=["x"])] == ["a"]
        mem.add("B", ["beta"], key="b", tags=["x"])
        assert {h.item.key for h in ep.recall("beta", tags=["x"])} == {"a", "b"}
        assert not ep.recall("beta", tags=["y"])
