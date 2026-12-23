"""Behaviour that keeps relock usable on large memories and busy processes.

These tests count work (rows read, postings visited, model calls) instead of timing it.
"""

from __future__ import annotations

import os
import random

import pytest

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
        for term, qf in Counter(rl.retrieval.search_terms(query)).items():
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
    terms = r._query_terms(rl.retrieval.Counter(rl.retrieval.search_terms(long_query)), len(items))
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


# ---------------------------------------------------------------------- evidence
def _failing(mem, correction=None):
    """Fail the ``t`` tool once in an episode of its own and return the decision."""
    with mem.episode("task") as ep:
        ep.use("t")
        signal = rl.Signal.tool_error("bad input", error_class="programmatic", correction=correction)
        return ep.tool_result("t", signal=signal)[0].decision


def _counting(reply, calls):
    def propose(request):
        calls.append([e.correction for e in request.evidence])
        return reply(request) if callable(reply) else reply
    return rl.CallableRewriter(propose)


def test_a_rewriter_that_declines_is_not_asked_after_every_failure(store):
    calls = []
    m = rl.Memory(store, rewriter=_counting(None, calls))
    m.add("T", ["do x"], key="t", tools=["t"])
    verdicts = [_failing(m).verdict for _ in range(40)]
    assert len(calls) == 5  # at evidence 2, 4, 8, 16 and 32
    assert verdicts.count(rl.Verdict.DECLINED) == 39
    # The wait is in the ledger, so another process doesn't ask either.
    again = rl.Memory(store, rewriter=_counting(None, calls))
    assert "asked again" in _failing(again).reason
    assert len(calls) == 5


def test_a_new_correction_or_version_or_rewriter_is_not_held_back(store):
    calls = []
    m = rl.Memory(store, rewriter=_counting(None, calls))
    item = m.add("T", ["do x"], key="t", tools=["t"])
    for _ in range(3):
        _failing(m)
    assert len(calls) == 1
    _failing(m, correction="Do y.")
    assert len(calls) == 2
    with m.episode() as ep:  # an authenticated correction always goes to the rewriter
        ep.use("t")
        ep.correct("t", "Do z.", authenticated=True)
    assert len(calls) == 3
    m.edit(item.id, [{"op": "replace", "id": "c1", "text": "do w"}])
    for _ in range(2):
        _failing(m)
    assert len(calls) == 4
    assert _failing(rl.Memory(store), correction="Do y.").verdict is rl.Verdict.REWRITTEN


def test_an_unreachable_rewriter_is_retried_after_a_minute(store, monkeypatch):
    def down(prompt):
        calls.append(prompt)
        raise ConnectionError("refused")
    calls = []
    m = rl.Memory(store, rewriter=rl.LLMRewriter(down, fallback=None))
    m.add("T", ["do x"], key="t", tools=["t"])
    for _ in range(3):
        _failing(m)
    assert len(calls) == 1
    monkeypatch.setattr("relock_memory.episode.RETRY_UNREACHABLE_S", -1.0)
    _failing(m)
    assert len(calls) == 2


def test_a_long_backlog_is_not_read_again_for_every_outcome(mem, monkeypatch):
    mem.add("T", ["do x"], key="t", tools=["t"])
    for _ in range(130):
        _failing(mem)
    read = []
    real = type(mem.store)._errors_from
    monkeypatch.setattr(type(mem.store), "_errors_from",
                        lambda self, cur: (lambda rows: (read.append(len(rows)), rows)[1])(real(self, cur)))
    _failing(mem)
    assert 0 < sum(read) <= 100
    monkeypatch.undo()
    # The first failure that says what is right still repairs the item; the old backlog is retired.
    assert _failing(mem, correction="Do y.").verdict is rl.Verdict.REWRITTEN
    assert mem.stats()["errors_pending"] == 0


def test_an_old_authenticated_correction_is_found_behind_a_backlog(store):
    m = rl.Memory(store, policy=rl.WritePolicy(rewrite_on="close", max_rewrites_per_item_per_episode=0))
    m.add("T", ["do x"], key="t", tools=["t"])
    with m.episode() as ep:
        ep.use("t")
        ep.correct("t", "Do exactly this.", authenticated=True)
    for _ in range(60):
        _failing(m, correction="Do something else.")
    _failing(rl.Memory(store), correction="Do something else.")
    assert m.get("t").text == "do x\nDo exactly this."


def test_evidence_another_policy_ignores_does_not_hide_what_counts(store):
    """A page full of errors this policy doesn't admit must not end the search."""
    m = rl.Memory(store)
    m.add("T", ["do x"], key="t", tools=["t"])
    strict = rl.Memory(store, policy=rl.WritePolicy.strict().with_(min_evidence=2.0, inertia=0.0))

    def check(memory):
        with memory.episode() as ep:
            ep.use("t")
            return ep.check("t", False, "wrong total").decision
    check(strict)
    for _ in range(60):
        _failing(m)
    decision = check(strict)
    assert decision.evidence == 2.0


def test_an_open_review_is_found_behind_a_backlog(store):
    m = rl.Memory(store, policy=rl.WritePolicy(require_review=True))
    m.add("T", ["do x"], key="t", tools=["t"])
    _failing(m, correction="Do y.")
    review = _failing(m, correction="Do y.")
    assert review.verdict is rl.Verdict.REVIEW
    for _ in range(60):
        last = _failing(m, correction="Do z.")
    assert last.review_id == review.review_id


def test_rewriter_errors_are_not_shared_between_threads():
    import threading

    r = rl.LLMRewriter(lambda p: "{}")
    r.last_error = "mine"
    seen = []
    t = threading.Thread(target=lambda: seen.append(r.last_error))
    t.start()
    t.join()
    assert seen == [None] and r.last_error == "mine"


def test_indexes_reach_a_current_database_without_a_schema_change(tmp_path):
    import sqlite3

    path = tmp_path / "old.db"
    rl.Memory(path).close()
    db = sqlite3.connect(path)
    db.executescript("DROP INDEX relock_errors_recent; DELETE FROM relock_meta WHERE k = 'indexes';"
                     "CREATE INDEX relock_errors_item ON relock_errors (item_id, version, status);")
    rl.Memory(path).close()
    names = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type = 'index'")}
    assert "relock_errors_recent" in names and "relock_errors_item" not in names
    assert db.execute("SELECT v FROM relock_meta WHERE k = 'schema_version'").fetchone() == ("2",)
    db.close()


# ---------------------------------------------------------------------- storage
def test_reads_do_not_wait_for_a_write_held_up_by_another_process(tmp_path):
    import sqlite3
    import threading

    m = rl.Memory(tmp_path / "r.db")
    m.add("T", ["do x"], key="t")
    other = sqlite3.connect(tmp_path / "r.db", isolation_level=None, check_same_thread=False)
    other.execute("BEGIN IMMEDIATE")  # another process in the middle of a write
    writer = threading.Thread(target=lambda: m.add("U", ["do y"], key="u"))
    writer.start()
    done = threading.Event()
    reader = threading.Thread(target=lambda: (m.search("x"), m.get("t"), m.history("t"), done.set()))
    reader.start()
    try:
        assert done.wait(10)  # the write itself would wait 30 s
        assert writer.is_alive()
    finally:
        other.execute("ROLLBACK")
        other.close()
        writer.join()
        reader.join()
    assert m.get("u").text == "do y"
    m.close()


def test_a_closed_store_holds_no_files_and_reopens(tmp_path):
    import threading

    path = tmp_path / "c.db"
    m = rl.Memory(path)
    m.add("T", ["do x"], key="t")
    threads = [threading.Thread(target=lambda: [m.get("t") for _ in range(20)]) for _ in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(m.store._readers) <= 8 and not m.store._reading
    m.close()
    path.rename(tmp_path / "moved.db")  # fails on Windows while any connection is open
    (tmp_path / "moved.db").rename(path)
    assert m.get("t").text == "do x"
    m.close()


def test_every_step_commits_with_its_audit_event(mem, orders, monkeypatch):
    item, _ = orders
    with mem.episode("task") as ep:
        monkeypatch.setattr(type(mem.store), "_insert_event", lambda *a: (_ for _ in ()).throw(RuntimeError("full")))
        for step in (lambda: ep.recall("orders"), lambda: ep.use(item), lambda: mem.episode("other")):
            with pytest.raises(RuntimeError):
                step()
        assert not ep.labile  # nothing unlocked without a trace
        assert mem.store.retrieved(ep.id) == {}
        monkeypatch.undo()
        ep.use(item)
    assert mem.stats()["episodes"] == 1
    assert [e["type"] for e in mem.events(episode_id=ep.id)] == ["relock", "recall", "episode_open"]


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_a_memory_opened_before_fork_works_in_both_processes(mem, orders):
    """Pre-fork servers (gunicorn --preload) open the memory once, then fork workers."""
    mem.search("orders")
    pid = os.fork()
    if pid == 0:
        code = 1
        try:
            mem.add("Child", ["from the child"], key="child")
            code = 0 if mem.search("child")[0].item.key == "child" else 2
        finally:
            os._exit(code)
    for i in range(20):
        mem.add(f"P{i}", ["from the parent"], key=f"p{i}")
    assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == 0
    assert mem.get("p19").text == "from the parent"
    if ":memory:" not in repr(mem.store):  # an in-memory database was copied, not shared
        assert mem.get("child").text == "from the child"


def test_prune_goes_through_the_episodes_once(mem, orders, monkeypatch):
    """Episodes that must stay are not looked at again for every batch that is deleted."""
    item, _ = orders
    for i in range(12):
        with mem.episode(f"e{i}") as ep:
            ep.use(item)
            if i % 3 == 0:  # pending evidence: stays
                ep.check(item, False, "wrong")
    seen = []
    real = type(mem.store)._exec

    def spy(self, cur, sql, params=()):
        if sql.startswith("SELECT e.id") and "LIMIT" in sql:
            seen.append(params[-1])
        return real(self, cur, sql, params)
    monkeypatch.setattr(type(mem.store), "_exec", spy)
    cutoff = "2999-01-01T00:00:00+00:00"
    counts = mem.store.prune(cutoff, keep_events=("create",), batch=2)
    assert counts["episodes"] == 8 and mem.stats()["episodes"] == 4
    assert len(set(seen[:5])) == 5  # each batch starts after the last


# ---------------------------------------------------------------------- servers
def test_warm_loads_the_index_before_the_first_recall(mem, orders, monkeypatch):
    assert mem.warm() == 2
    monkeypatch.setattr(BM25Retriever, "_add", lambda *a: pytest.fail("indexed again"))
    assert mem.search("fetch orders")
    assert rl.Memory(":memory:").warm() == 0


def test_the_http_server_queues_a_burst_of_connections(mem):
    import http.client
    import threading

    from relock_memory.integrations.http import make_server

    server, svc = make_server(mem, port=0)
    port = server.server_address[1]
    # Not serving yet: every connection has to fit in the listen queue.
    conns = [http.client.HTTPConnection("127.0.0.1", port, timeout=20) for _ in range(60)]
    try:
        for c in conns:
            c.connect()
        threading.Thread(target=server.serve_forever, daemon=True).start()
        for c in conns:
            c.request("GET", "/v1/health")
        assert {c.getresponse().status for c in conns} == {200}
    finally:
        for c in conns:
            c.close()
        server.shutdown()
        server.server_close()
        svc.close_all()


# ---------------------------------------------------------------------- embeddings
def _vector(text):
    return [1.0 + text.count("a"), 1.0 + text.count("b"), 1.0]


def test_items_are_embedded_in_batches_and_a_failure_keeps_earlier_ones():
    items = _items([f"a{'b' * i}" for i in range(10)])
    sizes, broken = [], [True]

    def embed(texts):
        sizes.append(len(texts))
        if broken[0] and len(sizes) == 4:
            raise ConnectionError("down")
        return [_vector(t) for t in texts]
    r = rl.EmbeddingRetriever(embed, batch_size=3)
    with pytest.raises(ConnectionError):
        r.rank("a", items, 2)
    assert sizes == [1, 3, 3, 3]
    broken[0] = False
    sizes.clear()
    assert len(r.rank("a", items, 2)) == 2
    assert sizes == [1, 3, 1]  # the query and the four items still missing


def test_recall_survives_an_embedding_outage(store, caplog):
    up = [True]

    def embed(texts):
        if not up[0]:
            raise ConnectionError("embeddings are down")
        return [_vector(t) for t in texts]
    m = rl.Memory(store, embed=embed)
    m.add("Orders", ["fetch by date"], key="o")
    assert m.search("date")
    up[0] = False
    for _ in range(3):
        assert m.search("date")[0].item.key == "o"
    assert caplog.text.count("embeddings are down") == 1
    both = rl.HybridRetriever(rl.EmbeddingRetriever(embed))
    with pytest.raises(ConnectionError):
        both.rank("date", m._active_items(), 1)


def test_vectors_of_different_models_are_refused():
    item, = _items(["x"])
    r = rl.EmbeddingRetriever(lambda texts: [[1.0] * (2 if texts == ["q"] else 3) for _ in texts])
    with pytest.raises(ValueError, match="dimensions"):
        r.rank("q", [item], 1)


def test_hybrid_search_returns_as_many_items_as_asked_for(store):
    m = rl.Memory(store, embed=lambda texts: [_vector(t) for t in texts])
    m.add_many([{"title": f"T{i}", "clauses": ["same words"]} for i in range(70)])
    assert len(m.search("same", k=60)) == 60


# ---------------------------------------------------------------------- differences between databases
def test_driver_times_in_any_zone_compare_as_text():
    from datetime import datetime, timedelta, timezone

    from relock_memory._util import ts
    at = datetime(2026, 12, 17, 10, 0, tzinfo=timezone.utc)
    for hours in (-8, 0, 5.5):
        local = at.astimezone(timezone(timedelta(hours=hours)))
        assert ts(local) == "2026-12-17T10:00:00.000000+00:00"


def test_an_unstamped_change_is_found_when_a_stamped_one_lands_during_the_read(store):
    """0.2 writers advance the revision without stamping the item; Postgres can show a later
    commit between two statements of one read."""
    m = rl.Memory(store)
    old, new = m.add("Old", ["x"], key="old"), m.add("New", ["y"], key="new")
    with store._tx() as cur:
        store._exec(cur, "SELECT v FROM relock_meta WHERE k = 'revision'")
        seen = int(cur.fetchone()[0])
        # Revision seen+1 was made by an old writer; seen+2 is stamped but not yet counted in meta.
        store._exec(cur, "UPDATE relock_meta SET v = ? WHERE k = 'revision'", (str(seen + 1),))
        store._exec(cur, "UPDATE relock_items SET rev = ? WHERE id = ?", (seen + 2, new.id))
    assert {i.key for i in store.changed_since(seen, old.created_at)} == {"old", "new"}
