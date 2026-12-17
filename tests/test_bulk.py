"""Many items at once: add_many, edit_many and importing an existing memory."""

from __future__ import annotations

import json
import threading

import pytest

import relock_memory as rl
from relock_memory.cli import main
from relock_memory.delta import apply
from relock_memory.importers import parse_markdown, read_items


def _entries(n, start=0):
    return [{"title": f"Item {i}", "clauses": [f"step {i}"], "key": f"k{i}"} for i in range(start, start + n)]


# ---------------------------------------------------------------------- add_many
def test_add_many_stores_what_add_would(mem):
    entry = {"title": " Orders ", "clauses": "- one\n- two", "key": "o", "kind": "fact", "tags": ["a", "a"],
             "tools": "get", "meta": {"x": 1}}
    one = mem.add(**{**entry, "key": "single"})
    many, = mem.add_many([entry])
    ignored = {"id", "key", "created_at"}
    strip = lambda i: {k: v for k, v in mem.get(i.id).to_dict().items() if k not in ignored}  # noqa: E731
    assert strip(one) == strip(many)
    assert [e["type"] for e in mem.events("o")] == ["create"]


def test_add_many_is_found_by_recall_in_every_process(tmp_path):
    a, b = rl.Memory(tmp_path / "x.db"), rl.Memory(tmp_path / "x.db")
    b.add("First", ["zebra"], key="first")
    assert b.search("zebra")
    assert len(a.add_many(_entries(1203))) == 1203
    assert b.search("step 777")[0].item.key == "k777"
    assert a.stats()["items"] == 1204
    a.close()
    b.close()


def test_an_interrupted_import_continues_and_keeps_corrections(mem):
    mem.add_many(_entries(5))
    mem.edit("k2", [{"op": "replace", "id": "c1", "text": "corrected"}])
    created = mem.add_many(_entries(8), exist_ok=True, batch=3)
    assert [i.key for i in created] == ["k5", "k6", "k7"]
    assert mem.get("k2").text == "corrected"


@pytest.mark.parametrize("bad", [
    {"title": "x"}, {"title": "x", "clauses": []}, {"title": "x", "clauses": ["y"], "colour": 1},
    {"title": None, "clauses": ["y"]}, {"title": "x", "clauses": ["y"], "key": "k0"},
    {"title": "x", "clauses": ["y"], "key": 5}, "text",
])
def test_add_many_checks_everything_before_writing(mem, bad):
    with pytest.raises((ValueError, TypeError)):
        mem.add_many([*_entries(3), bad], batch=1)
    assert mem.stats()["items"] == 0


def test_add_many_refuses_existing_keys_unless_told_otherwise(mem):
    mem.add("T", ["x"], key="k1")
    with pytest.raises(rl.ConflictError):
        mem.add_many(_entries(3))
    assert mem.stats()["items"] == 1


def test_add_many_skips_a_key_another_process_adds_meanwhile(mem, monkeypatch):
    real = mem.store.create_items

    def raced(items, **kw):
        monkeypatch.setattr(mem.store, "create_items", real)
        mem.add("Theirs", ["theirs"], key="k1")
        return real(items, **kw)
    monkeypatch.setattr(mem.store, "create_items", raced)
    assert [i.key for i in mem.add_many(_entries(3), exist_ok=True)] == ["k0", "k2"]
    assert mem.get("k1").title == "Theirs"


# ---------------------------------------------------------------------- edit_many
def _replace(text):
    return [{"op": "replace", "id": "c1", "text": text}]


def test_edit_many_applies_every_edit_in_order(mem):
    mem.add_many(_entries(4))
    new = mem.edit_many({"k3": _replace("three"), "k1": _replace("one")}, reason="rename", actor="alex")
    assert [(i.key, i.version, i.text) for i in new] == [("k3", 2, "three"), ("k1", 2, "one")]
    assert mem.search("three")[0].item.key == "k3"
    event = mem.events("k1", type="manual")[0]
    assert event["data"]["reason"] == "rename" and event["data"]["actor"] == "alex"
    assert mem.edit_many({}) == []


def test_edit_many_writes_nothing_if_one_edit_fails(mem, monkeypatch):
    mem.add_many(_entries(3))
    with pytest.raises(rl.DeltaError, match="k1"):
        mem.edit_many({"k0": _replace("x"), "k1": [{"op": "remove", "id": "c9"}]})
    with pytest.raises(rl.NotFoundError):
        mem.edit_many({"k0": _replace("x"), "nope": _replace("x")})
    with pytest.raises(ValueError):
        mem.edit_many({"k0": _replace("x"), mem.get("k0").id: _replace("y")})
    # One item changes between reading and committing.
    real = mem.store.get_many

    def raced(refs):
        monkeypatch.setattr(mem.store, "get_many", real)
        found = real(refs)
        mem.edit("k2", _replace("theirs"))
        return found
    monkeypatch.setattr(mem.store, "get_many", raced)
    with pytest.raises(rl.ConflictError):
        mem.edit_many({"k0": _replace("x"), "k2": _replace("x")})
    assert [mem.get(k).text for k in ("k0", "k2")] == ["step 0", "theirs"]
    assert mem.events(type="manual", limit=10)[0]["data"]["to_version"] == 2


def test_concurrent_edits_of_one_item_lose_nothing_silently(tmp_path):
    """Every edit either becomes a version or raises ConflictError; none is overwritten."""
    m = rl.Memory(tmp_path / "c.db")
    m.add("T", ["start"], key="t")
    done, conflicts = [], []

    def work(n):
        for i in range(10):
            while True:
                try:
                    m.edit("t", [{"op": "add", "text": f"{n}-{i}"}])
                    done.append(f"{n}-{i}")
                    break
                except rl.ConflictError:
                    conflicts.append(1)
    threads = [threading.Thread(target=work, args=(n,)) for n in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    item = m.get("t")
    assert item.version == 61 and {c.text for c in item.clauses} == {"start", *done}
    assert len({c.id for c in item.clauses}) == 61
    assert [v.version for v in m.history("t") if v.status == "active"] == [61]
    m.close()


def test_clauses_added_after_the_same_clause_keep_their_order():
    clauses = (rl.Clause("c1", "a"), rl.Clause("c2", "b"))
    ops = [rl.Op("add", text="x", after="c1"), rl.Op("add", text="y", after="c1"), rl.Op("remove", id="c1"),
           rl.Op("add", text="z"), rl.Op("replace", id="c2", text="B")]
    new, seq = apply(clauses, ops, 2)
    assert [(c.id, c.text) for c in new] == [("c4", "y"), ("c3", "x"), ("c2", "B"), ("c5", "z")] and seq == 5


# ---------------------------------------------------------------------- importing
RULES = """---
description: ignored
---
# Project rules

Read this
first.

## Orders API
- Call get_orders with the date as MM/DD/YYYY,
  never a timestamp.
- [x] Authenticate first.
<!-- - hidden -->
```sh
# not a heading
make test
```
### Paging
1. Ask for 100 rows.

## Orders API
Second section of the same name.
"""


def test_markdown_rules_become_items():
    got = [(e["key"], e["title"], e["clauses"]) for e in parse_markdown(RULES, "agents")]
    assert got == [
        ("agents.project-rules", "Project rules", ["Read this first."]),
        ("agents.orders-api", "Orders API", ["Call get_orders with the date as MM/DD/YYYY, never a timestamp.",
                                             "Authenticate first.", "`# not a heading`", "`make test`"]),
        ("agents.orders-api-paging", "Orders API > Paging", ["Ask for 100 rows."]),
        ("agents.orders-api", "Orders API", ["Second section of the same name."]),
    ]


def test_imported_rules_are_corrected_by_real_outcomes(tmp_path, capsys):
    path, db = tmp_path / "AGENTS.md", str(tmp_path / "a.db")
    path.write_text(RULES, encoding="utf-8")
    run = ["--db", db, "import", str(path), "--tool", "get_orders"]
    assert main([*run, "--dry-run"]) == 0
    assert "nothing was written" in capsys.readouterr().out
    assert main(run) == 0
    assert "imported 4 item(s)" in capsys.readouterr().out
    m = rl.Memory(db)

    @m.wrap
    def get_orders(date):
        raise rl.ToolError("bad date", correction="Call get_orders with the date as YYYY-MM-DD.")
    for _ in range(2):
        with m.episode("orders") as ep:
            assert ep.recall("get orders date")[0].item.key == "agents.orders-api"
            with pytest.raises(rl.ToolError):
                get_orders("03/14/2026")
    assert m.get("agents.orders-api").clauses[0].text == "Call get_orders with the date as YYYY-MM-DD."
    assert m.get("agents.orders-api-2").tools == ()
    m.close()
    assert main(run) == 0  # the file still has the stale rule; the correction stays
    assert "imported 0 item(s); 4 already in memory" in capsys.readouterr().out
    m = rl.Memory(db)
    assert "YYYY-MM-DD" in m.get("agents.orders-api").text
    m.close()


@pytest.mark.parametrize(("name", "content", "want"), [
    ("mem0.json", json.dumps({"results": [{"id": "a1", "memory": "Use tabs.", "metadata": {"u": 1}}]}),
     [("mem0.a1", "Use tabs.", ["Use tabs."])]),
    ("memory.jsonl", '{"type":"entity","name":"Deploys","entityType":"process","observations":["Tag first.","Then push."]}\n'
                     '{"type":"relation","from":"a","to":"b","relationType":"uses"}\n',
     [("memory.deploys", "Deploys", ["Tag first.", "Then push."])]),
    ("notes.json", '["Never force push."]', [("notes.", "Never force push.", ["Never force push."])]),
])
def test_exports_of_other_memories_are_read(tmp_path, name, content, want):
    (tmp_path / name).write_text(content, encoding="utf-8")
    got = read_items(tmp_path / name)
    assert [(e["title"], e["clauses"]) for e in got] == [w[1:] for w in want]
    assert all(e["key"].startswith(w[0]) for e, w in zip(got, want))
    assert rl.Memory(":memory:").add_many(got)


def test_relocks_own_listing_round_trips(mem, orders, tmp_path):
    (tmp_path / "dump.json").write_text(json.dumps([i.to_dict() for i in mem.items()]), encoding="utf-8")
    other = rl.Memory(":memory:")
    other.add_many(read_items(tmp_path / "dump.json"))
    for item in mem.items():
        copy = other.get(item.key)
        assert (copy.title, copy.clauses, copy.tools, copy.tags) == (item.title, item.clauses, item.tools, item.tags)


def test_import_errors_name_the_problem(tmp_path, capsys):
    db = str(tmp_path / "a.db")
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"text": "ok"}\n{oops\n', encoding="utf-8")
    assert main(["--db", db, "import", str(bad)]) == 1
    assert "bad.jsonl line 2" in capsys.readouterr().err
    bad.write_text('{"unknown": 1}\n', encoding="utf-8")
    assert main(["--db", db, "import", str(bad)]) == 1
    assert "record 1" in capsys.readouterr().err
    for package in ("a", "b"):  # the same file name in two packages
        (tmp_path / package).mkdir()
        (tmp_path / package / "AGENTS.md").write_text(f"# Rules\n- {package}\n", encoding="utf-8")
    assert main(["--db", db, "import", str(tmp_path / "a/AGENTS.md"), str(tmp_path / "b/AGENTS.md")]) == 2
    assert "--prefix" in capsys.readouterr().err
