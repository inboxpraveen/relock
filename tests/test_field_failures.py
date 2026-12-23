"""Failures that showed up when relock was used the way real agents use it.

Each test is one way a correct-looking setup used to go wrong: a rule that never got fixed, a rule
that got blamed for something it had no part in, or a tool call that waited for the wrong thing.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import subprocess
import sys
import threading
import time

import pytest

import relock_memory as rl
from relock_memory import ErrorClass, Verdict, checks
from relock_memory.signals import classify_exception

FIX = "Pass the date as YYYY-MM-DD."


def _dates(mem, **kw):
    """A stale date rule and the tool that rejects it, with an error that doesn't say what is right."""
    item = mem.add("Fetch orders", ["Authenticate first.", "Pass the date as MM/DD/YYYY."], key="orders",
                   tools=["get_orders"])

    @mem.wrap(**kw)
    def get_orders(date):
        if "/" in date:
            raise ValueError(f"invalid date {date!r}")
        return [date]

    return item, get_orders


def _model(calls, fix=FIX, clause="c2"):
    def llm(prompt):
        calls.append(prompt)
        return json.dumps({"ops": [{"op": "replace", "id": clause, "text": fix}]})

    return rl.LLMRewriter(llm)


# ---------------------------------------------------------------- learning from self-corrected calls
def test_a_rule_every_task_works_around_is_fixed(store):
    """The agent follows the stale rule, fails, fixes its own call and goes on. That is not a flake."""
    calls = []
    mem = rl.Memory(store, rewriter=_model(calls))
    item, get_orders = _dates(mem)
    for _ in range(3):
        with mem.episode("orders of March 14") as ep:
            stale = "MM/DD" in ep.recall("fetch orders by date")[0].item.text
            if stale:
                with pytest.raises(ValueError):
                    get_orders("03/14/2026")
            get_orders("2026-03-14")
    now = mem.get(item.id)
    assert (now.version, now.clause("c2").text, len(calls)) == (2, FIX, 1)
    assert now.confirmations == 1  # the third task, which followed the new rule


def test_a_retry_of_the_same_call_is_a_flake(mem):
    item = mem.add("Search the web", ["Use the search tool."], tools=["search"])
    outcomes = iter([RuntimeError("something odd"), "ok"] * 6)

    @mem.wrap
    def search(q):
        out = next(outcomes)
        if isinstance(out, Exception):
            raise out
        return out

    for _ in range(6):
        with mem.episode() as ep:
            ep.recall("search the web")
            with pytest.raises(RuntimeError):
                search("cats")
            search(q="cats")  # the same call, spelled differently
    now = mem.get(item.id)
    assert (now.version, now.confirmations) == (1, 6)
    assert mem.pending(item.id)["evidence"] == 0


def test_a_busy_tools_successes_do_not_hide_its_repeated_failure(store):
    """A general tool mostly works. Its successes cancel other tasks' failures only while this task has none."""
    calls = []
    mem = rl.Memory(store, rewriter=_model(calls, "Quote names with double quotes.", "c1"))
    item = mem.add("Query the warehouse", ["Quote names with backticks."], tools=["run_sql"])

    @mem.wrap
    def run_sql(q):
        if "`" in q:
            raise ValueError("syntax error near backtick")
        return []

    for n in range(6):
        with mem.episode() as ep:
            ep.recall("query the warehouse")
            run_sql(f"select {n}")
            if mem.get(item.id).version == 1:
                with pytest.raises(ValueError):
                    run_sql("select `a` from t")
    assert mem.get(item.id).version == 2 and len(calls) == 1


def test_call_arguments_are_never_stored(mem):
    item, _ = _dates(mem)
    with mem.episode() as ep:
        ep.recall("fetch orders")
        ep.tool_result("get_orders", error="rejected", args={"token": "s3cret-argument"})
        ep.tool_result("get_orders", "fine", args={"token": "another-s3cret"})
    assert "s3cret" not in json.dumps([mem.events(), mem.store.errors(item.id)], default=str)


# ---------------------------------------------------------------- only what the model saw is judged
def test_a_fix_the_model_has_not_seen_is_not_judged(mem):
    item = mem.add("Fetch orders", ["Pass the date as MM/DD/YYYY."], tools=["get_orders"])

    def fail(ep):
        return ep.tool_result("get_orders", error=rl.ToolError("invalid date", correction=FIX))[0]

    with mem.episode() as ep:
        ep.recall("fetch orders")
        assert [fail(ep).verdict for _ in range(4)] == [Verdict.PENDING, Verdict.REWRITTEN, Verdict.CONFLICT,
                                                        Verdict.CONFLICT]
        assert ep.tool_result("get_orders", "ok")[0].verdict is Verdict.IGNORED
        now = mem.get(item.id)
        assert (now.version, now.failures, now.confirmations) == (2, 0, 0)

        changed = ep.refresh()
        assert [h.item.version for h in changed] == [2] and FIX in changed.render()
        assert not ep.refresh()  # nothing new since
        assert ep.tool_result("get_orders", "ok")[0].verdict is Verdict.CONFIRMED
    assert mem.get(item.id).confirmations == 1


def test_items_cut_by_the_token_budget_get_no_outcomes(mem):
    for n in range(4):
        mem.add(f"Deploy rule {n}", ["Deploy with care. " * 20], key=f"d{n}", tools=["deploy"])
    with mem.episode() as ep:
        recall = ep.recall("deploy rule", k=4)
        text = recall.render(budget_tokens=150)
        seen = {h.item.key for h in recall if f'"{h.item.title}"' in text or h.item.title in text}
        assert 0 < len(seen) < 4 and recall.last_rendered == len(seen)
        ep.tool_result("deploy", "ok")
    assert {i.key for i in mem.items() if i.confirmations} == seen


def test_a_shared_tool_fixes_the_rule_that_is_wrong(mem):
    orders = mem.add("Query orders", ["Quote table names with backticks.", "Limit to 100 rows."],
                     tools=["run_sql"])
    refunds = mem.add("Sum refunds", ["Sum refunds by calendar month.", "Exclude test accounts."],
                      tools=["run_sql"])
    fix = "Quote table names with double quotes, never backticks."
    for _ in range(3):
        with mem.episode() as ep:
            ep.recall("query orders and sum refunds", k=5)
            ep.tool_result("run_sql", error=rl.ToolError("syntax error", correction=fix))
    assert mem.get(orders.id).clause("c1").text == fix
    assert mem.get(refunds.id).version == 1
    assert not any(e["status"] == "pending" and e["episode_id"] != ep.id
                   for e in mem.store.errors(refunds.id))  # explained by the other rule


# ---------------------------------------------------------------- waiting
def test_a_slow_rewriter_does_not_hold_up_the_event_loop(store):
    def slow(prompt):
        time.sleep(0.6)
        return json.dumps({"ops": [{"op": "replace", "id": "c2", "text": FIX}]})

    mem = rl.Memory(store, rewriter=rl.LLMRewriter(slow), policy=rl.WritePolicy.eager())
    item = mem.add("Fetch orders", ["Authenticate.", "Pass the date as MM/DD/YYYY."], tools=["get_orders"])

    @mem.wrap
    async def get_orders(date):
        raise ValueError("invalid date")

    async def main():
        longest = 0.0
        done = asyncio.Event()

        async def heartbeat():
            nonlocal longest
            while not done.is_set():
                t = time.perf_counter()
                await asyncio.sleep(0.01)
                longest = max(longest, time.perf_counter() - t)

        beat = asyncio.create_task(heartbeat())
        async with mem.episode() as ep:
            await ep.arecall("fetch orders")
            with pytest.raises(ValueError):
                await get_orders("03/14/2026")
        done.set()
        await beat
        return longest

    assert asyncio.run(main()) < 0.4
    assert mem.get(item.id).version == 2


def test_other_tool_calls_do_not_wait_for_a_rewrite(store):
    writing, go = threading.Event(), threading.Event()

    def llm(prompt):
        writing.set()
        assert go.wait(10)
        return json.dumps({"ops": [{"op": "replace", "id": "c2", "text": FIX}]})

    mem = rl.Memory(store, rewriter=rl.LLMRewriter(llm), policy=rl.WritePolicy.eager())
    item, _ = _dates(mem)
    mem.add("Send email", ["Use commas."], key="email", tools=["send_email"])
    with mem.episode() as ep:
        ep.use("orders")
        ep.use("email")
        t = threading.Thread(target=ep.tool_result, args=("get_orders",), kwargs={"error": ValueError("bad date")})
        t.start()
        assert writing.wait(10)
        assert ep.tool_result("send_email", "sent")[0].verdict is Verdict.CONFIRMED  # while the model works
        go.set()
        t.join(10)
    assert mem.get(item.id).version == 2


def test_an_outage_seen_by_many_agents_asks_the_model_once(store):
    calls = []
    n = 6
    all_failed = threading.Barrier(n)

    def llm(prompt):
        calls.append(prompt)
        time.sleep(0.5)
        return json.dumps({"ops": [{"op": "replace", "id": "c2", "text": FIX}]})

    mem = rl.Memory(store, rewriter=rl.LLMRewriter(llm), policy=rl.WritePolicy.eager())
    item, _ = _dates(mem)

    def agent():
        with mem.episode() as ep:
            ep.recall("fetch orders")
            all_failed.wait(20)
            ep.tool_result("get_orders", error=ValueError("invalid date"))

    threads = [threading.Thread(target=agent) for _ in range(n)]
    [t.start() for t in threads]
    [t.join(60) for t in threads]
    assert len(calls) == 1 and mem.get(item.id).version == 2


def test_closing_while_a_fix_is_written_keeps_the_evidence(store):
    writing, go = threading.Event(), threading.Event()

    def llm(prompt):
        writing.set()
        go.wait(10)
        return json.dumps({"ops": [{"op": "replace", "id": "c2", "text": FIX}]})

    mem = rl.Memory(store, rewriter=rl.LLMRewriter(llm), policy=rl.WritePolicy.eager())
    item, _ = _dates(mem)
    out = []
    with mem.episode() as ep:
        ep.recall("fetch orders")
        t = threading.Thread(target=lambda: out.extend(ep.tool_result("get_orders", error=ValueError("bad"))))
        t.start()
        assert writing.wait(10)
    go.set()
    t.join(10)
    assert out[0].verdict is Verdict.PENDING and mem.get(item.id).version == 1  # a closed episode writes nothing
    assert "re-locked" in mem.events(type="rewrite_deferred")[0]["data"]["reason"]
    assert mem.pending(item.id)["evidence"] > 0


def test_a_model_that_hangs_is_given_up_on(store):
    release = threading.Event()
    mem = rl.Memory(store, rewriter=rl.LLMRewriter(lambda p: release.wait(30) and "", timeout=0.3),
                    policy=rl.WritePolicy.eager())
    _dates(mem)
    with mem.episode() as ep:
        ep.recall("fetch orders")
        t = time.perf_counter()
        obs = ep.tool_result("get_orders", error=ValueError("bad date"))[0]
        took = time.perf_counter() - t
    release.set()
    assert obs.verdict is Verdict.DECLINED and "0.3s" in obs.decision.reason and took < 5


# ---------------------------------------------------------------- every kind of tool
def _counts(mem, item):
    now = mem.get(item.id)
    return now.confirmations, now.failures


def test_streaming_tools_are_judged_when_they_end(mem):
    item = mem.add("Tail logs", ["Stream them."], tools=["tail"])

    @mem.wrap
    def tail(fail):
        """Stream."""
        got = yield "a"
        if fail:
            raise ValueError("bad filter")
        yield got
        return "end"

    with mem.episode() as ep:
        ep.recall("tail logs")
        stream = tail(False)
        assert next(stream) == "a" and stream.send("sent") == "sent"
        with pytest.raises(StopIteration) as stop:
            next(stream)
        assert stop.value.value == "end" and _counts(mem, item) == (1, 0)
        with pytest.raises(ValueError):
            list(tail(True))
        assert _counts(mem, item) == (1, 1)
        abandoned = tail(False)
        next(abandoned)
        abandoned.close()
        assert _counts(mem, item) == (1, 1)


def test_async_streaming_tools_and_async_tools_behind_a_plain_function(mem):
    item = mem.add("Tail logs", ["Stream them."], tools=["tail", "fetch"])

    @mem.wrap
    async def tail(fail):
        yield "a"
        if fail:
            raise ValueError("bad filter")

    async def _fetch(fail):
        await asyncio.sleep(0)
        if fail:
            raise ValueError("bad filter")
        return "ok"

    fetch = mem.wrap(lambda fail: _fetch(fail), name="fetch")

    async def main():
        async with mem.episode() as ep:
            await ep.arecall("tail logs")
            assert [x async for x in tail(False)] == ["a"]
            assert await fetch(False) == "ok"
            assert _counts(mem, item) == (2, 0)
            with pytest.raises(ValueError):
                [x async for x in tail(True)]
            with pytest.raises(ValueError):
                await fetch(True)
            assert _counts(mem, item) == (2, 2)

    asyncio.run(main())


def test_a_cancelled_tool_leaves_its_prediction_open(mem):
    item = mem.add("Fetch", ["Fetch it."], tools=["fetch"])

    @mem.wrap
    async def fetch(wait):
        await asyncio.sleep(wait)
        return "ok"

    async def main():
        async with mem.episode() as ep:
            await ep.arecall("fetch")
            exp = ep.expect(item, "it comes back", tool="fetch")
            for delay in (0, 0.2):  # while relock binds the call, and while the tool runs
                task = asyncio.create_task(fetch(30))
                await asyncio.sleep(delay)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            await asyncio.sleep(0.2)
            assert _counts(mem, item) == (0, 0)
            await fetch(0)
            assert mem.store.get_expectation(exp.id)["status"] == "confirmed"

    asyncio.run(main())


def test_a_returned_error_is_not_a_success(mem, caplog):
    item = mem.add("Look up a user", ["Use the numeric id."], tools=["lookup"])
    lookup = mem.wrap(lambda uid: {"error": "no such user"}, name="lookup")
    judged = mem.wrap(lambda uid: {"error": "no such user"}, name="lookup", check=checks.no_error())
    normal = mem.wrap(lambda uid: {"error": "no such user"}, name="lookup", check=checks.succeeds())
    with mem.episode() as ep:
        ep.recall("look up a user")
        lookup(1)
        lookup(2)
        assert _counts(mem, item) == (0, 0)
        assert sum("instead of raising" in r.getMessage() for r in caplog.records) == 1
        judged(3)
        assert _counts(mem, item) == (0, 1)
    with mem.episode() as ep:
        ep.recall("look up a user")
        normal(4)
        assert _counts(mem, item) == (1, 1)


# ---------------------------------------------------------------- telling outages from mistakes
@pytest.mark.parametrize("message, expected", [
    ("429 Too Many Requests", ErrorClass.TRANSIENT), ("HTTP 503", ErrorClass.TRANSIENT),
    ("rate limit exceeded", ErrorClass.TRANSIENT), ("400 Bad Request: unknown field 'dt'", ErrorClass.PROGRAMMATIC),
    ("something odd happened", ErrorClass.UNKNOWN)])
def test_plain_exceptions_are_classified_by_their_message(message, expected):
    assert classify_exception(RuntimeError(message)) is expected


def test_database_errors_are_classified(tmp_path):
    con = sqlite3.connect(tmp_path / "t.db", timeout=0)
    con.execute("CREATE TABLE t (a UNIQUE)")
    con.execute("INSERT INTO t VALUES (1)")
    con.commit()

    def raised(sql, c=con):
        with pytest.raises(sqlite3.Error) as e:
            c.execute(sql)
        return classify_exception(e.value)

    assert raised("SELECT nope FROM t") is ErrorClass.PROGRAMMATIC
    assert raised("INSERT INTO t VALUES (1)") is ErrorClass.PROGRAMMATIC
    con.rollback()
    other = sqlite3.connect(tmp_path / "t.db", timeout=0)
    other.execute("BEGIN IMMEDIATE")
    assert raised("BEGIN IMMEDIATE") is ErrorClass.TRANSIENT
    other.close()
    con.close()


@pytest.mark.parametrize("state, expected", [
    ("42703", ErrorClass.PROGRAMMATIC), ("23505", ErrorClass.PROGRAMMATIC), ("40P01", ErrorClass.TRANSIENT),
    ("57P01", ErrorClass.TRANSIENT), ("53300", ErrorClass.TRANSIENT)])
def test_sqlstates_are_classified_also_when_wrapped(state, expected):
    class DbError(Exception):
        sqlstate = state

    class OrmError(Exception):
        orig = DbError("x")

    assert classify_exception(DbError("x")) is classify_exception(OrmError("y")) is expected


def test_an_outage_behind_a_generic_error_is_an_outage():
    try:
        try:
            raise TimeoutError("timed out")
        except TimeoutError as e:
            raise RuntimeError("search failed") from e
    except RuntimeError as e:
        assert classify_exception(e) is ErrorClass.TRANSIENT


# ---------------------------------------------------------------- people
def test_a_correction_survives_another_agents_rewrite(mem):
    item = mem.add("Send email", ["Separate recipients with commas."])
    with mem.episode() as ep:
        ep.recall("send email")
        mem.edit(item.id, [rl.delta.replace("c1", "Separate recipients with spaces.")], reason="another agent")
        obs = ep.correct(item, "Separate recipients with semicolons.", authenticated=True)
    assert obs.verdict is Verdict.REWRITTEN
    assert mem.get(item.id).clause("c1").text == "Separate recipients with semicolons."


def test_attention_lists_what_nothing_will_fix(mem, caplog, tmp_path):
    item, _ = _dates(mem)
    watched = mem.add("Send email", ["Use commas."], key="email", tools=["send_email"])
    for _ in range(3):
        with mem.episode() as ep:
            ep.recall("fetch orders")
            ep.tool_result("get_orders", error=ValueError("invalid date"))
    with mem.episode() as ep:
        ep.use(watched)
        ep.tool_result("send_email", error=ValueError("bad recipient"))
    rows = mem.attention()
    assert [(r["item"], r["state"], r["failures"]) for r in rows] == [("orders", "stuck", 3), ("email", "watching", 1)]
    assert "invalid date" in rows[0]["last_error"] and "relock edit orders" in rows[0]["next"]
    assert sum("keeps failing" in r.getMessage() for r in caplog.records) == 1
    mem.edit(item.id, [rl.delta.replace("c2", FIX)], reason="by hand")
    assert [r["item"] for r in mem.attention()] == ["email"]


def test_redact_keeps_secrets_out_of_the_ledger(store):
    prompts = []

    def llm(prompt):
        prompts.append(prompt)
        return '{"ops": []}'

    mem = rl.Memory(store, rewriter=rl.LLMRewriter(llm), policy=rl.WritePolicy.eager(),
                    redact=lambda s: s.replace("hunter2", "[secret]"))
    item, _ = _dates(mem)
    with mem.episode("log in with hunter2", meta={"note": ["hunter2"]}) as ep:
        ep.recall("fetch orders hunter2")
        ep.expect(item, "hunter2 works", tool="get_orders")
        ep.tool_result("get_orders", {"password": "hunter2"}, error=ValueError("hunter2 rejected"))
        ep.tool_result("get_orders", {"password": "hunter2"})
    ledger = json.dumps([mem.events(limit=1000), mem.store.errors(item.id)], default=str)
    assert "hunter2" not in ledger and "[secret] rejected" in ledger
    assert prompts and "hunter2" not in prompts[0]

    def broken(text):
        raise KeyError(text)

    mem2 = rl.Memory(store, redact=broken)
    assert "hunter2" not in mem2.episode("use hunter2").task


# ---------------------------------------------------------------- MCP verifiers
def test_workspace_state_follows_the_files(tmp_path):
    pytest.importorskip("mcp")
    from relock_memory.integrations.mcp import workspace_state

    def git(*args):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args], cwd=tmp_path,
                       check=True, capture_output=True)

    assert workspace_state(str(tmp_path)) is None  # not a repository
    try:
        git("init", "-q")
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("git is not available")
    (tmp_path / "a.py").write_text("x = 1")
    git("add", ".")
    git("commit", "-qm", "one")
    clean = workspace_state(str(tmp_path))
    assert clean and clean == workspace_state(str(tmp_path))
    (tmp_path / "a.py").write_text("x = 2")
    first = workspace_state(str(tmp_path))
    (tmp_path / "a.py").write_text("x = 3")
    assert len({clean, first, workspace_state(str(tmp_path))}) == 3
    (tmp_path / "a.py").write_text("x = 1")
    (tmp_path / "new.py").write_text("")
    assert workspace_state(str(tmp_path)) not in (clean, first)


def test_a_red_check_the_agent_fixes_still_counts_against_the_rule(mem, tmp_path):
    """The usual coding loop: lint fails, the agent edits the file, lint passes. Every session."""
    pytest.importorskip("mcp")
    from relock_memory.integrations.mcp import build_server
    from test_integrations import _mcp_client, _text

    item = mem.add("Format code", ["Indent with tabs."], key="fmt")
    flag = tmp_path / "ok"
    lint = f'"{sys.executable}" -c "import os,sys; sys.exit(not os.path.exists(sys.argv[1]))" "{flag}"'
    server = build_server(mem, verifiers={"lint": lint}, verifier_cwd=str(tmp_path))

    async def main():
        async with _mcp_client(server) as c:
            for n in range(2):
                await c.call_tool("relock_begin", {"task": f"feature {n}"})
                await c.call_tool("relock_recall", {"query": "format code"})
                verdicts = []
                for fixed in (False, True):
                    flag.touch() if fixed else flag.unlink(missing_ok=True)
                    exp = _text(await c.call_tool("relock_expect", {"item": "fmt", "prediction": "lint passes"}))
                    out = json.loads(_text(await c.call_tool("relock_verify", {
                        "expectation_id": exp, "verifier": "lint"})))
                    verdicts.append(out["verdict"])
                assert verdicts[1] == "ignored"
                await c.call_tool("relock_end", {})

    asyncio.run(main())
    assert mem.pending(item.id)["evidence"] == 2 and mem.attention()[0]["state"] == "stuck"
