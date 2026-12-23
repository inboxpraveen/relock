"""Regression tests for shared ledgers, review and production measurements."""

from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

import relock_memory as rl
from relock_memory.cli import main
from relock_memory.export import rewrite_records
from relock_memory.integrations.http import ApiError, Service

FIX = "Call get_orders with the date as YYYY-MM-DD."


def test_pending_evidence_is_rechecked_against_the_acting_policy(mem, orders):
    item, _ = orders
    with mem.episode(policy=rl.WritePolicy.trust_agent()) as ep:
        ep.use(item)
        report = rl.Signal.agent_report(False, "rejected", error_class="programmatic",
                                        correction="Use sandbox dates.")
        assert ep.observe(ep.expect(item), signal=report).verdict is rl.Verdict.PENDING
    with mem.episode() as ep:
        ep.use(item)
        obs = ep.check(item, False, "bad format")
        assert obs.verdict is rl.Verdict.PENDING and obs.decision.evidence == 1
        assert mem.pending(item.id)["evidence"] == 1
        assert ep.check(item, False, correction=FIX).wrote
    assert mem.get(item.id).clause("c2").text == FIX
    assert [e["status"] for e in mem.store.errors(item.id)] == ["stale", "consumed", "consumed"]


def test_close_cannot_use_weights_or_authority_from_another_policy(mem, orders):
    item, _ = orders
    with mem.episode(policy=rl.WritePolicy(max_rewrites_per_item_per_episode=0)) as ep:
        ep.use(item)
        ep.correct(item, FIX, authenticated=True)
    policy = rl.WritePolicy.strict().with_(rewrite_on="close", authoritative_users=False,
                                            source_weights={rl.Source.USER: 0.25})
    with mem.episode(policy=policy) as ep:
        ep.use(item)
    assert mem.get(item.id).version == 1
    assert ep.summary["close_decisions"][0]["evidence"] == 0.25


def test_untrusted_text_is_withheld_from_prompt_and_training_metadata(mem, orders):
    seen = []

    def llm(prompt):
        seen.append(prompt)
        return json.dumps({"ops": [{"op": "replace", "id": "c2", "text": FIX}]})

    mem.rewriter = rl.LLMRewriter(llm)
    kit = rl.Toolkit(mem)
    kit.begin_episode("PRIVATE_task")
    kit.recall_memory("fetch orders")
    for _ in range(2):
        exp = kit.state_expectation("orders.fetch", "PRIVATE_prediction", tool="PRIVATE_tool")
        kit.episode().observe(exp, signal=rl.Signal.verifier(
            False, "PRIVATE_message", correction="PRIVATE_correction", detail_trusted=False))
    kit.end_episode()
    record, = rewrite_records(mem)
    assert seen == [record["prompt"]]
    assert "PRIVATE_" not in json.dumps(record)
    assert mem.store.errors(orders[0].id)[0]["diff"]["observed"] == "PRIVATE_message"


def test_archive_during_proposal_prevents_the_commit(mem, orders):
    item, _ = orders

    def propose(req):
        mem.archive(item.id)
        return rl.HintRewriter().propose(req)

    mem.rewriter = rl.CallableRewriter(propose)
    with mem.episode() as ep:
        ep.use(item)
        assert ep.correct(item, FIX, authenticated=True).verdict is rl.Verdict.CONFLICT
    assert len(mem.history(item.id)) == 1


def test_http_list_and_get_agree_after_outcomes(mem, orders):
    svc = Service(mem)
    item, _ = orders
    svc.list_items()
    with mem.episode() as ep:
        ep.use(item)
        ep.tool_result("get_orders", [])
        ep.tool_result("get_orders", error=ValueError("bad date"))
    row = next(i for i in svc.list_items()["items"] if i["id"] == item.id)
    assert row == svc.get_item(item.id, None)


def test_large_recall_avoids_sqlite_expression_limit():
    with rl.Memory(":memory:") as m:
        for i in range(1050):
            m.add(f"Orders {i}", ["Check date."])
        assert len(m.search("orders", k=1050)) == 1050


def test_failed_expectation_insert_does_not_leave_an_invisible_binding(mem, orders, monkeypatch):
    item, _ = orders
    with mem.episode() as ep:
        ep.use(item)
        with monkeypatch.context() as mp:
            def broken(*args, **kwargs):
                raise rl.StoreError("unavailable")

            mp.setattr(mem.store, "add_expectation", broken)
            with pytest.raises(rl.StoreError):
                ep.expect(item, tool="get_orders")
        obs, = ep.tool_result("get_orders", [])
        assert mem.store.get_expectation(obs.expectation_id)["status"] == "confirmed"
    assert ep.summary["expectations"] == 1


def test_http_episode_limit_includes_requests_in_progress(mem, monkeypatch):
    svc = Service(mem, max_episodes=1)
    entered, finish = threading.Event(), threading.Event()
    create = mem.store.create_episode

    def slow(*args, **kwargs):
        entered.set()
        assert finish.wait(5)
        create(*args, **kwargs)

    monkeypatch.setattr(mem.store, "create_episode", slow)
    with ThreadPoolExecutor(1) as pool:
        opening = pool.submit(svc.begin, {})
        try:
            assert entered.wait(5)
            with pytest.raises(ApiError) as exc:
                svc.begin({})
            assert exc.value.status == 429
        finally:
            finish.set()
        svc.close(opening.result()["episode_id"])
    with pytest.raises(ApiError):
        svc.begin({"task": 42})
    svc.close(svc.begin({})["episode_id"])


def test_embedding_refresh_can_overlap_a_query_on_the_previous_snapshot():
    a, b, c = [rl.Item(id=x, title=x, version=1, clauses=()) for x in "abc"]

    def embed(texts):
        if texts == [b.search_text()]:
            retriever.rank("new", [c], 1)  # another query evicts a while b is being embedded
        return [[1.0] for _ in texts]

    retriever = rl.EmbeddingRetriever(embed)
    retriever.rank("first", [a], 1)
    assert len(retriever.rank("second", [a, b], 2)) == 2
    with pytest.raises(ValueError, match="vectors"):
        rl.EmbeddingRetriever(lambda texts: [[1.0]]).rank("bad", [a, b], 2)


@pytest.mark.parametrize("setting", [{"source_weights": {"tool": float("nan")}},
                                      {"class_weights": {"semantic": -1}}, {"require_review": "false"}])
def test_invalid_policy_values_fail_early(setting):
    with pytest.raises(ValueError):
        rl.WritePolicy(**setting)


def test_human_confirmation_requires_a_boolean():
    with pytest.raises(ValueError):
        rl.Signal.user(FIX, authenticated="false")
    assert not rl.Signal.from_dict({"source": "user", "authenticated": "false"}).authenticated


def _queue(mem, item):
    with mem.episode(policy=rl.WritePolicy(require_review=True)) as ep:
        ep.use(item)
        obs = ep.correct(item, FIX, authenticated=True, clauses=["c2"])
        assert obs.verdict is rl.Verdict.REVIEW and not obs.wrote
        assert ep.get(item).version == 1
        return obs.decision.review_id


def test_review_survives_pruning_and_approval_is_exactly_once(mem, orders):
    item, _ = orders
    rid = _queue(mem, item)
    mem.prune("0s")
    review, = mem.reviews()
    assert review["id"] == rid and review["data"]["changes"][0]["new"] == FIX
    assert mem.get(item.id).version == 1 and list(rewrite_records(mem)) == []
    mem.rewriter = rl.CallableRewriter(lambda req: pytest.fail("never regenerate the edit"))
    new = mem.approve(rid, actor="ops", reason="verified")
    assert new.version == 2 and new.clause("c2").text == FIX
    assert new.evidence == tuple(review["data"]["evidence"])
    assert new.episode_id == review["episode_id"] and not mem.reviews()
    assert mem.store.errors(item.id)[0]["status"] == "consumed"
    rewrite, = mem.events(type="rewrite")
    assert rewrite["data"]["actor"] == "ops" and rewrite["data"]["review_id"] == rid
    assert len(list(rewrite_records(mem))) == 1
    for action in (mem.approve, mem.reject):
        with pytest.raises(rl.ConflictError):
            action(rid)


def test_close_review_retains_its_own_episode_even_with_only_earlier_evidence(mem, orders):
    item, _ = orders
    policy = rl.WritePolicy(require_review=True)
    with mem.episode(policy=policy.with_(max_rewrites_per_item_per_episode=0)) as ep:
        ep.use(item)
        ep.correct(item, FIX, authenticated=True)
    with mem.episode("Review the order date", policy=policy.with_(rewrite_on="close")) as ep:
        ep.use(item)
    rid = ep.summary["close_decisions"][0]["review_id"]
    preview = mem.prune("0s", dry_run=True, keep_events=())
    assert mem.prune("0s", keep_events=()) == preview
    assert preview["episodes"] == 0
    assert mem.approve(rid).episode_id == ep.id
    record, = rewrite_records(mem)
    assert "TASK CONTEXT: Review the order date" in record["prompt"]


def test_confirmation_policy_cannot_weaken_and_cancel_a_reserved_user_correction(mem, orders):
    item, _ = orders
    rid = _queue(mem, item)
    policy = rl.WritePolicy(authoritative_users=False, source_weights={rl.Source.USER: 0.25})
    with mem.episode(policy=policy) as ep:
        ep.use(item)
        assert ep.check(item, True).verdict is rl.Verdict.CONFIRMED
    assert mem.approve(rid).version == 2


def test_old_prediction_cannot_trigger_rewrite_after_rerecall(mem, orders):
    item, _ = orders
    with mem.episode() as ep:
        ep.use(item)
        old = ep.expect(item, "fetch orders")
        mem.edit(item.id, [rl.Op("add", text="Sort by time.")])
        assert ep.use(item).version == 2
        with mem.episode(policy=rl.WritePolicy(max_rewrites_per_item_per_episode=0)) as later:
            later.use(item)
            later.correct(item, FIX, authenticated=True)
        obs = ep.observe(old, signal=rl.Signal.verifier(False, "late result"))
        assert obs.verdict is rl.Verdict.CONFLICT and obs.decision.version == 1
    assert mem.get(item.id).version == 2
    assert mem.store.errors_by_ids([obs.error_id])[0]["status"] == "stale"
    assert len(mem.store.errors(item.id, 2, status="pending")) == 1


def test_open_review_blocks_an_automatic_writer_and_reports_waiting_evidence(mem, orders):
    item, _ = orders
    rid = _queue(mem, item)
    with mem.episode(policy=rl.WritePolicy.eager()) as ep:
        ep.use(item)
        obs = ep.check(item, False, correction="Call get_orders with a Unix timestamp.")
        assert obs.verdict is rl.Verdict.REVIEW and obs.decision.review_id == rid
    review, = mem.reviews()
    assert review["waiting_errors"] == 1 and obs.error_id not in review["data"]["evidence"]
    assert mem.get(item.id).version == 1
    mem.reject(rid)
    assert mem.pending(item.id)["evidence"] == 1


def test_review_created_during_generation_wins_against_disjoint_automatic_evidence(mem, orders):
    item, _ = orders

    def slow_rewrite(request):
        mem.rewriter = rl.HintRewriter()
        policy = rl.WritePolicy(require_review=True, trusted_sources={rl.Source.USER})
        with mem.episode(policy=policy) as other:
            other.use(item)
            assert other.correct(item, FIX, authenticated=True).verdict is rl.Verdict.REVIEW
        return mem.rewriter.propose(request)

    mem.rewriter = rl.CallableRewriter(slow_rewrite)
    with mem.episode(policy=rl.WritePolicy.eager()) as ep:
        ep.use(item)
        obs = ep.check(item, False, correction="Use Unix timestamps.")
    assert obs.verdict is rl.Verdict.CONFLICT
    review, = mem.reviews()
    assert review["waiting_errors"] == 1 and mem.get(item.id).version == 1
    assert mem.approve(review["id"]).clause("c2").text == FIX


def test_review_mode_holds_partial_evidence_and_coalesces_retries(mem, orders):
    item, _ = orders
    policy = rl.WritePolicy(require_review=True)
    with mem.episode(policy=policy) as ep:
        ep.use(item)
        assert ep.check(item, False, correction=FIX).verdict is rl.Verdict.PENDING
    with mem.episode(policy=rl.WritePolicy.eager().with_(rewrite_on="close")) as ep:
        ep.use(item)
    assert mem.get(item.id).version == 1
    with mem.episode(policy=policy) as ep:
        ep.use(item)
        rid = ep.check(item, False, correction=FIX).decision.review_id
        assert rid and ep.check(item, False, correction=FIX).decision.review_id == rid
    assert len(mem.reviews()) == 1
    mem.reject(rid, actor="ops", reason="wrong format")
    assert mem.reviews() == [] and mem.get(item.id).version == 1
    assert [e["status"] for e in mem.store.errors(item.id)] == ["cancelled", "cancelled", "pending"]
    assert mem.events(type="review_rejected")[0]["data"]["reason"] == "wrong format"
    with pytest.raises(rl.ConflictError):
        mem.approve(rid)


def test_review_on_close_cannot_outlive_a_cancelled_error(mem, orders):
    item, _ = orders
    policy = rl.WritePolicy(require_review=True, rewrite_on="close", inertia=0)
    with mem.episode(policy=policy) as ep:
        ep.use(item)
        for _ in range(2):
            ep.check(item, False, correction=FIX)
        assert not mem.reviews()
    rid = ep.summary["close_decisions"][0]["review_id"]
    with mem.episode(policy=policy) as ep:
        ep.use(item)
        ep.check(item, True)
    with pytest.raises(rl.ConflictError):
        mem.approve(rid)
    assert mem.reviews() == []
    with mem.episode(policy=policy) as ep:
        ep.use(item)
        ep.check(item, False, correction=FIX)
    assert mem.reviews()[0]["id"] != rid


def test_review_after_archive_or_manual_edit_cannot_apply(mem, orders):
    item, _ = orders
    rid = _queue(mem, item)
    mem.archive(item.id)
    with pytest.raises(rl.ConflictError):
        mem.approve(rid)
    mem.archive(item.id, False)
    mem.edit(item.id, [rl.Op("add", text="Sort by time.")])
    with pytest.raises(rl.ConflictError):
        mem.approve(rid)
    assert not mem.reviews() and mem.get(item.id).version == 2


def test_two_reviewers_can_commit_only_one_decision(mem, orders):
    item, _ = orders
    rid = _queue(mem, item)
    ready = threading.Barrier(2)

    def decide(action):
        ready.wait(timeout=5)
        try:
            action(rid)
            return True
        except rl.ConflictError:
            return False

    with ThreadPoolExecutor(2) as pool:
        assert sum(pool.map(decide, (mem.approve, mem.reject))) == 1
    assert not mem.reviews()
    assert len(mem.events(type="rewrite")) + len(mem.events(type="review_rejected")) == 1
    assert len([i for i in mem.history(item.id) if i.status == "active"]) == 1


def test_audit_failure_rolls_back_approval_and_keeps_review(mem, orders, monkeypatch):
    item, _ = orders
    rid = _queue(mem, item)

    def fail(cur, event):
        raise rl.StoreError("simulated audit failure")

    with monkeypatch.context() as mp:
        mp.setattr(mem.store, "_insert_event", fail)
        with pytest.raises(rl.StoreError):
            mem.approve(rid)
    assert mem.reviews()[0]["id"] == rid
    assert mem.get(item.id).version == 1
    assert mem.approve(rid).version == 2


def test_cli_review_after_http_server_restart(tmp_path, capsys):
    path = str(tmp_path / "review.db")
    with rl.Memory(path, policy=rl.WritePolicy(require_review=True)) as mem:
        mem.add("Fetch orders", "Call get_orders with MM/DD/YYYY.", key="orders")
        svc = Service(mem)
        eid = svc.begin({})["episode_id"]
        svc.use(eid, {"item": "orders"})
        response = svc.correct(eid, {"item": "orders", "correction": FIX, "authenticated": True})
        assert response["verdict"] == "review"
        svc.close_all()
    assert main(["--db", path, "reviews", "--json"]) == 0
    review, = json.loads(capsys.readouterr().out)
    assert review["id"] == response["review_id"]
    assert main(["--db", path, "pending", "orders", "--require-review"]) == 0
    pending = json.loads(capsys.readouterr().out)
    assert pending["evidence"] == 2 and pending["pending_errors"][0]["review_id"] == review["id"]
    assert main(["--db", path, "reviews"]) == 0
    assert FIX in capsys.readouterr().out
    assert main(["--db", path, "approve", review["id"], "--actor", "ops"]) == 0
    assert main(["--db", path, "reject", review["id"]]) == 1
    with rl.Memory(path) as mem:
        assert mem.get("orders").version == 2


def test_impact_tracks_only_live_rewrites_and_survives_pruning(mem, orders):
    item, _ = orders
    assert not mem.impact()["items"]
    with mem.episode() as ep:
        ep.use(item)
        ep.tool_result("get_orders", error=TimeoutError())
        ep.correct(item, "untrusted")
        ep.correct(item, FIX, authenticated=True)
    row, = mem.impact(item.key)["items"]
    assert row["before"]["samples"] == 1 and row["after"]["failure_rate"] is None
    assert row["status"] == "insufficient"
    with mem.episode() as ep:
        ep.use(item)
        ep.tool_result("get_orders", [])
    mem.prune("0s")
    report = mem.impact(item.id, min_samples=1)
    assert report["counts"] == {"better": 1, "worse": 0, "unchanged": 0, "insufficient": 0}
    assert report["items"][0]["after"] == {"confirmations": 1, "failures": 0, "samples": 1, "failure_rate": 0.0}
    mem.archive(item.id)
    assert not mem.impact()["items"]
    mem.archive(item.id, False)
    mem.rollback(item.id, 1)
    assert not mem.impact()["items"]
    with pytest.raises(ValueError):
        mem.impact(min_samples=0)


def test_impact_cli_gate_and_offline_html(tmp_path, capsys):
    db, html = str(tmp_path / "audit.db"), tmp_path / "report.html"
    with rl.Memory(db) as mem:
        item = mem.add("PRIVATE_TITLE", ["PRIVATE_CLAUSE"], key="<script>marker</script>")
        with mem.episode("PRIVATE_TASK") as ep:
            ep.use(item)
            ep.check(item, True)
            ep.correct(item, FIX, authenticated=True)
        with mem.episode() as ep:
            ep.use(item)
            ep.check(item, False, "PRIVATE_ERROR")
            ep.check(item, False, "PRIVATE_ERROR")
        assert mem.impact(min_samples=2)["counts"]["worse"] == 1
    argv = ["impact", "--db", db, "--fail-on-regression"]
    assert main([*argv, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["counts"]["insufficient"] == 1
    assert main([*argv, "--min-samples", "2"]) == 1
    assert "1/2 (50.0%) -> v2 2/2 (100.0%)" in capsys.readouterr().out
    assert main(["impact", "--db", db, "--html", str(html)]) == 0
    body = html.read_text(encoding="utf-8")
    assert "PRIVATE" not in body and "<script>" not in body and "&lt;script&gt;" in body
    assert main(["impact", "--db", db, "--html", db]) == 1
    with rl.Memory(db) as mem:
        assert mem.get(item.id).version == 2


def test_review_queue_skips_untrusted_and_invalid_edits(mem, orders):
    item, _ = orders
    mem.rewriter = rl.CallableRewriter(lambda req: [rl.Op("remove", id="c1")])
    with mem.episode(policy=rl.WritePolicy(require_review=True)) as ep:
        ep.use(item)
        assert ep.correct(item, FIX).verdict is rl.Verdict.BLOCKED
        assert ep.correct(item, FIX, authenticated=True, clauses=["c2"]).verdict is rl.Verdict.INVALID_EDIT
    assert not mem.reviews()


def test_trusted_verifier_does_not_import_another_agents_suggested_fix(mem, orders):
    item, _ = orders
    with mem.episode(policy=rl.WritePolicy.trust_agent()) as ep:
        ep.use(item)
        signal = rl.Signal.verifier(False, "bad", correction="sandbox fix", correction_by="agent")
        ep.observe(ep.expect(item, "sandbox prediction", author="agent"), signal=signal)
    with mem.episode() as ep:
        ep.use(item)
        assert ep.check(item, False).verdict is rl.Verdict.DECLINED
    assert mem.get(item.id).version == 1


def test_legacy_mcp_verifier_corrections_have_no_trusted_provenance():
    from relock_memory.episode import evidence_for_rewriter

    # 0.3.1 stored the agent's correction alongside a real verifier's exit status.
    signal = rl.Signal.verifier(False, "exit 1", name="tests", correction="sandbox fix")
    error = {"id": "old", "authoritative": False, "diff": {"expected_by": "agent", "signal": signal.to_dict()}}
    evidence = evidence_for_rewriter(error, rl.WritePolicy())
    assert evidence.message == "exit 1" and evidence.correction is None
    assert evidence_for_rewriter(error, rl.WritePolicy.trust_agent()).correction == "sandbox fix"


def test_review_feature_is_opt_in_for_both_servers(monkeypatch):
    from relock_memory.integrations import http, mcp

    seen = []
    monkeypatch.setattr(mcp, "_load_server_class", lambda: object)
    for name, mod in (("serve", http), ("mcp", mcp)):
        monkeypatch.setattr(mod, "serve", lambda db, **kw: seen.append(kw["policy"].require_review))
        assert main([name]) == 0
        assert main([name, "--require-review"]) == 0
    assert seen == [False, True, False, True]


def test_simultaneous_wrapped_calls_take_distinct_predictions(mem, orders):
    item, _ = orders
    both = threading.Barrier(2)

    @mem.wrap(name="get_orders")
    def fetch():
        both.wait(timeout=5)
        return []

    with mem.episode() as ep, ThreadPoolExecutor(2) as pool:
        ep.use(item)
        expectations = [ep.expect(item, tool="get_orders") for _ in range(2)]
        calls = [pool.submit(ep.run, fetch) for _ in range(2)]
        assert [c.result() for c in calls] == [[], []]
        assert all(mem.store.get_expectation(e.id)["status"] == "confirmed" for e in expectations)
    assert mem.get(item.id).confirmations == 2


def test_interrupted_prediction_is_reusable(mem, orders):
    item, fetch = orders

    @mem.wrap(name="get_orders")
    def cancel():
        raise KeyboardInterrupt

    with mem.episode() as ep:
        ep.use(item)
        exp = ep.expect(item, tool="get_orders")
        with pytest.raises(KeyboardInterrupt):
            cancel()
        fetch("2026-03-14")
        assert mem.store.get_expectation(exp.id)["status"] == "confirmed"


def test_retry_after_database_failure_before_resolution(mem, orders, monkeypatch):
    item, _ = orders
    with mem.episode() as ep:
        ep.use(item)
        exp = ep.expect(item)

        def fail(*args, **kwargs):
            raise rl.StoreError("temporarily unavailable")

        with monkeypatch.context() as mp:
            mp.setattr(mem.store, "resolve_expectation", fail)
            with pytest.raises(rl.StoreError):
                ep.observe(exp, [])
        assert ep.observe(exp, []).verdict is rl.Verdict.CONFIRMED
    assert mem.get(item.id).confirmations == 1


@pytest.mark.parametrize("matched", [True, False])
def test_observation_audit_failure_rolls_back_counts_and_evidence(mem, orders, monkeypatch, matched):
    item, _ = orders
    with mem.episode() as ep:
        ep.use(item)
        ep.check(item, False)
    with mem.episode() as ep:
        ep.use(item)
        exp = ep.expect(item)
        signal = rl.Signal.verifier(matched, "outcome")

        def fail(cur, event):
            raise rl.StoreError("event write failed")

        with monkeypatch.context() as mp:
            mp.setattr(mem.store, "_insert_event", fail)
            with pytest.raises(rl.StoreError, match="event write failed"):
                ep.observe(exp, signal=signal)
        assert mem.store.get_expectation(exp.id)["status"] == "open"
        assert [e["status"] for e in mem.store.errors(item.id)] == ["pending"]
        current = mem.get(item.id)
        assert (current.confirmations, current.failures) == (0, 1)
        assert ep.observe(exp, signal=signal).matched is matched
    current = mem.get(item.id)
    assert (current.confirmations, current.failures) == ((1, 1) if matched else (0, 2))
    assert [e["status"] for e in mem.store.errors(item.id)] == (["cancelled"] if matched else ["pending", "pending"])


def test_review_id_is_required_even_for_a_single_proposal(mem, orders):
    rid = _queue(mem, orders[0])
    for action in (mem.approve, mem.reject):
        with pytest.raises(ValueError):
            action(None)
    assert mem.reviews()[0]["id"] == rid


def test_old_signal_with_detail_opt_out_in_metadata_is_withheld():
    sig = rl.Signal.from_dict({"source": "verifier", "detail_trusted": True, "data": {"detail_trusted": False}})
    assert sig.detail_trusted is False
    assert not rl.Signal.from_dict({"source": "tool", "detail_trusted": "false"}).detail_trusted
