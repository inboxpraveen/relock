"""Failures that never say what is right: the model first decides whether the rule is to blame."""

from __future__ import annotations

import json

import pytest

import relock_memory as rl
from relock_memory import ErrorClass, Verdict
from relock_memory.export import rewrite_records
from relock_memory.signals import classify_message


def _llm(seen, *replies):
    left = list(replies)

    def llm(prompt):
        seen.append(prompt)
        return left.pop(0) if len(left) > 1 else left[0]

    return rl.LLMRewriter(llm)


def _fail(mem, item, *errors):
    for n, e in enumerate(errors):
        with mem.episode("charge the card") as ep:
            ep.use(item.id)
            [obs] = ep.tool_result("charge", error=e, args=n)
    return obs


def _charge(mem):
    return mem.add("Charge a card", ["Look up the card.", "Pass the amount in dollars."], key="charge", tools=["charge"])


CLAUSE = json.dumps({"why": "c2 says dollars", "cause": "clause", "clause": "c2",
                     "ops": [{"op": "replace", "id": "c2", "text": "Pass the amount in cents."},
                             {"op": "add", "text": "Be careful."}]})
CALL = json.dumps({"why": "The card ids were mistyped.", "cause": "call", "clause": None, "ops": []})


def test_only_the_clause_to_blame_is_changed(store):
    seen = []
    mem = rl.Memory(store, rewriter=_llm(seen, CLAUSE))
    item = _charge(mem)
    obs = _fail(mem, item, ValueError("Invalid integer: 12.50"), ValueError("Invalid integer: 89.99"))
    assert obs.verdict is Verdict.REWRITTEN
    assert [c.text for c in mem.get(item.id).clauses] == ["Look up the card.", "Pass the amount in cents."]
    [prompt] = seen
    assert 'cause "call"' in prompt and "1. charge: " in prompt and "Invalid integer: 12.50" in prompt
    [record] = rewrite_records(mem)
    assert record["prompt"] == prompt
    done = json.loads(record["completion"])
    assert (done["cause"], done["clause"], done["why"]) == ("clause", "c2", "c2 says dollars")


def test_a_slip_of_the_agent_leaves_the_rule_alone_and_says_why(store):
    seen = []
    mem = rl.Memory(store, rewriter=_llm(seen, CALL))
    item = _charge(mem)
    obs = _fail(mem, item, ValueError("no card card_1"), ValueError("no card card_l"))
    assert obs.verdict is Verdict.DECLINED and "mistyped" in obs.decision.reason
    assert mem.get(item.id).version == 1
    [event] = mem.store.events(item_id=item.id, type_="declined")
    assert event["data"]["judged"] == "The card ids were mistyped."
    [row] = mem.attention()
    assert (row["state"], row["judged"]) == ("watching", "The card ids were mistyped.")
    _fail(mem, item, ValueError("no card a"), ValueError("no card b"))
    [row] = mem.attention()  # it goes on failing well past the model's answer: a person should look
    assert row["state"] == "stuck" and "relock edit charge" in row["next"]


def test_a_missing_step_is_added(mem):
    reply = {"why": "a new required header", "cause": "missing", "clause": None,
             "ops": [{"op": "add", "text": "Send an Idempotency-Key header."}, {"op": "remove", "id": "c1"}]}
    mem.rewriter = _llm([], json.dumps(reply))
    item = _charge(mem)
    _fail(mem, item, ValueError("Header Idempotency-Key is required"), ValueError("Header Idempotency-Key is required"))
    assert [c.text for c in mem.get(item.id).clauses][-1] == "Send an Idempotency-Key header."
    assert len(mem.get(item.id).clauses) == 3


def test_an_edit_that_does_not_fit_the_cause_is_sent_back(mem):
    seen = []
    odd = json.dumps({"why": "?", "cause": "clause", "clause": "c2", "ops": [{"op": "add", "text": "Use cents."}]})
    mem.rewriter = _llm(seen, odd, CLAUSE)
    item = _charge(mem)
    _fail(mem, item, ValueError("Invalid integer: 1.5"), ValueError("Invalid integer: 2.5"))
    assert len(seen) == 2 and "no op fits it" in seen[1]
    assert mem.get(item.id).clause("c2").text == "Pass the amount in cents."


def test_a_reply_that_names_no_cause_is_taken_as_it_is(mem):
    mem.rewriter = _llm([], json.dumps({"ops": [{"op": "replace", "id": "c2", "text": "Pass the amount in cents."}]}))
    item = _charge(mem)
    _fail(mem, item, ValueError("Invalid integer: 1.5"), ValueError("Invalid integer: 2.5"))
    assert mem.get(item.id).version == 2


def test_a_stated_correction_is_not_second_guessed(mem):
    seen = []
    mem.rewriter = _llm(seen, json.dumps({"ops": [{"op": "replace", "id": "c2", "text": "Pass the amount in cents."}]}))
    item = _charge(mem)
    fix = "Pass the amount in cents."
    _fail(mem, item, rl.ToolError("Invalid integer", correction=fix), rl.ToolError("Invalid integer", correction=fix))
    assert "TRUSTED CORRECTION: Pass the amount in cents." in seen[0] and 'cause "call"' not in seen[0]


def test_an_export_names_the_other_items_the_prompt_named(store):
    seen = []
    mem = rl.Memory(store, rewriter=_llm(seen, CLAUSE))
    mine = _charge(mem)
    other = mem.add("Refund a card", ["Pass the amount as a number."], key="refund", tools=["charge"])
    for n in range(2):
        with mem.episode("charge the card") as ep:
            ep.use(mine.id)
            ep.use(other.id)
            ep.tool_result("charge", error=ValueError("Invalid integer"), args=n)
    records = list(rewrite_records(mem))
    assert records and all(r["prompt"] in seen for r in records)
    assert "Refund a card" in records[0]["prompt"]


@pytest.mark.parametrize("message", [
    "HTTPSConnectionPool(host='x', port=443): Max retries exceeded with url: /v1",
    "502 Server Error: Bad Gateway for url: https://x", "HTTP/1.1 503 Service Unavailable", "429 {\"error\": \"slow down\"}",
    "Error code: 529 - {'type': 'error'}", "read ECONNRESET", "TypeError: fetch failed", "context deadline exceeded",
    "An error occurred (ThrottlingException) when calling the InvokeModel operation: Rate exceeded",
    "FATAL: the database system is starting up", "FATAL: sorry, too many clients already",
    "Error: 14 UNAVAILABLE: No connection established", "Page.goto: Timeout 30000ms exceeded.",
    "asyncio.exceptions.TimeoutError", "openai.RateLimitError: Error code: 429 - {'error': 1}", '{"status":503}',
    "[SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in violation of protocol",
    "Traceback (most recent call last):\n  File \"a.py\", line 1\nKeyError: 'k'\n\nDuring handling of the above exception, "
    "another exception occurred:\n\nTraceback (most recent call last):\n  File \"b.py\", line 2\nhttpx.ConnectTimeout: x",
    "The connection to the server localhost:8080 was refused - did you specify the right host or port?",
])
def test_an_outage_in_words_never_counts(message):
    assert classify_message(message) is ErrorClass.TRANSIENT


@pytest.mark.parametrize("message", [
    "422 [{\"type\": \"missing\", \"msg\": \"Field required\"}]", "HTTP/1.1 410 Gone", "Error: 3 INVALID_ARGUMENT: bad date",
    "405 Client Error: Method Not Allowed for url: https://x", "Request failed with status code 404",
    "Traceback (most recent call last):\n  File \"a.py\"\nAttributeError: 'DataFrame' object has no attribute 'append'",
    "Invalid integer: 12.50", "value 72 is outside the allowed range 10-30", "bash: yarn: command not found",
    "get() got an unexpected keyword argument 'timeout'", "Received unknown parameter: timeout_ms",
])
def test_a_rejected_call_in_words_counts_in_full(message):
    assert classify_message(message) is ErrorClass.PROGRAMMATIC


@pytest.mark.parametrize("message", [
    "SyntaxError: unexpected EOF while parsing", "bash: -c: line 1: unexpected EOF while looking for matching `\"'",
    "error[E0308]: mismatched types\n   --> src/lexer.rs:502:20\n    |\n502 |         self.pos = offset;\n    |     ^^^^^^",
    "  500 |   expect(total).toBe(10)\n      |                 ^\n  501 | })", "500 passed, 1 failed",
    "FAILED (failures=1)\n503 tests run", "error: 500 lines exceed the limit of 400", "504 files changed, 2 insertions(+)",
    "src/ratelimit.ts(5,3): error TS2322: Type 'string' is not assignable to type 'number'.",
    "FAILED tests/timeout.py::test_rate_limit - assert 1 == 2", "CONFLICT (content): Merge conflict in src/timeouts.py",
    "error: cannot find function `throttle` in this scope", "unused variable: `timeout`", "KeyError: 'timeout'",
    "ReferenceError: rateLimiter is not defined", "NameError: name 'timeout' is not defined",
    "error TS2339: Property 'timeout' does not exist on type 'Options'.", "assert 503 == 200",
    "invalid value for '--timeout': 'abc' is not a valid integer.", 'syntax error at or near "timeouts"',
    "Traceback (most recent call last):\n  File \"a.py\", line 502, in run\n    get(url, timeout=30)\nValueError: bad date",
])
def test_code_that_mentions_a_timeout_is_not_an_outage(message):
    """An outage never counts, so a rule behind an error like these would never be fixed."""
    assert classify_message(message) is not ErrorClass.TRANSIENT


@pytest.mark.parametrize("message", ["something odd", "exit status 1", "500 rows were skipped", "it didn't work"])
def test_unclear_words_count_half(message):
    assert classify_message(message) is ErrorClass.UNKNOWN


def test_a_huge_error_is_judged_quickly_by_its_ends():
    import time
    start = time.perf_counter()
    assert classify_message("x = 1;\n" * 200_000 + "ValueError: bad date") is ErrorClass.PROGRAMMATIC
    assert time.perf_counter() - start < 1
