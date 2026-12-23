"""Finding the right procedure: word forms, other scripts, embeddings, and what a model is told."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

import relock_memory as rl
from relock_memory._words import search_terms, stem, tokenize
from relock_memory.integrations.toolkit import Toolkit
from relock_memory.signals import ErrorClass, classify_exception

DATA = json.loads(Path(__file__).resolve().parents[1].joinpath("docs/results/search/queries.json").read_text("utf-8"))


# ---------------------------------------------------------------- words
@pytest.mark.parametrize("words", [
    "order orders ordered ordering", "deploy deploys deployed deploying deployment deployments",
    "migrate migrated migrating migration migrations", "query queries", "invoice invoices invoicing",
    "delete deleted deletion", "create created creation", "cancel cancelled cancellation", "approve approval approved",
    "pay paying payment payments", "ship shipping shipment", "configure configuration", "address addresses",
    "batch batches", "month monthly", "api apis", "id ids", "company companies", "log logs logged logging"])
def test_forms_of_a_word_are_one_word(words):
    assert len({stem(w) for w in words.split()}) == 1


@pytest.mark.parametrize("a, b", [
    ("important", "import"), ("internal", "intern"), ("station", "state"), ("general", "generate"),
    ("policy", "police"), ("custom", "customer"), ("status", "state"), ("rate", "rat"), ("organ", "organization")])
def test_different_words_stay_apart(a, b):
    assert stem(a) != stem(b)


def test_names_and_codes_are_left_alone():
    for word in ("v2", "sha256", "eu", "m5", "50000", "über"):
        assert stem(word) == word
    assert {"get", "order", "getorder"} <= set(search_terms("getOrders"))
    assert {"http", "server"} <= set(search_terms("HTTPServer"))
    assert set(search_terms("APIs")) == {"api"}


@pytest.mark.parametrize("clause, query", [
    ("退款需要经理批准", "退款"), ("退款需要经理批准", "经理批准"), ("注文をキャンセルする前に確認する", "注文 キャンセル"),
    ("환불은 관리자가 승인합니다", "환불 승인"), ("भुगतान से पहले पूछें", "भुगतान"), ("Rückerstattung prüfen", "ruckerstattung"),
    ("Déployer après validation", "deployer apres"), ("ＡＰＩ キーを使う", "api")])  # noqa: RUF001
def test_every_script_is_searchable(mem, clause, query):
    mem.add("X", [clause], key="hit")
    mem.add("Unrelated", ["Nothing in common here."], key="other")
    assert [h.item.key for h in mem.search(query)] == ["hit"]


def test_a_correction_in_chinese_replaces_the_rule_it_corrects(mem):
    item = mem.add("退款", ["先确认订单号。", "退款金额以美元为单位传递。"], tools=["refund"])
    with mem.episode() as ep:
        ep.recall("退款")
        for _ in range(2):
            ep.tool_result("refund", error=rl.ToolError("bad amount", correction="退款金额以美分为单位传递。"))
    assert [c.text for c in mem.get(item.id).clauses] == ["先确认订单号。", "退款金额以美分为单位传递。"]


def test_the_study_still_searches_by_the_words_as_written():
    from relock_memory.bench.systems import AppendNotes, RelockSystem

    assert RelockSystem().mem.retriever.tokenizer is tokenize and AppendNotes().retriever.tokenizer is tokenize


# ---------------------------------------------------------------- quality on the published queries
def test_search_quality_does_not_get_worse():
    mem = rl.Memory(":memory:")
    for i in DATA["items"]:
        mem.add(i["title"], i["clauses"], key=i["key"], tools=i["tools"], tags=i["tags"])

    def found(kind):
        queries = [q for q in DATA["queries"] if q["kind"] == kind]
        return sum(q["key"] in {h.item.key for h in mem.search(q["q"], k=3)} for q in queries) / len(queries)

    assert found("close") >= 0.97 and found("short") >= 0.83
    # what "Also in memory" relies on: a procedure is found by its title
    assert all(mem.search(i["title"], k=3)[0].item.key == i["key"] for i in DATA["items"])


# ---------------------------------------------------------------- words and meaning together
MEANING = {"money": (1.0, 0.0, 0.1), "travel": (0.0, 1.0, 0.1), "other": (0.1, 0.1, 1.0)}


def _embed(texts):
    def topic(text):
        t = text.lower()
        return ("money" if any(w in t for w in ("refund", "cash", "invoice")) else
                "travel" if any(w in t for w in ("flight", "train")) else "other")
    return [MEANING[topic(t)] for t in texts]


def test_a_weak_match_by_words_does_not_outvote_the_meaning(store):
    mem = rl.Memory(store, embed=_embed)
    mem.add("Refund an order", ["Check the receipt."], key="refund")
    for n in range(8):
        mem.add(f"Note {n}", ["Somebody asked about their things back in May."], key=f"n{n}")
    assert mem.search("somebody wants their cash back")[0].item.key == "refund"


def test_an_exact_word_decides_between_items_of_the_same_meaning(store):
    mem = rl.Memory(store, embed=_embed)
    mem.add("Refund an order", ["Use refund_v1."], key="a")
    mem.add("Refund a subscription", ["Use refund_v2."], key="b")
    mem.add("Book a flight", ["Ask for the dates."], key="c")
    assert mem.search("refund for a subscription")[0].item.key == "b"


def test_a_retriever_without_relevance_is_fused_by_position(mem):
    class Mine:
        def rank(self, query, items, k):
            return [(i, 1000.0) for i in items if i.key == "mine"][:k]

    mem.add("Words match", ["alpha beta"], key="words")
    mem.add("Unrelated", ["gamma"], key="mine")
    both = rl.HybridRetriever(rl.BM25Retriever(), Mine())
    assert {i.key for i, _ in both.rank("alpha beta", mem._active_items(), 5)} == {"words", "mine"}


def test_failed_embeddings_are_not_tried_on_every_recall(store):
    calls = []

    def embed(texts):
        calls.append(texts)
        raise TimeoutError("no answer")

    retriever = rl.HybridRetriever(rl.BM25Retriever(), rl.EmbeddingRetriever(embed), retry_after=0.3)
    mem = rl.Memory(store, retriever=retriever)
    mem.add("Orders", ["fetch by date"], key="o")
    for _ in range(5):
        assert mem.search("date")[0].item.key == "o"
    assert len(calls) == 1
    retriever._resting.clear()  # as after retry_after seconds
    assert mem.search("date") and len(calls) == 2


def test_your_own_tokenizer(store):
    mem = rl.Memory(store, retriever=rl.BM25Retriever(tokenizer=lambda text: text.split("/")))
    mem.add("a b/c d", ["x"], key="k")
    assert mem.search("a b") and not mem.search("a")


# ---------------------------------------------------------------- the embeddings client
@pytest.fixture
def endpoint():
    class Handler(BaseHTTPRequestHandler):
        status, seen, drop = 200, [], 0

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            Handler.seen.append((self.path, self.headers.get("Authorization"), body))
            rows = [{"index": n, "embedding": v} for n, v in enumerate(_embed(body["input"]))][Handler.drop:]
            out = json.dumps({"data": rows[::-1]}).encode()  # the order is not guaranteed
            self.send_response(Handler.status)
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield Handler, f"http://127.0.0.1:{server.server_address[1]}/v1"
    server.shutdown()
    server.server_close()


def test_embeddings_client(endpoint, monkeypatch, store):
    handler, url = endpoint
    monkeypatch.setenv("OPENAI_API_KEY", "sk-never-sent-elsewhere")
    monkeypatch.setenv("RELOCK_EMBED_BASE_URL", url)
    monkeypatch.setenv("RELOCK_EMBED_MODEL", "m")
    client = rl.OpenAICompatibleEmbeddings()
    assert client(["cash", "flight"]) == [list(MEANING["money"]), list(MEANING["travel"])]
    assert handler.seen == [("/v1/embeddings", None, {"model": "m", "input": ["cash", "flight"]})]
    mem = rl.Memory(store, embed=rl.OpenAICompatibleEmbeddings(url, "m", api_key="k"))
    mem.add("Refund an order", ["Check the receipt."], key="refund")
    mem.add("Book a flight", ["Ask for the dates."], key="flight")
    assert mem.search("cash")[0].item.key == "refund" and handler.seen[-1][1] == "Bearer k"

    handler.drop = 1
    with pytest.raises(rl.ToolError, match="1 vectors for 2"):
        client(["a", "b"])
    handler.status = 503
    with pytest.raises(rl.TransientToolError) as down:
        client(["a"])
    assert classify_exception(down.value) is ErrorClass.TRANSIENT
    monkeypatch.delenv("RELOCK_EMBED_MODEL")
    with pytest.raises(ValueError, match="RELOCK_EMBED_MODEL"):
        rl.OpenAICompatibleEmbeddings()


def test_the_servers_take_an_embeddings_endpoint(monkeypatch):
    from relock_memory import cli

    parse = cli.build_parser().parse_args
    assert cli._embed(parse(["serve"])) is None
    for command in ("serve", "mcp"):
        client = cli._embed(parse([command, "--embed-base-url", "http://x/v1/", "--embed-model", "m"]))
        assert (client.base_url, client.model) == ("http://x/v1", "m")


# ---------------------------------------------------------------- what the model is shown
def test_a_recall_lists_what_else_is_in_memory_once_per_task(mem):
    mem.add("Refund an order", ["Check the receipt."], key="refund")
    mem.add("Book a\nflight", ["Ask for the dates."], key="flight")
    kit = Toolkit(mem, k=1)
    first = kit.recall_memory("refund")
    assert "Check the receipt" in first and first.endswith("recall it by its title): Book a flight")
    assert "Also in memory" not in kit.recall_memory("refund")
    assert kit.recall_memory("zzz").startswith("No relevant procedures") and "Refund an order" in kit.recall_memory("zzz")
    kit.begin_episode("another task")
    assert "Also in memory" in kit.recall_memory("refund")
    assert set(i.key for i in kit.episode().labile.values()) == {"refund"}  # a listed title is not a recalled item
    assert "Also in memory" not in Toolkit(mem, k=1, titles=0).recall_memory("zzz")
    kit.end_episode()


def test_a_large_memory_lists_only_the_next_best_titles(mem):
    mem.add_many([{"title": f"Refund case {n}", "clauses": ["Ask first."]} for n in range(80)])
    text = Toolkit(mem, k=2).recall_memory("refund case")
    assert text.count("Refund case") == 2 + 15
    small = Toolkit(mem, k=2, budget_tokens=100).recall_memory("refund case")
    assert rl._util.approx_tokens(small) <= 100


def test_a_rewritten_procedure_is_returned_with_the_outcome(mem):
    mem.add("Fetch orders", ["Pass the date as MM/DD/YYYY."], key="orders")
    kit = Toolkit(mem, policy=rl.WritePolicy.trust_agent().with_(min_evidence=1.0))
    kit.recall_memory("fetch orders")
    exp = kit.state_expectation("orders", "orders come back")
    out = json.loads(kit.report_outcome(exp, "failed", "invalid date", correction="Pass the date as YYYY-MM-DD.",
                                        error_type="programmatic"))
    assert out["verdict"] == "rewritten" and "YYYY-MM-DD" in out["updated_procedure"]
    kit.end_episode()
