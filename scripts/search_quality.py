"""How often does recall find the right procedure? Writes docs/results/search/README.md.

    python scripts/search_quality.py                                     # by words only: no network
    python scripts/search_quality.py --embed-model openai/text-embedding-3-small --llm-model ...

The queries are in docs/results/search/queries.json: 120 procedures in six languages, and three
queries for each. Models are called through an OpenAI-compatible endpoint (--base-url, OpenRouter by
default). The key is read from $OPENROUTER_API_KEY, or from OPENROUTER_API_KEY or API_KEY in ./.env,
and is never printed. Replies are cached in bench-results/search/, so a rerun is free.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import os
import re
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import relock_memory as relock
from relock_memory._words import STOPWORDS
from relock_memory.integrations.toolkit import RECALL, RECALL_QUERY

OUT = Path("docs/results/search")
CACHE = Path("bench-results/search/cache.json")
KINDS = {"close": "names the job", "short": "1 to 3 words", "task": "a user's own words"}
OLD_TOOL = ("Look up procedures learned from earlier tasks that are relevant to what you are about to do. "
            "Follow them and cite their ids in state_expectation.", "What you are trying to do.")
ASK = ("You are an agent with a memory tool.\nTOOL recall_memory(query): {tool}\nquery: {query}\n\n"
       "The user's task: {task}\n\nReply with only the query string you would pass to recall_memory, nothing else.")
PICK = ("You are an agent. The user's task: {task}\n\nThese procedures are in memory:\n{titles}\n\n"
        "Reply with only the exact title of the one that fits the task best, or NONE.")


def words_as_written(text: str) -> list[str]:
    """How relock 0.5 split text into words."""
    return [w for w in re.findall(r"[^\W_]+", text.lower()) if w not in STOPWORDS]


class ByRank:
    """Hides a retriever's relevance scores, so that HybridRetriever fuses positions, as in 0.5."""

    supports_candidates = True

    def __init__(self, inner: relock.Retriever) -> None:
        self.rank = inner.rank


def api_key() -> str:
    if os.environ.get("OPENROUTER_API_KEY"):
        return os.environ["OPENROUTER_API_KEY"]
    env = Path(".env")
    for line in env.read_text(encoding="utf-8").splitlines() if env.exists() else ():
        name, sep, value = line.partition("=")
        if sep and name.strip() in ("OPENROUTER_API_KEY", "API_KEY"):
            return value.strip().strip("'\"")
    raise SystemExit("no API key: set OPENROUTER_API_KEY")


class Cached:
    def __init__(self) -> None:
        self.data: dict[str, Any] = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}

    def embed(self, client: relock.OpenAICompatibleEmbeddings) -> Callable[[list[str]], list[list[float]]]:
        def run(texts: list[str]) -> list[list[float]]:
            key = {t: hashlib.sha256(f"{client.model}|{t}".encode()).hexdigest() for t in texts}
            missing = [t for t in dict.fromkeys(texts) if key[t] not in self.data]
            for at in range(0, len(missing), 64):
                part = missing[at:at + 64]
                self.data.update(zip((key[t] for t in part), client(part)))
            return [self.data[key[t]] for t in texts]
        return run

    def ask(self, client: relock.OpenAICompatible, prompt: str) -> str:
        key = hashlib.sha256(f"{client.model}|{prompt}".encode()).hexdigest()
        if key not in self.data:
            self.data[key] = client(prompt).strip()
        return self.data[key]

    def ask_all(self, client: relock.OpenAICompatible, prompts: list[str]) -> list[str]:
        with ThreadPoolExecutor(16) as pool:
            return list(pool.map(functools.partial(self.ask, client), prompts))

    def save(self) -> None:
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        CACHE.write_text(json.dumps(self.data), encoding="utf-8")


def rate(hits: list[bool]) -> str:
    return f"{100 * sum(hits) / len(hits):.0f}%"


def measure(retriever: relock.Retriever, items: tuple[relock.Item, ...], queries: list[dict]) -> dict[str, str]:
    top = [[i.key for i, _ in retriever.rank(q["q"], items, 3)] for q in queries]

    def hits(keep: Callable[[dict], bool]) -> str:
        return rate([q["key"] in keys for q, keys in zip(queries, top) if keep(q)])

    return {"all": hits(lambda q: True), **{k: hits(lambda q, k=k: q["kind"] == k) for k in KINDS},
            "English": hits(lambda q: q["lang"] == "en"),
            "Chinese, Japanese, Korean": hits(lambda q: q["lang"] in ("zh", "ja", "ko")),
            "first": rate([keys[:1] == [q["key"]] for q, keys in zip(queries, top)])}


def table(first: str, columns: list[str], rows: list[tuple[str, list[str]]]) -> str:
    lines = [f"| {first} | " + " | ".join(columns) + " |", "|---|" + "---:|" * len(columns)]
    return "\n".join(lines + [f"| {name} | " + " | ".join(cells) + " |" for name, cells in rows])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--embed-model", action="append", default=[])
    p.add_argument("--llm-model", action="append", default=[])
    p.add_argument("--base-url", default="https://openrouter.ai/api/v1")
    p.add_argument("--print", action="store_true", help="print the tables instead of writing the README")
    args = p.parse_args()

    data = json.loads((OUT / "queries.json").read_text(encoding="utf-8"))
    mem = relock.Memory(":memory:")
    for i in data["items"]:
        mem.add(i["title"], i["clauses"], key=i["key"], tools=i["tools"], tags=i["tags"])
    items, queries, cache = tuple(mem.items()), data["queries"], Cached()

    groups = ["all", *KINDS, "English", "Chinese, Japanese, Korean"]
    names = ["all queries", *(f"{k}: {what}" for k, what in KINDS.items()), "English", "Chinese, Japanese, Korean"]
    words = [(name, measure(r, items, queries)) for name, r in (
        ("relock 0.5", relock.BM25Retriever(tokenizer=words_as_written)), ("now", relock.BM25Retriever()))]
    parts = {"WORDS": table("search by words", names, [(n, [m[g] for g in groups]) for n, m in words])}

    rows = []
    for model in args.embed_model:
        embed = cache.embed(relock.OpenAICompatibleEmbeddings(args.base_url, model, api_key=api_key(), timeout=90,
                                                              retries=2))
        embed([q["q"] for q in queries])
        by_words, by_meaning = relock.BM25Retriever(), relock.EmbeddingRetriever(embed)
        ways = [measure(r, items, queries) for r in (
            by_meaning, relock.HybridRetriever(ByRank(by_words), ByRank(by_meaning)),
            relock.HybridRetriever(by_words, by_meaning))]
        rows.append((f"`{model}`", [f"{w['all']} / {w['task']}" for w in ways]))
    parts["MEANING"] = table("embedding model", ["embeddings only", "relock 0.5", "now"], rows)

    rows, tasks = [], [q for q in queries if q["kind"] == "task"]
    titles = {i["title"]: i["key"] for i in data["items"]}
    for model in args.llm_model:
        llm = relock.OpenAICompatible(args.base_url, model, api_key=api_key(), max_tokens=200, extra_body={
            "reasoning": {"enabled": False}, "provider": {"sort": "price"}})
        cells = []
        for tool, query in (OLD_TOOL, (RECALL, RECALL_QUERY)):
            asked = cache.ask_all(llm, [ASK.format(tool=tool, query=query, task=t["q"]) for t in tasks])
            cells.append(rate([t["key"] in {h.item.key for h in mem.search(q, k=3)} for t, q in zip(tasks, asked)]))
        listed = "\n".join(f"- {t}" for t in titles)
        picks = cache.ask_all(llm, [PICK.format(task=t["q"], titles=listed) for t in tasks])
        cells.append(rate([titles.get(p.strip("- \n")) == t["key"] for p, t in zip(picks, tasks)]))
        rows.append((f"`{model}`", [words[1][1]["task"], *cells]))
    parts["AGENT"] = table("model", ["the user's words, searched as they are", "the model's own query, 0.5 tool text",
                                     "the model's own query, now", "the model picks from the titles"], rows)
    cache.save()

    if args.print:
        print("\n\n".join(parts.values()))
        return
    readme = (OUT / "README.md").read_text(encoding="utf-8")
    for name, text in parts.items():
        if text.count("\n") > 1:  # leave a table alone when its models weren't asked for
            readme = re.sub(rf"(<!-- {name} -->\n).*?(\n<!-- /{name} -->)", lambda m, t=text: m[1] + t + m[2], readme,
                            flags=re.DOTALL)
    (OUT / "README.md").write_text(readme, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
