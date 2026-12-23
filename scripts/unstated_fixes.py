"""Can a model fix a rule when the errors never say what is right? And does it leave a good rule alone?

    python scripts/unstated_fixes.py --llm-model openai/gpt-6-luna --llm-model ...

Each case in docs/results/unstated/cases.json is a stored procedure and the errors its tool raised in
two tasks, worded as real services word them. In "wrong" cases one clause is out of date, in "missing"
cases the tool wants something no clause mentions, and in "fine" cases the procedure is right and the
agent slipped. The errors are raised as ToolError, so each counts in full: this measures what the model
decides, not whether relock recognises an error's wording. The API key is read like in search_quality.py; replies are cached in bench-results/unstated/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from search_quality import api_key

import relock_memory as relock
from relock_memory import rewriters

RESULTS = Path("docs/results/unstated")
CACHE = Path("bench-results/unstated/cache.json")
COLUMNS = ("fixed", "left as it was", "changed, not fixed", "added", "not added", "untouched", "clause added",
           "good clause changed")


def run(case: dict[str, Any], llm: Any) -> list[str]:
    """The procedure's clauses after its tool failed in two tasks."""
    mem = relock.Memory(":memory:", rewriter=relock.LLMRewriter(llm, fallback=None))
    item = mem.add(case["title"], case["clauses"], tools=["tool"])
    for n, error in enumerate(case["errors"]):
        with mem.episode(case["title"]) as ep:
            ep.use(item.id)
            ep.tool_result("tool", error=relock.ToolError(error), args=n)
            ep.tool_result("tool", "ok", args=-1)  # the agent changed the call, and it worked
    return [c.text for c in mem.get(item.id).clauses]


def judge(case: dict[str, Any], after: list[str]) -> str:
    before = case["clauses"]
    new = " ".join(c for c in after if c not in before).lower()
    right = any(a in new for a in case["accept"])
    kept = all(c in after for i, c in enumerate(before) if i != case["wrong_clause"])
    if case["kind"] == "fine":
        return "untouched" if after == before else "clause added" if kept else "good clause changed"
    if case["kind"] == "missing":
        return "added" if kept and right else "not added"
    if after == before:
        return "left as it was"
    return "fixed" if kept and right and before[case["wrong_clause"]] not in after else "changed, not fixed"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--llm-model", action="append", required=True)
    p.add_argument("--base-url", default="https://openrouter.ai/api/v1")
    p.add_argument("--set", default="held_out", choices=("held_out", "tuning"))
    p.add_argument("--show", action="store_true", help="print what went wrong instead of writing the tables")
    args = p.parse_args()
    cases = json.loads((RESULTS / "cases.json").read_text(encoding="utf-8"))[args.set]
    kinds = Counter(c["kind"] for c in cases)
    cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
    asks_first = rewriters.corrected
    rows = []
    for model in args.llm_model:
        client = relock.OpenAICompatible(args.base_url, model, api_key=api_key(), max_tokens=800, extra_body={
            "reasoning": {"enabled": False}, "provider": {"sort": "price"}})

        def llm(prompt: str, client: relock.OpenAICompatible = client) -> str:
            key = hashlib.sha256(f"{client.model}|{prompt}".encode()).hexdigest()
            if key not in cache:
                cache[key] = client(prompt)
            return cache[key]

        for prompt in ("repair it (0.5)", "what is to blame? (0.6)"):
            # Up to 0.5 the model was asked for a repair right away, as it still is when a correction is stated.
            rewriters.corrected = (lambda request: True) if "0.5" in prompt else asks_first
            with ThreadPoolExecutor(8) as pool:
                results = list(pool.map(lambda c, llm=llm: run(c, llm), cases))
            got: Counter[str] = Counter()
            for case, after in zip(cases, results):
                verdict = judge(case, after)
                got[verdict] += 1
                if args.show and "0.6" in prompt and verdict not in ("fixed", "added", "untouched"):
                    print(f"{model} | {verdict} | {case['title']} | {[c for c in after if c not in case['clauses']]}")
            rows.append(f"| `{model}` | {prompt} | " + " | ".join(str(got[c]) for c in COLUMNS) + " |")
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(cache), encoding="utf-8")
    table = "\n".join([
        f"| model | the model is asked | wrong rule ({kinds['wrong']}): fixed | left as it was | changed, not fixed "
        f"| missing rule ({kinds['missing']}): added | not added "
        f"| good rule ({kinds['fine']}): untouched | clause added | good clause changed |",
        "|---|---|" + "---:|" * len(COLUMNS), *rows])
    out = RESULTS / "README.md"
    if args.show or not out.exists():
        print(table)
        return
    text = out.read_text(encoding="utf-8")
    text = re.sub(rf"(<!-- {args.set} -->\n).*?(\n<!-- /{args.set} -->)", lambda m: m[1] + table + m[2], text,
                  flags=re.DOTALL)
    out.write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
