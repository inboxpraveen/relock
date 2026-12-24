<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/inboxpraveen/relock/main/docs/assets/cover-dark.png">
    <img src="docs/assets/cover.png" alt="relock. Memory for AI agents that fixes the rule behind a mistake." width="100%">
  </picture>
</p>

<p align="center">
  <strong>You corrected your AI agent. A week later it made the same mistake again.<br>
  relock is agent memory that makes corrections stick.</strong>
</p>

<p align="center">
  <a href="https://github.com/inboxpraveen/relock/actions/workflows/ci.yml"><img alt="ci" src="https://github.com/inboxpraveen/relock/actions/workflows/ci.yml/badge.svg"></a>
  <a href="https://pypi.org/project/relock-memory/"><img alt="pypi" src="https://img.shields.io/pypi/v/relock-memory"></a>
  <a href="https://pypi.org/project/relock-memory/"><img alt="python" src="https://img.shields.io/pypi/pyversions/relock-memory"></a>
  <a href="https://github.com/inboxpraveen/relock/pkgs/container/relock"><img alt="docker" src="https://img.shields.io/badge/docker-ghcr.io%2Finboxpraveen%2Frelock-blue"></a>
  <a href="LICENSE"><img alt="license" src="https://img.shields.io/badge/license-Apache--2.0-blue"></a>
</p>

<p align="center">
  <a href="docs/getting-started.md">Getting started</a> ·
  <a href="docs/use-cases.md">Use cases</a> ·
  <a href="docs/concepts.md">How it works</a> ·
  <a href="docs/README.md">Documentation</a> ·
  <a href="docs/benchmarks.md">Benchmarks</a>
</p>

**relock keeps the instructions your AI agent works by, and fixes them when they turn out to be wrong.**
When a rule is out of date, relock *replaces* it. It doesn't add a second note next to the old one, so
your agent only ever sees the current version.

- **Works with** Claude Code, Cursor, VS Code and other tools that support MCP, with agents you write in
  Python (any framework), and with any other language over HTTP.
- **Free, open source, and runs on your machine.** Rules live in one file, or in Postgres for a team.
  There is no account, and nothing leaves your machine unless you connect a hosted AI model.
- **Quick to try:** `pip install relock-memory`, then run [one short Python example](#see-it-happen). No API
  key needed. For Claude Code or Cursor, [connect it as an MCP server](#start-with-what-you-already-have).
- **Tested:** across 8 AI models in long sessions, agents followed a correction **98%** of the time with
  relock, and **60%** when the correction was added as a note next to the old rule.
  [See the results](#does-it-work).
- **Careful:** a rule changes only when calls that use it, or checks you chose, keep failing, or when a
  person you have verified corrects it. An outage doesn't count, and neither does what a web page, an
  email or the agent itself says. You can approve each change first, and undo it later.

## Sound familiar?

- You told your coding assistant to use `pnpm`. It did, for a while. Then it ran `npm install`.
- Your `CLAUDE.md`, `AGENTS.md` or Cursor rules are filling up with "IMPORTANT", "actually" and
  "do NOT", and you aren't sure the agent reads them any more.
- An API your agent calls has changed. You fixed the prompt, and it still sometimes sends the old format.
- Your agent learned something wrong from a web page or an unreliable test, and now it believes it.

It looks like forgetfulness. Often, though, the old instruction is still there. When you correct an
agent, the usual fix is to **add a note** and leave the old line where it was. Now the agent has been
told two different things, and each time it picks one.

![An API starts charging in cents. A typical memory adds a note next to the old rule, and the agent still sends dollars. relock replaces the rule, and the next charge is right.](docs/assets/hero.svg)

**relock fixes the old instruction instead of adding another one.** It knows which rule the agent was
using when a tool call or a check failed. Once there is enough evidence against that rule, relock
replaces the line that was wrong. The agent then sees one rule, the right one. The old version is
kept in the history, so you can always see what changed and undo it.

## Some mistakes never show an error

That makes this problem easy to miss. A charge goes out in the wrong unit. A report skips a page. A
file is saved in the wrong encoding. The agent says it's done, and nobody finds out until a customer
does. relock can't see a mistake that nothing checks, but once a check or a person catches
it, the fix goes into the rule itself.

A quick way to look for it is to search your rules files for corrections that were added on top:

```
grep -niE "actually|important|no longer|do not|instead of" CLAUDE.md AGENTS.md .cursorrules
```

Look for matches that contradict another line. Wherever you find a pair, your agent is choosing
between them.

## What you can use it for

| If you have... | relock helps when... |
|---|---|
| **A coding assistant**, such as Claude Code, Cursor or VS Code | your project's commands and conventions change, and the assistant keeps using the old ones |
| **An agent that calls APIs**: payments, orders, CRM, internal services | a format, unit, field or login method changes under it |
| **A support or operations agent** | a person corrects it, and that has to hold for the next customer too |
| **A data or reporting agent** | it keeps writing queries that your database rejects |
| **An agent that reads the web, email or tickets** | nothing it reads should be able to change how it works |
| **Several agents sharing one memory** | one of them learns a fix and the others should have it |

[Use cases](docs/use-cases.md) walks through each one, with the code or command to start.

## Does it work?

We taught 8 AI models a correction for each of 10 tools. Then we put them in long sessions, with
outdated docs and a malicious web page in view, and counted how often they made the corrected call.

![Correct tool calls per model in a long session: append-notes, append-gated and relock](docs/results/models/by-model.svg)

With relock they got it right **98%** of the time. With a memory that saves every correction as a
note, **60%**. With corrections added to the instructions, like a rules file, **52%**. relock came out
ahead on all 8 models, and in fresh sessions the gap was wider.

Two things make the difference. The old rule is gone, and wrong lessons, such as the advice from a
flaky test, are kept out. The hollow circles in the chart show a memory that keeps wrong lessons out
but still adds notes: **74%** overall. You need both.

Some changes were much harder than others:

| The change | Correct with notes | Correct with relock |
|---|---|---|
| A payment API takes cents instead of dollars | 47% | 96% |
| A thermostat takes Celsius instead of Fahrenheit | 65% | 100% |
| A database quotes table names differently | 38% | 99% |
| Page numbers start at 0, and a flaky test suggested a wrong "fix" | 0% | 92% |

On two of the ten tasks, notes did just as well as relock. The test plan and all 11,520 calls are
published: [benchmarks](docs/benchmarks.md), [full results and caveats](docs/results/models/).

**When the error doesn't say what is right**, an AI model can work it out. We tried that with 72 written
cases, using error messages like those of Postgres, git and Stripe. Four models fixed 25 to 28 of 28
outdated rules. They also made an unneeded edit to 4 to 18 of 36 procedures that were fine, mostly by
adding a line of general advice. So if you use a model for this, consider
[approving each change](#you-stay-in-charge). [The cases and results](docs/results/unstated/README.md) are
published too.

## Start with what you already have

relock works next to your agent and doesn't replace it.

**Claude Code, Cursor, VS Code or another tool that supports MCP.** Bring in the rules you already
wrote, then connect relock to your assistant:

```
pip install "relock-memory[mcp]"
relock --db /path/to/relock.db import CLAUDE.md
claude mcp add relock -- relock --db /path/to/relock.db mcp --verifier lint="ruff check ."
```

The last command is for Claude Code. [Cursor, VS Code and others](docs/mcp.md) take a few lines of JSON
instead.

Once you have seen the assistant look its rules up in relock, delete them from `CLAUDE.md`, so there is
only one copy. From then on, when something changes, you replace the rule with `relock edit` and every
later session gets the new one. relock can also write fixes itself from the output of your linter or
tests. That takes a model and a little care in choosing the check, which the [MCP guide](docs/mcp.md)
explains.

**A Python agent**, with any framework or your own loop. `pip install relock-memory`, then wrap
your tools as shown [below](#see-it-happen). [LangChain and LangGraph](docs/python.md#langchain-and-langgraph)
need one callback.

**Any other language.** Run the server and make four HTTP calls per task. There are tested clients
for [TypeScript](examples/http/typescript/relock.ts), [Rust](examples/http/rust/src/main.rs) and
[curl](examples/http/curl.sh), and an [HTTP guide](docs/http.md):

```
docker run -p 8765:8765 -e RELOCK_TOKEN=change-me -v relock-data:/data ghcr.io/inboxpraveen/relock
```

Already using another memory, such as mem0 or the MCP memory server?
[`relock import`](docs/cli.md#import-an-existing-memory) reads their exports too.

## See it happen

Paste this into a file and run it. It needs no model: one line plays the part of your agent and
does whatever the remembered rule says.

```python
import relock_memory as relock

mem = relock.Memory("agent.db")                    # a local file; "postgresql://..." works too
mem.add("Charge a card",
        ["Look up the customer's default card first.",
         "Pass the amount to charge_card in dollars, like 49.00."],   # out of date: it takes cents now
        key="payments.charge", tools=["charge_card"], exist_ok=True)

@mem.wrap                                          # your real tool; relock learns from what happens
def charge_card(amount):
    if not isinstance(amount, int):
        raise relock.ToolError(f"amount must be a whole number of cents, got {amount:.2f}",
                               correction="Pass the amount to charge_card in cents, like 4900.")
    return f"charged {amount} cents"

for attempt in range(1, 4):
    with mem.episode("charge the customer $49") as task:
        rules = task.recall("charge a card").render()     # goes into your model's prompt
        amount = 4900 if "in cents" in rules else 49.00   # stand-in for what your model would do
        try:
            print(attempt, charge_card(amount))
        except relock.ToolError as error:
            print(attempt, error)
```

```
1 amount must be a whole number of cents, got 49.00
2 amount must be a whole number of cents, got 49.00
3 charged 4900 cents
```

It failed twice, so relock replaced the line about dollars. One failure could be a fluke, so by
default it waits for a second. ("Reconsolidate by hint" below means it used the correction from the
error.) You can see exactly what changed, and undo it with
`relock rollback`:

```
$ relock --db agent.db history payments.charge
v1 [superseded] create by author at 2026-12-17T08:51:14.981148+00:00
    (c1) Look up the customer's default card first.
    (c2) Pass the amount to charge_card in dollars, like 49.00.
v2 [active] reconsolidate by hint at 2026-12-17T08:51:14.993003+00:00 (episode ep_01ma1k5kxdd0gd53fwdf)
    reason: replace c2 with trusted correction
  - (c2) Pass the amount to charge_card in dollars, like 49.00.
  + (c2) Pass the amount to charge_card in cents, like 4900.
```

Here the error said what the right rule was. When yours don't, a
[model can work out the fix](docs/getting-started.md#6-let-a-model-write-the-fixes), including a
small local one.

## How it works

![The lifecycle of a memory: locked, recalled and editable, through a trust gate, evidence, rewritten in place, re-locked](docs/assets/lifecycle.svg)

1. **Memory is locked.** The agent can read its rules, but it can't rewrite them.
2. **Looking up a rule lets it be changed**, for that one task.
3. **Only real results count.** A failed call, a failed test or a verified person can change a rule.
   A timeout, a web page or the agent's own opinion can't.
4. **The line that was wrong is replaced**, the old version goes into the history, and memory locks
   again.

Human memory seems to work in a similar way: recalling something makes it briefly open to change.
That research inspired the design and the name. [How relock works](docs/concepts.md) has the whole
story.

## You stay in charge

Want to approve changes before your agents use them? Turn on review, and each fix waits for you:

```sh
relock --db agent.db reviews                                   # see what it wants to change
relock --db agent.db approve REVIEW_ID --reason "Matches the new API docs"
relock --db agent.db impact --html outcomes.html               # did failures go down afterwards?
```

Set `policy=relock.WritePolicy(require_review=True)` in Python, or start the server with
`--require-review`, on everything that writes to that memory. See
[review and rollout](docs/production.md#review-changes-before-rollout).

## Common questions

**Why does my AI agent keep repeating a mistake I already corrected?**
Often because the old instruction is still in its memory or rules file, next to your correction.
The model sees both and can follow either one.

**Isn't a good `CLAUDE.md` or `AGENTS.md` enough?**
If you keep it short and rewrite the old line every time something changes, it may well be. relock
does that upkeep for you, based on what really failed. You can
[import the file](docs/cli.md#import-an-existing-memory) to start.

**How is it different from mem0 or a vector database?**
Those are good at remembering facts and conversations. relock looks after something narrower: the
instructions your agent acts on, and how they change when they turn out to be wrong.
[See the comparison](docs/concepts.md#whats-different).

**Can a malicious page or prompt teach my agent something bad?**
By default, nothing the agent reads or says is accepted as a reason to change a rule. Attempts are
logged, so you can see what tried. The [threat model](docs/design.md#threat-model) covers the limits.

**How does the agent find the right rule?**
It searches, and the result goes into its prompt. When the agent words the search itself, as it does
over MCP, four models found the right rule for 86% to 96% of the requests we tried. If your code
searches with the user's message as it is, [turn on embeddings](docs/configuration.md#search): search by
words alone finds the right rule for only about one in four of those.

**Will it slow my agent down?**
Looking up rules is quick: about 14 ms with 20,000 made-up rules on one laptop
([measurements](docs/production.md#scale)). If a model writes your fixes, the call that triggers one
waits for it, which is rare. Other calls carry on.

**Where does my data go?**
Into the database you name, and nowhere else. If you connect a model to write fixes, or one for search,
it is sent the text it needs for that. You can [remove secrets](docs/production.md#keep-secrets-out)
before anything is stored.

**When is it the wrong tool?**
If you want to remember chats, search documents, or your agent has no tools or tests that can show
it was wrong. relock learns from results, so it needs some.

## Documentation

- [Getting started](docs/getting-started.md): your first corrected rule, in about ten minutes.
- [Use cases](docs/use-cases.md): find your situation and copy the setup.
- Connect it: [Python](docs/python.md), [MCP](docs/mcp.md), [HTTP](docs/http.md).
- Run it: [configuration](docs/configuration.md), [command line](docs/cli.md),
  [production](docs/production.md).
- Go deeper: [how it works](docs/concepts.md), [design and threat model](docs/design.md),
  [benchmarks](docs/benchmarks.md).

On PyPI the package is `relock-memory`, and you import `relock_memory`. The PyPI package named
`relock` is an unrelated project.

## Status

Beta, and tested on every change: Python 3.10 to 3.14, SQLite and Postgres, and clients in
TypeScript, Rust and curl. The [changelog](CHANGELOG.md) lists anything that could affect an
upgrade, and the [roadmap](docs/README.md#roadmap) says what's next.

## Contributing

Has your agent made the same mistake twice? [Tell us about it](https://github.com/inboxpraveen/relock/issues):
real cases are the most useful thing you can send. Code, integrations, docs fixes and benchmark
runs on other models are welcome too. [CONTRIBUTING.md](CONTRIBUTING.md) explains the setup, and
[SECURITY.md](SECURITY.md) how to report a vulnerability privately.

## License

Apache-2.0. See [LICENSE](LICENSE).

There is a longer write-up of this project on [my portfolio](https://inboxpraveen.github.io/projects/project-16.html).
