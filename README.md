<p align="center">
  <img src="docs/assets/logo.svg" alt="relock" width="252" height="64">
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

## Sound familiar?

- You told your coding assistant to use `pnpm`. It did, for a while. Then it ran `npm install`.
- Your `CLAUDE.md`, `AGENTS.md` or Cursor rules are filling up with "IMPORTANT", "actually" and
  "do NOT", and you aren't sure the agent reads them any more.
- An API your agent calls changed. You fixed the prompt, and it still sends the old format now and
  then.
- It behaves in a fresh chat, then drifts back to its old habits deep into a long one.
- It learned something wrong from a web page or a flaky test, and now it believes it.

These look like a forgetful model. More often, the problem is the memory. When you correct an
agent, most tools **add a note** and leave the old instruction where it was. Now the agent has been
told two different things, and each time it picks one.

![An API starts charging in cents. A typical memory adds a note next to the old rule, and the agent still sends dollars. relock replaces the rule, and the next charge is right.](docs/assets/hero.svg)

**relock fixes the old instruction instead of adding another one.** When a tool call or a test
fails because of something the agent remembered, relock finds that line and replaces it. The agent
then sees one rule, the right one. The old version is kept in the history, so you can always see
what changed and undo it.

## You may have this problem without knowing it

Some of these mistakes never raise an error. A charge goes out in the wrong unit. A report skips a
page. A file is saved in the wrong encoding. The agent says it's done, and nobody finds out until a
customer does. relock can't see a mistake that nothing checks, but once a check or a person catches
it, the fix goes into the rule itself.

Here is a quick way to check. Search your rules files for corrections that were added on top:

```
grep -niE "actually|important|no longer|do not|instead of" CLAUDE.md AGENTS.md .cursorrules
```

If a match repeats or contradicts another line, your agent is choosing between the two.

## What people can use it for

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
outdated docs and a malicious web page in view, and counted how often they still made the corrected
call.

![Correct tool calls per model in a long session: append-notes, append-gated and relock](docs/results/models/by-model.svg)

With relock they got it right **98%** of the time. With a memory that saves each correction as a
note, **60%**. With the correction added to the instructions, like a rules file, **52%**. relock
came out ahead on all 8 models.

The average hides the painful ones:

| The change | Correct with notes | Correct with relock |
|---|---|---|
| A payment API takes cents instead of dollars | 47% | 96% |
| A thermostat takes Celsius instead of Fahrenheit | 65% | 100% |
| A database quotes table names differently | 38% | 99% |
| Page numbers start at 0, and a flaky test suggested a wrong "fix" | 0% | 92% |

Notes were fine on some tasks: on two of the ten they matched relock. The trouble is not knowing
which ones. The test was designed before it was run, and all 11,520 calls are published, along with
the caveats: [benchmarks](docs/benchmarks.md), [full results](docs/results/models/).

## Start with what you already have

relock works next to your agent and doesn't replace it. It is free, open source and runs on your
machine, with no account to create.

**Claude Code, Cursor, VS Code or another MCP client.** Bring in the rules you already wrote, then
add the server with a check that relock can trust, such as your tests:

```
pip install "relock-memory[mcp]"
relock --db relock.db import CLAUDE.md
claude mcp add relock -- relock --db relock.db mcp --verifier tests="pytest -q" --llm-base-url http://localhost:11434/v1 --llm-model YOUR_MODEL
```

A failed test shows that a rule is wrong, but not what the right one is. The model named at the end
writes the fix, and it can be local or hosted. Without one, relock keeps track of the failures and
you change the rule yourself with `relock edit`. [Set up other MCP clients](docs/mcp.md#set-it-up).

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
default it waits for a second. You can see exactly what changed, and undo it with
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
2. **Using a rule unlocks it**, for that one task.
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
The model sees both, and in a long session it can easily follow the old one.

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

**Will it slow my agent down?**
With 20,000 stored rules, finding the right ones took about 14 ms on a laptop.
[Measurements](docs/production.md#scale).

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
