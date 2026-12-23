# Running relock in production

Trying relock on your laptop is one thing. This page is for when real work depends on it: several
agents, a database that keeps growing, more than one server, and people who need to know what changed. [Configuration](configuration.md) covers the settings themselves.

## Checklist

- Wrap each task in `with mem.episode(...)`, so episodes always re-lock.
- Give each agent its own episode or its own `Toolkit`; in worker threads use `ep.run(fn, ...)`.
  See [several agents, threads and asyncio](python.md#several-agents-threads-and-asyncio).
- Mark failures whose text comes from outside your system `detail_trusted=False`.
- If your tools handle secrets or personal data, [keep them out](#keep-secrets-out) of the database.
- Check [what needs you](#see-what-needs-you) once a day, or let a scheduled job do it.
- Seed items with `exist_ok=True`, so a restart never overwrites what was learned.
- For a supervised rollout, [review changes](#review-changes-before-rollout) and
  [compare outcomes](#measure-rewrite-outcomes) before expanding to more agents.
- Route `relock_memory` logs to your log pipeline, and alert on warnings.
- Schedule `relock prune --older-than 30d`.
- For the HTTP API: set `RELOCK_TOKEN`, terminate TLS in front of it, and pin each episode to one
  replica. See [HTTP deployment](http.md#deployment) for handling unavailable servers.

## Review changes before rollout

By default, relock applies a fix as soon as it has enough evidence. If you would rather look at each
change first, turn on review with `WritePolicy(require_review=True)`, or start `relock serve` or
`relock mcp` with `--require-review`. relock then puts each fix in a queue and your agents keep using
the current rule until somebody approves it.

Use the same setting for everything that writes to the database. Versions before 0.4 don't know
about review and would write past it, so upgrade them all before you turn it on.

```sh
relock --db agent.db reviews              # read the diff, author and evidence count
relock --db agent.db reviews --json       # includes evidence ids and the originating episode
relock --db agent.db pending orders.fetch --require-review
relock --db agent.db approve REVIEW_ID --actor alex --reason "Verified in staging"
# Or, to decline a proposal
relock --db agent.db reject REVIEW_ID --actor alex --reason "Contract still supports both formats"
```

**What gets queued.** Only fixes that passed every other check, including corrections from verified
people. In code, such a decision has the verdict `review` and a `review_id`. The proposed text is
never put in a prompt. The queue survives restarts and pruning.

**Who can approve.** Whoever can reach the database, through the commands above or
`mem.reviews()`, `mem.approve(id, actor=...)` and `mem.reject(id, actor=...)` in Python. The HTTP and
MCP servers offer no way to approve, so an agent can't accept its own change. `--actor` is only a
label: relock records it but doesn't check it, so control access in your application or at the
database. Editing a rule by hand and rolling back still work at any time, without review.

**What approving does.** The exact diff you read becomes a new version, with no second model call.
Other failures waiting on the old version are dropped as `stale`, as they are with automatic fixes.
`relock reviews` shows how many are waiting, so look at that number first. If an approval turns out to
be wrong, [roll it back](cli.md#change-memory-by-hand).

**What rejecting does.** The evidence behind that proposal is cancelled and the rule stays as it is.
If the rule fails again, a new proposal can follow.

**If approving fails.** There is one open proposal per version, and it holds back automatic fixes to
that version. It becomes invalid if someone else decides first, if the rule gets a new version, or if
a failure behind it is cancelled. A proposal for an archived item can't be approved. In each case,
list the queue again and take it from there.

The review id, actor and reason are stored on the `rewrite` or `review_rejected` event. There is a
[working example](../examples/04_review_and_impact.py) you can run.

## See what needs you

Most rules look after themselves. Some keep failing, and relock can't tell what the right rule would be.
Those need a person:

```sh
relock --db agent.db attention           # what is stuck, why, and what you can do about it
relock --db agent.db attention --fail    # exits with 1 if there is something: for cron or CI
```

In Python it is `mem.attention()`, and over HTTP `GET /v1/attention`. Each entry has a state:

| state | meaning |
|---|---|
| `stuck` | It failed often enough to be changed, but nobody could work out the fix. Edit the rule, or give relock a model that can. |
| `review` | A fix is ready and waits for your approval. |
| `watching` | It has failed, but not often enough yet. Also a rule that a model looked at and found to be right, so that the calls were at fault. Its reason is in `judged`. If the failures go on, the rule becomes `stuck`. |

The command shows only the first two unless you add `--all`.

## Measure rewrite outcomes

A fix should make things better. This report compares how often each rule failed before and after it
was rewritten:

```sh
relock --db agent.db impact
relock --db agent.db impact --item orders.fetch --json
relock --db agent.db impact --html outcomes.html
relock --db agent.db impact --min-samples 30 --fail-on-regression
```

In Python it is `mem.impact(min_samples=5)`.

**Reading the result.** A rule is `better` if its failure rate went down, `worse` if it went up and
`unchanged` if it is the same. If either version has fewer than five counted results, it is
`insufficient`; change that number with `--min-samples`.

**What is counted.** Failures that relock accepted as evidence, including corrections from verified
people, against successes it could trust. Blocked and ignored results are left out. A success means
the prediction held, even when the prediction was that a call would fail. The report covers active
rules whose latest change was a rewrite, so a later manual edit or rollback takes a rule off it.
Pruning doesn't affect the numbers.

**In CI.** `--fail-on-regression` exits with 1 if any rule got worse with enough results. Rules with
too few results don't fail the check. If you need those covered too, look at `items` and
`counts.insufficient` in the JSON.

**Be careful with conclusions.** This is a comparison, not an experiment. The mix of tasks or the
traffic may have changed too. Before you roll something back, read its history and try a few typical
tasks.

The HTML report is a single file that needs no network. It contains item keys, versions and counts, so
check the keys for anything sensitive before you share it. Use a new file name for each report.

## Logs and audit

Every ledger event is logged on the `relock_memory` logger as it is stored.

| level | events |
|---|---|
| INFO | content changes (create, rewrite, manual edit, rollback, archive, prune), review requests and rejections, prediction errors, blocked or declined writes, conflicts, deferred rewrites |
| WARNING | an invalid edit proposed by the rewriter, a failing `on_event` hook, an unreachable LLM rewriter, a lost database connection |
| DEBUG | routine recalls, predictions and confirmations |

Each line names the event, episode, item and version, plus a short reason for failures: the first
300 characters of what went wrong, which can include the tool's error message. Full payloads, such
as clause text and complete tool errors, are attached to the record as `record.relock_event` only
at DEBUG, since they can carry user data.

The full trail stays queryable with `relock events` or SQL. Each content change and its audit
event commit in one transaction. Every version keeps its delta, reason, author and the ids of
the errors that justified it. An observation, its counters, changes to evidence and audit event
commit together. A proposed rewrite or review follows in a separate transaction so the database
doesn't hold locks during a model call.

## Keep secrets out

relock stores what it learned from: the task, the searches, what tools returned, and their errors. If those
can hold secrets or personal data, pass a function that removes them. It runs before anything is stored,
logged or sent to a model:

```python
import re

def redact(text: str) -> str:
    return re.sub(r"\b(sk|pk)_live_\w+", "[key]", text)

mem = relock.Memory("agent.db", redact=redact)
```

The arguments of a tool call are compared, never stored. An error message can repeat them, though, and it
goes through `redact` like any other text. Rules you add yourself are stored as you wrote them. To use
`redact` with the HTTP or MCP server, start it from Python: both `serve()` functions take it.

## Keep customers apart

Everyone who uses a database shares its rules. If one customer's corrections must never reach another,
give each a database of its own. On Postgres a schema per customer does the same job in one database:

```python
mem = relock.Memory("postgresql://user:password@host/agents?options=-csearch_path%3Dacme")
```

Create the schema first (`CREATE SCHEMA acme`). relock then creates its tables in it on first use. Each
`Memory` has its own connection pool, so with many customers open them as needed and `close()` the idle
ones, or set a small `$RELOCK_PG_POOL_SIZE`.

## Errors

- A database failure raises `relock.StoreError` naming the store, with the driver's exception as
  its cause. A lost connection is discarded and the next call reconnects. If a disconnect
  happens during commit, check the ledger before repeating a write. A recorded observation
  can still be pending even if a later rewrite failed.
- A write that lost a race to another process raises `relock.ConflictError`. Inside an episode it
  becomes a `conflict` decision instead, since the evidence was about a version that no longer
  exists.
- A write through a closed episode raises `relock.EpisodeClosedError`. A prediction about an item
  that wasn't recalled raises `relock.NotLabileError`. An unknown key or id raises
  `relock.NotFoundError`. All of them derive from `relock.RelockError`.
- A problem while recording a wrapped tool's outcome is logged, not raised, so your agent sees the
  tool's own result or exception.
- Text a database can't store, such as NUL bytes or lone surrogates in a tool's error message,
  is replaced with U+FFFD rather than failing the write. NaN and infinity in JSON payloads are
  stored as null.

## Growth and retention

Items and versions grow only when memory changes. The audit tables grow with use: each wrapped
tool call adds an expectation and about two events. Prune them on a schedule:

```
relock prune --older-than 30d --dry-run   # counts only
relock prune --older-than 30d
```

Pruning deletes an episode's retrievals, expectations, errors and events only when no version
was written in it, no open review depends on it and none of its errors is, or may become,
evidence for a rewrite. Episodes that must stay lose just their per-call confirmations.
By default, pruning preserves items, versions and content-change events.

Episodes a crashed process left open are marked `abandoned`. Other processes can't be checked, so
the age must exceed the longest an episode stays open in any replica. SQLite keeps its file size
until `VACUUM`; Postgres reuses the space after autovacuum.

## Postgres

`PostgresStore(dsn, pool_size=5)` serves concurrent calls from a connection pool. It checks idle
connections before use, replaces ones the server dropped, and fails fast on an unreachable host
(`connect_timeout` 10 s unless the DSN sets one). Replicas starting together on an empty database
are safe.

The ledger is plain SQL with `JSONB` columns, so you can query it directly:

```sql
-- which items were rewritten from verifier failures this week, and what changed?
SELECT v.item_id, v.version, v.delta, v.reason
FROM relock_versions v
WHERE v.change_kind = 'reconsolidate' AND v.created_at > now() - interval '7 days'
  AND EXISTS (SELECT 1 FROM relock_errors e
              WHERE e.id IN (SELECT jsonb_array_elements_text(v.evidence)) AND e.source = 'verifier');
```

The HTTP server keeps open episodes in memory, so with several replicas route each episode's
requests to the same one.

## Upgrading

The first process of a new version upgrades the database schema in place. On a large Postgres
ledger, run `relock init` once at a quiet time before the rollout, since an upgrade can build
indexes over the events and errors tables. A version can add indexes without changing the schema
version; older versions then keep working on the same database. A binary refuses a newer schema than it supports. Review uses
the existing schema, so that check cannot detect an older writer that ignores review holds.
Upgrade every writer before enabling review. Drain or reject open reviews and inspect held
evidence before downgrading. See the [changelog](../CHANGELOG.md).

## Scale

Medians measured on one Windows laptop with SQLite, on generated items of four 13-word clauses
drawn from about 230 words. Real text is more varied, so your times will differ; compare the first
two columns rather than relying on the absolute numbers. A range is the spread between two runs.

| | 20,000 items, 0.4.0 | 20,000 items | 100,000 items |
|---|---|---|---|
| recall | 70 ms | 14 ms | 73 ms |
| search with a tag filter | 21 ms | 1.3 ms | 4.5 ms |
| search with a 2,000-word query | 7.1 s | 0.21 s | not measured |
| edit, then the next search | 1.5 s | 7 ms | 11 to 28 ms |
| wrapped tool call | 1.1 ms | 1.2 ms | 0.4 to 1.5 ms |
| first recall in a new process | 3.7 s | 4.0 s | 21 to 25 s |
| heap | 130 MB | 74 MB | 366 MB |

- **Start-up:** the first recall reads every item and builds the index. (The 1 s and 7 s given here
  for 0.4.0 counted only the reading.) `relock serve` does this in
  the background when it starts. In your own process, call `mem.warm()` before taking traffic.
- **Version 0.6** searches better and does more work per word. On the same laptop its times for start-up,
  search and wrapped calls were within the run-to-run noise of the version measured here (0.5).
- **A model that writes fixes** can take seconds. The call that triggers a fix waits for it, up to
  `LLMRewriter(timeout=120)`. Other calls of the same task, and other agents, carry on.
- **Threads:** ranking is pure Python, so recalls in one process share one core. At 100,000 items
  that is about 15 recalls a second; run more processes for more.
- **Bulk writes:** `add_many` stored about 4,000 items a second, against 1,000 with one `add` each.
- **Pre-fork servers:** a store opened before the fork reconnects in each child. Don't fork while
  another thread is using the `Memory`.
- **Larger memories:** past about 100,000 items, plug in a [retriever](configuration.md#retrieval)
  backed by a vector index.
