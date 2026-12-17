# Running relock in production

This page covers what changes when relock runs for real: several agents, long-lived databases,
replicas and monitoring. [Configuration](configuration.md) covers the settings themselves.

## Checklist

- Wrap each task in `with mem.episode(...)`, so episodes always re-lock.
- Give each agent its own episode or its own `Toolkit`; in worker threads use `ep.run(fn, ...)`.
  See [several agents, threads and asyncio](python.md#several-agents-threads-and-asyncio).
- Mark failures whose text comes from outside your system `detail_trusted=False`.
- Seed items with `exist_ok=True`, so a restart never overwrites what was learned.
- For a supervised rollout, [review changes](#review-changes-before-rollout) and
  [compare outcomes](#measure-rewrite-outcomes) before expanding to more agents.
- Route `relock_memory` logs to your log pipeline, and alert on warnings.
- Schedule `relock prune --older-than 30d`.
- For the HTTP API: set `RELOCK_TOKEN`, terminate TLS in front of it, and pin each episode to one
  replica. See [HTTP deployment](http.md#deployment) for handling unavailable servers.

## Review changes before rollout

By default a validated rewrite takes effect immediately. For a supervised rollout, set
`WritePolicy(require_review=True)` or pass `--require-review` to `relock serve` or `relock mcp`.
Use the same setting on every writer for the ledger. Upgrade all writers before enabling it.
Old binaries do not understand reservations.

After the trust, evidence and edit checks pass, relock stores a proposal in the ledger. This
includes authenticated corrections. A decision with verdict `review` carries a `review_id`.
The recalled version stays unchanged and the proposed text stays out of prompts. The queue
survives process restarts and pruning.

```sh
relock --db agent.db reviews              # read the diff, author and evidence count
relock --db agent.db reviews --json       # includes evidence ids and the originating episode
relock --db agent.db pending orders.fetch --require-review
relock --db agent.db approve REVIEW_ID --actor alex --reason "Verified in staging"
# Or, to decline a proposal
relock --db agent.db reject REVIEW_ID --actor alex --reason "Contract still supports both formats"
```

Substitute the id of the proposal you inspected. Use a separate trusted process with ledger
access for these commands or the Python equivalents `mem.reviews()`, `mem.approve(id, actor=...)`
and `mem.reject(id, actor=...)`. The actor is a label you supply. Enforce operator permissions
in your application or through database access. The HTTP and MCP servers expose no approval
or rejection tool. Manual edits and rollback remain explicit administrative actions.

- Only one proposal can be open for a version. An open review also holds automatic rewrites
  on that version. More failures wait separately. Check the waiting count before approving.
  Rejection cancels the reviewed evidence only. The next eligible failure can trigger another proposal.
- Approval applies the exact reviewed diff as a new version without calling the rewriter again.
  As with automatic changes, other pending failures on the old version become stale.
- A competing decision, a new version or cancellation of any reviewed error invalidates the
  proposal. An archived item cannot be approved. Refresh the queue after a conflict.
- The review id, actor and reason are recorded on the `rewrite` or `review_rejected` event.
  For an incorrect approval use [rollback](cli.md#change-memory-by-hand).

See the [working example](../examples/04_review_and_impact.py).

## Measure rewrite outcomes

```sh
relock --db agent.db impact
relock --db agent.db impact --item orders.fetch --json
relock --db agent.db impact --html outcomes.html
relock --db agent.db impact --min-samples 30 --fail-on-regression
```

`mem.impact(min_samples=5)` and the CLI compare each active, unarchived rewrite with its
immediate parent. A subsequent manual edit or rollback removes it from the report.
The report uses the version counters, so pruning per-call detail leaves the comparison intact.
The standalone HTML file needs no network access. It includes item keys or ids, versions and
counts. Check keys for sensitive data before sharing. Choose a new filename for each report.

Failure rate is admitted failures divided by admitted failures plus trusted confirmations.
Human corrections count as failures. Blocked or ignored outcomes do not count. A matched
expectation is a confirmation even if the expected outcome was an exception. These counts
measure how often the version's predictions held across all its uses.

Each side needs at least five counted outcomes by default. With enough data, a higher failure
rate is `worse`, a lower one is `better` and a tie is `unchanged`. Otherwise the result is
`insufficient`. The optional CI flag exits 1 if any rate rose with enough samples. Empty and
insufficient comparisons do not trip it. To require coverage too, check `items` and
`counts.insufficient` in the JSON. The comparison is descriptive. Traffic, policies and the
mix of tasks can change between versions. Inspect history and replay representative tasks before
deciding to roll back.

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
- **Threads:** ranking is pure Python, so recalls in one process share one core. At 100,000 items
  that is about 15 recalls a second; run more processes for more.
- **Bulk writes:** `add_many` stored about 4,000 items a second, against 1,000 with one `add` each.
- **Pre-fork servers:** a store opened before the fork reconnects in each child. Don't fork while
  another thread is using the `Memory`.
- **Larger memories:** past about 100,000 items, plug in a [retriever](configuration.md#retrieval)
  backed by a vector index.
