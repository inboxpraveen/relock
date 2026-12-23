# CLI

The `relock` command lets you look inside your agent's memory: what it remembers, what changed and
why. You can also fix a rule by hand, undo a change, or bring in rules you already have. It comes with
`pip install relock-memory` and works on the same database as your agent.

```
relock [--db DB] [--log-level LEVEL] <command> ...
```

- **`--db`** is a SQLite path, a `sqlite:///` or `file:` URI, or a `postgresql://` URL. Without
  it, `$RELOCK_DB`, then `./relock.db`. It goes before or after the command:
  `relock --db agent.db ls` or `relock ls --db agent.db`. Any other `scheme://` is an error rather
  than a file name.
- **`--log-level`** (`DEBUG`, `INFO`, `WARNING`, `ERROR`, or `$RELOCK_LOG_LEVEL`) logs relock
  events to stderr. `relock serve` logs at INFO when it is unset. Like `--db`, it goes before or
  after the command.
- `relock --version` prints the version, and `relock <command> --help` shows every option.
- A usage error exits with status 2. A command that fails exits with 1 and prints `error: ...`
  to stderr.

## Read memory

```
relock ls [--all] [--json]                   # active items, with confidence and counters
relock show orders.fetch [--version 1] [--json]
relock history orders.fetch [--json]         # every version, as clause diffs
relock pending orders.fetch [--require-review]  # evidence vs. the rewrite threshold, and what was blocked
relock events [--item REF] [--episode ID] [--type TYPE] [--limit 50] [--json]   # --limit >= 1
relock attention [--all] [--fail] [--json]   # rules that keep failing and need a person
relock stats                                 # row counts, to watch growth
relock impact [--item REF] [--min-samples 5] [--json | --html FILE] [--fail-on-regression]
```

An item is referred to by its key (`orders.fetch`) or its id (`itm_...`). `relock pending`
answers the most common question, "why hasn't it rewritten yet?":

```
$ relock pending orders.fetch
{
  "item": "orders.fetch",
  "version": 1,
  "confidence": 0.3333,
  "evidence": 1.0,
  "required": 2.0,
  ...
}
```

`relock attention` answers the next one, "is there anything I should look at?":

```
$ relock attention
stuck     orders.fetch v1  Fetch orders by date
          failed 2 time(s) since 2026-12-24T09:12:44, evidence 2 of 2 needed
          last error: ValueError: invalid date '03/14/2026'
          next: relock edit orders.fetch, let a model write fixes (LLMRewriter), or have the tool say what is right with ToolError(correction=...)
```

With `--fail` it exits with 1 if there is something, for a scheduled job. `--all` includes rules that have
failed, but not often enough yet. See [what needs you](production.md#see-what-needs-you).

`relock events` is the audit log: recalls, predictions, confirmations, blocked signals with their
reasons, rewrites and conflicts. `--type` filters by event type, for example `--type blocked` or
`--type rewrite`.

## Review proposed changes

```
relock reviews [--json]
relock approve REVIEW_ID [--actor NAME] [--reason TEXT]
relock reject REVIEW_ID [--actor NAME] [--reason TEXT]
```

Use `--require-review` on `serve` or `mcp` to hold changes until an operator approves them.
Pass the same flag to `pending` to include held evidence, even before it reaches the threshold.
Reserved errors include a `review_id`. In `reviews --json`, `waiting_errors` counts other pending
errors on the same version that approval would make stale.
See [review and rollout](production.md#review-changes-before-rollout) and
[how to interpret the impact report](production.md#measure-rewrite-outcomes).

## Change memory by hand

```
relock add "Run tests" "Run the tests with pytest -q." --key tests.run --tool pytest [--tag ci] [--exist-ok]
relock edit orders.fetch --replace c2 "Pass dates as YYYY-MM-DD." --reason "API v2"
relock edit orders.fetch --add "Retry once on HTTP 409." [--after c1]
relock edit orders.fetch --remove c3
relock rollback orders.fetch 1 [--reason "bad rewrite"]
relock archive orders.fetch [--undo]          # hide from retrieval, or bring back
```

- `add` takes one argument per clause after the title.
- `edit` keeps several `--add` clauses in the order given, also with `--after`. Each clause takes
  one operation per command.
- `edit` and `rollback` bypass the evidence gates, since a person is making the change. Both
  still create a new version, so history is never lost. `--actor` records who did it (default:
  your user name).
- `rollback` restores an earlier version's clauses as a *new* version.

## Import an existing memory

```
relock import CLAUDE.md AGENTS.md --tool get_orders --tool pytest --dry-run
relock import memory.jsonl [--prefix NAME] [--tag TAG] [--kind KIND] [--json]
```

- **Markdown** (`CLAUDE.md`, `AGENTS.md`, `.cursorrules`, `.mdc`): each section becomes an item,
  and each bullet, paragraph or line of code a clause. Front matter and comments are skipped.
- **`.json`, `.jsonl` and `.ndjson`**: `relock ls --json`, mem0 exports, the MCP memory server's
  `memory.jsonl`, or any list of records with a `title` and `clauses`, or a `text`. Relations
  between entities and archived items are skipped.
- **`--tool`** names one of your tools (repeatable). Items that mention it are linked to it, so its
  real outcomes can confirm or correct them. Without a link, only explicit predictions and human
  corrections reach an item.
- Keys come from the file name and the section, such as `agents.testing`. Importing a file again
  adds new sections and leaves existing items as they are, including ones corrected since. It
  doesn't copy later edits of the file: change those items with `relock edit`.
- Two files that give the same key, such as the `AGENTS.md` of two packages, are refused. Import
  them one at a time, each with its own `--prefix`.

The files themselves are not changed. If your agent also reads them directly, it sees both the old
rule and relock's correction, so remove what you imported.

## Maintenance

```
relock init                                  # create or upgrade the tables, e.g. before a rollout
relock prune --older-than 30d --dry-run      # count the old audit detail that would be deleted
relock prune --older-than 30d                # delete it; items and versions are always kept
relock prune --older-than 30d --keep-events blocked   # also keep blocked-signal events (repeatable)
relock export traces.jsonl                   # rewrite traces as SFT and preference pairs
```

`--older-than` takes a number with a unit, `s`, `m`, `h`, `d` or `w`, such as `12h`, `30d` or
`2w`, up to 100 years. It must be longer than any episode stays open in any process, because prune
can't see episodes that other processes hold open. Ages under one hour therefore need `--force`;
`--dry-run` never does. Content changes (create, rewrite, edits, rollbacks, archiving) are always
kept. See [retention](production.md#growth-and-retention).

`export` replaces an existing dataset after writing all records. The active SQLite database
and its journal files cannot be used as export destinations.

## Servers and benchmarks

```
relock serve [--host 127.0.0.1] [--port 8765] [--idle-timeout 1800] [-k 3] [--require-review]
relock mcp --verifier tests="pytest -q" [--cwd DIR] [--allow-teach] [--trust-agent-reports] [--untrusted-verifier-output] [--require-review]
relock bench [--mode structural|behavioral|both] [--out DIR]
```

- `serve` runs the [HTTP API](http.md). Set `RELOCK_TOKEN` to require a bearer token. `--port`
  defaults to `$RELOCK_PORT` when that is a port number, else 8765. (Kubernetes sets
  `RELOCK_PORT` to a URL for a Service named `relock`; that is ignored with a warning.)
- `mcp` runs the [MCP server](mcp.md).
- `bench` runs [RelapseBench](benchmarks.md).

`serve` and `mcp` take `--llm-base-url`, `--llm-model` and `--llm-api-key` (or `RELOCK_LLM_*`) to
have a model write rewrites, and `--embed-base-url`, `--embed-model` and `--embed-api-key` (or
`RELOCK_EMBED_*`) to [search by meaning](configuration.md#search).
