# relock design

This is the precise version, for people who want to check the details, build on relock or review its
security: data model, lifecycle, gates, storage and threat model. For the ideas in plain language,
read [How relock works](concepts.md) first.

## Data model

An **item** is a versioned list of **clauses**. A clause is one short imperative sentence with a
stable id (`c1`, `c2`, ...). Clause ids are never reused within an item. A `replace` keeps the id,
and an `add` takes the next number. Each version carries:

| field | meaning |
|---|---|
| `status` | `active` (exactly one per item) or `superseded` |
| `alpha`, `beta` | Beta posterior over "this version's predictions hold". `confidence = alpha / (alpha + beta)`. New versions start at the prior `(1, 1)`. |
| `confirmations`, `failures` | raw counts of trusted confirmations and admitted prediction errors |
| `change_kind` | `create`, `reconsolidate`, `rollback` or `manual` |
| `delta` | the ops that produced this version from its parent |
| `evidence` | ids of the prediction errors consumed by the rewrite |
| `episode_id`, `author`, `reason` | provenance: which episode, which rewriter or person, and why |
| `tools` | tool names whose outcomes are attributed to this item |

## Lifecycle

```
episode = mem.episode(task)            # open window
  recall(query) / use(key)             # reactivation: items -> labile set (id -> version seen)
  expect(item, statement, clauses, check, tool)
  <act>
  observe(expectation, result | error, signal)
      matched  -> trusted?  confidence += 1, cancel same-tool pending evidence (flake damping)
                  (not counted if the agent changed the call after a failure in this episode)
      mismatch -> admit(signal)?
                    no  -> error row status=blocked (audited, never counts)
                    yes -> error row status=pending, beta += 1
                           reconsolidate(item) if rewrite_on == "observe"
close()                                # re-lock; open expectations -> void
```

`reconsolidate(item)` runs these checks in order. Any failure returns a `Decision` and writes nothing.

1. The item is labile in this episode.
2. The item's current version equals the version this episode recalled. Otherwise the result is
   `CONFLICT`: someone else rewrote it, so this evidence is about a version that no longer exists.
3. Pending evidence is checked again under the acting policy. Only evidence admitted both
   times counts, at the lower weight. Authority must hold under both policies. The sum satisfies
   `sum(weight) >= min_evidence + inertia * ln(1 + confirmations)`. An authenticated user
   correction is authoritative and skips this check.
4. Fewer than `max_rewrites_per_item_per_episode` rewrites have happened (default 1, which
   prevents oscillation within one window). An authenticated correction is not held to it, unless it is 0,
   which allows no rewrite at all.
5. The rewriter proposes a delta. It works outside the episode's lock, so other tool calls of the same
   task carry on, and each process asks about one version only once at a time. If the episode has closed
   or spent its budget by the time the answer comes, nothing is written (`rewrite_deferred`) and the
   evidence is kept.
6. The delta validates:
   - ops are `replace`, `add` or `remove`, with non-empty text where they write one;
   - ops reference existing clauses, and no two ops touch the same clause;
   - `replace`/`remove` touch only *cited* clauses when `edit_scope="cited"` and any were cited;
   - there are at most `max_ops` ops;
   - no clause exceeds `max_clause_chars`;
   - the item keeps at least one clause;
   - the delta is not a no-op, and leaves no two identical clauses that weren't there before.
7. With `require_review=True`, the episode records the validated proposal as a
   `review_requested` event and reserves its pending errors by setting their `resolved_ref`
   to the event id in the same transaction. No version changes. A trusted operator can later
   approve that exact diff or reject its evidence. Approval is an administrative action on
   the stored proposal, independent of the closed episode. See [review](production.md#review-changes-before-rollout).
8. Automatic changes and approved proposals use a compare-and-swap commit:
   ```
   UPDATE items SET current_version = new WHERE id = ? AND current_version = old AND archived = false
   ```
   followed by superseding the old version, inserting the new one, marking the evidence
   `consumed`, marking any other pending errors on the old version `stale` and recording the
   rewrite event in one transaction. If any of the evidence is no longer pending or its
   reservation changed (another process cancelled or used
   it), the whole commit rolls back and the result is `CONFLICT`. An error stored against a
   version that was already superseded is stored `stale`. A partial unique index `(item_id) WHERE status = 'active'` makes a second active
   version impossible even under bugs or concurrent writers.

After an automatic rewrite the item stays labile in the same episode at its new version, so the agent can
re-read it (`ep.get(item)` or `ep.refresh()`) and retry within the same task.

**Outcomes count for what the model was shown.** Until the agent has read the new version, its calls still
follow the old one. A success then says nothing about the new version and is `ignored`, and a failure is
stored as `stale`. If another episode made the rewrite and this one hasn't noticed, its outcomes count for the
old version, and the new one is unaffected. In the same way, an item that `render(budget_tokens=...)` cut
from the prompt gets no automatic outcomes, unless the agent had read it earlier in the task.

## Admission (trust gate)

`WritePolicy.admit(signal)` returns `(counts, weight, authoritative)`:

- `source` not in `trusted_sources` -> blocked. The default trusted set is `TOOL`, `VERIFIER`, `USER`.
- `USER` without `authenticated=True` -> blocked.
- `error_class == TRANSIENT` -> blocked.
- Otherwise `weight = source_weight * class_weight`. The defaults are:
  - source weights: tool 1, verifier 1, user 2;
  - class weights: programmatic 1, semantic 1, unknown 0.5, transient 0.

Confirmations raise confidence only from trusted sources. Otherwise an attacker could inflate
inertia with fake "it worked" reports and make a poisoned procedure harder to fix.

**Flake damping.** A trusted confirmation cancels up to `confirmation_cancels` (default 1.0) of
pending, non-authoritative evidence against the same version from the same tool or named verifier.
What a success says about an earlier failure of the same tool *in the same episode* depends on the call:

- **The same call, with the same arguments, now works:** the failure was a fluke and is cancelled.
- **A changed call works:** the agent worked around the rule. The success is `ignored`: it neither
  raises confidence nor cancels anything, so a rule that every task has to work around gets fixed.
- **The arguments are unknown** (not passed to `tool_result`): it counts as a changed call if the failure
  carried a correction or was a definite rejection (a programmatic or semantic error), since those fail
  the same way every time. Otherwise it may have been a fluke, and is damped.

Arguments are compared inside the process, as a digest. They are never stored and never reach the
rewriter. If a tool that had been working fails later in the same episode, the failures of other
episodes that its successes had cancelled are restored: a tool that serves many purposes works most of
the time, and that shouldn't hide the one purpose where its rule is wrong.

An authoritative correction that the rewriter declines, or that yields an invalid edit, is
cancelled rather than left pending.

### Error taxonomy

`classify_exception` resolves the error class from the first rule that matches:

1. An explicit `relock_error_class` attribute (set by `ToolError` / `TransientToolError`).
2. HTTP-style status codes on the exception or its `.response`:
   - 408, 425, 429 and 5xx -> transient;
   - 400, 401, 403, 404, 409, 422 and similar -> programmatic.
3. Built-in exception types:
   - `TimeoutError`, `ConnectionError` and `InterruptedError` -> transient;
   - `AssertionError` -> semantic;
   - `ValueError`, `TypeError`, `LookupError`, `AttributeError`, `NotImplementedError`, a file that is
     missing, exists already or may not be opened -> programmatic.
4. Class-name hints across the MRO (`ReadTimeout`, `RateLimitError`, `ValidationError`, ...).
5. Any other `OSError` (network errors, a full disk) -> transient. This errs towards never
   learning from an environment problem.
6. The wording of the message, as below.
7. Anything else -> unknown (weight 0.5).

SQLSTATE codes are used where a database driver gives them. If an exception was raised from another one
(`raise ToolFailed(...) from TimeoutError()`), a transient cause makes it transient. An exception group is
what its members are, and transient if any of them is.

A failure known only by its message (`tool_result(error="...")`, the HTTP API's `error.message`) is judged
by its wording. The exception it names comes first, as in `KeyError: 'timeout'`. Then outage wording makes
it transient: timed out, rate limit, a dropped connection, a 408, 425, 429 or 5xx status. Then a clear
rejection makes it programmatic: another 4xx status, a validation or SQL error, an unknown field. Source
code, file names and identifiers quoted in the message don't count as outage wording. What fits neither
is unknown.

`KeyboardInterrupt`, `asyncio.CancelledError` and LangGraph interrupts are not outcomes and are
never recorded.

**Errors that are returned, not raised.** A result such as `{"error": "..."}`, `{"ok": false}` or
`"Error: ..."` is not a success, but it may also be a normal record *about* a failure. Without a `check` it
is `ignored`, with a warning once per tool. An MCP result object with `isError` says so outright and is a
failure. Text or a `dict` never does, whatever it says, because it may be a page or a response that the tool
has fetched. If your tool reports its own errors that way, say so with `check=checks.no_error()`.

## Attribution of tool outcomes

A wrapped tool (`@mem.wrap`) or the LangChain callback handler looks up the episode active in the
caller's context (a context variable). Inside `with mem.episode(...)`, `with ep.activate():` and
`ep.run(fn, ...)` it is that episode; asyncio tasks inherit it, plain worker threads do not. There
is no process-wide fallback: with several agents in one process, a tool outcome is attributed only
to the episode of the agent that made the call. A wrapped tool that runs outside every episode
while some are open is not recorded, and a warning names it (once per tool). It then resolves:

1. any open, explicit expectation that names this tool for a labile item, whether or not the
   item lists the tool;
2. otherwise, an automatic `succeeds()` expectation for each labile item whose `tools` contains the
   tool name (plus items that declare no tools, if `attribute_undeclared=True`).

**Tools that several items share.** One failed call creates an expectation for each item that lists the
tool, but usually only one of them is at fault. When none of the evidence points at one item alone, the
rewriter is shown the others too, and the item the correction fits best is changed. That settles the
failure for the rest. An item that an agent taught is never shown, or preferred, when the item under repair
was written by a person.

Instrumentation never changes tool behaviour. Results are returned unchanged, exceptions are
re-raised, and errors inside relock are logged rather than raised. A tool wrapped twice, or wrapped
and also observed by the LangChain handler, is recorded once.

## Rewriters

A `RewriteRequest` contains the current item, the admitted evidence (sanitised), the editable
clause set, the limits, and `time_left`: the seconds this tool call may still wait, if it has already
waited for another item's fix. `detail_trusted=False` signals contribute their error class but never
their text. Implementations:

- `HintRewriter`: deterministic, model-free. It applies the explicit `correction` carried by
  trusted signals: authoritative corrections first, then the most frequent, then the most recent.
  It replaces the cited clause (or the most similar clause when nothing was cited) and adds a new
  clause when nothing is similar. It declines a correction longer than `max_clause_chars`, or one
  that the item already states.
- `LLMRewriter(llm)`: builds a one-item, clause-id prompt and parses JSON while tolerating
  `<think>` blocks, code fences and chatter. It validates the delta against the same rules and
  feeds errors back for up to `max_attempts`; a reply without an `ops` list counts as invalid.
  On failure it falls back to `HintRewriter` (pass `fallback=None` for none). When no evidence states a
  correction, a second prompt asks for the cause first: `clause`, `missing` or `call`. Only the edit that
  fits the cause is taken: one `replace` of the blamed clause, or one `add`. For `call` nothing changes, and
  the model's reason is stored on the `declined` event.
- `CallableRewriter(fn)`: any function returning ops.

A rewriter sees at most 20 eligible errors: the authoritative ones first, then the most recent. The
decision reads pending errors newest first, in pages of 50, until they reach the threshold, and
always includes every authoritative one. A rewrite consumes the errors it read and marks the rest
`stale`.

After a rewriter declines, proposes an invalid edit or fails, it is not asked about the same item
version again until one of these happens: a correction it has not seen arrives, the evidence
doubles, an hour passes (a minute if the model could not be reached), or the rewriter is replaced.
Authoritative corrections never wait. The last answer is read from the ledger, so the wait holds
across episodes and processes. Each held-back attempt emits `rewrite_deferred`.

Tool names from agent predictions and tasks supplied to
`Toolkit.begin_episode` (including MCP) are withheld unless the policy trusts the agent.
Application-supplied episode tasks are trusted.

## Storage schema

All tables are prefixed `relock_`. SQLite stores JSON and timestamps as `TEXT`. Postgres uses `JSONB`,
`TIMESTAMPTZ`, `BOOLEAN` and `DOUBLE PRECISION`.

| table | key columns |
|---|---|
| `items` | `id`, `key` (unique), `current_version`, `archived`, `rev` (revision of its last content change) |
| `versions` | `(item_id, version)` PK, `status`, `title`, `clauses`, `clause_seq`, `tags`, `tools`, `meta`, `alpha`, `beta`, `confirmations`, `failures`, `parent_version`, `superseded_by`, `change_kind`, `delta`, `reason`, `episode_id`, `evidence`, `author` |
| `episodes` | `id`, `task`, `status` (open/closed/abandoned), `meta`, `started_at`, `ended_at` |
| `retrievals` | `episode_id`, `item_id`, `version`, `query`, `rank`, `score` (the reactivation trace) |
| `expectations` | `id`, `episode_id`, `item_id`, `version`, `statement`, `clause_ids`, `tool`, `check_spec`, `status` (open/confirmed/violated/void), `outcome`, `signal` |
| `errors` | `id`, `expectation_id`, `item_id`, `version`, `source`, `error_class`, `weight`, `authoritative`, `diff`, `status` (pending/blocked/cancelled/consumed/stale), `reason` |
| `events` | append-only audit log: `type`, `episode_id`, `item_id`, `version`, `data` |
| `meta` | `schema_version` (2), `revision` (bumped on every content change; with `items.rev`, lets each process refresh only the items that changed), `indexes` (which set of indexes has been built) |

A database from relock 0.2 (schema v1) is upgraded in place by the first 0.3 process that opens
it. The upgrade adds `items.rev` and some indexes; 0.2 processes keep working against it, and their
changes are still picked up by time. `Memory.prune` (`relock prune`) deletes old audit detail
(retrievals, expectations, errors and events of episodes nothing depends on) and never items or
versions.

Example query on Postgres:

```sql
-- which items were rewritten from verifier failures this week, and what changed?
SELECT v.item_id, v.version, v.delta, v.reason
FROM relock_versions v
WHERE v.change_kind = 'reconsolidate' AND v.created_at > now() - interval '7 days'
  AND EXISTS (SELECT 1 FROM relock_errors e
              WHERE e.id IN (SELECT jsonb_array_elements_text(v.evidence)) AND e.source = 'verifier');
```

## Threat model

| Threat | Mitigation |
|---|---|
| Prompt injection rewrites a trusted procedure ("memory poisoning") | `ENVIRONMENT`, `AGENT` and `SELF` sources cannot open writes; their errors are stored as `blocked` for audit. |
| A (possibly injected) agent piggybacks its own text on a *trusted* failure | Text reaches the rewriter only from trusted authors. Predictions stated through the toolkit or MCP are marked `author="agent"` and withheld from the rewriter. A `correction` the agent passes to `relock_verify` is dropped. Clause ids the agent cites don't set the edit scope, so it can't aim a genuine failure's fix at a clause it wants gone. All three apply unless the operator trusts agent reports. As defence in depth, `HintRewriter` adds the correction rather than overwrite a cited clause when another clause resembles it more. |
| Secrets or personal data end up in the ledger | `Memory(redact=fn)` is applied to tasks, queries, results, errors, corrections and what an agent teaches, before they are stored, logged or sent to a model. Tracebacks are then left out of the log. Call arguments are never stored. Items you add are stored as given. |
| Injected text reaches the rewriter through a trusted tool's error message | Mark the signal `detail_trusted=False`. The failure counts, but its text is withheld from the rewriter. |
| One flaky failure overwrites a good procedure | Transient classes never count; evidence threshold with inertia; flake damping by later confirmations. |
| Fake confirmations make a poisoned item sticky | Only trusted confirmations raise confidence and inertia. |
| Rewriter edits unrelated parts of an item | `edit_scope="cited"` locks every clause the failed prediction did not rely on, when it cites clauses. Uncited predictions, such as `@mem.wrap` auto-expectations, leave every clause editable, so the choice falls to the rewriter. `HintRewriter` picks the clause most similar to the correction. Cite clauses when you use an LLM rewriter. |
| Repeated rewrites collapse an item | Edits are small clause deltas (`max_ops`, `max_clause_chars`); one rewrite per item per episode. |
| Concurrent episodes overwrite each other | Compare-and-swap on `current_version`; stale evidence becomes `CONFLICT`, recorded as a `conflict` event. |
| One agent's tool outcome rewrites another agent's memory | Outcomes go only to the episode in the caller's context; there is no process-wide fallback. `Toolkit` instances keep separate episodes, and `policy=` sets trust per episode. |
| A bad rewrite slips through | Full version history; `rollback` restores any version as a new version; every decision is in `relock_events`. |
| Late edits after the context is gone | Closed episodes raise `EpisodeClosedError` on any write. Episodes the toolkit or MCP server opened themselves are re-locked once they have been idle for `idle_timeout` seconds (default 1800): the next call closes them first, so a client that never ends its task does not keep items editable. |
| "The user said so" | `Signal.user` and `Episode.correct` default to `authenticated=False` and are blocked; the application must vouch for the user explicitly. |
| Someone on the network rewrites memory through the HTTP API | `relock serve` trusts the `source` its caller declares, so callers must be your harness. Without `RELOCK_TOKEN` it binds only to loopback and refuses a public address. With a token, every route except health and the OpenAPI document needs `Authorization: Bearer`, and the token check runs in constant time. JSON types are strict, so `"authenticated": "false"` is rejected rather than read as true. Bodies are capped at 1 MiB, and a request carrying both framings is refused. Connections and open episodes are capped, stalled connections time out, and idle episodes are re-locked in the background. |
| A write races the episode's close | `observe`, `expect`, `recall` and `use` re-check that the episode is open under the lock `close()` takes. A close that lands mid-request wins, and the write fails with `EpisodeClosedError` instead of committing after re-lock. `tool_result` binds and resolves under that lock, so concurrent reports never collide. |

Not mitigated:

- An attacker who controls your tool code or verifier commands.
- An authenticated user who gives wrong corrections. Their corrections are authoritative by
  design; use `authoritative_users=False` to put them through the evidence threshold.
- Agent-influenced text in verifier output. The MCP server passes a verifier's output to the
  rewriter so that an LLM rewriter can work out the fix. An agent that can edit what the verifier
  runs, such as the tests in a coding task, can put text into that output. The pass/fail verdict
  stays trusted; review rewrites made from verifier evidence, or start the server with
  `--untrusted-verifier-output` (`trust_verifier_output=False`) to keep that text from the
  rewriter.
- Retrieval-time injection through item *content* written by an agent. Teaching is off by
  default in both the toolkit (`allow_teach`) and the MCP server (`--allow-teach`). When it is on,
  agent-created items carry `meta.origin = "agent"` and author `agent`, and can be reviewed or
  archived. They are not quarantined automatically.

## Limits and non-goals

- Retrieval loads all active items into memory per revision. That is fine for thousands of
  items, up to about [100,000](production.md#scale); beyond that, plug in a `Retriever` backed by a
  vector index.
- Store access is synchronous. For async code there are `aepisode`, `arecall`, `aobserve` and the like, which run
  in relock's own threads. Wrapped `async` tools are recorded there too.
- relock does not decide *what* to remember. It manages how remembered procedures change. Pair it
  with whatever creates items (humans, `teach_memory`, distillation from traces).
