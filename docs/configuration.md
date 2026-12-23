# Configuration

The defaults are a good place to start, and they are the ones we tested. Come here when you want relock
to learn faster or more carefully, let a model write the fixes, or store memory somewhere else.

Everything is set on `Memory`:

```python
mem = relock.Memory(
    "agent.db",                         # storage: a path, ":memory:", "postgresql://...", or a store
    policy=relock.WritePolicy(),        # what may change memory, and how much evidence it needs
    rewriter=relock.HintRewriter(),     # who writes the new clause
    embed=None,                         # optional embeddings, to search by meaning as well as by words
    on_event=None,                      # a callback for every ledger event
    redact=None,                        # a function that removes secrets from text before it is stored
)
```

## Write policy

`WritePolicy` holds the gates. The defaults are the ones the [benchmarks](benchmarks.md) used.

```python
relock.WritePolicy(
    min_evidence=2.0,            # weighted trusted errors before a rewrite
    inertia=0.5,                 # extra evidence per ln(1 + confirmations) of the current version
    confirmation_cancels=1.0,    # a trusted success cancels up to this much pending evidence of the same tool
    rewrite_on="observe",        # or "close": rewrite only when the episode ends
    edit_scope="cited",          # replace/remove only clauses the prediction relied on, if it cited any
    max_ops=4,                   # most clause operations in one rewrite
    max_clause_chars=600,        # longest clause a rewrite may write
    max_rewrites_per_item_per_episode=1,  # automatic ones: a verified person isn't limited (0: none at all)
    attribute_undeclared=False,  # also attribute tool outcomes to recalled items that list no tools
    authoritative_users=True,    # authenticated user corrections skip the evidence threshold
    require_review=False,        # True holds validated edits for an operator
)
```

**Presets:**

| preset | use it for |
|---|---|
| `WritePolicy.strict()` | Only verifiers and authenticated users can rewrite, and a rewrite needs 3 units of evidence. |
| `WritePolicy.eager()` | One trusted error is enough. Learns a correction one failure sooner, at the cost of robustness to a one-off bad error. |
| `WritePolicy.trust_agent()` | Also trust the agent's own reports. Local, single-user sandboxes only. |

Change one field of any policy with `policy.with_(min_evidence=1.0)`. Set a policy for one
agent with `mem.episode(task, policy=...)` or `Toolkit(mem, policy=...)`. A setting that makes no
sense, such as a negative threshold, an unknown `rewrite_on` or an unknown source name, raises
`ValueError` when the policy is built.

**Different policies on one database.** If agents with different policies share a database, a piece of
evidence counts only if both the agent that recorded it and the agent using it would accept it, and
at the lower of the two weights. The same goes for corrections that skip the threshold. Evidence
collected for review never triggers an automatic change. Rules and their counters are shared by
everyone, so if one group of agents shouldn't be able to influence another, give them separate
databases.
See [review changes before rollout](production.md#review-changes-before-rollout).

**Evidence and weights.** A failure counts with weight `source_weight * class_weight`. Tools and
verifiers weigh 1 and authenticated users 2. Programmatic errors (the call was rejected) and semantic
errors (the result was wrong) weigh 1. Errors relock can't make sense of weigh 0.5, and outages, which it
calls transient, 0. A rewrite needs
`min_evidence + inertia * ln(1 + confirmations)`. `trusted_sources`, `source_weights` and
`class_weights` can be set too; the [design spec](design.md#admission-trust-gate) has the exact
admission rules.

**Why two errors by default?** A single error might be a fluke, a bad deploy, or a wrong
"correction". Waiting for a second trusted error costs one extra failure per real change and makes
one-off noise unable to rewrite a good procedure. The [benchmarks](benchmarks.md) measure that
trade.

## Rewriters

The rewriter turns trusted evidence into a small clause edit. relock validates whatever it
proposes against the policy before anything is written.

| rewriter | how it writes the fix |
|---|---|
| `HintRewriter()` (default) | Deterministic, no model. Applies the `correction` carried by trusted errors: authenticated users first, then the most frequent, then the most recent. It replaces the cited clause, or the most similar clause when none was cited, and adds a clause when nothing is similar. Without a correction it declines, and the evidence waits (see [when it is asked again](design.md#rewriters)). |
| `LLMRewriter(llm)` | A model reads the item, the evidence and the clause ids, and returns a JSON edit. Invalid output is fed back for up to `max_attempts=3` tries, then it falls back to `HintRewriter` (`fallback=None` for none). All of it together takes at most `timeout=120` seconds. |
| `CallableRewriter(fn)` | Your own function from a `RewriteRequest` to ops. |

`llm` is any `Callable[[str], str]`. `OpenAICompatible` is a dependency-free client for vLLM,
SGLang, Ollama, llama.cpp, LM Studio and hosted OpenAI-compatible endpoints:

```python
llm = relock.OpenAICompatible("http://localhost:8000/v1", model="Qwen/Qwen3-30B-A3B-Instruct-2507",
                              api_key=None, timeout=120.0, retries=2)
mem = relock.Memory("agent.db", rewriter=relock.LLMRewriter(llm))
```

With no arguments it reads `RELOCK_LLM_BASE_URL`, `RELOCK_LLM_MODEL` and `RELOCK_LLM_API_KEY`.
`max_tokens` (or `RELOCK_LLM_MAX_TOKENS`, default 1024) covers a reasoning model's thinking as well as
its answer. If the log says the model used it up before answering, raise it to 8000 or so, or turn
reasoning off through `extra_body`.
`OPENAI_API_KEY` is used only when the base URL is `api.openai.com`; it is never sent to another
endpoint.

### When no error says what is right

If the evidence carries a correction, the model only has to write it into the right clause. If it
doesn't, the model is first asked what is to blame: a clause, a missing step, or just this one call, such
as a mistyped id. It may change only what it blames (a reply that names nothing to blame is held to the
usual limits on an edit). When it blames the call, the rule stays as it is, and `relock attention --all`
shows the model's reason.

Models are good at this, and not perfect. In [our test](results/unstated/README.md) with 72 cases, four
models fixed 25 to 28 of 28 outdated rules and made an unneeded edit to 4 to 18 of 36 procedures that
were fine. To approve each change yourself, set
[`require_review=True`](production.md#review-changes-before-rollout).

### Small open models

The hard part of self-improving memory is credit assignment: which memory caused the failure?
relock answers that structurally, through the retrieval trace, the cited clauses and the
expectation diff. The rewriter only has to make a *local* edit: "here is the item, here is what it
predicted, here is what happened, rewrite this clause".

The rewrite prompts are built for models around 30B: one item, explicit clause ids, strict JSON and
a worked example. `<think>` blocks, code fences and chatter around the JSON are tolerated. In the
[behavioural study](results/models/), each of the 8 models wrote relock's rewrites itself, two of
them 27B models, and none of the 960 rewrites fell back to `HintRewriter`.

## Retrieval

Only the current version of a rule can be found, never an old or archived one.
`ep.recall(query, kinds=[...], tags=[...])` filters by item kind and tags.

### Search

By default relock searches by words (BM25), with no dependencies. It matches the forms of a word
(*refund*, *refunds*, *refunded*), splits names such as `getOrders`, and handles Chinese, Japanese, Korean
and other languages written without spaces.

**Search for the job, not the message.** "Refund an order" finds the right rule. "Hi, the blue kettle
arrived broken and I want my money back" often doesn't, because it shares no words with it.

| Who words the search? | What to do |
|---|---|
| Your agent, through MCP, `Toolkit` or the LangChain tools | Nothing. The tool tells the model how to word it, and lists the titles of other rules once per task. |
| Your code, with a short description of the job | Nothing. |
| Your code, with the user's message as it is | Turn on embeddings. By words alone, only about one in four of these finds the right rule. |

**Embeddings** search by meaning. They are added to the word search:

```python
embed = relock.OpenAICompatibleEmbeddings("https://api.openai.com/v1", "text-embedding-3-small")
mem = relock.Memory("agent.db", embed=embed)
```

Any OpenAI-compatible endpoint works, local ones included. With no arguments it reads
`RELOCK_EMBED_BASE_URL`, `RELOCK_EMBED_MODEL` and `RELOCK_EMBED_API_KEY`. `relock serve` and `relock mcp`
take `--embed-base-url` and `--embed-model`. You can also pass your own function from a list of texts to a
list of vectors. The model matters: [we compared six](results/search/README.md).

- The text of each rule, and each search, is sent to that endpoint. Rules are sent up to 256 at a time,
  once per process, and again only when they change.
- If the endpoint fails, relock logs a warning, searches by words alone, and tries again after 30 seconds.
- If it refuses one rule, because the text is too long for example, that rule is found by its words only.

**Your own index:** pass `retriever=` with any object that has
`rank(query, items, k) -> list[(item, score)]`. `BM25Retriever`, `EmbeddingRetriever` and
`HybridRetriever` are exported to build on. `HybridRetriever` adds up scores when each of its retrievers has
a `relevance` method, as the built-in ones do. Otherwise it combines their rankings by position.

Retrieval holds active items in memory and refreshes only the items that changed. That is
comfortable into the tens of thousands of items; see [measured scale](production.md#scale).

## Storage

| store | how to open it | notes |
|---|---|---|
| SQLite (default) | `Memory("agent.db")` | WAL mode, safe across processes on one machine. `":memory:"` for tests and notebooks. |
| Postgres | `Memory("postgresql://user:pw@host/db")` | Needs `relock-memory[postgres]`. Uses `JSONB` and `TIMESTAMPTZ`, so the ledger is directly queryable. |

With no argument, `Memory()` opens `$RELOCK_DB`, or `./relock.db`. A path may also be a
`pathlib.Path`, `sqlite:///relative.db`, `sqlite:////absolute.db` or a SQLite `file:` URI such as
`file:agent.db?mode=ro`. `postgres://` and `postgresql+psycopg://` URLs work like
`postgresql://`; any other `scheme://` raises `ValueError`. `$RELOCK_PG_POOL_SIZE` sets the
Postgres pool size (default 5). For other pool settings, construct the store yourself:

```python
from relock_memory.stores.postgres import PostgresStore
mem = relock.Memory(PostgresStore(dsn, pool_size=10, pool_timeout=30.0))
```

Tables are prefixed `relock_`; the schema is in the [design spec](design.md#storage-schema).
Running Postgres in production is covered in [Production](production.md#postgres).

## Event hook

`on_event` receives every ledger event as it is stored: recalls, predictions, confirmations,
blocked signals, rewrites, conflicts. Use it for tracing or metrics. It runs synchronously, so keep
it fast or hand events to a queue. If it raises, the error is logged and memory carries on. The
same events are logged on the `relock_memory` logger; see [Production](production.md#logs-and-audit).

## Training data from rewrites

Every rewrite is a labelled example. `relock export traces.jsonl` writes:

- SFT pairs: the rewrite `prompt` and the accepted `completion`;
- preference pairs: `rejected` is the superseded clauses, `chosen` the new clauses.

That is the raw material for distilling a rewriter, or for consolidating corrections into model
weights.

The prompt and evidence summaries withhold untrusted prediction and error text. The export
still includes procedure content, trusted task descriptions, accepted edits and rationale.
Review those before sharing a dataset. The underlying ledger retains raw evidence for audit.
