# How relock works

This page explains the idea behind relock and why it works the way it does. You don't need it to get
started; [Getting started](getting-started.md) is the place for that. The [design spec](design.md)
has the exact rules, the storage schema and the threat model.

## The problem: corrections that don't stick

Think about how you would correct a colleague. "We charge in cents now, not dollars." They don't keep
both versions in mind and choose between them each morning. The new fact replaces the old one.

Most agent memories don't work like that. A correction is saved as something *new*: a note, an entry
in a vector database, another line in a rules file. The old instruction is still there. The model
meets both, and may follow either one.

There is a second problem. If anything can add to memory, so can a wrong test result, a web page
with hidden instructions, or the agent's own bad guess.

relock handles both with three rules:

- **Fix the line that was wrong.** The correction replaces it, and the agent never sees the old
  version again. It stays in the history, so you can look it up or go back.
- **Only change what was in use.** relock records which rules the agent looked up for a task, so
  when something fails it knows where to look. Rules that weren't involved can't be touched.
- **Only believe real results.** A failed tool call, a failed check or a person your app has verified
  can change a rule. The agent's own claims, a web page or a timeout can't.

relock knows which rule was in use when something failed. It can't know for certain that the rule was
the *reason*. That is why it waits for more than one failure, drops failures that go away by themselves,
and works best with checks that fail because a rule is wrong rather than for many other reasons.

## The lifecycle of a memory

In short: looking up a rule unlocks it, a real failure rewrites it, and finishing the task locks it
again.

![The lifecycle of a memory: locked, recalled and editable, through a trust gate, evidence, rewritten in place, re-locked](assets/lifecycle.svg)

1. **Looking it up unlocks it.** The agent searches memory at the start of a task, and only the rules
   it gets back can change during that task. (The docs call one task an *episode*.)
2. **relock notes what should happen.** Before a rule is used, there is a prediction, such as "this
   call will succeed". Wrapped tools do this for you. You can also write your own, and say which
   lines of the rule it depends on.
3. **A surprise counts against the rule.** If the prediction fails for a reason that can be trusted,
   relock keeps it as evidence. By default it takes two failures to change a rule, and more if the
   rule has worked many times before. If the very same call works when it is tried again, the failure was
   a fluke and is dropped. If the agent had to change the call to make it work, the failure stands: the
   agent got there in spite of the rule.
4. **The wrong line is replaced.** The edit is small and limited to the lines involved. The database
   allows one active version of each rule, so an old version can't come back next to the new one.
5. **The task ends and memory locks.** A late write is refused with `EpisodeClosedError`. Evidence
   that wasn't enough yet is kept for the next time the rule is used.

## Where the idea comes from

The shape comes from **memory reconsolidation**, an idea in neuroscience. A memory you recall isn't
simply read. For a short while it can be changed, and then it settles again.

- [Nader, Schafe and LeDoux (2000)](https://doi.org/10.1038/35021052) showed in rats that a fear
  memory becomes editable again for a short window after it is recalled.
- [Sevenster, Beckers and Kindt (2013)](https://doi.org/10.1126/science.1231357) found, in people,
  that the update needs a surprise: the memory changes only when what happened differs from what it
  predicted.

relock borrows both parts, and the name: unlock, change, re-lock. It is a design idea, not a claim
about biology. The evidence comes mostly from animal work, and results in people are mixed.

## The trust gate

Agents read a lot of text they shouldn't learn from: web pages, documents, their own guesses, and
sometimes instructions planted to mislead them. So relock separates two jobs. The model can say what
it *expects* to happen. Only what *really* happened decides whether memory changes.

![The trust gate: tool errors, verifiers and authenticated users count as evidence; timeouts, the model's own reports, self-critique and retrieved text are logged but never change memory](assets/trust-gate.svg)

| Signal | Source | Can rewrite memory? |
|---|---|---|
| Exception or typed result from a wrapped tool | `TOOL` | yes, if not transient |
| `TimeoutError`, `ConnectionError`, HTTP 408/425/429/5xx | `TOOL` (transient) | **never** |
| Test suite, schema check, grader | `VERIFIER` | yes |
| Human correction your app has verified (`authenticated=True`) | `USER` | yes, immediately (authoritative) |
| Human correction without that flag (the default) | `USER` | no |
| The model's own report | `AGENT` | no (opt-in) |
| LLM-as-judge, self-critique | `SELF` | no |
| Web pages, documents, emails, retrieved text | `ENVIRONMENT` | **never** |

Blocked signals aren't thrown away. Each one is stored with the reason, so you can see what tried to
change memory. Some further safeguards sit on top, and each has a name you will meet in the settings:

- An **evidence threshold** stops a single noisy failure from rewriting a good rule. By default it
  takes two trusted errors; an error relock can't make sense of counts as half.
- **Inertia** makes well-proven versions need more evidence: `+0.5 * ln(1 + confirmations)`.
- **Flake damping** cancels a pending error when a later call of the same tool confirms the same
  version. A success the agent reached by changing a failed call in the same task is not counted,
  since it didn't follow the stored rule.
- **Edit scope** limits a rewrite to the clauses the failed prediction relied on, when it cites
  them (`ep.expect(..., clauses=["c2"])`). Automatic expectations from `@mem.wrap` cite none, so
  there the rewriter picks the clause; `HintRewriter` replaces the clause most similar to the
  correction.
- **Untrusted text never steers a fix.** A prediction the agent wrote, the clause ids it cites
  and a correction it suggests are withheld from the rewriter. A trusted tool whose error message
  echoes remote content can be marked `detail_trusted=False`: the failure still counts, but its
  text never reaches the rewriter.
- **Optimistic concurrency** turns evidence about a version someone else already rewrote into a
  `conflict`, never a lost update.

Every gate decision is written to an append-only event log (`relock events`). The defaults and how
to change them are in [Configuration](configuration.md#write-policy).

## What's different

| | lesson notes, vector memories | rules file, playbook | LLM-managed memory (a model picks add / update / delete) | relock |
|---|---|---|---|---|
| A correction replaces the old rule | no: both are retrievable | no: both are in the file | if the model chooses to | yes: the line that was wrong is replaced |
| What can change memory | any write | any write | a model, deciding from what it read | trusted signals only |
| A prompt injection's "fix" | stored | stored | can be stored | logged, never applied |
| A one-off flaky failure | stored | stored | can be stored | needs a second trusted error, and is dropped if the same call then works |
| Which memory caused a failure | the model guesses | the model guesses | the model guesses | recorded by the retrieval trace |
| History | varies | git, if any | varies | every version and decision, with rollback |

### How it relates to other work

If you know the field, this is where relock sits next to some well-known approaches:

- **Mem0** maintains memories with add/update/delete operations chosen by an LLM. It can update a
  memory in place, when its model chooses to.
- **ReasoningBank** distils strategies from the agent's own judged successes and failures.
- **ACE** grows playbooks through incremental deltas with helpful/harmful counters.

Each idea in relock exists somewhere, but we have not seen them packaged together:

- a memory can be changed only while it is **recalled**;
- a write is triggered by an **explicit, trusted prediction error**, never by what the model read;
- the edit is **scoped to the clause that fired**;
- the new version **supersedes** the old one instead of being appended, and every version is kept.

relock can sit under any of these, or under your own agent loop. It doesn't decide *what* to
remember. It looks after how the instructions you keep change over time.

## Does it help?

We tested 8 hosted models on 10 tools whose rules had changed. In long sessions, agents using relock
made the corrected call 98% of the time, against 60% for a memory that adds each lesson as a note.
Keeping bad lessons out but still adding notes reached 74%, so you need both: guard what gets in, and
replace the old rule. See [Benchmarks](benchmarks.md).

In that test every error said what the right rule was. When it doesn't, relock needs a model to work it
out, and a model can misjudge. [We measured that too](results/unstated/README.md).

## Is relock for you?

Probably, if any of these sounds like your agent:

- you have corrected it more than once for the same thing;
- its rules file or memory keeps growing lines like "actually, do X instead";
- it calls tools or APIs that change over time;
- it learns from its own failures, and a flaky test or a malicious page must not be able to teach it
  something wrong.

Probably not, if you want to remember chats, search documents, or your agent has no tools, tests or
people that can show it was wrong. [Use cases](use-cases.md) covers both sides in more detail.
