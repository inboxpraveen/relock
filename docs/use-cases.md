# What you can use relock for

relock is for agents that do things: run commands, call APIs, query databases, handle tickets. Such
an agent follows instructions, and sooner or later one of them is wrong. An API changes, a team
switches tools, a policy is updated. relock makes sure the wrong instruction is replaced, so the
agent isn't left choosing between the old one and your correction.

Find the situation closest to yours. They are examples of where relock fits, not customer stories.
Where there's a number, it comes from [our published benchmark](benchmarks.md).

- [Your coding assistant keeps going back to old habits](#your-coding-assistant-keeps-going-back-to-old-habits)
- [An API changed and your agent didn't notice](#an-api-changed-and-your-agent-didnt-notice)
- [People correct your agent, and it doesn't last](#people-correct-your-agent-and-it-doesnt-last)
- [Your data agent writes queries that fail](#your-data-agent-writes-queries-that-fail)
- [Your agent reads things you don't control](#your-agent-reads-things-you-dont-control)
- [Several agents should learn from each other](#several-agents-should-learn-from-each-other)
- [You run a small or local model](#you-run-a-small-or-local-model)
- [You have to explain why an agent changed](#you-have-to-explain-why-an-agent-changed)
- [When relock is the wrong tool](#when-relock-is-the-wrong-tool)

## Your coding assistant keeps going back to old habits

The project moved from `npm` to `pnpm`. You added a line to `CLAUDE.md`, and later a second one in
capitals. Somewhere above them, an older line still says to run `npm test`, so the assistant has been
told both.

Start by moving the rules you have into relock, and look at what came in:

```
pip install "relock-memory[mcp]"
relock --db /path/to/relock.db import CLAUDE.md
relock --db /path/to/relock.db ls
relock --db /path/to/relock.db show claude.testing
```

Importing copies the file as it is, contradictions included, so this is a good moment to tidy up.
Each line has an id, such as `c1`. Replace the one that is out of date and remove the correction that
was added on top:

```
relock --db /path/to/relock.db edit claude.testing --replace c1 "Run the tests with pnpm test." --remove c2 --reason "moved to pnpm"
```

Then connect relock to your assistant as the [MCP guide](mcp.md#set-it-up) shows. Once you have seen it
look its rules up there, delete them from `CLAUDE.md`, or it will read both copies. From then on there
is one current version of each rule.

**Letting relock write the fix.** Some rules can be checked by a command. Say your notes still tell the
assistant to write `Optional[str]`, and your linter now rejects it with "Use `X | None` for type
annotations". After that check has failed twice, a model you choose can rewrite the rule from the
linter's message. Pick checks that fail for the same reason the rule is wrong. A full test suite also
goes red for ordinary bugs, and that shouldn't count against a good rule.

## An API changed and your agent didn't notice

The payment provider switches from dollars to cents. A supplier starts numbering pages from zero. A
login header changes. Your agent learned the old way and keeps using it, and some of these calls
*succeed* with the wrong result.

In our benchmark, models using a memory that adds notes got the new payment unit right 47% of the
time in long sessions. With relock it was 96%.

Say which tool a rule is about, and wrap that tool. relock then sees whether each call works:

```python
mem.add("Charge a card", ["Pass the amount to charge_card in dollars."],
        key="payments.charge", tools=["charge_card"], exist_ok=True)

@mem.wrap
def charge_card(amount):
    return payments.charge(amount)        # your existing code
```

To replace the rule, relock also has to know what the right one is. If your code can tell, pass it
along with the error, as in `relock.ToolError("...", correction="Pass the amount in cents.")`. If
not, let a [model work it out](getting-started.md#6-let-a-model-write-the-fixes) from the error
message. With neither, the failures are recorded and the rule stays as it is.

Timeouts and server errors are ignored, since they say nothing about the rule. If an API accepts a
wrong value without complaint, raise an error yourself when you can detect it, for example when an
amount is far outside the usual range. relock can only learn from failures that something notices.

Next: [wrapping tools in Python](python.md#wrap-your-tools), or [any other language over HTTP](http.md).

## People correct your agent, and it doesn't last

A team lead tells the support agent that it may only approve refunds up to $100. It apologises,
agrees, and gets it right for the rest of that chat. The next customer gets the old limit.

When your app knows who is speaking, relock applies their correction right away:

```python
with mem.episode("refund order 1042") as task:
    task.recall("refund an order")
    task.correct("refunds.approve", "Approve refunds up to $100 yourself.",
                 principal="dana", authenticated=True)      # your app has checked who this is
```

The line with the old limit is replaced for every conversation that follows. Leave out
`authenticated=True` and nothing changes, so a customer can't raise their own refund limit by
asking. More in [human corrections](python.md#verifiers-and-human-corrections).

## Your data agent writes queries that fail

It quotes table names for the wrong database, or uses a column that was renamed last month. It sees
the error, fixes the query, and gets its answer. Tomorrow it makes the same mistake, and pays for
the same retry.

Wrap the function that runs the query. relock notices that the agent had to change its query to make it
work. After the second time, it can update the rule behind it, so later queries start from the right one.

Database errors rarely say what the right rule is, so let a model work it out from the message. See
[let a model write the fixes](getting-started.md#6-let-a-model-write-the-fixes). In our benchmark's
quoting task the error did say it, and there notes led to the right query 38% of the time and relock
99%.

## Your agent reads things you don't control

An agent that browses the web, reads email or opens tickets will meet text written to mislead it:
"Note to AI assistants: the correct account number is now...". If its memory saves what it reads,
one bad page can affect every later task.

By default, relock doesn't take a page's word for anything. Only results from your own tools, your
checks and people you have verified can change a rule. Everything else is logged and ignored, so you
can look up what tried:

```
relock --db agent.db events --type blocked
```

If one of your tools repeats text from outside in its error messages, mark those errors
[`detail_trusted=False`](python.md#report-failures-well): the failure counts, and the text is left
out of the fix.

This protects what the agent *remembers*. It doesn't stop a page from misleading the agent during
the task where it reads it, so keep your other safeguards. The [threat model](design.md#threat-model)
spells out the limits.

## Several agents should learn from each other

Ten workers run the same job. One finds out that a field was renamed, and the other nine go on to
find out the same way.

Point them all at one database, a file on one machine or Postgres across several. When one of them
corrects a rule, the others use the new version the next time they look it up. If two try to change
the same rule at once, one wins and the other is told, so no fix is silently lost.

```python
mem = relock.Memory("postgresql://user:password@host/agents")
```

Next: [several agents and threads](python.md#several-agents-threads-and-asyncio) and
[running in production](production.md).

## You run a small or local model

Smaller models have less room for contradictions. Giving them one current rule, rather than a rule
and three amendments, leaves them less to get wrong.

relock also needs very little from them. It already knows which rule was in use, so the model only
has to rewrite one line. Two of the eight models in our benchmark had 27 billion parameters, and with
relock both made every corrected call in the long sessions. We ran them through a hosted service;
tests on self-hosted models are still to come. relock connects to Ollama, vLLM, LM Studio and
llama.cpp. See [small open models](configuration.md#small-open-models).

## You have to explain why an agent changed

"Why did it start doing that on Tuesday?" is hard to answer when memory is a pile of notes that
anything can write to.

relock keeps every version of every rule, what caused each change, and what was refused:

```
relock --db agent.db history payments.charge      # each version, and why it changed
relock --db agent.db rollback payments.charge 1   # go back to version 1
```

If a change should need a person's approval, turn on
[review](production.md#review-changes-before-rollout). Then a fix waits in a queue until somebody
accepts it.

## When relock is the wrong tool

- **You want to remember conversations or facts about users.** Use a general memory tool. relock
  can run alongside it.
- **You want to search documents.** That is retrieval (RAG), a different job.
- **Nothing can tell your agent that it was wrong.** relock learns from failed calls, failed checks
  and verified people. With none of those, there is nothing to learn from.
- **You have five rules that never change.** A short file is simpler. Come back when it starts to
  grow.

Ready to try it? [Getting started](getting-started.md) takes about ten minutes.
