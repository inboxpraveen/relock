# The MCP server

Use this page to give Claude Code, Cursor, VS Code or any other MCP client a memory that fixes its own
outdated rules. There is no code to write. The OpenAI Agents SDK, LangGraph and PydanticAI can
connect to it too.

It works like this. Your assistant looks up the rules for a task before it starts. When the work is
done, it asks relock to run a check you chose, such as your linter. If a rule keeps leading to failed
checks, relock replaces the line that was wrong.

A few things to know before you set it up:

- **The assistant can't change a rule by saying it is wrong.** It may have read that somewhere. Only
  your checks count, and you decide what they are when you start the server.
- **A failed check doesn't say what the right rule is**, so relock needs a model to write the fix. Any
  OpenAI-compatible model works, local or hosted. Without one, failures are recorded and the rule
  stays as it is until you change it with [`relock edit`](cli.md#change-memory-by-hand).
- **Choose checks that fail because a rule is wrong.** Any red result counts against the rule the
  assistant was using, even if the cause was an ordinary bug. A linter or one targeted test is better
  than a whole test suite. Start with `--require-review`, so that you approve each change.
- **The assistant has to use the tools.** The server tells it when to look up rules and run checks, but
  an assistant can skip a step. If yours does, add a line to its own instructions asking for it.

If you already keep rules in `CLAUDE.md`, `AGENTS.md` or the MCP memory server, load them first with
[`relock import`](cli.md#import-an-existing-memory), and delete them from the original file once you
have seen the assistant look them up. [Review](production.md#review-changes-before-rollout) explains how to approve changes. The
assistant can't approve its own.

## Set it up

Most clients take a JSON server entry:

```json
{
  "mcpServers": {
    "relock": {
      "command": "uvx",
      "args": ["--from", "relock-memory[mcp]", "relock", "--db", "/path/to/relock.db", "mcp",
               "--verifier", "lint=ruff check .", "--require-review",
               "--llm-base-url", "http://localhost:11434/v1", "--llm-model", "YOUR_MODEL"]
    }
  }
}
```

[`uvx`](https://docs.astral.sh/uv/) fetches the package the first time the client starts the
server. If you installed `relock-memory[mcp]` with pip instead, use `"command": "relock"` and drop
the first two arguments. In Claude Code the same server is one command:

```
claude mcp add relock -- uvx --from "relock-memory[mcp]" relock --db /path/to/relock.db mcp --verifier lint="ruff check ." --require-review --llm-base-url http://localhost:11434/v1 --llm-model YOUR_MODEL
```

Use the full path of the database, so that the server and your own `relock` commands open the same
file. Replace `YOUR_MODEL` with a model your server has. The address above is Ollama's. For a hosted model, use its address and put the key in the
`RELOCK_LLM_API_KEY` environment variable of the server.

Verifier commands run in the server's working directory, which depends on the client. Pass
`--cwd /path/to/project` to pin it.

Seed the procedures the agent should follow with the [CLI](cli.md), against the same database:

```
relock --db /path/to/relock.db add "Run the tests" "Run the tests with pytest -q." --key tests.run --tool pytest
```

## Tools the agent gets

| tool | what it does |
|---|---|
| `relock_begin(task)` | Starts an episode for a new task. |
| `relock_recall(query)` | Returns matching procedures with item and clause ids. Recalled items become editable. The first recall of a task also lists the titles of the others, in case one of them fits better (in a memory of more than about 50, only the closest 15). |
| `relock_expect(item, prediction, clause_ids?, tool?)` | States what the agent expects before it relies on a procedure. Returns an expectation id. |
| `relock_verify(expectation_id, verifier)` | The server runs a configured verifier and resolves the expectation from its exit code. This is the trusted path. If this rewrites the procedure, the answer includes the new version. |
| `relock_report(expectation_id, outcome, ...)` | The agent's own account of what happened, with `outcome` `confirmed` or `failed`. Logged; never rewrites memory by default. |
| `relock_history(item)` | Every version of an item and what changed. |
| `relock_end()` | Finishes the task and re-locks. |
| `relock_teach(title, clauses, ...)` | Saves a new procedure. Only with `--allow-teach`. |

The server also sends instructions that tell the agent to call these in order. If a client never
calls `relock_end`, its episode is re-locked once it has been idle for 30 minutes
(`--idle-timeout`): the next call closes it before doing anything else.

## What the agent can and can't change

Because the agent calls these tools, anything it writes could come from a prompt injection. By
default:

- its `relock_report`s are logged but never rewrite memory;
- the prediction text it gives `relock_expect`, and the clause ids it cites, are withheld from the
  rewriter;
- a `correction` it suggests to `relock_verify` is ignored.

The agent can only pick a verifier by name. The server runs the command and reads the exit code
itself. Two red runs are enough evidence to rewrite a new rule; one that has passed many times needs
more. If the check turns green after the assistant changed something, the red run still counts: the
assistant had to work around the rule. If it turns green with nothing changed, the red run was a fluke and
is dropped. (relock compares the state of the git work tree. It doesn't see
changes to files that git ignores. Outside a git repository, or with another repository inside yours, it
can't tell, and the red run counts.) What the agent writes in its tool calls never reaches the rewriter. The verifier's output does, because the [LLM rewriter](configuration.md#rewriters)
works out the fix from it. It is first asked whether the rule is to blame at all, and leaves it alone if
not. (The default rewriter needs no model, but it only applies a correction
that came with the failure, and a verifier doesn't give one.) That output can include text the agent influenced,
such as messages in tests it wrote, so review rewrites made this way (`relock history`). Where the
agent can edit what a verifier prints, start the server with `--untrusted-verifier-output`: a red
run still counts as evidence, but its output never reaches the rewriter, which then knows only
that the check failed.

A verifier that times out, or can't start at all (a missing program), is never evidence. The
server warns at startup when a verifier's program isn't found, and a timeout stops everything the
verifier started.

Items the agent teaches with `--allow-teach` are marked `meta.origin = "agent"` and author `agent`,
so you can review or archive them.

For a single-user local sandbox, `--trust-agent-reports` opts in to all three kinds of agent
text. Don't use it where the agent reads untrusted content.

## Options

| option | default | meaning |
|---|---|---|
| `--verifier NAME=COMMAND` | none | A trusted check the agent may run by name. Repeatable. |
| `--verifier-timeout S` | 600 | A verifier that runs longer counts as a transient failure, which is never evidence. |
| `--cwd DIR` | server's working directory | Where verifier commands run. |
| `--allow-teach` | off | Expose `relock_teach`. |
| `--trust-agent-reports` | off | Let the agent's reports, predictions and corrections count. |
| `--untrusted-verifier-output` | off | Keep verifier output from the rewriter; pass/fail still counts. |
| `--idle-timeout S` | 1800 | Re-lock an episode after this many idle seconds; 0 disables. |
| `-k N` | 3 | Items per recall. |
| `--llm-base-url`, `--llm-model`, `--llm-api-key` | hint rewriter | An OpenAI-compatible model to write rewrites. Also read from `RELOCK_LLM_*`. |
| `--embed-base-url`, `--embed-model`, `--embed-api-key` | off | An OpenAI-compatible embeddings model, to [search by meaning](configuration.md#search) too. Also read from `RELOCK_EMBED_*`. |
| `--transport` | `stdio` | `stdio`, `sse` or `streamable-http`. The server holds one episode at a time, so serve a single client from each server; it warns on the network transports. |

The database is `--db` (before or after `mcp`), or `$RELOCK_DB`, or `./relock.db`. CI tests the
server on both the `mcp` 1.x and 2.x lines.

## From Python

`build_server(memory, verifiers={...})` in `relock_memory.integrations.mcp` returns the server
object, if you want to embed it or share a `Memory` with other code. `trust_agent_reports=True`
there widens trust for the server's own episodes only, and `trust_verifier_output=False` is the
`--untrusted-verifier-output` switch.
