<p align="center">
  <a href="../README.md"><img src="assets/logo.svg" alt="relock" width="189" height="48"></a>
</p>

# relock documentation

relock is memory for AI agents that makes corrections stick. When a rule your agent remembers turns
out to be wrong, relock replaces that rule, so the agent isn't left with the old one and your
correction side by side.

New here? The [project README](../README.md) explains the idea in a few minutes, and
[use cases](use-cases.md) shows where it helps.

## Start here

| I want to... | Read |
|---|---|
| see if it fits my situation | [Use cases](use-cases.md): coding assistants, API agents, support, data, shared memory, and when not to use it |
| try it | [Getting started](getting-started.md): your first corrected rule, in about ten minutes, with no model or API key |
| understand why it works | [How relock works](concepts.md): what can change a rule, what can't, and how other memories compare |

## Connect it to your agent

| My agent... | Read |
|---|---|
| is written in Python, with any framework | [Python](python.md), including LangChain and LangGraph |
| is Claude Code, Cursor, VS Code or another MCP client | [MCP server](mcp.md): configuration only, no code |
| is written in TypeScript, Rust, Go, Java, C# or anything else | [HTTP API](http.md): one server, four calls per task |

## Run it

| I want to... | Read |
|---|---|
| look at what my agent remembers, fix it, or undo a change | [CLI](cli.md) |
| bring in `CLAUDE.md`, `AGENTS.md` or another tool's memory | [Import an existing memory](cli.md#import-an-existing-memory) |
| approve changes before they take effect | [Review](production.md#review-changes-before-rollout) |
| see which rules need my attention | [What needs you](production.md#see-what-needs-you) |
| see whether the fixes helped | [Measure outcomes](production.md#measure-rewrite-outcomes) |
| help my agent find the right rule | [Search](configuration.md#search) |
| keep secrets out, or keep customers apart | [Keep secrets out](production.md#keep-secrets-out), [Keep customers apart](production.md#keep-customers-apart) |
| decide how quickly it learns, or which model writes the fixes | [Configuration](configuration.md) |
| run it for real, with logs, retention, Postgres and many agents | [Production](production.md) |

## Reference

| Page | What it covers |
|---|---|
| [Design](design.md) | The exact rules, the storage schema and the [threat model](design.md#threat-model). |
| [OpenAPI](openapi.json) | The HTTP contract (OpenAPI 3.1), for generating typed clients. |
| [Benchmarks](benchmarks.md) | How we tested it, the results, and how to run the test on your own model. |
| [Full results](results/models/) | The 8-model study: every table, cost and caveat, and every call. |
| [Errors that don't say what is right](results/unstated/README.md) | How often a model fixes the rule, and how often it changes one that was fine. |
| [Search quality](results/search/README.md) | How often the right rule is found, with and without embeddings. |

## Project

- [Changelog](../CHANGELOG.md)
- [Contributing](../CONTRIBUTING.md), including the rules a change must keep
- [Security policy](../SECURITY.md)
- [Examples](../examples/): small programs you can run, in Python, TypeScript, Rust and curl

## Roadmap

- The behavioural benchmark on self-hosted open models, and on longer sessions where the history is
  really compacted.
- Turning the fixes a skill has collected into training data for an adapter, so that lasting ones
  can move from memory into the model.
- Vector search inside Postgres, and ready-made client packages for npm and crates.io.
- Signed corrections from people.

Ideas, and results on other models, are welcome in
[issues](https://github.com/inboxpraveen/relock/issues).
