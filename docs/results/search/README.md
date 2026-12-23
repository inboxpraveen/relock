# Search quality

Memory only helps if the right procedure is found. This page measures how often that happens, and what
you can do to make it happen more often.

**The short version**

- **Your agent searches for itself** (MCP, the toolkit, LangChain tools): you are set. The model words
  its own search, and relock now tells it how to. It also sees the titles of what else is in memory.
- **You search with the user's message as it is:** turn on [embeddings](../../configuration.md#search).
  Searching by words finds the right procedure for only about one in four such messages.
- **You search with a description of the job** ("refund an order"): words are enough.

## How it was measured

[queries.json](queries.json) holds 120 procedures in six languages (90 English) and three queries for
each. They were written by a model that was not told what would be tested or changed. Several
procedures are close neighbours on purpose, such as creating, voiding and exporting invoices.

- **close** names the job: "How should I word a git commit message?"
- **short** is what you would type in a search box: "commit wording"
- **task** is how people really ask: "I've staged the fix for the timezone bug in PAY-318, now commit it
  and write something decent for the log"

The numbers say how often the right procedure is among the first three, which is what a recall returns by
default.

## Searching by words

This is the default, and needs no model.

<!-- WORDS -->
| search by words | all queries | close: names the job | short: 1 to 3 words | task: a user's own words | English | Chinese, Japanese, Korean |
|---|---:|---:|---:|---:|---:|---:|
| relock 0.5 | 54% | 81% | 68% | 13% | 64% | 9% |
| now | 69% | 98% | 84% | 23% | 65% | 82% |
<!-- /WORDS -->

Version 0.6 matches the forms of a word (*refund*, *refunds*, *refunded*), splits names such as
`getOrders`, and can search languages written without spaces. English gained little. Chinese, Japanese
and Korean hardly worked before.

## Adding embeddings

Each cell shows *all queries / task queries*.

<!-- MEANING -->
| embedding model | embeddings only | relock 0.5 | now |
|---|---:|---:|---:|
| `google/gemini-embedding-001` | 99% / 98% | 82% / 52% | 99% / 98% |
| `openai/text-embedding-3-small` | 96% / 91% | 81% / 49% | 96% / 90% |
| `qwen/qwen3-embedding-8b` | 89% / 88% | 80% / 50% | 93% / 88% |
| `baai/bge-m3` | 84% / 60% | 80% / 48% | 86% / 62% |
| `intfloat/multilingual-e5-large` | 87% / 68% | 81% / 48% | 88% / 68% |
| `sentence-transformers/all-minilm-l6-v2` | 76% / 52% | 76% / 40% | 79% / 52% |
<!-- /MEANING -->

Version 0.5 combined the two searches by position in each list. That throws away much of what a good
embedding model knows, because a poor match by words counts as much as a good one. Version 0.6 adds up
the scores, and so is as good as the better of the two or close to it, with every model tried.

## Letting the agent search

The same task queries, but a model first turns the user's message into a search. The last column is the
share where the model's single choice from all 120 titles was right.

<!-- AGENT -->
| model | the user's words, searched as they are | the model's own query, 0.5 tool text | the model's own query, now | the model picks from the titles |
|---|---:|---:|---:|---:|
| `qwen/qwen3.8-flash` | 23% | 68% | 96% | 98% |
| `openai/gpt-6-luna` | 23% | 76% | 94% | 96% |
| `deepseek/deepseek-v4.1-flash` | 23% | 76% | 93% | 99% |
| `thinkingmachines/inkling-2-mini` | 23% | 56% | 86% | 95% |
<!-- /AGENT -->

What changed is one sentence: the tool now asks for the kind of job in general words, *and other words
for the same job*. An earlier wording gave an example, and small models copied it word for word whatever
the task was. The wording was chosen from three candidates on these same queries, so expect a little less
on yours.

## Limits

- One test set, written by a model. Your procedures and your users will differ; the script below runs on
  any file in the same format.
- 120 procedures is a small memory. The more similar ones you have, the harder the search.
- The numbers are about finding a procedure, not about following it. For that, see the
  [behavioural study](../models/README.md). It was run before search changed, and
  the benchmark keeps the word matching of that time, so its results can be reproduced.

## Reproduce

```bash
python scripts/search_quality.py --print              # by words: no network, no key
python scripts/search_quality.py --embed-model openai/text-embedding-3-small --llm-model openai/gpt-6-luna
```
