# When the error never says what is right

A tool often rejects a call without saying what would have worked: `Invalid integer: 12.50`, `405 Method Not
Allowed`. If you give relock a model (`LLMRewriter`), it reads such errors and decides what to do with the rule.
Two things can go wrong. It can miss that a rule is out of date, or it can "repair" a rule that was right, because the
agent had only mistyped an id.

We measured both with 72 cases: a short procedure and the errors its tool raised in two tasks, worded the way Postgres,
git, npm, kubectl, Stripe and other real services word them. They were written by a separate AI agent that didn't know
the prompt. In 28 cases one rule is out of date, in 8 the tool needs something no rule mentions, and in 36 the
procedure is right and the agent slipped. No error states the fix.

## Results

Up to version 0.5 relock asked the model to repair the rule. Since 0.6 it first asks what is to blame: the rule, a
missing step, or the one call. Each case ran once per model, with reasoning switched off.

<!-- held_out -->
| model | the model is asked | wrong rule (28): fixed | left as it was | changed, not fixed | missing rule (8): added | not added | good rule (36): untouched | clause added | good clause changed |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `qwen/qwen3.8-flash` | repair it (0.5) | 28 | 0 | 0 | 5 | 3 | 0 | 5 | 31 |
| `qwen/qwen3.8-flash` | what is to blame? (0.6) | 27 | 0 | 1 | 8 | 0 | 28 | 5 | 3 |
| `openai/gpt-6-luna` | repair it (0.5) | 26 | 0 | 2 | 6 | 2 | 12 | 2 | 22 |
| `openai/gpt-6-luna` | what is to blame? (0.6) | 25 | 1 | 2 | 8 | 0 | 32 | 4 | 0 |
| `deepseek/deepseek-v4.1-flash` | repair it (0.5) | 28 | 0 | 0 | 7 | 1 | 0 | 5 | 31 |
| `deepseek/deepseek-v4.1-flash` | what is to blame? (0.6) | 28 | 0 | 0 | 8 | 0 | 22 | 13 | 1 |
| `thinkingmachines/inkling-2-mini` | repair it (0.5) | 27 | 0 | 1 | 6 | 2 | 1 | 3 | 32 |
| `thinkingmachines/inkling-2-mini` | what is to blame? (0.6) | 27 | 0 | 1 | 8 | 0 | 18 | 9 | 9 |
<!-- /held_out -->

- **Rules that are out of date get fixed**, in 25 to 28 of 28 cases.
- **Rules that are right are mostly left alone.** Asked for a repair, the models gave one for nearly every slip.
- **It isn't perfect.** The four models still touched 4 to 18 of the 36 good procedures. Most of those edits add a
  line of general advice ("set the end time later than the start time"). Some change a good rule.

### What this means if you come from 0.5

In 0.5 the model was asked only when a task **ended** on the failure. If the agent noticed the error and got the call
right in the same task, which good agents usually do, the success cancelled the failure and nothing was learned: none
of the 28 outdated rules was fixed, and none of the 36 good ones was touched.

0.6 learns from those tasks too. So it fixes rules that 0.5 never would, and it can also make a needless edit where
0.5 did nothing. If you would rather decide yourself, turn on review (below).

## What to do with this

- If your tools can say what is right, let them: `ToolError("...", correction="Pass the amount in cents.")`. Then
  nothing has to be guessed, and no model is needed.
- If they can't, use a model you trust for the job. It is called only when a rule keeps failing, so a strong one costs
  little.
- For rules that matter, turn on review: `WritePolicy(require_review=True)` holds each fix until a person approves it.
- Every version is kept, so `relock rollback` undoes a bad edit.

## What this does not show

72 written cases are a small sample, one run per model, and scored by matching words: a fix counts if the new clause
contains an accepted term and nothing else changed. A different but correct wording can count as wrong. These numbers
are separate from the [11,520-call study](../models/README.md), where the correction was always stated.

The prompt was tuned on 30 other cases, which are in the same file and give these results:

<!-- tuning -->
| model | the model is asked | wrong rule (15): fixed | left as it was | changed, not fixed | missing rule (0): added | not added | good rule (15): untouched | clause added | good clause changed |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `qwen/qwen3.8-flash` | repair it (0.5) | 15 | 0 | 0 | 0 | 0 | 1 | 6 | 8 |
| `qwen/qwen3.8-flash` | what is to blame? (0.6) | 15 | 0 | 0 | 0 | 0 | 13 | 2 | 0 |
| `openai/gpt-6-luna` | repair it (0.5) | 13 | 0 | 2 | 0 | 0 | 5 | 5 | 5 |
| `openai/gpt-6-luna` | what is to blame? (0.6) | 13 | 1 | 1 | 0 | 0 | 15 | 0 | 0 |
| `deepseek/deepseek-v4.1-flash` | repair it (0.5) | 15 | 0 | 0 | 0 | 0 | 1 | 8 | 6 |
| `deepseek/deepseek-v4.1-flash` | what is to blame? (0.6) | 15 | 0 | 0 | 0 | 0 | 7 | 8 | 0 |
| `thinkingmachines/inkling-2-mini` | repair it (0.5) | 15 | 0 | 0 | 0 | 0 | 0 | 5 | 10 |
| `thinkingmachines/inkling-2-mini` | what is to blame? (0.6) | 15 | 0 | 0 | 0 | 0 | 8 | 7 | 0 |
<!-- /tuning -->

## Reproduce

```bash
python scripts/unstated_fixes.py --llm-model openai/gpt-6-luna --llm-model deepseek/deepseek-v4.1-flash
```

It needs an API key for an OpenAI-compatible endpoint (`--base-url`, OpenRouter by default). `--show` prints each
miss. The cases are in [cases.json](cases.json).
