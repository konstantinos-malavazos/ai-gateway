# ai-gateway

A gateway that sits between an app and an LLM, reuses earlier answers to save model calls, and
**knows when reusing an answer would be wrong**.

Python 3.13 · FastAPI · PostgreSQL 18 + pgvector · local ONNX embeddings (fastembed) · async
throughout · `mypy --strict`. A learning and portfolio project, built with Claude Code.

## The problem

A semantic cache reuses an answer when two prompts look similar. Similar is not the same as correct.
These are real scores from the embedding model used here (`bge-small-en-v1.5`):

| Already answered | New prompt | Whole prompt | Values removed | Reuse? |
|---|---|---|---|---|
| "Return policy for order #1111?" | "Return policy for order #2222?" | 0.91 | 1.00 | **Yes**, same policy |
| "What is the balance on account ACC-9001?" | "... account ACC-9002?" | 0.96 | 1.00 | **No**, wrong account |
| "Translate 'hello' to Spanish." | "Translate 'goodbye' to Spanish." | 0.86 | 1.00 | **No**, wrong word |

The pair that is safe to reuse scores *lower* than the account pair, which is not. So no threshold
gets both right. Removing the values finds more matches, but then every row looks identical, and
something else has to decide. That something is the gate.

## What it does

**1. Three cache tiers, first hit wins.**

| Tier | Matches on | Example |
|---|---|---|
| Exact | hash of the prompt (case and spacing ignored) | "what is your RETURN policy?" |
| Semantic | cosine similarity of the whole prompt, at least 0.95 | a close rewording |
| Intent | similarity after removing the values: `translate {str} to spanish` | "Translate 'hello' to Spanish" asked again |

**2. A gate on the intent tier.** Finding a match is not permission to serve it. If the value
changed ("hello" → "goodbye"), the gate refuses when the old answer repeats the old value, and
otherwise asks a small model whether the old answer fits the new question. If the value is the same
but the wording is not ("to Spanish" → "to French"), it asks that model too.

**3. Actions are never cached.** If the model replies with a **tool call**, such as
`cancel_order(1111)`, the gateway passes it on and stores nothing. It looks at the model's reply,
not at words like "cancel" in the prompt.

**4. Conversations skip the cache.** "Is it refundable?" means one thing after a question about
boots and another after a question about a lamp, so a request with earlier turns always goes to the
model.

## The result

`uv run python -m evals.run_eval` tests the gate on 14 hand-labelled cases: 8 where reuse would be
wrong and 6 where it would be right. The second row is a separate run through the whole gateway with
the real models and database (2026-12-29):

| | Wrong answers served (of 8) | Good reuses served (of 6) |
|---|---|---|
| Gate logic, with scripted judge scores | **0** | 6 |
| Whole gateway, real `bge-small` and `gemma3:1b` | **0** | 0 |
| No gate: serve any intent match at 0.97 or above | 8 | 2 |

So the gate does its main job, never serving a wrong answer in this set. The cost is that today it is
**too careful**: 4 of the good reuses score below the 0.90 match threshold, and the small judge model
refuses the other 2. What the cache does serve is repeats, close rewordings, and the same question
with the same value. The eval also has 5 cases that check *which* stored
answer is served. Details are in [`FAILURES.md`](FAILURES.md) F5 and F10.

## Try it

You need **Docker** and **uv** (uv installs Python for you).

```bash
docker compose up -d --wait db    # Postgres 18 + pgvector
uv sync                           # Python 3.13 + locked dependencies
uv run pytest                     # tests
uv run python -m evals.run_eval   # the gate-logic row above, no model needed
```

To chat with it you also need [Ollama](https://ollama.com/download), which runs the models locally
for free. [`SETUP.md`](SETUP.md) has the commands, and [`DEMO.md`](DEMO.md) is a short walkthrough
with the expected output.

## How it fits together

```
console chat ──► eshop app ──────► ai-gateway ─────────► Ollama
                 orders            exact → semantic       llama3.2:3b  answers, picks tools
                 tool menu           → intent + gate      gemma3:1b    the gate's judge
                 FAQ text            → model
                 runs the tool     Postgres + pgvector
```

- **The gateway** (`src/gateway/`) knows nothing about shops. It never runs a tool.
- **The eshop** (`src/eshop/`) is a small demo app. It owns the orders, the tool menu and the FAQ,
  and it runs the tool the model picked.

An action, step by step:

```
"cancel order 1111"
  eshop   → gateway   prompt + tool menu + FAQ + earlier turns
  gateway → model     replies with a tool call: cancel_order(1111)
  gateway → eshop     passes the tool call on, stores nothing
  eshop               cancels the order: "Done — order 1111 cancelled."
```

The code is ports-and-adapters: eight small `Protocol`s in
[`domain/ports.py`](src/gateway/domain/ports.py) mark what can be swapped (embeddings, stores, model
backend, judge and so on), and [`main.py`](src/gateway/main.py) wires the real ones together. Moving
from Ollama to another OpenAI-compatible provider is a URL, model and key change.

## Known limits

- **The eshop only benefits from the cache on its first message.** It sends its history with every
  later message, and those skip the cache (D56). Call the gateway directly to see the cache work.
- **The intent tier rarely reuses an answer across different values.** The judge model is too strict
  (see the result above).
- **The semantic tier can confuse long questions that differ by one word.** "How do I enable dark mode in
  the settings page of the mobile app?", then the same with "disable", returns the "enable" answer:
  that tier checks similarity only. See [`FAILURES.md`](FAILURES.md) F13.
- **Rewording a question that contains a value goes to the model.** The judge is asked, and today's
  small one refuses good rewordings too ([`FAILURES.md`](FAILURES.md) F12).
- **The cache key is the prompt only, not the `context` text.** Changing the FAQ does not clear old
  answers.
- **One backend model.** The classifier and router are wired in but always pick the same one (D18).
- **One tool call per reply** (D48), **no streaming**, and **no separation between customers**: every
  caller shares one cache.

## What's next

- A judge that spots standalone questions inside a conversation, so they can use the cache again.
- The eshop finding its FAQ text by search (RAG) instead of a fixed string (D51).

## Where to read more

| File | What's in it |
|---|---|
| [`DEMO.md`](DEMO.md) | A short walkthrough you can record |
| [`SETUP.md`](SETUP.md) | Full setup, including Windows |
| [`DECISIONS.md`](DECISIONS.md) | 56 numbered decisions: why, and what each costs to reverse |
| [`FAILURES.md`](FAILURES.md) | What went wrong, including when the AI tooling got it wrong |
| [`GLOSSARY.md`](GLOSSARY.md) | The vocabulary |
| [`PROGRESS.md`](PROGRESS.md) | Milestones and current state |
