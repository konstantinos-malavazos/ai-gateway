# ai-gateway

A gateway that sits between an app and an LLM, reuses earlier answers to save model calls, and
**knows when reusing an answer would be wrong**.

Python 3.13 · FastAPI · PostgreSQL 18 + pgvector · local ONNX embeddings (fastembed) · async
throughout · `mypy --strict`. A learning and portfolio project, built with Claude Code.

## The problem

A normal semantic cache reuses an answer when two prompts look similar. Similar is not the same as
correct:

| Already answered | New prompt | Similar? | Reuse the answer? |
|---|---|---|---|
| "What is your return policy?" | "what is your RETURN policy?" | yes | **Yes**, same question |
| "Translate 'hello' to Spanish" → "Hola." | "Translate 'goodbye' to Spanish" | very | **No**, wrong translation |
| "cancel order 1111" → done | "cancel order 2222" | very | **Never**, nothing would be cancelled |

This gateway handles all three rows.

## What it does

**1. Three cache tiers, first hit wins.**

| Tier | Matches on | Example |
|---|---|---|
| Exact | hash of the prompt (case and spacing ignored) | "what is your RETURN policy?" |
| Semantic | cosine similarity of the whole prompt, at least 0.95 | a close rewording |
| Intent | similarity after removing the values: `translate {str} to spanish` | "Translate 'hello' to Spanish" asked again |

**2. A gate on the intent tier.** Finding a match is not permission to serve it. If the value
changed ("hello" → "goodbye"), the gate refuses when the old answer repeats the old value, and
otherwise asks a small model whether the old answer fits the new question.

**3. Actions are never cached.** If the model replies with a **tool call**, such as
`cancel_order(1111)`, the gateway passes it on and stores nothing. It looks at the model's reply,
not at words like "cancel" in the prompt.

**4. Conversations skip the cache.** "Is it refundable?" means one thing after a question about
boots and another after a question about a lamp, so a request with earlier turns always goes to the
model.

## The result

`uv run python -m evals.run_eval` runs 14 hand-labelled cases, 8 of which must not be reused:

| | Wrong answers served | Good reuses refused |
|---|---|---|
| Similarity only (serve at 0.97 or above) | **8** | 4 |
| This gateway's gate | **0** | 0 |

What this does and does not prove: the eval runs offline, so similarities and the small model's
scores are fixed by hand. It shows that the gate makes the right decision *given* a good judge.
With the real judge (`gemma3:1b`), a separate check covered the 6 cases that reach it: it refused
all 4 wrong reuses, but also refused both good ones. So it errs on the safe side: an extra model
call, not a wrong answer. Scores are in [`FAILURES.md`](FAILURES.md) F5.

## Try it

You need **Docker** and **uv** (uv installs Python for you).

```bash
docker compose up -d --wait db    # Postgres 18 + pgvector
uv sync                           # Python 3.13 + locked dependencies
uv run pytest                     # tests
uv run python -m evals.run_eval   # the table above, no model needed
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
- **The intent tier stops serving a question once two versions of it are stored.** After both
  "hello" and "goodbye" are stored, asking for "hello" again goes to the model. Safe, but a missed
  saving. Cause and fix are in [`FAILURES.md`](FAILURES.md) F8.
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
