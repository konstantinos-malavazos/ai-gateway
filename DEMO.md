# Demo script

A recording of about three minutes. It shows one idea: **the gateway reuses an answer when that is
safe, and refuses when it is not.** The commands are for Windows PowerShell; a macOS/Linux version of
the helper is at the bottom.

## Before you record

Do the setup in [`SETUP.md`](SETUP.md) once, including the two `ollama pull` commands. Then open
three terminals in the repo folder.

**Terminal 1**, the gateway:

```powershell
docker compose up -d --wait db
uv run python -m gateway
```

**Terminal 2**, the eshop:

```powershell
uv run uvicorn eshop.app:app --port 8001
```

**Terminal 3** is the one you record. Paste this helper. It sends a prompt to the gateway and shows
the answer, where it came from and how long it took:

```powershell
function ask($prompt) {
  $body = @{ prompt = $prompt; context = "Answer in one short sentence. Returns: 30 days, unworn, tags on." } | ConvertTo-Json
  $t = Measure-Command { $script:r = Invoke-RestMethod http://localhost:8000/v1/chat -Method Post -ContentType "application/json" -Body $body }
  "{0}`n  -> from: {1}, {2:N0} ms" -f $r.response, $r.tier, $t.TotalMilliseconds
}
```

**Before every take**, empty the cache, and restart terminal 2 so the orders and the chat history
reset. Then ask one throwaway question, so that loading the model doesn't slow down your first
answer.

```powershell
docker compose exec db psql -U gateway -d gateway -c "TRUNCATE cache_entries, intent_entries"
ask "Say hi"
```

`from: live` means the model was called. Anything else came from the cache. The model's wording will
vary; the `from:` value is what matters.

## The recording

### 1. The problem (20 seconds)

> "LLM calls are slow and cost money, so people cache them by similarity. But 'cancel order 1111' and
> 'cancel order 2222' look almost the same, and reusing that answer would be a bug. My gateway knows
> the difference."

### 2. A repeated question comes from the cache (30 seconds)

```powershell
ask "What is your return policy?"       # from: live
ask "what is your RETURN policy?"       # from: exact
```

> "The first one called the model. The second didn't: same question, much faster."

### 3. A lookalike question is refused (50 seconds)

```powershell
ask "Translate 'hello' to Spanish"      # from: live
ask "Translate 'hello' to Spanish"      # from: intent
ask "Translate 'goodbye' to Spanish"    # from: live   <- the important one
```

> "The gateway removes the value and sees the same intent: translate something to Spanish. For
> 'hello' again, it reuses the answer. For 'goodbye' it finds the same match, sees that the value
> changed, and refuses to reuse 'Hola'. A cache that only checks similarity could get this wrong."

Keep this order. Asking for "hello" again after "goodbye" goes to the model, which is a known limit
(`FAILURES.md` F8).

### 4. An action always runs (40 seconds)

```powershell
uv run python -m eshop.cli
```

```
you > cancel order 1111
shop> Done — order 1111 cancelled.
you > quit
```

Then show that the order really changed:

```powershell
(Invoke-RestMethod http://localhost:8001/orders/1111).reply    # Order 1111 is cancelled.
```

> "The model answered with a tool call, not text. The gateway passes a tool call on and never stores
> it, and the shop does the cancelling. So this can never be answered from the cache."

If the small model answers with text instead of cancelling, restart terminal 2 and try again. It is a
3B model and sometimes misses (`FAILURES.md` F7).

### 5. The measurement (30 seconds)

```powershell
uv run python -m evals.run_eval
```

> "Fourteen hand-labelled cases. Similarity alone serves eight wrong answers. My gate serves none.
> This run uses scripted judge scores, so it tests the gate's logic, not the small model."

Say that last sentence. It is the first thing a careful interviewer will ask.

## Questions to expect

- **Why not just raise the similarity threshold?** "Translate 'hello'" and "Translate 'goodbye'" stay
  close however high you set it, while a real rewording can score lower. Similarity measures
  distance, not correctness. (D26)
- **How do you know something is an action?** By the model's reply: a tool call is an action, text is
  an answer. No list of verbs. (D43)
- **What is its weakest point?** The small judge model is too strict, so some safe reuses are
  missed. And requests with chat history skip the cache completely. Both cost a model call, never a
  wrong answer. (D35, D56)

## macOS / Linux helper

Needs `curl` and `jq`. All the other commands are the same, except the order check:
`curl -s localhost:8001/orders/1111`.

```bash
ask() {
  jq -n --arg p "$1" '{prompt: $p, context: "Answer in one short sentence. Returns: 30 days, unworn, tags on."}' |
    curl -s -w '\n%{time_total}' localhost:8000/v1/chat -H 'content-type: application/json' -d @- |
    jq -rs '"\(.[0].response)\n  -> from: \(.[0].tier), \(.[1] * 1000 | round) ms"'
}
```
