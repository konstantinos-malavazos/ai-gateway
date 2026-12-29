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
function ask($prompt, $context = "Answer in one short sentence.") {
  $body = @{ prompt = $prompt; context = $context } | ConvertTo-Json
  $t = Measure-Command { $script:r = Invoke-RestMethod http://localhost:8000/v1/chat -Method Post -ContentType "application/json" -Body $body }
  "{0}`n  -> from: {1}, {2:N0} ms" -f $r.response, $r.tier, $t.TotalMilliseconds
}

$policy = "You are a shop assistant. Our return policy: 30 days, unworn, tags on. Answer in one short sentence."
```

**Before every take**, empty the cache, and restart terminal 2 so the orders and the chat history
reset. Then ask one throwaway question, so that loading the model doesn't slow down your first
answer.

```powershell
docker compose exec db psql -U gateway -d gateway -c "TRUNCATE cache_entries, intent_entries"
ask "Say hi"
```

`from: live` means the model was called. Anything else came from the cache. The model's wording will
vary; the `from:` value is what matters. Accents, as in "Adiós", can look wrong in
Windows PowerShell 5.1; PowerShell 7 shows them correctly.

## The recording

### 1. The problem (20 seconds)

> "LLM calls are slow and cost money, so people reuse answers when two questions look similar. But
> 'Translate hello' and 'Translate goodbye' are the same kind of question with different answers, and
> 'cancel order 1111' must never be answered from memory. My gateway handles both."

### 2. A repeated question comes from the cache (30 seconds)

```powershell
ask "What is your return policy?" $policy       # from: live
ask "what is your RETURN policy?" $policy       # from: exact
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
> changed, and refuses to reuse 'Hola'. Matching alone would have said 'Hola'."

Asking for "hello" once more now comes from the intent tier again: both answers are stored, and the
gateway picks the one for "hello".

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

> "Fourteen hand-labelled cases. Serving every intent match gives eight wrong answers. My gate gives
> none. This run scripts the judge's scores, so it tests the gate's logic. With the real small model
> it still serves nothing wrong, but it also turns down the good reuses. That is what I'd improve next."

Say the last part yourself. It is the first thing a careful interviewer will ask, and knowing it is
better than being caught by it.

## Questions to expect

- **Why not just pick a better similarity threshold?** The return policy for order 1111 and for 2222 is
  the same answer, and those prompts score 0.91. The balances of two accounts are different answers,
  and those score 0.96. The wrong pair scores higher, so no threshold works. (D26, F10)
- **How do you know something is an action?** By the model's reply: a tool call is an action, text is
  an answer. No list of verbs. (D43)
- **What is its weakest point?** The small judge model is too strict, so safe reuses across
  different values are missed: 0 of 6 in the full run. And requests with chat history skip the cache completely. Both cost a model call, never a
  wrong answer. (D35, D56)

## macOS / Linux helper

Needs `curl` and `jq`. Write `"$policy"` with quotes. The other commands are the same, except the order check:
`curl -s localhost:8001/orders/1111`.

```bash
policy="You are a shop assistant. Our return policy: 30 days, unworn, tags on. Answer in one short sentence."
ask() {
  jq -n --arg p "$1" --arg c "${2:-Answer in one short sentence.}" '{prompt: $p, context: $c}' |
    curl -s -w '\n%{time_total}' localhost:8000/v1/chat -H 'content-type: application/json' -d @- |
    jq -rs '"\(.[0].response)\n  -> from: \(.[0].tier), \(.[1] * 1000 | round) ms"'
}
```
