"""Unit tests for RequestPipeline against the in-memory fakes — no DB, no model.

Covers all three tiers (exact, semantic, intent) plus the live path and admission routing.
"""

from __future__ import annotations

from gateway.domain.models import (
    CacheTier,
    CompletionRequest,
    Complexity,
    IntentCandidate,
    Message,
    ServedCompletion,
    ToolCall,
)
from gateway.domain.ports import IntentExtractor
from gateway.services.cache_service import CacheService
from gateway.services.classifier import HeuristicClassifier
from gateway.services.intent_extractor import RegexIntentExtractor
from gateway.services.intent_gate import IntentGate
from gateway.services.pipeline import RequestPipeline
from gateway.services.router import CostAwareRouter
from tests.conftest import (
    FakeCacheRepository,
    FakeEmbeddingProvider,
    FakeIntentExtractor,
    FakeIntentRepository,
    FakeModelBackend,
    FakeVerifier,
)


def _make_pipeline(
    embeddings: FakeEmbeddingProvider,
    repository: FakeCacheRepository,
    backend: FakeModelBackend,
    *,
    extractor: IntentExtractor | None = None,
    intent_repo: FakeIntentRepository | None = None,
    verifier: FakeVerifier | None = None,
    verifier_score: float = 0.0,
    sem_similarity: float = 0.0,
) -> RequestPipeline:
    cache = CacheService(embeddings, repository, threshold=0.95)
    classifier = HeuristicClassifier()
    router = CostAwareRouter({c: backend for c in Complexity})
    verifier = verifier or FakeVerifier(score=verifier_score)
    gate = IntentGate(
        verifier,
        margin_min=0.05,
        staleness_max_seconds=86400.0,
        verify_pass_threshold=0.80,
    )
    return RequestPipeline(
        cache,
        classifier,
        router,
        embeddings,
        extractor or FakeIntentExtractor(),
        intent_repo or FakeIntentRepository(),
        gate,
        intent_match_threshold=0.90,
    )


# ---------------------------------------------------------------------------
# Exact tier
# ---------------------------------------------------------------------------


async def test_exact_hit_serves_without_embedding() -> None:
    """Exact tier: a stored entry matching the hash returns without computing an embedding."""
    embeddings = FakeEmbeddingProvider()
    repository = FakeCacheRepository(similarity=0.0)  # no semantic hits
    backend = FakeModelBackend()
    pipeline = _make_pipeline(embeddings, repository, backend)
    cache = CacheService(embeddings, repository, threshold=0.95)

    await cache.store("What is Python?", "A programming language.", "fake")
    embeddings.calls = 0  # reset after the store's embed call

    result = await pipeline.process(CompletionRequest(prompt="What is Python?"))

    assert isinstance(result, ServedCompletion)
    assert result.cached is True
    assert result.tier == CacheTier.EXACT
    assert result.similarity == 1.0
    assert result.text == "A programming language."
    assert embeddings.calls == 0  # no embedding for exact lookup
    assert backend.calls == 0


# ---------------------------------------------------------------------------
# Semantic tier
# ---------------------------------------------------------------------------


async def test_semantic_hit_does_not_call_backend() -> None:
    embeddings = FakeEmbeddingProvider()
    repository = FakeCacheRepository(similarity=0.99)
    backend = FakeModelBackend()
    pipeline = _make_pipeline(embeddings, repository, backend, sem_similarity=0.99)
    cache = CacheService(embeddings, repository, threshold=0.95)

    await cache.store("What is Python?", "A programming language.", "fake")
    embeddings.calls = 0

    result = await pipeline.process(CompletionRequest(prompt="What is Python paraphrase?"))

    assert isinstance(result, ServedCompletion)
    assert result.cached is True
    assert result.tier == CacheTier.SEMANTIC
    assert result.similarity is not None
    assert backend.calls == 0


# ---------------------------------------------------------------------------
# Intent tier
# ---------------------------------------------------------------------------


def _make_candidate(
    response: str = "Generic return policy: 30 days.",
    parameters: list[str] | None = None,
    similarity: float = 0.95,
    age_seconds: float = 100.0,
    canonical_prompt: str = "stored intent",
) -> IntentCandidate:
    return IntentCandidate(
        canonical_prompt=canonical_prompt,
        response=response,
        model_used="fake",
        similarity=similarity,
        age_seconds=age_seconds,
        parameters=parameters or [],
    )


async def test_intent_serve_sets_tier_and_confidence() -> None:
    """A paramless cached answer clears the gate on cheap signals → tier=INTENT, confidence None."""
    embeddings = FakeEmbeddingProvider()
    repository = FakeCacheRepository(similarity=0.0)  # no semantic hit
    backend = FakeModelBackend()

    candidate = _make_candidate(
        response="Generic return policy: 30 days.",
        parameters=[],  # paramless answer → value-independent → serves without the model
        similarity=0.97,
        age_seconds=100.0,
    )
    # Two candidates so margin is computable: top1=0.97, top2=0.80 → margin=0.17 > 0.05
    candidate2 = _make_candidate(similarity=0.80)
    intent_repo = FakeIntentRepository(candidates=[candidate, candidate2])
    extractor = FakeIntentExtractor(canonical="How do I {ACTION} an order?", parameters=[])
    verifier = FakeVerifier(score=0.95)  # must NOT be consulted for a value-independent answer
    pipeline = _make_pipeline(
        embeddings,
        repository,
        backend,
        extractor=extractor,
        intent_repo=intent_repo,
        verifier=verifier,
    )

    result = await pipeline.process(CompletionRequest(prompt="How do I return an order?"))

    assert isinstance(result, ServedCompletion)
    assert result.cached is True
    assert result.tier == CacheTier.INTENT
    assert result.confidence is None  # served on cheap signals, not model-scored (D34)
    assert backend.calls == 0
    assert verifier.calls == 0


async def test_intent_transform_refuses_falls_through_to_live() -> None:
    """F5 regression: a transform-bound answer for a changed value is refused via the Verifier.

    Cached "Translate 'hello' to Spanish" → "Hola." (params=["hello"]); request the same intent for
    "goodbye". Value changed + answer does not echo "hello" → Verifier consulted; low score → refuse
    → LIVE. Confirms the incoming parameters thread through and the model is actually exercised.
    """
    embeddings = FakeEmbeddingProvider()
    repository = FakeCacheRepository(similarity=0.0)
    backend = FakeModelBackend()

    candidate = _make_candidate(response="Hola.", parameters=["hello"], similarity=0.98)
    candidate2 = _make_candidate(similarity=0.80)
    intent_repo = FakeIntentRepository(candidates=[candidate, candidate2])
    extractor = FakeIntentExtractor(canonical="translate {str} to spanish", parameters=["goodbye"])
    verifier = FakeVerifier(score=0.1)  # the model catches the transform mismatch
    pipeline = _make_pipeline(
        embeddings,
        repository,
        backend,
        extractor=extractor,
        intent_repo=intent_repo,
        verifier=verifier,
    )

    result = await pipeline.process(CompletionRequest(prompt="Translate 'goodbye' to Spanish."))

    assert result.tier == CacheTier.LIVE
    assert result.cached is False
    assert backend.calls == 1
    assert verifier.calls == 1  # the showpiece model-gate was genuinely consulted


async def test_intent_value_mismatch_serves_with_verifier_score() -> None:
    """The showpiece serve: a value-independent-but-parameterised answer the Verifier rescues.

    Cached "Return policy for order #1111" → "All orders can be returned within 30 days."
    (params=["1111"]); request order #2222. Value changed + answer does not echo "1111" → Verifier
    consulted; high score → serve. Proves the score flows Verifier → GateVerdict → ServedCompletion.
    """
    embeddings = FakeEmbeddingProvider()
    repository = FakeCacheRepository(similarity=0.0)
    backend = FakeModelBackend()

    candidate = _make_candidate(
        response="All orders can be returned within 30 days.",
        parameters=["1111"],
        similarity=0.98,
    )
    candidate2 = _make_candidate(similarity=0.80)
    intent_repo = FakeIntentRepository(candidates=[candidate, candidate2])
    extractor = FakeIntentExtractor(canonical="return policy for order {id}", parameters=["2222"])
    verifier = FakeVerifier(score=0.9)
    pipeline = _make_pipeline(
        embeddings,
        repository,
        backend,
        extractor=extractor,
        intent_repo=intent_repo,
        verifier=verifier,
    )

    result = await pipeline.process(
        CompletionRequest(prompt="What is the return policy for order #2222?")
    )

    assert result.tier == CacheTier.INTENT
    assert result.confidence == 0.9  # exact: the Verifier's score, untouched (D34)
    assert backend.calls == 0
    assert verifier.calls == 1


async def test_intent_repeat_is_served_after_another_value_was_stored() -> None:
    """F8 regression: hello, goodbye, then hello again is served from the intent tier.

    Uses the real extractor, so the canonical form it produces is what the gate compares.
    """
    backend = FakeModelBackend()
    canonical = "translate {str} to spanish"
    goodbye = _make_candidate("Adiós.", ["goodbye"], similarity=1.0, canonical_prompt=canonical)
    hello = _make_candidate("Hola.", ["hello"], similarity=1.0, canonical_prompt=canonical)
    pipeline = _make_pipeline(
        FakeEmbeddingProvider(),
        FakeCacheRepository(similarity=0.0),
        backend,
        extractor=RegexIntentExtractor(),
        intent_repo=FakeIntentRepository(candidates=[goodbye, hello]),
    )

    result = await pipeline.process(CompletionRequest(prompt="Translate 'hello' to Spanish"))

    assert result.tier == CacheTier.INTENT
    assert result.text == "Hola."
    assert backend.calls == 0


async def test_intent_bound_answer_falls_through_to_live() -> None:
    """A bound answer (response contains the stored parameter) is refused → LIVE path."""
    embeddings = FakeEmbeddingProvider()
    repository = FakeCacheRepository(similarity=0.0)
    backend = FakeModelBackend()

    # Answer contains the parameter "1111" — it is bound to that order
    candidate = _make_candidate(
        response="Order 1111 ships on Thursday.",
        parameters=["1111"],
        similarity=0.97,
        age_seconds=100.0,
    )
    candidate2 = _make_candidate(similarity=0.80)
    intent_repo = FakeIntentRepository(candidates=[candidate, candidate2])
    extractor = FakeIntentExtractor(canonical="Where is order {ID}?", parameters=["2222"])
    pipeline = _make_pipeline(
        embeddings, repository, backend, extractor=extractor, intent_repo=intent_repo
    )

    result = await pipeline.process(CompletionRequest(prompt="Where is order 2222?"))

    assert result.tier == CacheTier.LIVE
    assert result.cached is False
    assert backend.calls == 1


# ---------------------------------------------------------------------------
# Live path
# ---------------------------------------------------------------------------


async def test_cache_miss_calls_backend_once_and_stores() -> None:
    embeddings = FakeEmbeddingProvider()
    repository = FakeCacheRepository(similarity=0.0)
    backend = FakeModelBackend()
    pipeline = _make_pipeline(embeddings, repository, backend)

    result = await pipeline.process(CompletionRequest(prompt="Hello world"))

    assert isinstance(result, ServedCompletion)
    assert result.cached is False
    assert result.tier == CacheTier.LIVE
    assert backend.calls == 1
    assert len(repository.entries) == 1
    assert repository.entries[0].prompt == "Hello world"


async def test_miss_embeds_prompt_exactly_once() -> None:
    """lookup embeds the full prompt once; store reuses the miss's embedding — total == 1
    for the full-prompt embedding. The stripped embedding is an additional call."""
    embeddings = FakeEmbeddingProvider()
    repository = FakeCacheRepository(similarity=0.0)
    backend = FakeModelBackend()
    # Paramless extractor: stripped == prompt, so stripped embedding is 1 call
    pipeline = _make_pipeline(embeddings, repository, backend)

    await pipeline.process(CompletionRequest(prompt="embed me once"))

    # semantic lookup (1) + stripped embed for intent tier (1) = 2 total
    # The semantic store reuses the miss embedding, so no extra embed for the store.
    assert embeddings.calls == 2


# ---------------------------------------------------------------------------
# Admission routing (D28)
# ---------------------------------------------------------------------------


async def test_parameterized_prompt_goes_to_intent_store_not_semantic() -> None:
    """Parameterized prompt → intent store only; cache_entries stays empty."""
    embeddings = FakeEmbeddingProvider()
    repository = FakeCacheRepository(similarity=0.0)
    backend = FakeModelBackend()
    intent_repo = FakeIntentRepository()
    extractor = FakeIntentExtractor(canonical="Where is order {ID}?", parameters=["1234"])
    pipeline = _make_pipeline(
        embeddings, repository, backend, extractor=extractor, intent_repo=intent_repo
    )

    await pipeline.process(CompletionRequest(prompt="Where is order 1234?"))

    assert len(repository.entries) == 0  # semantic store untouched
    assert len(intent_repo.entries) == 1
    assert intent_repo.entries[0].parameters == ["1234"]


async def test_paramless_prompt_goes_to_semantic_store() -> None:
    """Paramless prompt → semantic store only; intent store stays empty."""
    embeddings = FakeEmbeddingProvider()
    repository = FakeCacheRepository(similarity=0.0)
    backend = FakeModelBackend()
    intent_repo = FakeIntentRepository()
    extractor = FakeIntentExtractor(canonical="What is Python?", parameters=[])
    pipeline = _make_pipeline(
        embeddings, repository, backend, extractor=extractor, intent_repo=intent_repo
    )

    await pipeline.process(CompletionRequest(prompt="What is Python?"))

    assert len(repository.entries) == 1
    assert len(intent_repo.entries) == 0


# ---------------------------------------------------------------------------
# Action seam (F6 / D45): a tool-call reply is never cached, so never re-served
# ---------------------------------------------------------------------------


async def test_tool_call_reply_is_never_cached_and_always_reruns() -> None:
    """A tool-call reply is an action: stored in neither tier, so it can never be re-served.

    The F6 proof — a cached value-free confirmation must never stand in for a live action.
    """
    embeddings = FakeEmbeddingProvider()
    repository = FakeCacheRepository(similarity=0.0)  # semantic miss → reach the live path
    intent_repo = FakeIntentRepository()  # intent miss too
    tool_call = ToolCall(name="cancel_order", arguments={"order_id": "1111"})
    backend = FakeModelBackend(tool_call=tool_call)
    pipeline = _make_pipeline(embeddings, repository, backend, intent_repo=intent_repo)

    result = await pipeline.process(CompletionRequest(prompt="Cancel order #1111"))

    # Cached in neither tier.
    assert len(repository.entries) == 0
    assert len(intent_repo.entries) == 0
    # Served live, carrying the structured action for the app to execute.
    assert isinstance(result, ServedCompletion)
    assert result.tool_call == tool_call
    assert result.cached is False
    assert result.tier == CacheTier.LIVE
    assert backend.calls == 1

    # A second identical action hits the backend again — never served from cache.
    await pipeline.process(CompletionRequest(prompt="Cancel order #1111"))
    assert backend.calls == 2


# ---------------------------------------------------------------------------
# History guard (D56): a request carrying history is cache-ineligible, both directions
# ---------------------------------------------------------------------------


def _sample_history() -> list[Message]:
    return [
        Message(role="user", content="show order 1111"),
        Message(role="assistant", content="It's shipped."),
    ]


async def test_history_request_bypasses_every_tier_but_backend_gets_full_context() -> None:
    """T3 policy-domination: history skips every cache tier — the embedder is never fed a thing,
    not the prompt and not the transcript — but the backend still receives the full request
    (prompt, history, context) unchanged, so a follow-up like "cancel it" can resolve against its
    history. Structural reading: deleting the D56 guard would route "cancel it" through the
    semantic tier, which calls ``embeddings.embed("cancel it")`` (never the transcript) — that
    would flip the ``embeddings.texts == []`` assertion red.
    """
    embeddings = FakeEmbeddingProvider()
    repository = FakeCacheRepository(similarity=0.0)
    backend = FakeModelBackend()
    pipeline = _make_pipeline(embeddings, repository, backend)

    history = _sample_history()
    request = CompletionRequest(prompt="cancel it", context="FAQ", history=history)

    result = await pipeline.process(request)

    assert isinstance(result, ServedCompletion)
    assert result.tier == CacheTier.LIVE
    assert result.cached is False
    assert backend.last_request is not None
    assert backend.last_request.prompt == "cancel it"
    assert backend.last_request.history == history
    assert backend.last_request.context == "FAQ"
    assert embeddings.texts == []  # the guard skips the embedder entirely (D56)


async def test_history_request_is_never_served_from_cache_on_identical_prompt() -> None:
    """T4 no-serve: seed the cache via a history-free request, then send the SAME prompt text
    but carrying history — it must be served LIVE, not from cache, because its meaning may
    differ ("is it refundable?" means something different depending on the prior turn)."""
    embeddings = FakeEmbeddingProvider()
    repository = FakeCacheRepository(similarity=0.99)  # would hit if a tier ran
    backend = FakeModelBackend()
    pipeline = _make_pipeline(embeddings, repository, backend, sem_similarity=0.99)
    cache = CacheService(embeddings, repository, threshold=0.95)
    await cache.store("is it refundable?", "Yes, within 30 days.", "fake")
    backend.calls = 0

    result = await pipeline.process(
        CompletionRequest(prompt="is it refundable?", history=_sample_history())
    )

    assert result.cached is False
    assert result.tier == CacheTier.LIVE
    assert backend.calls == 1


async def test_history_request_never_writes_to_either_store() -> None:
    """T5 no-store: a history-carrying request's text reply is written to neither tier; a
    history-free re-ask of the same prompt afterwards is still a miss — nothing leaked in."""
    embeddings = FakeEmbeddingProvider()
    repository = FakeCacheRepository(similarity=0.0)
    backend = FakeModelBackend()
    intent_repo = FakeIntentRepository()
    pipeline = _make_pipeline(embeddings, repository, backend, intent_repo=intent_repo)

    await pipeline.process(CompletionRequest(prompt="cancel it", history=_sample_history()))

    assert repository.entries == []
    assert intent_repo.entries == []

    # A history-free re-ask of the same prompt is still a miss (nothing leaked into either store).
    backend.calls = 0
    result = await pipeline.process(CompletionRequest(prompt="cancel it"))
    assert result.cached is False
    assert backend.calls == 1


async def test_history_request_with_tool_call_reply_threads_the_action_live() -> None:
    """A history request whose reply is a tool call still surfaces the structured action, served
    LIVE and cached in neither tier. Pins that the D56 guard threads ``tool_call`` through to the
    ``ServedCompletion`` (pipeline.py's ``tool_call=completion.tool_call``); ``embeddings.texts ==
    []`` keeps it guard-sensitive — deleting D56 would embed "cancel it" and flip it red."""
    embeddings = FakeEmbeddingProvider()
    repository = FakeCacheRepository(similarity=0.0)
    intent_repo = FakeIntentRepository()
    tool_call = ToolCall(name="cancel_order", arguments={"order_id": "1111"})
    backend = FakeModelBackend(tool_call=tool_call)
    pipeline = _make_pipeline(embeddings, repository, backend, intent_repo=intent_repo)

    result = await pipeline.process(
        CompletionRequest(prompt="cancel it", history=_sample_history())
    )

    assert result.tier == CacheTier.LIVE
    assert result.cached is False
    assert result.tool_call == tool_call  # the action threaded through the history branch
    assert repository.entries == []
    assert intent_repo.entries == []
    assert embeddings.texts == []  # the guard skipped the cache entirely (D56)


async def test_history_free_request_still_uses_tiers_and_stores() -> None:
    """T6 positive control: the guard is history-gated only — a plain (history-free) request
    still does lookups and stores exactly as before Slice 7. Confirms D56 didn't overreach."""
    embeddings = FakeEmbeddingProvider()
    repository = FakeCacheRepository(similarity=0.0)
    backend = FakeModelBackend()
    pipeline = _make_pipeline(embeddings, repository, backend)

    result = await pipeline.process(CompletionRequest(prompt="Hello world"))

    assert result.cached is False
    assert result.tier == CacheTier.LIVE
    assert backend.calls == 1
    assert len(repository.entries) == 1
