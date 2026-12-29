"""Unit tests for IntentGate and RegexIntentExtractor — no DB, no model."""

from __future__ import annotations

import pytest

from gateway.domain.models import ExtractedIntent, IntentCandidate
from gateway.services.intent_extractor import RegexIntentExtractor
from gateway.services.intent_gate import IntentGate, _answer_echoes_param
from tests.conftest import FakeVerifier

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _gate(verifier: FakeVerifier | None = None, *, verifier_score: float = 0.0) -> IntentGate:
    return IntentGate(
        verifier or FakeVerifier(score=verifier_score),
        margin_min=0.05,
        staleness_max_seconds=3600.0,
        verify_pass_threshold=0.80,
    )


def _intent(parameters: list[str], canonical: str = "incoming intent") -> ExtractedIntent:
    """The incoming request. By default no candidate shares its canonical form (a fuzzy match)."""
    return ExtractedIntent(canonical=canonical, parameters=parameters)


def _candidate(
    response: str = "Generic answer.",
    parameters: list[str] | None = None,
    similarity: float = 0.97,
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


# ---------------------------------------------------------------------------
# IntentGate: cheap-signal refusals (no model call, confidence None)
# ---------------------------------------------------------------------------


async def test_empty_candidates_refuses() -> None:
    verdict = await _gate().evaluate("question?", _intent([]), [])
    assert verdict.serve is False
    assert verdict.confidence is None


async def test_stale_entry_refuses() -> None:
    old = _candidate(age_seconds=9999.0)  # well over 3600s staleness_max
    verdict = await _gate().evaluate("question?", _intent([]), [old])
    assert verdict.serve is False
    assert verdict.confidence is None


async def test_low_margin_refuses() -> None:
    # top1 = 0.97, top2 = 0.93 → margin = 0.04 < margin_min 0.05
    top1 = _candidate(similarity=0.97)
    top2 = _candidate(similarity=0.93)
    verdict = await _gate().evaluate("question?", _intent([]), [top1, top2])
    assert verdict.serve is False
    assert verdict.confidence is None


# ---------------------------------------------------------------------------
# IntentGate: cheap-signal serves (no model call, confidence None)
# ---------------------------------------------------------------------------


_ORDER = "where is order {id}?"


async def test_value_independent_answer_serves_without_verifier() -> None:
    # Paramless cached answer → reusable across any value; serves on cheap signals alone.
    v = FakeVerifier(score=0.95)
    top1 = _candidate(response="Return within 30 days.", parameters=[], similarity=0.99)
    top2 = _candidate(similarity=0.80)
    verdict = await _gate(v).evaluate(
        "How do I return an item?", _intent(["anything"]), [top1, top2]
    )
    assert verdict.serve is True
    assert verdict.confidence is None
    assert v.calls == 0  # the model is never consulted for a value-independent answer


async def test_same_value_serves_without_verifier() -> None:
    # Cached parameters == incoming parameters → the answer was generated for this exact input.
    v = FakeVerifier(score=0.0)
    top1 = _candidate(
        response="Order status: shipped.", parameters=["1111"], canonical_prompt=_ORDER
    )
    top2 = _candidate(similarity=0.80)
    verdict = await _gate(v).evaluate(
        "Where is order 1111?", _intent(["1111"], _ORDER), [top1, top2]
    )
    assert verdict.serve is True
    assert verdict.confidence is None
    assert v.calls == 0


async def test_same_value_serves_ignoring_case_and_whitespace() -> None:
    # Parameter comparison is normalised (set, lowercased, stripped) — D32.
    v = FakeVerifier(score=0.0)
    top1 = _candidate(response="Delivered.", parameters=["ORD-500"], canonical_prompt=_ORDER)
    top2 = _candidate(similarity=0.80)
    verdict = await _gate(v).evaluate(
        "status of ord-500?", _intent([" ord-500 "], _ORDER), [top1, top2]
    )
    assert verdict.serve is True
    assert v.calls == 0


# ---------------------------------------------------------------------------
# IntentGate: value changed
# ---------------------------------------------------------------------------


async def test_value_mismatch_echoing_answer_reject_fast() -> None:
    # Answer echoes the old value → provably bound → reject-fast, model NOT consulted even though
    # the (irrelevant) verifier would have passed.
    v = FakeVerifier(score=0.95)
    candidate = _candidate(
        response="Order 1111 ships Thursday.", parameters=["1111"], similarity=0.97
    )
    top2 = _candidate(similarity=0.80)
    verdict = await _gate(v).evaluate("Where is order 2222?", _intent(["2222"]), [candidate, top2])
    assert verdict.serve is False
    assert verdict.confidence is None
    assert v.calls == 0


async def test_value_mismatch_nonechoing_answer_serves_on_high_verify() -> None:
    # Possible transform (answer shares no letters with the value) → Verifier; high → serve.
    v = FakeVerifier(score=0.95)
    candidate = _candidate(response="Hola.", parameters=["hello"], similarity=0.97)
    top2 = _candidate(similarity=0.80)
    verdict = await _gate(v).evaluate(
        "Translate 'goodbye' to Spanish.", _intent(["goodbye"]), [candidate, top2]
    )
    assert verdict.serve is True
    assert verdict.confidence == 0.95  # the Verifier's score, recorded verbatim (D34)
    assert verdict.candidate is candidate
    assert v.calls == 1


async def test_value_mismatch_nonechoing_answer_refuses_on_low_verify() -> None:
    # The F5 hole, now closed: transform answer + changed value → Verifier; low → refuse.
    v = FakeVerifier(score=0.10)
    candidate = _candidate(response="Hola.", parameters=["hello"], similarity=0.97)
    top2 = _candidate(similarity=0.80)
    verdict = await _gate(v).evaluate(
        "Translate 'goodbye' to Spanish.", _intent(["goodbye"]), [candidate, top2]
    )
    assert verdict.serve is False
    assert verdict.confidence == 0.10  # score recorded even on refuse
    assert verdict.candidate is None
    assert v.calls == 1


# ---------------------------------------------------------------------------
# IntentGate: several stored rows of the same intent (F8, F11, D57)
# ---------------------------------------------------------------------------

_SPANISH = "translate {str} to spanish"
_FRENCH = "translate {str} to french"


async def test_sibling_rows_serve_the_one_for_the_incoming_value() -> None:
    # The F8 bug: "goodbye" stored after "hello" ties with it (margin 0), yet "hello" is answered.
    v = FakeVerifier(score=0.95)
    goodbye = _candidate("Adiós.", ["goodbye"], similarity=1.0, canonical_prompt=_SPANISH)
    hello = _candidate("Hola.", ["hello"], similarity=1.0, canonical_prompt=_SPANISH)
    verdict = await _gate(v).evaluate(
        "Translate 'hello' to Spanish", _intent(["hello"], _SPANISH), [goodbye, hello]
    )
    assert verdict.serve is True
    assert verdict.candidate is hello
    assert v.calls == 0


async def test_sibling_rows_without_the_incoming_value_ask_the_verifier() -> None:
    # Skipping the margin is not permission to serve: a new value still has to pass the Verifier.
    v = FakeVerifier(score=0.10)
    goodbye = _candidate("Adiós.", ["goodbye"], similarity=1.0, canonical_prompt=_SPANISH)
    hello = _candidate("Hola.", ["hello"], similarity=1.0, canonical_prompt=_SPANISH)
    verdict = await _gate(v).evaluate(
        "Translate 'cat' to Spanish", _intent(["cat"], _SPANISH), [goodbye, hello]
    )
    assert verdict.serve is False
    assert v.calls == 1


async def test_same_value_of_another_intent_is_not_preferred() -> None:
    # "hello" is stored, but for French. Preferring any equal value would serve "Bonjour."
    v = FakeVerifier(score=0.0)
    goodbye = _candidate("Adiós.", ["goodbye"], similarity=1.0, canonical_prompt=_SPANISH)
    french = _candidate("Bonjour.", ["hello"], similarity=0.95, canonical_prompt=_FRENCH)
    verdict = await _gate(v).evaluate(
        "Translate 'hello' to Spanish", _intent(["hello"], _SPANISH), [goodbye, french]
    )
    assert verdict.serve is False


async def test_stale_sibling_refuses() -> None:
    old = _candidate("Hola.", ["hello"], age_seconds=9999.0, canonical_prompt=_SPANISH)
    verdict = await _gate().evaluate(
        "Translate 'hello' to Spanish", _intent(["hello"], _SPANISH), [old]
    )
    assert verdict.serve is False


async def test_swapped_values_are_not_the_same_value() -> None:
    # F11: "7 minus 8" and "8 minus 7" hold the same numbers but have different answers.
    v = FakeVerifier(score=0.0)
    canonical = "what is {n} minus {n}?"
    stored = _candidate("-1.", ["7", "8"], similarity=1.0, canonical_prompt=canonical)
    verdict = await _gate(v).evaluate(
        "What is 8 minus 7?", _intent(["8", "7"], canonical), [stored]
    )
    assert verdict.serve is False
    assert v.calls == 1


async def test_same_value_in_other_wording_asks_the_verifier_and_refuses() -> None:
    # F12: close enough to match, and "hello" is the same, but the question is a different one.
    v = FakeVerifier(score=0.10)
    spanish = _candidate("Hola.", ["hello"], similarity=0.91, canonical_prompt=_SPANISH)
    verdict = await _gate(v).evaluate(
        "Translate 'hello' to French", _intent(["hello"], _FRENCH), [spanish]
    )
    assert verdict.serve is False
    assert verdict.confidence == 0.10
    assert v.calls == 1


async def test_same_value_rewording_serves_on_high_verify_despite_an_echo() -> None:
    # The echoed value is also the incoming one, so it must not trigger the reject-fast.
    v = FakeVerifier(score=0.95)
    stored = _candidate("'Hello' is 'Hola'.", ["hello"], similarity=0.96, canonical_prompt=_SPANISH)
    verdict = await _gate(v).evaluate(
        "Translate 'hello' into Spanish",
        _intent(["hello"], "translate {str} into spanish"),
        [stored],
    )
    assert verdict.serve is True
    assert verdict.confidence == 0.95
    assert v.calls == 1


# ---------------------------------------------------------------------------
# _answer_echoes_param helper (reject-fast signal only)
# ---------------------------------------------------------------------------


def test_answer_echoes_param_true_when_param_in_response() -> None:
    c = _candidate(response="Order 1111 ships Thursday.", parameters=["1111"])
    assert _answer_echoes_param(c) is True


def test_answer_echoes_param_false_when_param_not_in_response() -> None:
    c = _candidate(response="Return within 30 days.", parameters=["1111"])
    assert _answer_echoes_param(c) is False


def test_answer_echoes_param_false_with_no_parameters() -> None:
    c = _candidate(response="Some generic answer.", parameters=[])
    assert _answer_echoes_param(c) is False


# ---------------------------------------------------------------------------
# RegexIntentExtractor
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("prompt", "expected_canonical_substr", "expected_params_non_empty"),
    [
        ("Where is order 1234?", "{ID}", True),
        ("Where is order #999?", "{n}", True),  # # not a word char → \b#\d+ doesn't match; 999→{N}
        ("Contact us at bob@example.com", "{EMAIL}", True),
        ("Check out https://example.com/docs", "{URL}", True),
        ("Meeting on 2024-01-15", "{DATE}", True),
        ("What is the return policy?", "return policy", False),  # no parameters
    ],
)
def test_extractor_strips_parameters(
    prompt: str, expected_canonical_substr: str, expected_params_non_empty: bool
) -> None:
    extractor = RegexIntentExtractor()
    result = extractor.extract(prompt)
    assert expected_canonical_substr.lower() in result.canonical.lower()
    if expected_params_non_empty:
        assert result.parameters  # non-empty
    else:
        assert not result.parameters


def test_extractor_normalizes_whitespace() -> None:
    extractor = RegexIntentExtractor()
    result = extractor.extract("  what   is   Python  ")
    assert result.canonical == "what is python"


def test_extractor_returns_extracted_intent_type() -> None:
    from gateway.domain.models import ExtractedIntent

    extractor = RegexIntentExtractor()
    result = extractor.extract("order 123 status?")
    assert isinstance(result, ExtractedIntent)
