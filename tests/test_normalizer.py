from src.ingest.normalizer import normalize_event
from src.ingest.schema import CallEvent


def event(text: str, confidence: float = 1.0) -> CallEvent:
    return CallEvent("id", 1, 0, "user", text, asr_confidence=confidence)


def test_collapses_spaced_initials_and_preserves_words() -> None:
    original = event("Please read o t p and p i n, then c v v.")
    normalized = normalize_event(original)
    assert normalized.collapsed_tokens_text == "please read otp and pin, then cvv."
    assert normalized.normalized_text == "please read o t p and p i n, then c v v."
    assert normalized.deobfuscated_applied


def test_converts_spoken_digit_and_cardinal_sequences() -> None:
    normalized = normalize_event(event("My code is zero oh five; total one hundred twenty three thousand four."))
    assert normalized.normalized_text == "my code is 005; total 123004."
    assert normalized.collapsed_tokens_text == normalized.normalized_text


def test_removes_isolated_fillers_and_collapses_whitespace() -> None:
    normalized = normalize_event(event("  Uh,  um I   think, er... yes ah!  "))
    assert normalized.normalized_text == "i think, yes"


def test_low_confidence_flag_can_use_custom_threshold() -> None:
    low = normalize_event(event("hello", 0.69))
    edge = normalize_event(event("hello", 0.70), confidence_threshold=0.70)
    assert low.low_confidence_asr
    assert not edge.low_confidence_asr


def test_does_not_mutate_original_call_event() -> None:
    original = event("UM O T P", 0.5)
    before = original.text
    normalized = normalize_event(original)
    assert original.text == before
    assert normalized.event is original
    assert normalized.collapsed_tokens_text == "otp"
