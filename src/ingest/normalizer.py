"""Normalize common speech recognition noise without changing source events."""

from dataclasses import dataclass
import re

from src.ingest.schema import CallEvent


@dataclass(frozen=True)
class NormalizedEvent:
    event: CallEvent
    normalized_text: str
    collapsed_tokens_text: str
    low_confidence_asr: bool
    deobfuscated_applied: bool


_FILLERS = {"uh", "um", "er", "ah"}
_NUMBER_WORDS = {
    "zero": 0,
    "oh": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
}
_TENS = {
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}
_MAGNITUDES = {"hundred", "thousand"}
_NUMERIC_WORDS = set(_NUMBER_WORDS) | set(_TENS) | _MAGNITUDES
_SPACED_INITIALS_RE = re.compile(r"(?<![\w])(?:[a-z]\s+){1,}[a-z](?![\w])", re.IGNORECASE)


def _number_value(words: list[str]) -> str:
    """Render a spoken number run as digits; digit runs retain code semantics."""
    if all(word in _NUMBER_WORDS for word in words):
        return "".join(str(_NUMBER_WORDS[word]) for word in words)

    total = 0
    current = 0
    for word in words:
        if word in _NUMBER_WORDS:
            current += _NUMBER_WORDS[word]
        elif word in _TENS:
            current += _TENS[word]
        elif word == "hundred":
            current = max(current, 1) * 100
        elif word == "thousand":
            total += max(current, 1) * 1000
            current = 0
    return str(total + current)


def _normalize_number_runs(text: str) -> tuple[str, bool]:
    # Match only runs of at least two number words, so ordinary prose such as
    # "one person" keeps its natural spelling.
    words = "|".join(sorted(_NUMERIC_WORDS, key=len, reverse=True))
    token_re = re.compile(rf"\b(?:{words})(?:\s+(?:{words}))+\b")
    applied = False

    def replace(match: re.Match[str]) -> str:
        nonlocal applied
        applied = True
        return _number_value(match.group(0).split())

    return token_re.sub(replace, text), applied


def _collapse_initials(text: str) -> tuple[str, bool]:
    applied = False

    def replace(match: re.Match[str]) -> str:
        nonlocal applied
        applied = True
        return re.sub(r"\s+", "", match.group(0))

    return _SPACED_INITIALS_RE.sub(replace, text), applied


def normalize_event(event: CallEvent, confidence_threshold: float = 0.70) -> NormalizedEvent:
    """Return cleaned transcript views while retaining the original event."""
    text = event.text.lower()
    text = re.sub(r"\s+", " ", text).strip()

    # Remove fillers only when they are standalone tokens, ignoring punctuation
    # around the token (for example, "um," and "uh...").
    filler_pattern = re.compile(r"(?<!\w)(?:uh|um|er|ah)(?!\w)(?:[,;:!?]+|\.{1,3})?", re.IGNORECASE)
    text, filler_count = filler_pattern.subn("", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+([,;:.!?])", r"\1", text)
    text = re.sub(r"^[,;:]+\s*", "", text)

    text, numbers_changed = _normalize_number_runs(text)
    text = re.sub(r"\s+", " ", text).strip()
    collapsed, initials_changed = _collapse_initials(text)
    collapsed = re.sub(r"\s+", " ", collapsed).strip()
    collapsed = re.sub(r"\s+([,;:.!?])", r"\1", collapsed)

    return NormalizedEvent(
        event=event,
        normalized_text=text,
        collapsed_tokens_text=collapsed,
        low_confidence_asr=event.asr_confidence < confidence_threshold,
        deobfuscated_applied=bool(filler_count or numbers_changed or initials_changed),
    )
