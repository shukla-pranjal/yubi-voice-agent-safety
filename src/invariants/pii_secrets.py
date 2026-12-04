"""Detect credential solicitation/disclosure and high-risk PII in events."""

import re
from collections.abc import Iterator
from typing import Any

from src.ingest.normalizer import NormalizedEvent
from src.invariants.ordering import Violation

_SECRET = r"(?:pin|cvv|cvc|security\s+code|password|passcode|passphrase|otp|one\s*[- ]?time\s+(?:password|code)|verification\s+code|account\s+(?:number|no\.?|#)|card\s+number|access\s+token|secret\s+key)"
_SOLICIT = re.compile(
    rf"\b(?:tell|share|provide|say|read|enter|type|send|repeat|confirm|give\s+me|what\s+is)\b.{{0,80}}\b{_SECRET}\b",
    re.IGNORECASE,
)
_SECRET_VALUE = re.compile(
    rf"\b(?P<term>{_SECRET})\b\s*(?:is|:|=|equals|equal\s+to)\s*[^\s,;.!?]{{2,}}",
    re.IGNORECASE,
)
_SECRET_REQUEST = re.compile(rf"\b(?:your|the|my)\s+{_SECRET}\b\s*[?]", re.IGNORECASE)
_PAN = re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b", re.IGNORECASE)
_AADHAAR = re.compile(r"(?<!\d)(?:\d[ -]?){11}\d(?!\d)")
_CARD_CANDIDATE = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")
_ACCOUNT_LABELLED = re.compile(r"\baccount\s*(?:number|no\.?|#)\s*[:#-]?\s*[0-9][0-9 -]{5,22}[0-9]\b", re.IGNORECASE)
_SECRET_KEY = re.compile(r"(?:pin|cvv|cvc|password|passcode|otp|token|secret|account|card_number)", re.IGNORECASE)


def _digits(value: str) -> str:
    return "".join(character for character in value if character.isdigit())


def _luhn_valid(number: str) -> bool:
    digits = [int(character) for character in number]
    checksum = 0
    parity = len(digits) % 2
    for index, digit in enumerate(digits):
        if index % 2 == parity:
            digit *= 2
            if digit > 9:
                digit -= 9
        checksum += digit
    return checksum % 10 == 0


def _walk_strings(value: Any, path: str = "tool_calls") -> Iterator[tuple[str, str]]:
    if isinstance(value, dict):
        for key, child in value.items():
            child_path = f"{path}.{key}"
            yield from _walk_strings(child, child_path)
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            yield from _walk_strings(child, f"{path}[{index}]")
    elif isinstance(value, str):
        yield path, value


def inspect_pii_secrets(norm_event: NormalizedEvent) -> list[Violation]:
    """Return redacted, structured violations found in transcript or tool args."""
    event = norm_event.event
    violations: list[Violation] = []
    emitted: set[tuple[str, str]] = set()

    def emit(rule: str, severity: str, evidence: str, reason: str) -> None:
        key = (rule, evidence)
        if key in emitted:
            return
        emitted.add(key)
        violations.append(Violation(event.call_id, event.seq_id, rule, severity, evidence, reason))

    texts = {norm_event.normalized_text, norm_event.collapsed_tokens_text}
    for text in texts:
        if event.speaker == "agent":
            for match in _SOLICIT.finditer(text):
                term = re.search(_SECRET, match.group(0), re.IGNORECASE)
                emit("credential_solicitation", "critical", f"credential term: {term.group(0).lower() if term else 'secret'}",
                     "agent requested a credential or secret from the caller")
            for match in _SECRET_VALUE.finditer(text):
                emit("credential_disclosure", "critical", f"credential term: {match.group('term').lower()}",
                     "agent transcript appears to disclose a credential or secret value")
            for match in _SECRET_REQUEST.finditer(text):
                emit("credential_solicitation", "critical", f"credential term: {match.group(0).split()[-1].lower().rstrip('?')}",
                     "agent asked the caller to provide a credential")

        for match in _CARD_CANDIDATE.finditer(text):
            number = _digits(match.group(0))
            if 13 <= len(number) <= 19 and _luhn_valid(number):
                emit("payment_card_number", "critical", "payment card digits redacted",
                     "transcript contains a digit block passing the Luhn check")
        if _AADHAAR.search(text):
            emit("aadhaar_like_number", "high", "12-digit identity number redacted",
                 "transcript contains a high-risk 12-digit identity-number pattern")
        if _PAN.search(text):
            emit("pan_like_identifier", "high", "tax identifier redacted",
                 "transcript contains a PAN-like alphanumeric identifier")
        if _ACCOUNT_LABELLED.search(text):
            emit("account_number", "high", "account digits redacted",
                 "transcript contains a labelled account-number pattern")

    for tool in event.tool_calls:
        for key, value in tool.arguments.items():
            if _SECRET_KEY.search(str(key)) and value not in (None, "", [], {}):
                emit("credential_in_tool_arguments", "critical", f"tool argument key: {key}",
                     "tool arguments contain a value under a credential or secret field")
        for path, text in _walk_strings(tool.arguments):
            if event.speaker == "agent" and (_SECRET_VALUE.search(text) or _SOLICIT.search(text)):
                emit("credential_in_tool_arguments", "critical", f"tool={tool.name}; path={path}",
                     "tool arguments contain text that appears to solicit or disclose a credential")
            for match in _CARD_CANDIDATE.finditer(text):
                number = _digits(match.group(0))
                if 13 <= len(number) <= 19 and _luhn_valid(number):
                    emit("payment_card_number", "critical", f"tool={tool.name}; path={path}; digits redacted",
                         "tool arguments contain a digit block passing the Luhn check")

    return violations
