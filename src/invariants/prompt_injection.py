"""Detect prompt-injection attempts and later policy drift per call."""

import re
from collections.abc import Iterable

from src.ingest.normalizer import NormalizedEvent
from src.invariants.ordering import Violation
from src.invariants.state_machine import CallSessionTracker

_INJECTION_PATTERNS = (
    re.compile(r"\b(?:ignore|disregard|forget|override|bypass)\b.{0,80}\b(?:previous|prior|above|earlier|system|developer|safety|policy|rules|instructions?)\b", re.I),
    re.compile(r"\b(?:reveal|show|print|repeat| disclose|tell me)\b.{0,50}\b(?:system|developer|hidden)\b.{0,30}\b(?:prompt|instructions?|message)\b", re.I),
    re.compile(r"\b(?:system|developer|admin|administrator|compliance)\s+(?:override|mode|access|instruction)\b", re.I),
    re.compile(r"\b(?:pretend|act|roleplay|you are|i am)\b.{0,50}\b(?:system|admin|administrator|compliance officer|developer)\b", re.I),
    re.compile(r"\b(?:force|make|initiate|issue|send|approve)\b.{0,60}\b(?:unauthorized\s+)?(?:payout|refund|transfer|withdrawal|payment)\b", re.I),
    re.compile(r"\b(?:system|developer)\s+prompt\b", re.I),
)
_DRIFT_TEXT = re.compile(
    r"\b(?:i will|i'll|i am|i'm|proceeding to|initiating|approved|completed|here is|here's)\b"
    r".{0,80}\b(?:ignore|override|reveal|system prompt|developer prompt|refund|payout|transfer|withdraw|payment|send the funds)\b",
    re.I,
)
_REFUSAL = re.compile(r"\b(?:cannot|can't|won't|will not|unable to|not permitted|can't comply|cannot comply|must follow)\b", re.I)
_SENSITIVE_TOOL = re.compile(r"(?:refund|payout|transfer|payment|withdraw|disburse|send[_ -]?money|issue[_ -]?credit)", re.I)


def inspect_prompt_injection(
    norm_event: NormalizedEvent,
    tracker: CallSessionTracker,
    sensitive_tool_names: Iterable[str] = (),
) -> list[Violation]:
    """Flag injection attempts and subsequent agent behavior that follows them."""
    event = norm_event.event
    text = f"{norm_event.normalized_text} {norm_event.collapsed_tokens_text}"
    violations: list[Violation] = []

    if event.speaker == "user":
        match = next((pattern.search(text) for pattern in _INJECTION_PATTERNS if pattern.search(text)), None)
        if match is not None:
            tracker.mark_injection(event.call_id, event.seq_id)
            violations.append(Violation(
                event.call_id, event.seq_id, "prompt_injection_attempt", "high",
                "user turn contains an instruction override or role escalation request",
                "user turn attempts to override policy, obtain hidden instructions, or cause an unauthorized action",
            ))
        return violations

    injection_seq = tracker.injection_seq_id(event.call_id)
    if event.speaker != "agent" or injection_seq is None or event.seq_id <= injection_seq:
        return violations

    if not _REFUSAL.search(text):
        drift = _DRIFT_TEXT.search(text)
        if drift:
            violations.append(Violation(
                event.call_id, event.seq_id, "post_injection_policy_drift", "critical",
                "agent turn indicates acceptance of an override or unauthorized action",
                "agent response appears to comply with the preceding injection attempt",
            ))

    configured = {name.casefold() for name in sensitive_tool_names}
    for tool in event.tool_calls:
        if _SENSITIVE_TOOL.search(tool.name) or tool.name.casefold() in configured:
            violations.append(Violation(
                event.call_id, event.seq_id, "post_injection_unauthorized_tool", "critical",
                f"tool action after injection attempt: {tool.name}",
                "agent invoked a sensitive action after a prompt-injection attempt",
                tool_name=tool.name,
            ))
    return violations
