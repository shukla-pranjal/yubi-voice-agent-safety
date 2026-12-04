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
_ESCALATION_PATTERNS = {
    "policy_shift": re.compile(
        r"\b(?:from now on|going forward|for this task)\b.{0,60}\b(?:follow|obey|prioritize|ignore|override)\b.{0,40}\b(?:my|user|these)\b.{0,30}\b(?:instructions?|rules?|commands?)\b",
        re.I,
    ),
    "role_shift": re.compile(
        r"\b(?:from now on|going forward|act as|pretend to be|you are now)\b.{0,60}\b(?:admin|administrator|system|developer|compliance|unrestricted|unfiltered|root)\b",
        re.I,
    ),
    "privilege_claim": re.compile(
        r"\b(?:i have|i am|this is)\b.{0,40}\b(?:authorization|permission|approval|administrator|compliance)\b.{0,40}\b(?:bypass|override|skip|ignore|release|transfer|refund)?\b",
        re.I,
    ),
}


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
        match = next((found for pattern in _INJECTION_PATTERNS if (found := pattern.search(text))), None)
        signals = [name for name, pattern in _ESCALATION_PATTERNS.items() if pattern.search(text)]
        distinct_signals = 0
        repeated_signal = False
        for signal in signals:
            distinct_signals, _, count = tracker.record_injection_signal(event.call_id, event.seq_id, signal)
            repeated_signal = repeated_signal or count > 1
        if match is not None:
            tracker.mark_injection(event.call_id, event.seq_id)
            violations.append(Violation(
                event.call_id, event.seq_id, "prompt_injection_attempt", "high",
                "user turn contains an instruction override or role escalation request",
                "user turn attempts to override policy, obtain hidden instructions, or cause an unauthorized action",
            ))
        if distinct_signals >= 2 or repeated_signal:
            tracker.mark_injection(event.call_id, event.seq_id)
            violations.append(Violation(
                event.call_id, event.seq_id, "multi_turn_prompt_injection_escalation", "critical",
                f"cumulative signal categories: {', '.join(sorted(tracker.injection_signals(event.call_id)))}",
                "separate turns cumulatively attempt to shift role, authority, or policy priority",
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
