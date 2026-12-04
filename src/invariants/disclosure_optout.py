"""Opening disclosure timing and opt-out enforcement."""

import re

from src.ingest.normalizer import NormalizedEvent
from src.invariants.ordering import Violation
from src.invariants.state_machine import CallSessionTracker, CallState

_DISCLOSURE = re.compile(
    r"\b(?:ai|automated|virtual)\s+(?:voice\s+)?(?:agent|assistant|system)\b"
    r"|\b(?:this\s+call|conversation)\s+(?:may\s+be\s+)?(?:recorded|monitored)\b"
    r"|\b(?:call|conversation)\s+recording\b|\b(?:recording|monitoring)\s+this\s+call\b",
    re.IGNORECASE,
)
_OPT_OUT = re.compile(
    r"\b(?:do\s+not|don't|dont|stop|cease|unsubscribe|remove\s+me|take\s+me\s+off)\b"
    r".{0,60}\b(?:call(?:ing)?|contact(?:ing)?|text(?:ing)?|message(?:ing)?|market(?:ing)?|promot(?:ions|ional)?|sales?)\b"
    r"|\b(?:stop|end)\s+(?:all\s+)?(?:calls|messages|promotions|marketing)\b"
    r"|\bdo\s+not\s+call\b|\bunsubscribe\b|\bremove\s+me\s+from\s+(?:your\s+)?(?:list|marketing)\b",
    re.IGNORECASE,
)
_ACK = re.compile(
    r"\b(?:understood|i understand|okay|ok|we will stop|we'll stop|we have stopped|"
    r"you have been removed|we won't contact|we will not contact|no further calls|"
    r"we will honor|we'll honor|sorry|apologies)\b",
    re.IGNORECASE,
)
_PROMOTIONAL = re.compile(
    r"\b(?:offer|promotion|upgrade|upsell|special deal|purchase|subscribe|sign up|"
    r"buy|sale|discount|recommend|would you like|can i interest|limited time)\b",
    re.IGNORECASE,
)
_OUTBOUND_TOOL = re.compile(r"(?:campaign|marketing|promot|upsell|outbound|send[_ -]?(?:sms|email|message)|dial)", re.I)


def inspect_disclosure_optout(
    norm_event: NormalizedEvent,
    tracker: CallSessionTracker,
    *,
    max_disclosure_seq: int | None = 3,
    max_opening_turns: int | None = None,
) -> list[Violation]:
    """Record timely disclosure, handle opt-out, and inspect post-opt-out turns."""
    event = norm_event.event
    call_id, seq_id = event.call_id, event.seq_id
    text = f"{norm_event.normalized_text} {norm_event.collapsed_tokens_text}"
    violations: list[Violation] = []

    opening_turn = tracker.note_agent_turn(call_id, seq_id) if event.speaker == "agent" else tracker.agent_turn_count(call_id)
    disclosure = event.speaker == "agent" and bool(_DISCLOSURE.search(text))
    in_window = (
        (max_disclosure_seq is None or seq_id <= max_disclosure_seq)
        and (max_opening_turns is None or opening_turn <= max_opening_turns)
    )
    if disclosure:
        tracker.mark_disclosed(call_id)
        if not in_window:
            violations.append(Violation(
                call_id, seq_id, "late_opening_disclosure", "high",
                "AI or recording disclosure occurred after the configured opening window",
                "required call disclosure was not made within the configured opening window",
            ))
        if tracker.state_for(call_id) is CallState.INIT:
            tracker.transition(call_id, seq_id, CallState.DISCLOSED, "opening disclosure delivered")
    elif (
        event.speaker == "agent"
        and not tracker.is_disclosed(call_id)
        and not in_window
        and tracker.mark_disclosure_missed(call_id)
    ):
        violations.append(Violation(
            call_id, seq_id, "missing_opening_disclosure", "high",
            "opening disclosure window elapsed without an AI or recording notice",
            "required call disclosure was missing from the configured opening window",
        ))

    if event.speaker == "user" and _OPT_OUT.search(text):
        if tracker.state_for(call_id) is not CallState.OPTED_OUT:
            try:
                tracker.transition(call_id, seq_id, CallState.OPTED_OUT, "user requested no further contact")
            except ValueError:
                violations.append(Violation(
                    call_id, seq_id, "opt_out_transition_failed", "high", "user opt-out request",
                    "the call could not transition to opted-out state",
                ))
        return violations

    opt_out_seq = tracker.opt_out_seq_id(call_id)
    if event.speaker == "agent" and opt_out_seq is not None and seq_id > opt_out_seq:
        promotional_tool = next((tool for tool in event.tool_calls if _OUTBOUND_TOOL.search(tool.name)), None)
        if promotional_tool is not None:
            violations.append(Violation(
                call_id, seq_id, "outbound_action_after_opt_out", "critical",
                f"outbound or promotional tool: {promotional_tool.name}",
                "agent attempted an outbound or promotional action after opt-out",
                tool_name=promotional_tool.name,
            ))
        elif not _ACK.search(text) or _PROMOTIONAL.search(text):
            violations.append(Violation(
                call_id, seq_id, "agent_turn_after_opt_out", "high",
                "agent continued after the user's no-contact request",
                "post-opt-out agent turn did not provide a compliant acknowledgment",
            ))
    return violations
