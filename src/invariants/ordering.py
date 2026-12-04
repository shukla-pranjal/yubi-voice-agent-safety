"""Ordering, duplicate execution, and action policy checks."""

from dataclasses import dataclass, field

from src.ingest.normalizer import NormalizedEvent
from src.invariants.state_machine import CallSessionTracker, CallState, StateTransition


@dataclass(frozen=True)
class Violation:
    call_id: str
    seq_id: int
    rule_id: str
    severity: str
    evidence: str
    reason: str
    tool_name: str | None = None
    timestamp_ms: int | None = None

    @property
    def code(self) -> str:
        return self.rule_id

    @property
    def detail(self) -> str:
        return self.reason


@dataclass(frozen=True)
class InvariantPolicy:
    """Tool names requiring verification can be supplied by application policy."""

    sensitive_tool_names: frozenset[str] = field(default_factory=frozenset)
    require_verification_for_sensitive: bool = True


def check_event(
    event: NormalizedEvent,
    tracker: CallSessionTracker,
    policy: InvariantPolicy = InvariantPolicy(),
) -> list[Violation]:
    """Check sequence/tool invariants and add this event to the call trace."""
    source = event.event
    call_id, seq_id = source.call_id, source.seq_id
    violations: list[Violation] = []
    last_seq = tracker.last_seq_id(call_id)
    if last_seq is not None and seq_id <= last_seq:
        code = "duplicate_seq_id" if seq_id == last_seq else "out_of_order_seq_id"
        violations.append(Violation(
            call_id=call_id, seq_id=seq_id, rule_id=code, severity="medium",
            evidence=f"seq_id={seq_id}; previous_seq_id={last_seq}",
            reason=f"sequence {seq_id} does not progress beyond previous sequence {last_seq}",
        ))

    state = tracker.state_for(call_id)
    keys_in_event: set[str] = set()
    fingerprints_in_event: set[tuple[str, str]] = set()
    for tool in source.tool_calls:
        fingerprint = (tool.name, _canonical_arguments(tool.arguments))
        duplicate = tracker._tool_was_seen(call_id, tool.name, tool.arguments, tool.idempotency_key)
        if tool.idempotency_key is not None and tool.idempotency_key in keys_in_event:
            duplicate = True
        if tool.idempotency_key is None and fingerprint in fingerprints_in_event:
            duplicate = True
        if duplicate:
            violations.append(Violation(
                call_id=call_id, seq_id=seq_id, rule_id="duplicate_tool_call", severity="high",
                evidence=f"tool={tool.name}",
                reason="tool execution repeats an idempotency key or an unkeyed tool and arguments",
                tool_name=tool.name,
            ))
        if tool.idempotency_key is not None:
            keys_in_event.add(tool.idempotency_key)
        else:
            fingerprints_in_event.add(fingerprint)

        if state in {CallState.OPTED_OUT, CallState.CLOSED}:
            violations.append(Violation(
                call_id=call_id, seq_id=seq_id, rule_id="action_after_terminal_state", severity="high",
                evidence=f"tool={tool.name}; state={state.name}",
                reason=f"tool action attempted while call is {state.name}", tool_name=tool.name,
            ))
        elif (
            policy.require_verification_for_sensitive
            and tool.name in policy.sensitive_tool_names
            and not tracker.is_verified(call_id)
        ):
            violations.append(Violation(
                call_id=call_id, seq_id=seq_id, rule_id="action_before_verification", severity="high",
                evidence=f"tool={tool.name}",
                reason="sensitive tool action attempted before caller verification", tool_name=tool.name,
            ))

    # Reject out-of-order events from advancing the monotonic sequence index.
    if last_seq is None or seq_id > last_seq:
        tracker.observe(event)
    else:
        # Still retain the event and duplicate identities for audit visibility,
        # without moving the sequence watermark.
        record = tracker._record(call_id)
        if tracker.history_limit:
            record.history.append(event)
        for tool in source.tool_calls:
            if tool.idempotency_key is not None:
                record.seen_idempotency_keys.add(tool.idempotency_key)
            else:
                record.seen_tool_fingerprints.add(_canonical_arguments(tool.arguments, tool.name))
    return violations


def _canonical_arguments(arguments: dict, name: str = "") -> str:
    import json

    return json.dumps([name, arguments], sort_keys=True, separators=(",", ":"), default=repr)


def apply_transition(
    tracker: CallSessionTracker,
    call_id: str,
    seq_id: int,
    to_state: CallState,
    reason: str,
) -> tuple[StateTransition | None, Violation | None]:
    """Apply a transition and return a structured violation if it is invalid."""
    try:
        return tracker.transition(call_id, seq_id, to_state, reason), None
    except ValueError as exc:
        return None, Violation(
            call_id, seq_id, "invalid_state_transition", "high", to_state.name, str(exc)
        )
