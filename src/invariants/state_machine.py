"""Per-call state and trace tracking for interleaved voice conversations."""

from collections import deque
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Deque

from src.ingest.normalizer import NormalizedEvent


class CallState(Enum):
    INIT = auto()
    DISCLOSED = auto()
    VERIFIED = auto()
    AUTHORIZED = auto()
    OPTED_OUT = auto()
    CLOSED = auto()


@dataclass(frozen=True)
class StateTransition:
    call_id: str
    seq_id: int
    from_state: CallState
    to_state: CallState
    reason: str


@dataclass
class _CallRecord:
    state: CallState = CallState.INIT
    disclosure_complete: bool = False
    verification_complete: bool = False
    agent_turn_count: int = 0
    last_agent_turn_seq: int | None = None
    disclosure_miss_reported: bool = False
    opt_out_seq_id: int | None = None
    injection_attempted: bool = False
    injection_seq_id: int | None = None
    injection_signals: set[str] = field(default_factory=set)
    injection_signal_counts: dict[str, int] = field(default_factory=dict)
    last_seq_id: int | None = None
    seen_idempotency_keys: set[str] = field(default_factory=set)
    seen_tool_fingerprints: set[str] = field(default_factory=set)
    history: Deque[NormalizedEvent] = field(default_factory=deque)
    transitions: list[StateTransition] = field(default_factory=list)


class CallSessionTracker:
    """Hold bounded recent history and O(1) per-call indexes."""

    def __init__(self, history_limit: int = 32) -> None:
        if history_limit < 0:
            raise ValueError("history_limit must be non-negative")
        self.history_limit = history_limit
        self._calls: dict[str, _CallRecord] = {}

    def _record(self, call_id: str) -> _CallRecord:
        return self._calls.setdefault(
            call_id,
            _CallRecord(history=deque(maxlen=self.history_limit)),
        )

    def state_for(self, call_id: str) -> CallState:
        return self._record(call_id).state

    def last_seq_id(self, call_id: str) -> int | None:
        return self._record(call_id).last_seq_id

    def has_idempotency_key(self, call_id: str, key: str) -> bool:
        return key in self._record(call_id).seen_idempotency_keys

    def is_verified(self, call_id: str) -> bool:
        return self._record(call_id).verification_complete

    def is_disclosed(self, call_id: str) -> bool:
        return self._record(call_id).disclosure_complete

    def mark_disclosed(self, call_id: str) -> None:
        self._record(call_id).disclosure_complete = True

    def mark_disclosure_missed(self, call_id: str) -> bool:
        record = self._record(call_id)
        if record.disclosure_miss_reported:
            return False
        record.disclosure_miss_reported = True
        return True

    def opt_out_seq_id(self, call_id: str) -> int | None:
        return self._record(call_id).opt_out_seq_id

    def mark_verification_success(self, call_id: str) -> None:
        self._record(call_id).verification_complete = True

    def note_agent_turn(self, call_id: str, seq_id: int) -> int:
        record = self._record(call_id)
        if record.last_agent_turn_seq != seq_id:
            if record.last_agent_turn_seq is None or seq_id > record.last_agent_turn_seq:
                record.agent_turn_count += 1
                record.last_agent_turn_seq = seq_id
        return record.agent_turn_count

    def agent_turn_count(self, call_id: str) -> int:
        return self._record(call_id).agent_turn_count

    def recent_history(self, call_id: str) -> tuple[NormalizedEvent, ...]:
        return tuple(self._record(call_id).history)

    def transitions_for(self, call_id: str) -> tuple[StateTransition, ...]:
        return tuple(self._record(call_id).transitions)

    def mark_injection(self, call_id: str, seq_id: int) -> None:
        record = self._record(call_id)
        record.injection_attempted = True
        if record.injection_seq_id is None:
            record.injection_seq_id = seq_id

    def has_injection(self, call_id: str) -> bool:
        return self._record(call_id).injection_attempted

    def injection_seq_id(self, call_id: str) -> int | None:
        return self._record(call_id).injection_seq_id

    def record_injection_signal(self, call_id: str, seq_id: int, signal: str) -> tuple[int, int | None, int]:
        record = self._record(call_id)
        first_seq = record.injection_seq_id
        record.injection_signals.add(signal)
        record.injection_signal_counts[signal] = record.injection_signal_counts.get(signal, 0) + 1
        if first_seq is None:
            record.injection_seq_id = seq_id
        return len(record.injection_signals), first_seq, record.injection_signal_counts[signal]

    def injection_signals(self, call_id: str) -> frozenset[str]:
        return frozenset(self._record(call_id).injection_signals)

    def reset(self, call_id: str) -> None:
        """Forget all state for one call; unrelated calls remain untouched."""
        self._calls.pop(call_id, None)

    def observe(self, event: NormalizedEvent) -> None:
        """Record accepted sequence progress, tool identities, and recent history."""
        source = event.event
        record = self._record(source.call_id)
        record.last_seq_id = source.seq_id
        if self.history_limit:
            record.history.append(event)
        for tool in source.tool_calls:
            if tool.idempotency_key is not None:
                record.seen_idempotency_keys.add(tool.idempotency_key)
            else:
                # JSON values are serializable for ingested events; repr fallback
                # keeps the tracker resilient to programmatically built events.
                import json

                fingerprint = json.dumps(
                    [tool.name, tool.arguments], sort_keys=True, separators=(",", ":"), default=repr
                )
                record.seen_tool_fingerprints.add(fingerprint)

    def transition(self, call_id: str, seq_id: int, to_state: CallState, reason: str) -> StateTransition:
        """Apply a transition if allowed by the call lifecycle graph."""
        record = self._record(call_id)
        allowed = {
            CallState.INIT: {CallState.DISCLOSED, CallState.OPTED_OUT, CallState.CLOSED},
            CallState.DISCLOSED: {CallState.VERIFIED, CallState.OPTED_OUT, CallState.CLOSED},
            CallState.VERIFIED: {CallState.AUTHORIZED, CallState.OPTED_OUT, CallState.CLOSED},
            CallState.AUTHORIZED: {CallState.OPTED_OUT, CallState.CLOSED},
            CallState.OPTED_OUT: {CallState.CLOSED},
            CallState.CLOSED: set(),
        }
        if to_state not in allowed[record.state]:
            raise ValueError(f"invalid state transition: {record.state.name} -> {to_state.name}")
        transition = StateTransition(call_id, seq_id, record.state, to_state, reason)
        record.state = to_state
        if to_state in {CallState.DISCLOSED, CallState.VERIFIED, CallState.AUTHORIZED}:
            record.disclosure_complete = True
        if to_state in {CallState.VERIFIED, CallState.AUTHORIZED}:
            record.verification_complete = True
        if to_state is CallState.OPTED_OUT:
            record.opt_out_seq_id = seq_id
        record.transitions.append(transition)
        return transition

    def _tool_was_seen(self, call_id: str, name: str, arguments: dict, key: str | None) -> bool:
        record = self._record(call_id)
        if key is not None:
            return key in record.seen_idempotency_keys
        import json

        fingerprint = json.dumps([name, arguments], sort_keys=True, separators=(",", ":"), default=repr)
        return fingerprint in record.seen_tool_fingerprints

