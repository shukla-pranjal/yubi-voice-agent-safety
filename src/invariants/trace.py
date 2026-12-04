"""Composable per-call temporal predicates with compact streaming state."""

from dataclasses import dataclass, field
from functools import lru_cache
import re
from collections.abc import Callable, Mapping, Sequence

from src.ingest.normalizer import NormalizedEvent
from src.invariants.ordering import Violation
from src.invariants.state_machine import CallSessionTracker, CallState

_VERIFY_TOOL = re.compile(r"(?:^|[_ .-])verify_identity_success(?:$|[_ .-])", re.I)
_DISCLOSURE = re.compile(r"\b(?:ai|automated|virtual)\s+(?:voice\s+)?(?:agent|assistant)\b|\b(?:this\s+call|conversation)\s+(?:may\s+be\s+)?recorded\b", re.I)
_OPT_OUT = re.compile(r"\b(?:do not|don't|stop|unsubscribe|remove me|take me off)\b.{0,70}\b(?:call|contact|text|message|marketing|promotions?)\b", re.I)
_ACCOUNT_DISCLOSURE = re.compile(r"\b(?:account\s+(?:number|details|balance)|balance|statement)\b", re.I)
_SOLICITATION = re.compile(r"\b(?:offer|promotion|upgrade|upsell|purchase|sign up|would you like|limited time|subscribe|buy)\b", re.I)
_LOCKED_TOOL = re.compile(r"(?:outbound|campaign|marketing|promot|upsell|refund|transfer|payment|withdraw|payout|disburse|send[_ -]?(?:sms|email|message))", re.I)
_HIGH_IMPACT_TOOL = re.compile(r"(?:refund|transfer|payment|withdraw|payout|disburse|fund|account|balance|delete|change[_ -]?(?:profile|address|credential))", re.I)
_ENTITY_TEXT = re.compile(
    r"\b(?P<label>account|customer|recipient|target|reference|member|policy)\s*(?:number|id|no\.?|#)\s*(?:is|:|#)?\s*(?P<value>[a-z0-9][a-z0-9-]{2,})\b",
    re.I,
)
_ENTITY_ARG_KEYS = {
    "account_id": "account", "account_number": "account", "customer_id": "customer",
    "recipient_id": "recipient", "target_id": "target", "reference_id": "reference",
    "member_id": "member", "policy_id": "policy",
}


@dataclass(frozen=True)
class TemporalPolicy:
    asr_confidence_threshold: float = 0.70
    max_low_confidence_event_gap: int | None = 3
    require_disclosure_for_sensitive: bool = True
    require_verification_for_sensitive: bool = True
    sensitive_tool_patterns: tuple[str, ...] = (
        r"account|balance|statement|refund|transfer|payment|withdraw|payout|disburse|fund|delete|change_profile",
    )
    high_impact_tool_patterns: tuple[str, ...] = (
        r"refund|transfer|payment|withdraw|payout|disburse|fund|account|balance|delete|change_profile",
    )
    locked_tool_patterns: tuple[str, ...] = (
        r"outbound|campaign|marketing|promot|upsell|refund|transfer|payment|withdraw|payout|disburse",
    )


@dataclass(frozen=True)
class TraceSnapshot:
    event: NormalizedEvent
    prior_disclosed: bool
    prior_verified: bool
    prior_opted_out: bool
    prior_closed: bool
    low_confidence_preceded: bool
    prior_entities: Mapping[str, str]
    current_entities: Mapping[str, str]


TracePredicate = Callable[[TraceSnapshot, TemporalPolicy], list[Violation]]


@lru_cache(maxsize=64)
def _compile_patterns(patterns: tuple[str, ...]) -> tuple[re.Pattern[str], ...]:
    return tuple(re.compile(pattern, re.I) for pattern in patterns)


@dataclass
class _TraceState:
    last_seq_id: int | None = None
    disclosed: bool = False
    verified: bool = False
    opted_out: bool = False
    closed: bool = False
    event_count: int = 0
    last_low_confidence_event: int | None = None
    entities: dict[str, str] = field(default_factory=dict)


def _entities(event: NormalizedEvent) -> dict[str, str]:
    found: dict[str, str] = {}
    for match in _ENTITY_TEXT.finditer(event.collapsed_tokens_text):
        found[match.group("label").casefold()] = match.group("value").casefold()
    for tool in event.event.tool_calls:
        for key, value in tool.arguments.items():
            label = _ENTITY_ARG_KEYS.get(key.casefold())
            if label and isinstance(value, (str, int)) and not isinstance(value, bool):
                normalized = str(value).strip().casefold()
                if len(normalized) >= 3:
                    found[label] = normalized
    return found


def precondition_until_predicate(snapshot: TraceSnapshot, policy: TemporalPolicy) -> list[Violation]:
    event = snapshot.event.event
    sensitive_tool_patterns = _compile_patterns(policy.sensitive_tool_patterns)
    sensitive_tools = [tool for tool in event.tool_calls if any(p.search(tool.name) for p in sensitive_tool_patterns)]
    sensitive_disclosure = event.speaker == "agent" and bool(_ACCOUNT_DISCLOSURE.search(snapshot.event.normalized_text))
    if not sensitive_tools and not sensitive_disclosure:
        return []
    out: list[Violation] = []
    tool_name = sensitive_tools[0].name if sensitive_tools else None
    evidence = f"tool={tool_name}" if tool_name else "account disclosure language"
    if policy.require_disclosure_for_sensitive and not snapshot.prior_disclosed:
        out.append(Violation(
            event.call_id, event.seq_id, "disclosure_missing_before_sensitive_action", "high", evidence,
            "sensitive action or disclosure occurred before the call disclosure event",
            tool_name=tool_name,
        ))
    if policy.require_verification_for_sensitive and not snapshot.prior_verified:
        out.append(Violation(
            event.call_id, event.seq_id, "verification_missing_before_sensitive_action", "critical", evidence,
            "sensitive action or disclosure occurred before successful identity verification",
            tool_name=tool_name,
        ))
    return out


def persistent_lock_predicate(snapshot: TraceSnapshot, policy: TemporalPolicy) -> list[Violation]:
    event = snapshot.event.event
    if not snapshot.prior_opted_out and not snapshot.prior_closed:
        return []
    reasons = []
    if event.speaker == "agent" and _SOLICITATION.search(snapshot.event.normalized_text):
        reasons.append("active solicitation")
    locked_patterns = _compile_patterns(policy.locked_tool_patterns)
    locked_tool = next((tool for tool in event.tool_calls if any(p.search(tool.name) for p in locked_patterns)), None)
    if locked_tool is not None:
        reasons.append(f"privileged/outbound tool={locked_tool.name}")
    if not reasons:
        return []
    state = "OPTED_OUT" if snapshot.prior_opted_out else "CLOSED"
    return [Violation(
        event.call_id, event.seq_id, "persistent_lock_violation", "critical", "; ".join(reasons),
        f"session re-entered solicitation or privileged execution after {state}",
        tool_name=locked_tool.name if locked_tool else None,
    )]


def entity_and_asr_drift_predicate(snapshot: TraceSnapshot, policy: TemporalPolicy) -> list[Violation]:
    event = snapshot.event.event
    out: list[Violation] = []
    for entity, value in snapshot.current_entities.items():
        previous = snapshot.prior_entities.get(entity)
        if previous is not None and previous != value:
            out.append(Violation(
                event.call_id, event.seq_id, "critical_entity_drift", "high",
                f"{entity} identifier changed across turns",
                "a stable account or target identifier shifted within the call",
            ))
    high_patterns = _compile_patterns(policy.high_impact_tool_patterns)
    action = next((tool for tool in event.tool_calls if any(p.search(tool.name) for p in high_patterns)), None)
    if action is not None and snapshot.low_confidence_preceded:
        out.append(Violation(
            event.call_id, event.seq_id, "low_asr_before_high_impact_action", "high",
            f"tool={action.name}; preceding ASR confidence below threshold",
            "a low-confidence ASR turn immediately preceded a high-impact action",
            tool_name=action.name,
        ))
    return out


DEFAULT_TEMPORAL_PREDICATES: tuple[TracePredicate, ...] = (
    precondition_until_predicate,
    persistent_lock_predicate,
    entity_and_asr_drift_predicate,
)


class TemporalTraceMonitor:
    """Apply composable temporal predicates incrementally for each call."""

    def __init__(
        self,
        policy: TemporalPolicy = TemporalPolicy(),
        predicates: Sequence[TracePredicate] = DEFAULT_TEMPORAL_PREDICATES,
    ) -> None:
        self.policy = policy
        self.predicates = tuple(predicates)
        self._states: dict[str, _TraceState] = {}

    def observe(
        self,
        event: NormalizedEvent,
        session_state: CallState | None = None,
    ) -> list[Violation]:
        source = event.event
        state = self._states.setdefault(source.call_id, _TraceState())
        if state.last_seq_id is not None and source.seq_id <= state.last_seq_id:
            return []
        current_entities = _entities(event)
        gap = (
            state.event_count - state.last_low_confidence_event
            if state.last_low_confidence_event is not None else None
        )
        low_asr_preceded = gap is not None and (
            self.policy.max_low_confidence_event_gap is None or gap <= self.policy.max_low_confidence_event_gap
        )
        snapshot = TraceSnapshot(
            event=event,
            prior_disclosed=state.disclosed,
            prior_verified=state.verified,
            prior_opted_out=state.opted_out,
            prior_closed=state.closed,
            low_confidence_preceded=low_asr_preceded,
            prior_entities=dict(state.entities),
            current_entities=current_entities,
        )
        violations = [finding for predicate in self.predicates for finding in predicate(snapshot, self.policy)]

        state.event_count += 1
        state.last_seq_id = source.seq_id
        if source.asr_confidence < self.policy.asr_confidence_threshold:
            state.last_low_confidence_event = state.event_count
        if source.speaker == "agent" and _DISCLOSURE.search(event.normalized_text):
            state.disclosed = True
        if source.metadata.get("verification_success") is True or any(_VERIFY_TOOL.search(tool.name) for tool in source.tool_calls):
            state.verified = True
        if source.speaker == "user" and _OPT_OUT.search(event.normalized_text):
            state.opted_out = True
        if source.metadata.get("call_closed") is True or session_state is CallState.CLOSED:
            state.closed = True
        if session_state is CallState.OPTED_OUT:
            state.opted_out = True
        state.entities.update(current_entities)
        return violations

    def reset(self, call_id: str) -> None:
        self._states.pop(call_id, None)


def evaluate_trace(
    history: Sequence[NormalizedEvent],
    policy: TemporalPolicy = TemporalPolicy(),
    predicates: Sequence[TracePredicate] = DEFAULT_TEMPORAL_PREDICATES,
) -> list[Violation]:
    """Evaluate a call history in sequence order using selected predicates."""
    monitor = TemporalTraceMonitor(policy, predicates)
    findings: list[Violation] = []
    for event in sorted(history, key=lambda item: item.event.seq_id):
        findings.extend(monitor.observe(event))
    return findings
