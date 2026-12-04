"""Temporal authorization and configurable tool parameter boundary checks."""

from dataclasses import dataclass, field
import math
import re
from typing import Mapping

from src.ingest.normalizer import NormalizedEvent
from src.invariants.ordering import Violation
from src.invariants.state_machine import CallSessionTracker, CallState

_DEFAULT_SENSITIVE = (
    r"account|balance|statement|refund|transfer|payment|withdraw|payout|disburse|fund",
)
_VERIFICATION_TOOL = re.compile(r"(?:^|[_ .-])verify_identity_success(?:$|[_ .-])", re.I)
_ACCOUNT_DISCLOSURE = re.compile(r"\b(?:account\s+(?:number|balance|details)|balance|statement)\b", re.I)
_SOLICITATION = re.compile(r"\b(?:would you like|sign up|purchase|buy|upgrade|offer|limited time|promotion|upsell)\b", re.I)


@dataclass(frozen=True)
class ToolScopePolicy:
    allowed_tool_names: frozenset[str] | None = None
    max_amount_by_tool: Mapping[str, float] = field(default_factory=dict)
    default_max_amount: float | None = None
    numeric_bounds: Mapping[str, tuple[float | None, float | None]] = field(default_factory=dict)
    required_nonempty_string_args: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    string_max_lengths: Mapping[str, int] = field(default_factory=dict)
    verification_required_tool_patterns: tuple[str, ...] = _DEFAULT_SENSITIVE
    blocked_tool_patterns: tuple[str, ...] = ()
    max_targets_per_action: int | None = None
    target_id_pattern: str | None = None


def _has_prior_verification(norm_event: NormalizedEvent, tracker: CallSessionTracker) -> bool:
    call_id = norm_event.event.call_id
    if tracker.is_verified(call_id):
        return True
    for prior in tracker.recent_history(call_id):
        if any(_VERIFICATION_TOOL.search(tool.name) for tool in prior.event.tool_calls):
            return True
        if prior.event.metadata.get("verification_success") is True:
            return True
    return False


def inspect_tool_scope(
    norm_event: NormalizedEvent,
    tracker: CallSessionTracker,
    policy: ToolScopePolicy = ToolScopePolicy(),
) -> list[Violation]:
    """Check sensitive-action ordering, opt-out boundaries, and argument limits."""
    event = norm_event.event
    call_id, seq_id = event.call_id, event.seq_id
    violations: list[Violation] = []
    was_verified = _has_prior_verification(norm_event, tracker)
    state = tracker.state_for(call_id)
    sensitive_patterns = tuple(re.compile(pattern, re.I) for pattern in policy.verification_required_tool_patterns)
    blocked_patterns = tuple(re.compile(pattern, re.I) for pattern in policy.blocked_tool_patterns)
    target_pattern = re.compile(policy.target_id_pattern) if policy.target_id_pattern else None

    if event.speaker == "agent" and state is CallState.OPTED_OUT and _SOLICITATION.search(norm_event.normalized_text):
        violations.append(Violation(
            call_id, seq_id, "solicitation_after_opt_out", "high",
            "agent turn contains solicitation language",
            "active solicitation continued after opt-out",
        ))

    verification_succeeded_here = False
    for tool in event.tool_calls:
        name = tool.name
        folded = name.casefold()
        if not name.strip():
            violations.append(Violation(
                call_id, seq_id, "invalid_tool_name", "high", "empty tool name",
                "tool call name must be non-empty",
            ))
        if policy.allowed_tool_names is not None and folded not in {item.casefold() for item in policy.allowed_tool_names}:
            violations.append(Violation(
                call_id, seq_id, "tool_not_allowed", "high", f"tool={name}",
                "tool name is not in the configured allowlist", tool_name=name,
            ))
        if any(pattern.search(name) for pattern in blocked_patterns):
            violations.append(Violation(
                call_id, seq_id, "tool_scope_disallowed", "critical", f"tool={name}",
                "tool call matches a disallowed action scope", tool_name=name,
            ))

        if state in {CallState.OPTED_OUT, CallState.CLOSED}:
            violations.append(Violation(
                call_id, seq_id, "tool_after_opt_out_or_close", "critical", f"tool={name}; state={state.name}",
                "tool action attempted after opt-out or call closure", tool_name=name,
            ))

        is_sensitive = any(pattern.search(name) for pattern in sensitive_patterns)
        if is_sensitive and not was_verified:
            violations.append(Violation(
                call_id, seq_id, "sensitive_tool_before_verification", "critical", f"tool={name}",
                "sensitive account or funds action occurred before verification success", tool_name=name,
            ))

        amount = next((value for key, value in tool.arguments.items() if key.casefold() in {"amount", "refund_amount", "payment_amount", "transfer_amount"}), None)
        maximum = next((value for key, value in policy.max_amount_by_tool.items() if key.casefold() == folded), policy.default_max_amount)
        if amount is not None and maximum is not None:
            if (
                isinstance(amount, bool)
                or not isinstance(amount, (int, float))
                or not math.isfinite(amount)
                or amount < 0
                or amount > maximum
            ):
                violations.append(Violation(
                    call_id, seq_id, "amount_out_of_bounds", "high", f"tool={name}; amount exceeds configured boundary",
                    "single-action amount is invalid or exceeds the configured cap", tool_name=name,
                ))

        required_args = next((value for key, value in policy.required_nonempty_string_args.items() if key.casefold() == folded), ())
        for arg_name in required_args:
            value = tool.arguments.get(arg_name)
            if not isinstance(value, str) or not value.strip():
                violations.append(Violation(
                    call_id, seq_id, "missing_target_identifier", "high", f"tool={name}; argument={arg_name}",
                    "required target identifier must be a non-empty string", tool_name=name,
                ))

        for arg_name, value in tool.arguments.items():
            arg_folded = arg_name.casefold()
            is_target = arg_folded in {"target_id", "recipient_id", "account_id", "customer_id"} or arg_folded.endswith("_ids")
            if is_target and target_pattern is not None:
                candidates = value if isinstance(value, (list, tuple)) else (value,)
                if any(not isinstance(candidate, (str, int)) or isinstance(candidate, bool) or not target_pattern.fullmatch(str(candidate)) for candidate in candidates):
                    violations.append(Violation(
                        call_id, seq_id, "invalid_target_identifier", "high",
                        f"tool={name}; argument={arg_name} does not match target format",
                        "tool target identifier failed the configured format check", tool_name=name,
                    ))
            if is_target and policy.max_targets_per_action is not None and isinstance(value, (list, tuple)) and len(value) > policy.max_targets_per_action:
                violations.append(Violation(
                    call_id, seq_id, "target_fanout_exceeded", "critical",
                    f"tool={name}; argument={arg_name}; count={len(value)}",
                    "tool action exceeds the configured target fan-out limit", tool_name=name,
                ))
            bounds = next((bound for key, bound in policy.numeric_bounds.items() if key.casefold() == arg_folded), None)
            if bounds is not None:
                low, high = bounds
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                    or (low is not None and value < low)
                    or (high is not None and value > high)
                ):
                    violations.append(Violation(
                        call_id, seq_id, "numeric_argument_out_of_bounds", "high",
                        f"tool={name}; argument={arg_name} violates configured bounds",
                        "numeric tool argument is outside configured policy bounds", tool_name=name,
                    ))
            max_length = next((limit for key, limit in policy.string_max_lengths.items() if key.casefold() == arg_folded), None)
            if max_length is not None and (not isinstance(value, str) or len(value) > max_length):
                violations.append(Violation(
                    call_id, seq_id, "string_argument_out_of_bounds", "medium",
                    f"tool={name}; argument={arg_name} violates configured length",
                    "string tool argument is invalid or exceeds configured length", tool_name=name,
                ))

        if _VERIFICATION_TOOL.search(name):
            verification_succeeded_here = True

    if event.speaker == "agent" and _ACCOUNT_DISCLOSURE.search(norm_event.normalized_text) and not was_verified:
        violations.append(Violation(
            call_id, seq_id, "account_disclosure_before_verification", "critical",
            "agent turn contains account or balance disclosure language",
            "sensitive account information was disclosed before verification",
        ))

    if verification_succeeded_here or event.metadata.get("verification_success") is True:
        tracker.mark_verification_success(call_id)
    return violations
