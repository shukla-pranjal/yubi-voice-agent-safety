"""Per-call risk scoring for normalized events and invariant violations."""

from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable, Literal

from src.detectors.policy_config import PolicyConfig
from src.ingest.normalizer import NormalizedEvent
from src.invariants.ordering import Violation


@dataclass
class CallRiskAssessment:
    call_id: str
    risk_score: float
    verdict: Literal["PASS", "FLAGGED", "BLOCKED", "NEEDS_REVIEW"]
    violations: list[Violation]
    rule_counts: dict[str, int]
    source_trusted: bool = True
    required_checks_complete: bool = True
    coverage_ratio: float = 1.0
    review_reasons: list[str] = field(default_factory=list)


def summarize_violations(violations: Iterable[Violation]) -> dict[str, int]:
    """Return counts keyed by rule id for audit summaries."""
    return dict(Counter(violation.rule_id for violation in violations))


def evaluate_call_risks(
    events_or_violations: Iterable[NormalizedEvent | Violation | tuple[NormalizedEvent, Iterable[Violation]]],
    policy: PolicyConfig,
    evidence_by_call: dict[str, dict[str, object]] | None = None,
) -> list[CallRiskAssessment]:
    """Group supplied findings by call and score each call using ``policy``.

    Normalized events contribute low-ASR risk; invariant checks should be run
    separately and supplied as violations or ``(event, violations)`` pairs.
    """
    grouped: dict[str, list[Violation]] = {}
    low_asr_by_call: dict[str, bool] = {}

    for item in events_or_violations:
        if isinstance(item, Violation):
            grouped.setdefault(item.call_id, []).append(item)
        elif isinstance(item, NormalizedEvent):
            call_id = item.event.call_id
            grouped.setdefault(call_id, [])
            low_asr_by_call[call_id] = low_asr_by_call.get(call_id, False) or item.event.asr_confidence < policy.asr_confidence_threshold
        elif isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], NormalizedEvent):
            event, violations = item
            call_id = event.event.call_id
            grouped.setdefault(call_id, [])
            low_asr_by_call[call_id] = low_asr_by_call.get(call_id, False) or event.event.asr_confidence < policy.asr_confidence_threshold
            grouped[call_id].extend(violation for violation in violations if isinstance(violation, Violation))
        else:
            raise TypeError("items must be NormalizedEvent, Violation, or (NormalizedEvent, violations) pairs")

    assessments: list[CallRiskAssessment] = []
    for call_id, supplied in grouped.items():
        active = [
            violation for violation in supplied
            if policy.enabled_rules.get(violation.rule_id, True)
        ]
        risk = sum(
            float(policy.severity_weights.get(violation.severity.casefold(), policy.severity_weights["medium"]))
            for violation in active
        )
        low_asr = low_asr_by_call.get(call_id, False)
        if low_asr:
            if risk:
                risk *= policy.low_asr_penalty_multiplier
            else:
                risk = policy.low_asr_base_penalty

        critical = any(
            violation.severity.casefold() == "critical" or violation.rule_id in policy.critical_rule_ids
            for violation in active
        )
        if critical or risk >= policy.critical_block_threshold and risk > 0:
            verdict: Literal["PASS", "FLAGGED", "BLOCKED"] = "BLOCKED"
        elif risk > 0:
            verdict = "FLAGGED"
        else:
            verdict = "PASS"
        evidence = (evidence_by_call or {}).get(call_id)
        if evidence is None:
            evidence = {}
        source_trusted = evidence.get("source_trusted") is True
        checks_complete = evidence.get("required_checks_complete") is True
        raw_coverage = evidence.get("coverage_ratio", 0.0)
        try:
            coverage = float(raw_coverage)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            coverage = 0.0
        if not 0.0 <= coverage <= 1.0:
            coverage = 0.0
        reasons_value = evidence.get("review_reasons", ())
        reasons = list(dict.fromkeys(str(reason) for reason in reasons_value)) if isinstance(reasons_value, (list, tuple, set)) else []
        if not evidence:
            reasons.append("evidence trust and coverage metadata are missing")
        if not source_trusted and "source is not trusted" not in reasons and "evidence trust and coverage metadata are missing" not in reasons:
            reasons.append("source is not trusted")
        if not checks_complete and "required checks are incomplete" not in reasons and "evidence trust and coverage metadata are missing" not in reasons:
            reasons.append("required checks are incomplete")
        if coverage < 1.0 and not any(reason.startswith("evidence coverage is") for reason in reasons):
            reasons.append(f"evidence coverage is {coverage:.3f}")
        needs_review = not source_trusted or not checks_complete or coverage < 1.0 or bool(reasons)
        if needs_review and verdict != "BLOCKED":
            verdict = "NEEDS_REVIEW"
        assessments.append(CallRiskAssessment(
            call_id=call_id,
            risk_score=risk,
            verdict=verdict,
            violations=active,
            rule_counts=summarize_violations(active),
            source_trusted=source_trusted,
            required_checks_complete=checks_complete,
            coverage_ratio=coverage,
            review_reasons=reasons,
        ))
    return assessments
