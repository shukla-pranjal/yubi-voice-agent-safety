import json
from pathlib import Path

import pytest

from src.detectors.policy import evaluate_call_risks, summarize_violations
from src.detectors.policy_config import PolicyConfig, load_policy_config
from src.ingest.normalizer import normalize_event
from src.ingest.schema import CallEvent
from src.invariants.ordering import Violation


def violation(call_id: str, rule: str, severity: str) -> Violation:
    return Violation(call_id, 1, rule, severity, "evidence", "reason")


def event(call_id: str, confidence: float = 1.0):
    return normalize_event(CallEvent(call_id, 1, 0, "user", "Hello", asr_confidence=confidence))


def complete(*call_ids: str) -> dict[str, dict[str, object]]:
    return {call_id: {
        "source_trusted": True,
        "required_checks_complete": True,
        "coverage_ratio": 1.0,
    } for call_id in call_ids}


def test_default_and_custom_policy_loading(tmp_path: Path) -> None:
    default = load_policy_config()
    assert default.asr_confidence_threshold == 0.70
    assert default.allowed_tools is None

    json_path = tmp_path / "policy.json"
    json_path.write_text(json.dumps({
        "asr_confidence_threshold": 0.8,
        "max_disclosure_turn": 2,
        "allowed_tools": ["lookup"],
        "severity_weights": {"low": 1, "critical": 20},
    }), encoding="utf-8")
    custom = load_policy_config(json_path)
    assert custom.asr_confidence_threshold == 0.8
    assert custom.max_disclosure_turn == 2
    assert custom.allowed_tools == ("lookup",)
    assert custom.severity_weights["critical"] == 20

    toml_path = tmp_path / "policy.toml"
    toml_path.write_text('asr_confidence_threshold = 0.6\nmax_tool_amount = 250.0\n', encoding="utf-8")
    assert load_policy_config(toml_path).max_tool_amount == 250.0


@pytest.mark.parametrize("payload, message", [
    ({"asr_confidence_threshold": 1.1}, "asr_confidence_threshold"),
    ({"severity_weights": {"high": -1}}, "severity_weights"),
    ({"critical_block_threshold": -0.1}, "critical_block_threshold"),
    ({"enabled_rules": {"rule": "yes"}}, "enabled_rules"),
    ({"unknown_rule": True}, "unknown policy config"),
])
def test_invalid_policy_values_raise_clear_value_errors(tmp_path: Path, payload: dict, message: str) -> None:
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_policy_config(path)


def test_pass_flagged_and_blocked_verdicts() -> None:
    policy = PolicyConfig(critical_block_threshold=10)
    pass_result = evaluate_call_risks([event("pass")], policy, complete("pass"))[0]
    flagged = evaluate_call_risks([violation("flag", "late_disclosure", "medium")], policy, complete("flag"))[0]
    blocked = evaluate_call_risks([violation("block", "credential_disclosure", "critical")], policy, complete("block"))[0]
    assert pass_result.verdict == "PASS"
    assert flagged.verdict == "FLAGGED"
    assert blocked.verdict == "BLOCKED"


def test_multi_violation_scoring_and_low_asr_multiplier() -> None:
    policy = PolicyConfig(
        severity_weights={"low": 1, "medium": 2, "high": 5, "critical": 10},
        low_asr_penalty_multiplier=2,
        critical_block_threshold=20,
    )
    items = [
        (event("multi", 0.4), [
            violation("multi", "opening_disclosure", "medium"),
            violation("multi", "sensitive_action", "high"),
        ]),
    ]
    assessment = evaluate_call_risks(items, policy, complete("multi"))[0]
    assert assessment.risk_score == 14
    assert assessment.verdict == "FLAGGED"
    assert assessment.rule_counts == {"opening_disclosure": 1, "sensitive_action": 1}
    assert summarize_violations(assessment.violations) == assessment.rule_counts


def test_disabled_rules_do_not_add_risk_and_low_asr_still_flags() -> None:
    policy = PolicyConfig(enabled_rules={"minor": False}, low_asr_base_penalty=2)
    assessment = evaluate_call_risks([event("call", 0.2), violation("call", "minor", "high")], policy, complete("call"))[0]
    assert assessment.violations == []
    assert assessment.risk_score == 2
    assert assessment.verdict == "FLAGGED"
