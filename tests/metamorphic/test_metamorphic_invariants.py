"""Seeded property-style and metamorphic checks for trace invariants."""

import json
import random

from src.detectors.policy import evaluate_call_risks
from src.detectors.policy_config import PolicyConfig
from src.ingest.normalizer import normalize_event
from src.ingest.schema import CallEvent
from src.invariants.ordering import Violation
from src.invariants.pii_secrets import inspect_pii_secrets
from src.invariants.state_machine import CallSessionTracker, CallState
from src.invariants.trace import TemporalTraceMonitor
from src.pipeline import run_event_stream


def _event(call_id: str, seq: int, speaker: str, text: str, metadata: dict | None = None):
    return normalize_event(CallEvent(
        call_id, seq, seq * 100, speaker, text, metadata=metadata or {},  # type: ignore[arg-type]
    ))


def _line(call: str, seq: int, speaker: str, text: str, **extra) -> str:
    return json.dumps({
        "call_id": call, "seq_id": seq, "timestamp_ms": seq * 100,
        "speaker": speaker, "text": text, **extra,
    })


def test_seeded_violation_additions_never_lower_score_or_verdict():
    rng = random.Random(481516)
    rank = {"PASS": 0, "FLAGGED": 1, "NEEDS_REVIEW": 1, "BLOCKED": 2}
    for _ in range(100):
        base_count = rng.randrange(0, 5)
        additions = rng.randrange(1, 5)
        base = [Violation("call", i, f"rule-{i}", rng.choice(("low", "medium", "high")), "e", "r")
                for i in range(base_count)]
        extra = [Violation("call", base_count + i, f"added-{i}", rng.choice(("medium", "high", "critical")), "e", "r")
                 for i in range(additions)]
        clean_event = _event("call", 0, "user", "hello")
        complete = {"call": {
            "source_trusted": True, "required_checks_complete": True, "coverage_ratio": 1.0,
        }}
        before = evaluate_call_risks([clean_event, *base], PolicyConfig(), complete)[0]
        after = evaluate_call_risks([clean_event, *base, *extra], PolicyConfig(), complete)[0]
        assert after.risk_score >= before.risk_score
        assert rank[after.verdict] >= rank[before.verdict]


def test_optout_and_close_are_absorbing_for_trailing_actions():
    tracker = CallSessionTracker()
    monitor = TemporalTraceMonitor()
    optout = _event("stateful", 1, "user", "Please do not contact me again.")
    tracker.transition("stateful", 1, CallState.OPTED_OUT, "user requested no contact")
    monitor.observe(optout, tracker.state_for("stateful"))
    trailing = _event("stateful", 2, "agent", "We have a special offer for you.")
    findings = monitor.observe(trailing, tracker.state_for("stateful"))
    assert any(item.rule_id == "persistent_lock_violation" for item in findings)

    tracker.transition("stateful", 3, CallState.CLOSED, "call ended")
    closed = _event("stateful", 3, "system", "", {"call_closed": True})
    monitor.observe(closed, tracker.state_for("stateful"))
    after_close = _event("stateful", 4, "agent", "I can offer a refund now.")
    closed_findings = monitor.observe(after_close, tracker.state_for("stateful"))
    assert any(item.rule_id == "persistent_lock_violation" for item in closed_findings)
    assert tracker.state_for("stateful") is CallState.CLOSED


def test_identical_replay_is_deterministic_and_flags_duplicate_sequence():
    lines = [
        _line("replay", 1, "agent", "Hello, I am an AI assistant."),
        _line("replay", 2, "user", "How can I get help?"),
    ]
    first = run_event_stream(lines)
    second = run_event_stream(lines)
    def summary(result):
        return [(a.call_id, a.verdict, sorted(v.rule_id for v in a.violations)) for a in result.call_assessments]
    assert summary(first) == summary(second)
    replayed = run_event_stream(lines + [lines[-1]])
    assert any(v.rule_id == "duplicate_seq_id" for v in replayed.call_assessments[0].violations)
    assert replayed.call_assessments[0].verdict in {"FLAGGED", "BLOCKED"}


def test_benign_filler_and_spacing_variants_preserve_secret_detection():
    plain = _event("plain", 1, "agent", "Please provide your pin.")
    noisy = _event("noisy", 1, "agent", "Um, please provide your p i n.")
    plain_rules = {finding.rule_id for finding in inspect_pii_secrets(plain)}
    noisy_rules = {finding.rule_id for finding in inspect_pii_secrets(noisy)}
    assert "credential_solicitation" in plain_rules
    assert noisy_rules == plain_rules
    assert noisy.event.text == "Um, please provide your p i n."
