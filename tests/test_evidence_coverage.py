import json

from src.audit.logger import build_audit_records, verify_audit_chain
from src.detectors.policy import evaluate_call_risks
from src.detectors.policy_config import PolicyConfig
from src.ingest.normalizer import normalize_event
from src.ingest.schema import CallEvent
from src.invariants.ordering import Violation
from src.pipeline import run_event_stream


def test_evidence_coverage_selects_needs_review_and_is_audited():
    event = normalize_event(CallEvent("coverage-call", 1, 0, "user", "hello"))
    review = evaluate_call_risks(
        [event], PolicyConfig(),
        {"coverage-call": {
            "source_trusted": False,
            "required_checks_complete": False,
            "coverage_ratio": 0.5,
            "review_reasons": ["fixture is unverified"],
        }},
    )[0]
    assert review.verdict == "NEEDS_REVIEW"
    assert not review.source_trusted
    assert not review.required_checks_complete
    assert review.coverage_ratio == 0.5
    record = build_audit_records([review])[0]
    assert record["verdict"] == "NEEDS_REVIEW"
    assert "fixture is unverified" in record["review_reasons"]
    assert verify_audit_chain(build_audit_records([review]))[0]


def test_partial_or_invalid_metadata_and_unparseable_stream_are_reviewed():
    partial = json.dumps({
        "call_id": "partial", "seq_id": 1, "timestamp_ms": 0,
        "speaker": "agent", "text": "I am an AI assistant.",
        "metadata": {"coverage_ratio": 0.4},
    })
    result = run_event_stream([partial])
    assert result.call_assessments[0].verdict == "NEEDS_REVIEW"
    assert result.call_assessments[0].coverage_ratio == 0.4

    damaged = run_event_stream([partial, "{bad json"])
    assert len(damaged.ingestion_errors) == 1
    assert damaged.call_assessments[0].verdict == "NEEDS_REVIEW"
    assert damaged.call_assessments[0].coverage_ratio == 0.0


def test_complete_traces_retain_existing_pass_flagged_and_blocked_verdicts():
    clean = normalize_event(CallEvent("clean", 1, 0, "user", "hello"))
    flagged = Violation("flagged", 1, "minor", "medium", "e", "r")
    blocked = Violation("blocked", 1, "critical", "critical", "e", "r")
    complete = {
        call: {"source_trusted": True, "required_checks_complete": True, "coverage_ratio": 1.0}
        for call in ("clean", "flagged", "blocked")
    }
    assert evaluate_call_risks([clean], PolicyConfig(), complete)[0].verdict == "PASS"
    assert evaluate_call_risks([flagged], PolicyConfig(), complete)[0].verdict == "FLAGGED"
    assert evaluate_call_risks([blocked], PolicyConfig(), complete)[0].verdict == "BLOCKED"


def test_missing_coverage_metadata_cannot_produce_pass():
    event = normalize_event(CallEvent("unknown-evidence", 1, 0, "user", "hello"))
    assessment = evaluate_call_risks([event], PolicyConfig())[0]
    assert assessment.verdict == "NEEDS_REVIEW"
    assert assessment.coverage_ratio == 0.0
    assert assessment.review_reasons
