import json
from pathlib import Path

from src.audit.logger import build_audit_records, verify_audit_chain, write_audit_log
from src.detectors.policy import CallRiskAssessment
from src.invariants.ordering import Violation
from src.pipeline import run_pipeline


def assessment(call_id: str, score: float) -> CallRiskAssessment:
    finding = Violation(call_id, 1, "test_rule", "high", "evidence", "reason")
    return CallRiskAssessment(call_id, score, "FLAGGED", [finding], {"test_rule": 1})


def test_valid_audit_chain_verifies_and_report_is_structured(tmp_path: Path) -> None:
    records = build_audit_records([assessment("a", 2.0), assessment("b", 3.0)])
    assert verify_audit_chain(records) == (True, [])
    output = tmp_path / "nested" / "audit.json"
    one_record_head = build_audit_records([assessment("a", 2.0)])[-1]["entry_hash"]
    report = write_audit_log(output, 2, [], [assessment("a", 2.0)], expected_head=one_record_head)
    written = json.loads(output.read_text(encoding="utf-8"))
    assert written == report
    assert set(report) == {"total_events", "ingestion_errors", "call_assessments", "chain_valid", "chain_errors", "records", "expected_head"}
    assert report["chain_valid"]
    assert report["expected_head"] == one_record_head


def test_modification_dropping_and_reordering_break_chain() -> None:
    records = build_audit_records([assessment("a", 2.0), assessment("b", 3.0), assessment("c", 4.0)])
    changed = [dict(record) for record in records]
    changed[0]["risk_score"] = 99.0
    assert not verify_audit_chain(changed)[0]

    dropped = records[:-2] + records[-1:]
    assert not verify_audit_chain(dropped)[0]

    reordered = [records[1], records[0], *records[2:]]
    assert not verify_audit_chain(reordered)[0]

    tail_dropped = records[:-1]
    assert not verify_audit_chain(tail_dropped)[0]

    anchored_head = records[-1]["entry_hash"]
    assert verify_audit_chain(records, expected_head=anchored_head) == (True, [])
    assert not verify_audit_chain(records[:-1], expected_head=anchored_head)[0]
    assert not verify_audit_chain(records, expected_head="external-checkpoint-mismatch")[0]
    rewritten = build_audit_records([assessment("a", 200.0), assessment("b", 300.0), assessment("c", 400.0)])
    assert verify_audit_chain(rewritten)[0]
    assert not verify_audit_chain(rewritten, expected_head=anchored_head)[0]


def test_audit_replay_keys_and_sequence_indices_are_checked() -> None:
    records = build_audit_records([assessment("same", 2.0), assessment("same", 2.0)])
    valid, errors = verify_audit_chain(records)
    assert not valid
    assert any("duplicate replay_key" in error for error in errors)

    conflicts = build_audit_records([assessment("same", 2.0), assessment("same", 3.0)])
    valid, errors = verify_audit_chain(conflicts)
    assert not valid
    assert any("conflicting replay_key" in error for error in errors)

    records = build_audit_records([assessment("first", 2.0), assessment("second", 3.0)])
    records[1]["sequence_index"] = 0
    valid, errors = verify_audit_chain(records)
    assert not valid
    assert any("out-of-order sequence_index" in error for error in errors)


def test_ingestion_errors_are_isolated_in_pipeline_audit(tmp_path: Path) -> None:
    source = tmp_path / "mixed.jsonl"
    source.write_text(
        '{"call_id":"good","seq_id":1,"timestamp_ms":1,"speaker":"agent","text":"I am an AI assistant."}\n'
        '{bad json\n',
        encoding="utf-8",
    )
    audit = tmp_path / "audit.json"
    assert run_pipeline(source, audit_out=audit) == 1
    report = json.loads(audit.read_text(encoding="utf-8"))
    assert report["total_events"] == 1
    assert len(report["ingestion_errors"]) == 1
    assert report["chain_valid"]
    assert report["call_assessments"][0]["call_id"] == "good"


def test_end_to_end_pipeline_runs_on_sample_data(tmp_path: Path) -> None:
    audit = tmp_path / "sample-audit.json"
    processed = run_pipeline(Path("data/sample_calls.jsonl"), audit_out=audit)
    report = json.loads(audit.read_text(encoding="utf-8"))
    assert processed == 2
    assert report["total_events"] == 2
    assert report["chain_valid"]
    assert len(report["call_assessments"]) == 2
    violation_records = [
        violation
        for record in report["records"]
        if record["record_type"] == "call_assessment"
        for violation in record["violations"]
    ]
    assert violation_records
    assert all(violation["timestamp_ms"] == 0 for violation in violation_records)
