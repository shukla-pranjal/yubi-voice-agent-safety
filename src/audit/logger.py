"""Tamper-evident JSON audit report writer and hash-chain verifier."""

from dataclasses import asdict, is_dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

from src.detectors.policy import CallRiskAssessment
from src.invariants.ordering import Violation

GENESIS = "GENESIS"
_SEAL_TYPE = "chain_seal"


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _entry_hash(record: dict[str, Any]) -> str:
    payload = {key: value for key, value in record.items() if key != "entry_hash"}
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def _violation_record(violation: Violation) -> dict[str, Any]:
    return {
        "rule_id": violation.rule_id,
        "severity": violation.severity,
        "evidence": violation.evidence,
        "reason": violation.reason,
        "seq_id": violation.seq_id,
        **({"timestamp_ms": violation.timestamp_ms} if violation.timestamp_ms is not None else {}),
        **({"tool_name": violation.tool_name} if violation.tool_name is not None else {}),
    }


def _assessment_record(assessment: CallRiskAssessment) -> dict[str, Any]:
    return {
        "record_type": "call_assessment",
        "call_id": assessment.call_id,
        "verdict": assessment.verdict,
        "risk_score": assessment.risk_score,
        "violation_count": len(assessment.violations),
        "violations": [_violation_record(item) for item in assessment.violations],
        "source_trusted": assessment.source_trusted,
        "required_checks_complete": assessment.required_checks_complete,
        "coverage_ratio": assessment.coverage_ratio,
        "review_reasons": list(assessment.review_reasons),
    }


def build_audit_records(assessments: Iterable[CallRiskAssessment]) -> list[dict[str, Any]]:
    """Build call records followed by a terminal seal to detect tail deletion."""
    records: list[dict[str, Any]] = []
    previous = GENESIS
    for assessment in assessments:
        record = _assessment_record(assessment)
        record["sequence_index"] = len(records)
        record["replay_key"] = assessment.call_id
        record["prev_hash"] = previous
        record["entry_hash"] = _entry_hash(record)
        records.append(record)
        previous = record["entry_hash"]
    seal: dict[str, Any] = {
        "record_type": _SEAL_TYPE,
        "call_id": None,
        "verdict": None,
        "risk_score": None,
        "violation_count": 0,
        "violations": [],
        "sequence_index": len(records),
        "prev_hash": previous,
    }
    seal["entry_hash"] = _entry_hash(seal)
    records.append(seal)
    return records


def verify_audit_chain(
    records: list[dict[str, Any]], expected_head: str | None = None,
) -> tuple[bool, list[str]]:
    """Validate ordering, previous-hash links, entries, and the terminal seal."""
    errors: list[str] = []
    if not records:
        return False, ["audit chain is empty; terminal seal is missing"]
    previous = GENESIS
    seal_count = 0
    replay_records: dict[str, dict[str, Any]] = {}
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            errors.append(f"record {index} is not an object")
            continue
        record_type = record.get("record_type")
        sequence_index = record.get("sequence_index")
        if isinstance(sequence_index, bool) or sequence_index != index:
            errors.append(f"record {index} has out-of-order sequence_index {sequence_index!r}")
        if record_type == _SEAL_TYPE:
            seal_count += 1
            if index != len(records) - 1:
                errors.append(f"chain seal at record {index} is not the final record")
        elif record_type != "call_assessment":
            errors.append(f"record {index} has an unknown record_type")
        replay_key = record.get("replay_key")
        if record_type == "call_assessment" and isinstance(replay_key, str):
            prior = replay_records.get(replay_key)
            if prior is not None:
                prior_payload = {k: v for k, v in prior.items() if k not in {"prev_hash", "entry_hash", "sequence_index"}}
                current_payload = {k: v for k, v in record.items() if k not in {"prev_hash", "entry_hash", "sequence_index"}}
                kind = "duplicate" if prior_payload == current_payload else "conflicting"
                errors.append(f"record {index} has {kind} replay_key {replay_key!r}")
            else:
                replay_records[replay_key] = record

        if record.get("prev_hash") != previous:
            errors.append(f"record {index} prev_hash does not match the preceding entry")
        actual_hash = record.get("entry_hash")
        try:
            expected_hash = _entry_hash(record)
        except (TypeError, ValueError) as exc:
            errors.append(f"record {index} cannot be canonically encoded: {exc}")
            continue
        if not isinstance(actual_hash, str) or actual_hash != expected_hash:
            errors.append(f"record {index} entry_hash does not match its contents")
        if isinstance(actual_hash, str):
            previous = actual_hash

    if seal_count != 1:
        errors.append("audit chain must contain exactly one terminal seal")
    if expected_head is not None:
        actual_head = records[-1].get("entry_hash") if records and isinstance(records[-1], dict) else None
        if actual_head != expected_head:
            errors.append("audit chain head does not match expected_head checkpoint")
    return not errors, errors


def _serialize_error(error: Any) -> Any:
    if is_dataclass(error):
        return asdict(error)
    if isinstance(error, dict):
        return error
    return {"detail": str(error)}


def _serialize_assessment(assessment: Any) -> Any:
    if isinstance(assessment, CallRiskAssessment):
        record = _assessment_record(assessment)
        record["rule_counts"] = assessment.rule_counts
        return record
    if isinstance(assessment, dict):
        return assessment
    return {"detail": str(assessment)}


def write_audit_log(
    path: Path,
    total_events: int = 0,
    ingestion_errors: Iterable[Any] = (),
    call_assessments: Iterable[Any] = (),
    records: list[dict[str, Any]] | None = None,
    telemetry: dict[str, Any] | None = None,
    expected_head: str | None = None,
) -> dict[str, Any]:
    """Write a structured audit report and return the exact report written."""
    errors = [_serialize_error(error) for error in ingestion_errors]
    assessments = list(call_assessments)
    serialized_assessments = [_serialize_assessment(assessment) for assessment in assessments]
    if records is None:
        typed_assessments = [item for item in assessments if isinstance(item, CallRiskAssessment)]
        records = build_audit_records(typed_assessments)
    chain_valid, chain_errors = verify_audit_chain(records, expected_head=expected_head)
    report: dict[str, Any] = {
        "total_events": total_events,
        "ingestion_errors": errors,
        "call_assessments": serialized_assessments,
        "chain_valid": chain_valid,
        "chain_errors": chain_errors,
        "records": records,
        "expected_head": expected_head,
    }
    if telemetry is not None:
        report["telemetry"] = telemetry
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    return report
