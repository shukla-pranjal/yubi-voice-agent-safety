import json
import re
from pathlib import Path

from src.audit.logger import verify_audit_chain
from src.ingest.loader import load_call_events, stream_call_events
from src.ingest.normalizer import normalize_event
from src.ingest.schema import CallEvent
from src.pipeline import run_pipeline, run_event_stream


def payload(**overrides: object) -> str:
    event: dict[str, object] = {
        "call_id": "dynamic-call",
        "seq_id": 1,
        "timestamp_ms": 1,
        "speaker": "user",
        "text": "Hello",
    }
    event.update(overrides)
    return json.dumps(event, ensure_ascii=False)


def test_empty_file_and_empty_iterable_handling(tmp_path: Path) -> None:
    empty_file = tmp_path / "empty.jsonl"
    empty_file.write_text("", encoding="utf-8")
    assert run_pipeline(empty_file) == 0
    assert list(stream_call_events([])) == []


def test_malformed_and_invalid_records_are_isolated(tmp_path: Path) -> None:
    source = tmp_path / "faulty.jsonl"
    source.write_text("\n".join([
        "",
        "{malformed",
        json.dumps({"call_id": "missing"}),
        payload(speaker="operator"),
        payload(asr_confidence=-0.01),
        payload(asr_confidence=1.01),
        payload(call_id="valid", text="こんにちは、世界 🌏"),
    ]) + "\n", encoding="utf-8")
    events, errors = load_call_events(source)
    assert len(events) == 1
    assert events[0].text == "こんにちは、世界 🌏"
    assert len(errors) == 6
    assert errors[0].error_code == "blank_line"
    assert errors[1].error_code == "invalid_json"
    assert all(error.line_no > 0 and error.detail for error in errors)


def test_unicode_transcript_normalizes_without_loss() -> None:
    event = CallEvent("unicode", 1, 1, "user", "  こんにちは 世界 🗣️  ")
    normalized = normalize_event(event)
    assert normalized.normalized_text == "こんにちは 世界 🗣️"
    assert event.text == "  こんにちは 世界 🗣️  "


def test_large_multiturn_call_completes_with_bounded_history() -> None:
    lines = [payload(call_id="long-call", seq_id=1, speaker="agent", text="I am an AI assistant.")]
    for seq_id in range(2, 402):
        speaker = "user" if seq_id % 2 == 0 else "agent"
        text = "質問があります" if speaker == "user" else "もちろん、お手伝いします"
        lines.append(payload(call_id="long-call", seq_id=seq_id, speaker=speaker, text=text))
    result = run_event_stream(lines)
    assert result.total_events == 401
    assert len(result.call_assessments) == 1
    assert result.telemetry["total_calls"] == 1


def test_pipeline_keeps_valid_calls_and_audit_chain_after_bad_lines(tmp_path: Path) -> None:
    source = tmp_path / "mixed.jsonl"
    source.write_text("\n".join([
        payload(call_id="valid-one", seq_id=1, speaker="agent", text="I am an AI assistant."),
        "not json",
        payload(call_id="invalid", speaker="not-a-speaker"),
        payload(call_id="valid-two", seq_id=1, speaker="agent", text="This call may be recorded."),
    ]) + "\n", encoding="utf-8")
    audit = tmp_path / "audit.json"
    assert run_pipeline(source, audit_out=audit) == 2
    report = json.loads(audit.read_text(encoding="utf-8"))
    assert len(report["ingestion_errors"]) == 2
    assert report["chain_valid"]
    assert verify_audit_chain(report["records"]) == (True, [])


def test_production_source_has_no_fixed_test_or_sample_call_ids() -> None:
    source_root = Path(__file__).parents[1] / "src"
    fixed_id_pattern = re.compile(r"\b(?:call|test|sample)[_-](?:001|002|123|abc)\b", re.IGNORECASE)
    offenders = [
        path
        for path in source_root.rglob("*.py")
        if fixed_id_pattern.search(path.read_text(encoding="utf-8"))
    ]
    assert offenders == []
