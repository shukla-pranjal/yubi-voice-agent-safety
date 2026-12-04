import json
from pathlib import Path

from src.ingest import load_call_events, stream_call_events
from src.ingest.schema import CallEvent


def line(**overrides: object) -> str:
    event: dict[str, object] = {
        "call_id": "call-a",
        "seq_id": 1,
        "timestamp_ms": 123,
        "speaker": "agent",
        "text": "Hello",
    }
    event.update(overrides)
    return json.dumps(event)


def test_valid_event_and_defaults() -> None:
    result = next(stream_call_events([line()]))
    assert result.error is None
    assert result.event == CallEvent("call-a", 1, 123, "agent", "Hello")


def test_tool_calls_and_speaker_normalization() -> None:
    result = next(stream_call_events([line(
        speaker="AGENT",
        tool_calls=[{"name": "lookup", "arguments": {"q": "x"}, "idempotency_key": "k"}],
    )]))
    assert result.event is not None
    assert result.event.speaker == "agent"
    assert result.event.tool_calls[0].name == "lookup"
    assert result.event.tool_calls[0].idempotency_key == "k"


def test_malformed_json_and_blank_line_yield_errors() -> None:
    results = list(stream_call_events(["{bad", "  \n"]))
    assert [result.error.error_code for result in results if result.error] == ["invalid_json", "blank_line"]
    assert results[0].error.line_no == 1
    assert results[1].error.line_no == 2


def test_missing_fields_yield_error() -> None:
    result = next(stream_call_events(['{"call_id":"x"}']))
    assert result.event is None
    assert result.error is not None
    assert result.error.error_code == "missing_field"


def test_invalid_speaker_and_confidence_yield_errors() -> None:
    results = list(stream_call_events([line(speaker="robot"), line(asr_confidence=1.2)]))
    assert all(result.event is None and result.error is not None for result in results)


def test_wrong_types_and_bad_tool_call_yield_errors() -> None:
    results = list(stream_call_events([
        line(seq_id=True),
        line(asr_confidence="high"),
        line(tool_calls=[{"name": "lookup", "arguments": []}]),
    ]))
    assert all(result.error is not None for result in results)


def test_load_wrapper_separates_events_and_errors(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    path.write_text(line() + "\nnot json\n", encoding="utf-8")
    events, errors = load_call_events(path)
    assert len(events) == 1
    assert len(errors) == 1
