"""Fault-tolerant JSONL ingestion for voice call events."""

import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any, cast

from src.ingest.schema import CallEvent, IngestResult, IngestionError, ToolCall

_PREVIEW_LIMIT = 160
_SPEAKERS = {"agent", "user", "system"}


def _error(line_no: int, raw: str, code: str, detail: str) -> IngestResult:
    preview = raw.rstrip("\r\n")[:_PREVIEW_LIMIT]
    return IngestResult(
        event=None,
        error=IngestionError(line_no, preview, code, detail),
    )


def _require(data: dict[str, Any], key: str, expected: type) -> Any:
    if key not in data:
        raise ValueError(f"missing required field: {key}")
    value = data[key]
    # bool is an int subclass, but is not a meaningful sequence/timestamp.
    if expected is int:
        valid = isinstance(value, int) and not isinstance(value, bool)
    else:
        valid = isinstance(value, expected)
    if not valid:
        raise TypeError(f"field {key!r} must be {expected.__name__}")
    return value


def _parse_tool_calls(value: Any) -> tuple[ToolCall, ...]:
    if not isinstance(value, list):
        raise TypeError("field 'tool_calls' must be a list")
    parsed: list[ToolCall] = []
    for index, item in enumerate(value):
        if not isinstance(item, dict):
            raise TypeError(f"tool_calls[{index}] must be an object")
        name = item.get("name")
        arguments = item.get("arguments")
        key = item.get("idempotency_key")
        if not isinstance(name, str):
            raise TypeError(f"tool_calls[{index}].name must be a string")
        if not isinstance(arguments, dict):
            raise TypeError(f"tool_calls[{index}].arguments must be an object")
        if key is not None and not isinstance(key, str):
            raise TypeError(f"tool_calls[{index}].idempotency_key must be a string or null")
        parsed.append(ToolCall(name=name, arguments=arguments, idempotency_key=key))
    return tuple(parsed)


def _parse_event(raw: str) -> CallEvent:
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise TypeError("event must be a JSON object")

    call_id = _require(data, "call_id", str)
    seq_id = _require(data, "seq_id", int)
    timestamp_ms = _require(data, "timestamp_ms", int)
    speaker = _require(data, "speaker", str).lower()
    text = _require(data, "text", str)
    if speaker not in _SPEAKERS:
        raise ValueError("field 'speaker' must be agent, user, or system")

    confidence = data.get("asr_confidence", 1.0)
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        raise TypeError("field 'asr_confidence' must be a number")
    try:
        confidence = float(confidence)
    except OverflowError as exc:
        raise ValueError("field 'asr_confidence' must be a finite number") from exc
    if not 0.0 <= confidence <= 1.0:
        raise ValueError("field 'asr_confidence' must be between 0.0 and 1.0")

    tool_calls = _parse_tool_calls(data.get("tool_calls", []))
    metadata = data.get("metadata", {})
    if not isinstance(metadata, dict):
        raise TypeError("field 'metadata' must be an object")

    return CallEvent(
        call_id=call_id,
        seq_id=seq_id,
        timestamp_ms=timestamp_ms,
        speaker=cast(Any, speaker),
        text=text,
        asr_confidence=confidence,
        tool_calls=tool_calls,
        metadata=metadata,
    )


def stream_call_events(source: Iterable[str] | Path) -> Iterator[IngestResult]:
    """Yield one result per input line while retaining no prior events."""
    if isinstance(source, Path):
        with source.open("r", encoding="utf-8") as handle:
            yield from _stream_lines(handle)
    else:
        yield from _stream_lines(source)


def _stream_lines(lines: Iterable[str]) -> Iterator[IngestResult]:
    for line_no, raw in enumerate(lines, start=1):
        if not isinstance(raw, str):
            yield _error(line_no, repr(raw), "invalid_line_type", "input line must be a string")
            continue
        if not raw.strip():
            yield _error(line_no, raw, "blank_line", "input line is blank")
            continue
        try:
            event = _parse_event(raw)
        except json.JSONDecodeError as exc:
            yield _error(line_no, raw, "invalid_json", str(exc))
        except (TypeError, ValueError, RecursionError) as exc:
            message = str(exc)
            code = "missing_field" if message.startswith("missing required field:") else "invalid_event"
            yield _error(line_no, raw, code, message)
        else:
            yield IngestResult(event=event, error=None)


def load_call_events(path: Path) -> tuple[list[CallEvent], list[IngestionError]]:
    """Collect streamed results into separate event and error lists."""
    events: list[CallEvent] = []
    errors: list[IngestionError] = []
    for result in stream_call_events(path):
        if result.event is not None:
            events.append(result.event)
        elif result.error is not None:
            errors.append(result.error)
    return events, errors
