"""Immutable records used by the streaming event ingester."""

from dataclasses import dataclass, field
from typing import Any, Literal


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict[str, Any]
    idempotency_key: str | None = None


@dataclass(frozen=True)
class CallEvent:
    call_id: str
    seq_id: int
    timestamp_ms: int
    speaker: Literal["agent", "user", "system"]
    text: str
    asr_confidence: float = 1.0
    tool_calls: tuple[ToolCall, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class IngestionError:
    line_no: int
    raw_preview: str
    error_code: str
    detail: str


@dataclass(frozen=True)
class IngestResult:
    event: CallEvent | None
    error: IngestionError | None
