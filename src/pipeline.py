"""End-to-end AI voice safety ingestion, invariant, scoring, and audit runner."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter_ns
from collections.abc import Iterable

from src.audit.logger import write_audit_log
from src.audit.telemetry import LatencyTelemetry
from src.detectors.policy import CallRiskAssessment, evaluate_call_risks
from src.detectors.policy_config import PolicyConfig, load_policy_config
from src.ingest.loader import stream_call_events
from src.ingest.normalizer import NormalizedEvent, normalize_event
from src.invariants.disclosure_optout import inspect_disclosure_optout
from src.invariants.ordering import InvariantPolicy, Violation, check_event
from src.invariants.pii_secrets import inspect_pii_secrets
from src.invariants.prompt_injection import inspect_prompt_injection
from src.invariants.state_machine import CallSessionTracker
from src.invariants.tool_scope import ToolScopePolicy, inspect_tool_scope


@dataclass
class PipelineRunResult:
    total_events: int
    ingestion_errors: list
    call_assessments: list[CallRiskAssessment]
    telemetry: dict
    ground_truth_rules: set[tuple[str, str]]


def _tool_scope_policy(policy: PolicyConfig) -> ToolScopePolicy:
    return ToolScopePolicy(
        allowed_tool_names=frozenset(policy.allowed_tools) if policy.allowed_tools is not None else None,
        default_max_amount=policy.max_tool_amount,
    )


def run_event_stream(
    source: Iterable[str] | Path,
    policy: PolicyConfig | None = None,
    telemetry: LatencyTelemetry | None = None,
) -> PipelineRunResult:
    """Run all checks over a path or line iterable, aggregating memory per call."""
    active_policy = policy or PolicyConfig()
    timing = telemetry or LatencyTelemetry()
    timing.start_run()
    trackers: dict[str, CallSessionTracker] = {}
    first_event_by_call: dict[str, NormalizedEvent] = {}
    low_asr_event_by_call: dict[str, NormalizedEvent] = {}
    last_event_by_call: dict[str, NormalizedEvent] = {}
    violations_by_call: dict[str, list[Violation]] = {}
    ingestion_errors = []
    ground_truth_rules: set[tuple[str, str]] = set()
    total_events = 0

    for result in stream_call_events(source):
        if result.error is not None:
            ingestion_errors.append(result.error)
            continue
        if result.event is None:
            continue
        event_started = perf_counter_ns()
        total_events += 1
        normalized = normalize_event(result.event, active_policy.asr_confidence_threshold)
        call_id = result.event.call_id
        tracker = trackers.setdefault(call_id, CallSessionTracker())
        first_event_by_call.setdefault(call_id, normalized)
        if result.event.asr_confidence < active_policy.asr_confidence_threshold:
            low_asr_event_by_call[call_id] = normalized
        last_event_by_call[call_id] = normalized
        findings = violations_by_call.setdefault(call_id, [])

        findings.extend(check_event(
            normalized,
            tracker,
            InvariantPolicy(sensitive_tool_names=frozenset(active_policy.sensitive_tools)),
        ))
        findings.extend(inspect_pii_secrets(normalized))
        findings.extend(inspect_prompt_injection(normalized, tracker))
        findings.extend(inspect_disclosure_optout(
            normalized,
            tracker,
            max_disclosure_seq=None,
            max_opening_turns=active_policy.max_disclosure_turn,
        ))
        findings.extend(inspect_tool_scope(normalized, tracker, _tool_scope_policy(active_policy)))
        labels = result.event.metadata.get("ground_truth_rules", ())
        if isinstance(labels, str):
            labels = (labels,)
        if isinstance(labels, (list, tuple, set)):
            ground_truth_rules.update((call_id, label) for label in labels if isinstance(label, str))
        timing.record_event_duration(call_id, perf_counter_ns() - event_started)

    # Calls that end without an explicit close are finalized against disclosure.
    for call_id, normalized in last_event_by_call.items():
        if not trackers[call_id].is_disclosed(call_id) and not any(
            finding.rule_id in {"missing_opening_disclosure", "late_opening_disclosure"}
            for finding in violations_by_call[call_id]
        ):
            event = normalized.event
            violations_by_call[call_id].append(Violation(
                call_id, event.seq_id, "missing_opening_disclosure", "high",
                "call ended without an AI or recording disclosure",
                "required call disclosure did not occur during the observed call",
            ))

    scoring_input = []
    for call_id, first_event in first_event_by_call.items():
        event_for_asr = low_asr_event_by_call.get(call_id, first_event)
        scoring_input.append((event_for_asr, violations_by_call[call_id]))
    assessments = evaluate_call_risks(scoring_input, active_policy)
    telemetry_summary = timing.finish_run(total_events, len(first_event_by_call))
    return PipelineRunResult(total_events, ingestion_errors, assessments, telemetry_summary, ground_truth_rules)


def run_pipeline(
    input_path: Path,
    audit_out: Path | None = None,
    policy_path: Path | None = None,
    telemetry: LatencyTelemetry | None = None,
) -> int:
    """Process a JSONL file and optionally write the structured audit report.

    Returns successfully ingested event count for compatibility with the earlier
    pipeline entry point.
    """
    policy = load_policy_config(policy_path)
    result = run_event_stream(input_path, policy, telemetry)
    if audit_out is not None:
        report = write_audit_log(
            audit_out,
            total_events=result.total_events,
            ingestion_errors=result.ingestion_errors,
            call_assessments=result.call_assessments,
            telemetry=result.telemetry,
        )
        chain_status = report["chain_valid"]
    else:
        chain_status = None
    print(
        f"Processed {result.total_events} call events from {input_path}; "
        f"{len(result.ingestion_errors)} ingestion errors; "
        f"calls/sec={result.telemetry['calls_per_sec']:.2f}; audit chain valid={chain_status}"
    )
    return result.total_events


def main() -> None:
    parser = argparse.ArgumentParser(description="Run voice safety verifier")
    parser.add_argument("--input", type=Path, default=Path("data/sample_calls.jsonl"))
    parser.add_argument("--audit-out", type=Path, default=Path("audit_report.json"))
    parser.add_argument("--policy", type=Path)
    args = parser.parse_args()
    run_pipeline(args.input, audit_out=args.audit_out, policy_path=args.policy)


if __name__ == "__main__":
    main()
