import json

from src.audit.telemetry import LatencyTelemetry, percentile, wilson_interval
from src.benchmark import _metrics, generate_synthetic_events, run_benchmark


def test_percentile_uses_linear_interpolation() -> None:
    values = [0, 10, 20, 30]
    assert percentile(values, 0.0) == 0
    assert percentile(values, 0.5) == 15
    assert round(percentile(values, 0.95), 8) == 28.5
    assert percentile([], 0.99) == 0


def test_synthetic_generation_is_seed_deterministic_and_valid_jsonl() -> None:
    first = list(generate_synthetic_events(12, seed=91, violation_rate=0.5))
    second = list(generate_synthetic_events(12, seed=91, violation_rate=0.5))
    assert first == second
    assert len(first) == 36
    assert all(isinstance(json.loads(line), dict) for line in first)


def test_precision_recall_f1_calculation() -> None:
    truth = {("a", "one"), ("b", "two"), ("c", "three")}
    detected = {("a", "one"), ("b", "extra"), ("z", "other")}
    metrics = _metrics(truth, detected)
    assert metrics.true_positives == 1
    assert metrics.false_positives == 2
    assert metrics.false_negatives == 2
    assert metrics.precision == 1 / 3
    assert metrics.recall == 1 / 3
    assert metrics.f1 == 1 / 3


def test_wilson_intervals_and_rule_stratum_slices():
    truth = {("a", "credential"), ("b", "injection"), ("c", "credential")}
    detected = {("a", "credential"), ("b", "injection"), ("x", "credential")}
    metrics = _metrics(truth, detected, {"a": "seen", "b": "heldout", "c": "seen", "x": "heldout"})
    assert metrics.support == 3
    assert 0 <= metrics.precision_ci95[0] <= metrics.precision <= metrics.precision_ci95[1] <= 1
    assert set(metrics.per_rule) == {"credential", "injection"}
    assert metrics.per_rule["credential"]["support"] == 2
    assert set(metrics.by_stratum) == {"seen", "heldout"}
    assert metrics.by_stratum["seen"]["false_negatives"] == 1
    assert wilson_interval(0, 0) == (0.0, 1.0)
    low, high = wilson_interval(5, 5)
    assert 0 < low <= 1 <= high


def test_fast_benchmark_smoke_has_throughput_and_burst_stats() -> None:
    summary = run_benchmark(calls=30, seed=13, violation_rate=1.0, burst_window_size=20)
    assert summary.calls == 30
    assert summary.events == 90
    assert summary.planted_violation_calls == 30
    assert summary.telemetry["calls_per_sec"] > 0
    assert summary.telemetry["events_per_sec"] > 0
    assert summary.telemetry["projected_daily_call_capacity"] > 0
    assert summary.telemetry["event_latency"]["p99_ms"] >= summary.telemetry["event_latency"]["p50_ms"]
    assert summary.telemetry["event_latency"]["p99_ns"] >= summary.telemetry["event_latency"]["p95_ns"]
    assert summary.telemetry["event_latency"]["tail_ratio_p95_p50"] >= 1
    assert summary.telemetry["daily_call_target"] == 100_000
    assert summary.total_runtime_seconds < 180
    assert summary.telemetry["burst_windows"]
    assert summary.detection.true_positives > 0
    assert summary.detection.per_rule
    assert summary.detection.by_stratum
    assert summary.telemetry["elapsed_ms"] < 180_000


def test_telemetry_collects_event_call_and_chunk_latency() -> None:
    telemetry = LatencyTelemetry(burst_window_size=2)
    telemetry.start_run()
    telemetry.record_event_duration("a", 1_000_000)
    telemetry.record_event_duration("a", 2_000_000)
    telemetry.record_event_duration("b", 3_000_000)
    summary = telemetry.finish_run(total_events=3, total_calls=2)
    assert summary["event_latency"]["mean_ms"] == 2
    assert summary["event_latency"]["p50_ns"] == 2_000_000
    assert summary["event_latency"]["tail_ratio_p95_p50"] > 1
    assert summary["call_processing_latency"]["max_ms"] == 3
    assert len(summary["burst_windows"]) == 2
