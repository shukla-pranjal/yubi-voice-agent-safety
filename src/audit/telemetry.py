"""Exact latency percentiles and throughput telemetry."""

from dataclasses import dataclass, field
import math
from time import perf_counter_ns
from typing import Any

DAILY_CALL_TARGET = 100_000


def wilson_interval(successes: int, trials: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score confidence interval for a binomial rate (95% by default)."""
    if trials < 0 or successes < 0 or successes > trials:
        raise ValueError("successes and trials must satisfy 0 <= successes <= trials")
    if trials == 0:
        return (0.0, 1.0)
    rate = successes / trials
    denom = 1.0 + z * z / trials
    centre = (rate + z * z / (2 * trials)) / denom
    half = z * math.sqrt(rate * (1 - rate) / trials + z * z / (4 * trials * trials)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def percentile(values: list[int] | tuple[int, ...], quantile: float) -> float:
    """Return an exact linearly interpolated percentile of nanosecond samples."""
    if not 0.0 <= quantile <= 1.0:
        raise ValueError("quantile must be between 0.0 and 1.0")
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(ordered[lower])
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def _latency_stats(samples_ns: list[int]) -> dict[str, float]:
    if not samples_ns:
        return {
            "p50_ns": 0.0, "p95_ns": 0.0, "p99_ns": 0.0, "tail_ratio_p95_p50": 0.0,
            "p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0,
            "mean_ms": 0.0, "min_ms": 0.0, "max_ms": 0.0,
        }
    p50_ns = percentile(samples_ns, 0.50)
    p95_ns = percentile(samples_ns, 0.95)
    p99_ns = percentile(samples_ns, 0.99)
    scale = 1_000_000
    return {
        "p50_ns": p50_ns,
        "p95_ns": p95_ns,
        "p99_ns": p99_ns,
        "tail_ratio_p95_p50": p95_ns / p50_ns if p50_ns else 0.0,
        "p50_ms": p50_ns / scale,
        "p95_ms": p95_ns / scale,
        "p99_ms": p99_ns / scale,
        "mean_ms": sum(samples_ns) / len(samples_ns) / scale,
        "min_ms": min(samples_ns) / scale,
        "max_ms": max(samples_ns) / scale,
    }


@dataclass
class LatencyTelemetry:
    """Collect per-event/per-call durations and chunked burst windows."""

    burst_window_size: int = 1000
    event_latencies_ns: list[int] = field(default_factory=list)
    call_latencies_ns: list[int] = field(default_factory=list)
    burst_windows: list[dict[str, float | int]] = field(default_factory=list)
    elapsed_ns: int = 0
    _run_started_ns: int | None = field(default=None, init=False, repr=False)
    _call_work_ns: dict[str, int] = field(default_factory=dict, init=False, repr=False)
    _window_event_count: int = field(default=0, init=False, repr=False)
    _window_duration_ns: int = field(default=0, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.burst_window_size < 1:
            raise ValueError("burst_window_size must be positive")

    def start_run(self) -> None:
        self._run_started_ns = perf_counter_ns()

    def record_event_duration(self, call_id: str, duration_ns: int) -> None:
        duration_ns = max(0, duration_ns)
        self.event_latencies_ns.append(duration_ns)
        self._call_work_ns[call_id] = self._call_work_ns.get(call_id, 0) + duration_ns
        self._window_event_count += 1
        self._window_duration_ns += duration_ns
        if self._window_event_count >= self.burst_window_size:
            self._flush_window()

    def _flush_window(self) -> None:
        if not self._window_event_count:
            return
        duration = self._window_duration_ns
        self.burst_windows.append({
            "events": self._window_event_count,
            "duration_ms": duration / 1_000_000,
            "events_per_sec": self._window_event_count * 1_000_000_000 / duration if duration else 0.0,
        })
        self._window_event_count = 0
        self._window_duration_ns = 0

    def finish_run(self, total_events: int, total_calls: int) -> dict[str, Any]:
        if self._run_started_ns is not None:
            self.elapsed_ns = max(0, perf_counter_ns() - self._run_started_ns)
        self._flush_window()
        self.call_latencies_ns.extend(self._call_work_ns.values())
        elapsed = self.elapsed_ns
        elapsed_seconds = elapsed / 1_000_000_000
        events_per_sec = total_events / elapsed_seconds if elapsed_seconds else 0.0
        calls_per_sec = total_calls / elapsed_seconds if elapsed_seconds else 0.0
        burst_rates = [float(window["events_per_sec"]) for window in self.burst_windows]
        return {
            "units": "milliseconds",
            "elapsed_ms": elapsed / 1_000_000,
            "total_events": total_events,
            "total_calls": total_calls,
            "event_latency": _latency_stats(self.event_latencies_ns),
            "call_processing_latency": _latency_stats(self.call_latencies_ns),
            "events_per_sec": events_per_sec,
            "calls_per_sec": calls_per_sec,
            "projected_daily_call_capacity": calls_per_sec * 86_400,
            "daily_call_target": DAILY_CALL_TARGET,
            "daily_capacity_target_ratio": calls_per_sec * 86_400 / DAILY_CALL_TARGET,
            "daily_capacity_meets_target": calls_per_sec * 86_400 >= DAILY_CALL_TARGET,
            "burst_windows": list(self.burst_windows),
            "burst_events_per_sec_min": min(burst_rates, default=0.0),
            "burst_events_per_sec_max": max(burst_rates, default=0.0),
        }
