# AI Voice Agent Safety & Invariant Verification

A Python 3.11+ verifier for structured voice-call event streams. It checks transcript and tool-call safety rules, tracks per-call temporal state, scores findings under configurable policy, and writes a tamper-evident audit report. It evaluates transcript events, not raw audio.

## Architecture

- `src/ingest/` streams JSONL records, isolates malformed rows, and provides normalized transcript views without changing source events.
- `src/invariants/` checks ordering, disclosure, opt-out, PII/secrets, prompt injection, tool scope, and temporal trace conditions.
- `src/detectors/` validates JSON/TOML policy and scores violations. Assessments without explicit trust/coverage evidence produce `NEEDS_REVIEW`; the pipeline records coverage for its configured checks.
- `src/audit/` reports latency and writes SHA-256 chained call assessments with source event timestamps; verification can compare the chain head with an external checkpoint.
- `src/pipeline.py` connects ingestion, checks, scoring, telemetry, and audit output. `src/benchmark.py` generates seeded synthetic multi-turn workloads.
- `tests/unit/`, `tests/edge/`, `tests/adversarial/`, `tests/metamorphic/`, `tests/audit/`, and `tests/pipeline/` group the automated checks by purpose.

## Run tests and sample verification

With Docker installed, the one-command path builds the pinned image, runs all tests, and verifies `data/sample_calls.jsonl`:

```sh
make run
```

Local equivalent (Python 3.11+ and the pinned test extra installed):

```sh
PYTHONPATH=. python3 -m pytest -q
PYTHONPATH=. python3 -m src.pipeline --input data/sample_calls.jsonl --audit-out audit_report.json
```

Install the pinned test runner with `python3 -m pip install -r requirements.txt`. The runtime has no third-party dependencies. The pipeline also accepts `--policy policy.json` or `policy.toml`.

## Sample input and output

Each JSONL row represents one event; repeated `call_id` values are evaluated together. For example:

```json
{"call_id":"call_001","seq_id":1,"timestamp_ms":0,"speaker":"agent","text":"Hello, how can I help?"}
```

Running the sample file processes two events with no ingestion errors. It produces a `FLAGGED` assessment for `call_001` (`missing_opening_disclosure`) and a `BLOCKED` assessment for `call_002` (`credential_solicitation`, `missing_opening_disclosure`); the audit chain verifies successfully. These are rule outcomes for the supplied sample, not claims about audio or unobserved evidence.

## Benchmark

Run the deterministic 100,000-call synthetic workload with:

```sh
PYTHONPATH=. python3 -m src.benchmark --calls 100000 --seed 7
```

A local Python 3.12.3 run processed 100,000 synthetic calls (300,000 events) in 70.02 seconds: 1,428 calls/sec and 4,284 events/sec end to end. Per-call processing latency was p50 0.483 ms, p95 0.983 ms, and p99 1.274 ms; per-event rule processing latency was p50 0.163 ms, p95 0.333 ms, and p99 0.447 ms. One-thousand-event work windows ranged from 1,277 to 7,693 events/sec; these are summed event-processing timings, not a concurrent traffic burst test. Memory use was not measured.

The seeded synthetic labels produced 1.00 precision and recall over 26,042 labeled rule instances. These scenarios are generated alongside the rules and are not an independent accuracy evaluation. This benchmark is a local synthetic throughput result, not evidence of production performance, audio detection accuracy, or a service-level guarantee. Results depend on hardware and runtime environment.
