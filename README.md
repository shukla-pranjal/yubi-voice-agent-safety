# AI Voice Agent Safety & Invariant Verification

Verifies voice-agent event streams for transcript risks, unsafe tool actions, call-state violations, and prompt-injection drift. The JSONL loader streams one record at a time; per-call state is isolated, findings receive configurable risk scores, and the final report contains a SHA-256 chained audit ledger.

## Architecture

- `src/ingest/` defines immutable event records, fault-tolerant JSONL ingestion, and transcript normalization.
- `src/invariants/` checks call ordering, disclosure and opt-out, PII/secrets, prompt injection, tool scope, and per-call state.
- `src/detectors/` loads validated JSON/TOML policy and scores call risk.
- `src/audit/` writes verifiable audit chains and latency telemetry.
- `src/pipeline.py` wires ingestion through audit output; `src/benchmark.py` generates seeded adversarial workloads.
- `tests/` covers unit, fault-tolerance, adversarial, pipeline, audit, policy, and benchmark behavior.

## One-command run

With Docker installed, build the pinned container, run all tests, and verify the sample stream with one command:

```sh
make run
```

The container writes `audit_report.json` internally and prints event, ingestion-error, throughput, and chain status. The default evaluation input is `data/sample_calls.jsonl`.

For direct local execution after installing the pinned test extra, run `python -m pytest` and `python -m src.pipeline --input data/sample_calls.jsonl --audit-out audit_report.json`. The pipeline accepts `--policy path.json` or `path.toml`; the benchmark runs with `python -m src.benchmark --calls 100000 --seed 7`.

Python 3.11+ is required. Runtime code uses only the standard library; the test dependencies and container base image are pinned.
