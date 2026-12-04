Submission Header: Problem 4 - AI Voice Agent Safety & Invariant Verification

Candidate Name: Pranjal Kumar Shukla
Institution & Roll Identifier: VIT University | 23BAI10411
GitHub Repository Link: https://github.com/shukla-pranjal/yubi-voice-agent-safety
Frozen Git Commit SHA: `21fad731f65bd88782b35e8d8f3045f336fbdcce`

## 1. Problem Definition
Voice-agent calls can expose credentials, ignore opt-outs, follow injected instructions, or trigger unsafe tools. This project checks structured call-event streams against safety invariants and creates auditable risk assessments. The target workload is 100,000 calls per day; it is a design and benchmark target, not a production guarantee.

## 2. Solution Approach with usecase
Operators provide JSONL events. The pipeline validates and normalizes each record, evaluates deterministic transcript, state, temporal, and tool rules, then scores findings using configurable policy. A call with incomplete, untrusted, or missing evidence coverage is marked `NEEDS_REVIEW` rather than `PASS`.

## 3. User Interface Design wherever applicable
Run `make run` to build the pinned Docker image, execute the test suite, and verify the sample JSONL. The CLI also accepts `--input`, `--audit-out`, and optional `--policy` arguments. The report contains ingestion errors, risk assessments, telemetry, and hash-chain verification status.

## 4. System Architecture & Technical Approach
`src/ingest/` streams and normalizes events. `src/invariants/` checks ordering, per-call state, disclosure, opt-out, PII, injection, tool scope, and temporal traces. `src/detectors/` loads policy and produces risk verdicts with evidence coverage. `src/audit/` measures latency and writes canonical SHA-256 chained records. The verifier can compare the final chain head to an externally retained checkpoint. `src/benchmark.py` generates seeded synthetic calls.

## 5. Invariants, Concurrency & Edge Conditions
State and sequence tracking are isolated by call ID. Duplicate or out-of-order events and repeated tool executions are reported. Sensitive actions require verification; opt-out and closure persist across later events. Invalid JSON is isolated from valid records, while stream errors lower evidence coverage. Tests include Unicode, ASR obfuscation, prompt injection, replay, partial coverage, and audit tampering.

## 6. Empirical Benchmarks & Performance Metrics
A seeded 100,000-call synthetic command processed approximately 300,000 events in 125.22 seconds wall time in the available Python 3.12.3 environment. The harness reports p50/p95/p99 event and call latency, throughput, burst windows, projected capacity, per-rule Wilson intervals, and workload slices. Generated scenarios validate workload execution and detector accounting; they are not independent evidence of real-world accuracy or a production service-level guarantee.

## 7. Trade-Off Analysis & Scalability Limits
Line-wise ingestion avoids retaining raw input, while per-call state, audit assessments, and exact latency samples grow with processed calls. Deterministic rules are explainable but cannot recognize every paraphrase. Policy values need calibration on representative labeled traffic. Audit-chain verification detects record changes and supports a trusted external head; secure checkpoint storage and access controls remain deployment responsibilities.

## 8. AI Assistance Audit Log (Mandatory)
AI assistance supported implementation, review, and test writing. Verification for this version: 78 tests passed. The frozen Git commit SHA remains a placeholder until the final repository freeze.
