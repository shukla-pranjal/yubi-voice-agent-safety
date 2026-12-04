Submission Header: Problem 4 - AI Voice Agent Safety & Invariant Verification

Candidate Name: [Full Name]
Institution & Roll Identifier: [Institution | Roll Number]
GitHub Repository Link: [Repository URL]
Frozen Git Commit SHA: [FROZEN_COMMIT_SHA — fill after final commit]

## 1. Problem Definition
Voice-agent calls can expose credentials, mishandle opt-outs, follow injected instructions, or invoke unsafe tools. This project validates event streams at a target scale of 100,000 daily calls while preserving an auditable record of each call's risk assessment.

## 2. Solution Approach with usecase
Operators stream JSONL events through validation and normalization. Per-call state tracks sequence order, disclosure, verification, opt-out, tool identities, and injection signals. Deterministic detectors emit structured violations; policy weights produce PASS, FLAGGED, or BLOCKED assessments for audit review.

## 3. User Interface Design wherever applicable
The CLI accepts `--input`, `--audit-out`, and optional `--policy`. `make run` builds the pinned container, runs the full test suite, and verifies the sample data. Reports contain ingestion errors, call assessments, telemetry, and a verifiable hash chain.

## 4. System Architecture & Technical Approach
`src/ingest/` parses and normalizes events. `src/invariants/` checks ordering, state transitions, disclosure, opt-out, PII, prompt injection, and tool scope. `src/detectors/` validates JSON/TOML policy and scores risk. `src/audit/` measures latency and writes SHA-256 chained records. The benchmark streams seeded synthetic workloads without storing every transcript.

## 5. Invariants, Concurrency & Edge Conditions
State is keyed by arbitrary call ID, so interleaved calls do not share status. Sequence numbers must increase; duplicate tool keys or identical unkeyed calls are flagged. Sensitive actions require verification, terminal states block follow-up actions, and errors on malformed lines do not stop valid events. Tests cover Unicode, ASR obfuscation, injection, opt-out, and tampered audit chains.

## 6. Empirical Benchmarks & Performance Metrics
A seeded 100,000-call run processed 300,000 events in about 62 seconds in the available Python 3.12 environment: approximately 4,838 events/second and 1,613 calls/second. Event latency was p50 0.139 ms, p95 0.310 ms, and p99 0.430 ms. The planted workload achieved precision, recall, and F1 of 1.0. These are local measurements, not production guarantees.

## 7. Trade-Off Analysis & Scalability Limits
Streaming ingestion avoids retaining raw input, while telemetry retains latency samples and state/audit summaries scale with call count. Regex-based checks are explainable and deterministic but cannot understand every paraphrase. Policy thresholds and tool allowlists are configurable; production deployment should calibrate them on representative labeled traffic and apply external access controls to audit files.

## 8. AI Assistance Audit Log (Mandatory)
AI assistance helped implement and test the pipeline. The audit log records diagnosed issues and fixes, including numeric overflow, cardinal-number parsing, opt-out solicitation coverage, floating-point percentile assertions, and integration edge cases. The final repository test suite passes; the frozen commit SHA is intentionally left as a placeholder until commit creation.
