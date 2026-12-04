Submission Header: Problem 4 - AI Voice Agent Safety & Invariant Verification

Candidate Name: Pranjal Kumar Shukla
Institution & Roll Identifier: VIT University | 23BAI10411
GitHub Repository Link: https://github.com/shukla-pranjal/yubi-voice-agent-safety
Frozen Git Commit SHA: `4a67604421cece1b5707bdbb05a2be05bde027bc` (implementation snapshot; metadata committed separately)

## 1. Problem Definition
Voice-agent calls can expose credentials, ignore opt-outs, follow injected instructions, or trigger unsafe tools. This project checks structured call-event streams against safety invariants and creates auditable risk assessments. The target workload is 100,000 calls per day; it is a design and benchmark target, not a production guarantee.

## 2. Solution Approach with usecase
Operators provide JSONL events. The pipeline validates and normalizes each record, evaluates deterministic transcript, state, temporal, and tool rules, then scores findings using configurable policy. A call with incomplete, untrusted, or missing evidence coverage is marked `NEEDS_REVIEW` rather than `PASS`.

## 3. User Interface Design wherever applicable
Run `make run` to build the pinned Docker image, execute the test suite, and verify the sample JSONL. The CLI also accepts `--input`, `--audit-out`, and optional `--policy` arguments. The report contains ingestion errors, risk assessments, telemetry, and hash-chain verification status.

## 4. System Architecture & Technical Approach
`src/ingest/` streams and normalizes events. `src/invariants/` checks ordering, per-call state, disclosure, opt-out, PII, injection, tool scope, and temporal traces. `src/detectors/` loads policy and produces risk verdicts with evidence coverage. `src/audit/` measures latency and writes canonical SHA-256 chained records with source event timestamps. The verifier can compare the final chain head to an externally retained checkpoint. `src/benchmark.py` generates seeded synthetic calls.

## 5. Invariants, Concurrency & Edge Conditions
State and sequence tracking are isolated by call ID. Duplicate or out-of-order events and repeated tool executions are reported. Sensitive actions require verification; opt-out and closure persist across later events. Invalid JSON is isolated from valid records, while stream errors lower evidence coverage. Tests include Unicode, ASR obfuscation, prompt injection, replay, partial coverage, and audit tampering.

## 6. Empirical Benchmarks & Performance Metrics
A seeded synthetic run processed 100,000 calls (300,000 events) in 70.02 seconds: 1,428 calls/sec and 4,284 events/sec. Per-call p50/p95/p99 latency was 0.483/0.983/1.274 ms; event-rule latency was 0.163/0.333/0.447 ms. Memory was not measured. Workload windows are not concurrent burst traffic. Generated labels yielded 1.00 precision/recall over 26,042 rule instances, but are not independent accuracy evidence or a production guarantee.

## 7. Trade-Off Analysis & Scalability Limits
Line-wise ingestion avoids retaining raw input, while per-call state, audit assessments, and exact latency samples grow with processed calls. Deterministic rules are explainable but cannot recognize every paraphrase. Policy values need calibration on representative labeled traffic. Audit-chain verification detects record changes and supports a trusted external head; secure checkpoint storage and access controls remain deployment responsibilities.

## 8. AI Assistance Audit Log (Mandatory)
ChatGPT/Codex assisted repository review, documentation, implementation, and tests. In an earlier review, Codex initially claimed the frozen SHA might not match the current tree, assuming it had to equal `HEAD`; inspection showed the cited SHA was an earlier implementation snapshot. This comparison review found audit findings had sequence IDs but omitted source timestamps; the pipeline now carries each event's timestamp into its hash-chained finding. The frozen SHA points to the implementation snapshot; this submission records it in a separate metadata commit. `make run` built the Docker image, passed 78 tests, and processed the sample with a valid audit chain; the 100,000-call benchmark also completed.
