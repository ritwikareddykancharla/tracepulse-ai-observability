# TracePulse — Unified AI & ML Observability, Replay & Judge Calibration Platform

![TracePulse Excalidraw Architecture](docs/architecture.svg)

> **Live CloudFront Workbench:** https://d20riy1t4j9xz4.cloudfront.net · **Editable Excalidraw Source:** [docs/architecture.excalidraw](docs/architecture.excalidraw) · **Systems Design RFC:** [ARCHITECTURE.md](ARCHITECTURE.md)

`TracePulse` is an end-to-end internal AI & ML observability platform combining **OpenTelemetry `gen_ai.*` + `ml.*` instrumentation**, **priority ring-buffer backpressure**, **inline PII + Shannon-entropy secret scrubbing**, **trace-level tail-based sampling**, **deterministic Mock-MCP trajectory CI replay**, **shadow-traffic gateway routing**, and a **Generator -> Judge -> Rationale Reflector calibration loop**.

> **Rebrandable in 1 Line:** Platform naming is centralized in `BRAND` inside [`tracepulse/__init__.py`](tracepulse/__init__.py), and the live UI includes a header toggle to preview `TracePulse` vs. `AgentDen` via URL hash state.

---

## Empirical Benchmarks (Full 231.7 MB Hugging Face Parquet Corpus + Live Bedrock)

Benchmarked locally and on AWS against all **9 Parquet shards (`231.71 MB`)** of [`Exgentic/agent-llm-traces-v2`](https://huggingface.co/datasets/Exgentic/agent-llm-traces-v2) (`10,056` multi-step agent runs, `389,709` OTel spans, `10.95B` tokens across `Claude Opus 4.5`, `GPT-5.2`, `Gemini 3 Pro`, `DeepSeek-V3.2`, and `Kimi-K2.5`), [`ibm-research/lmcache-agentic-traces_Otel`](https://huggingface.co/datasets/ibm-research/lmcache-agentic-traces_Otel) (`767` OTel span trees), and [`sammshen/lmcache-agentic-traces`](https://huggingface.co/datasets/sammshen/lmcache-agentic-traces) (`24,880` long-horizon turns):

| Subsystem / Metric | Target SLO | Measured Result |
|---|---|---|
| **SDK Hot-Path Overhead (`p99`)** | `< 2.00 ms` | **`0.15 ms`** (`0.04 ms` under `HTTP 503` collector brownout) |
| **Collector Outage Priority Eviction** | `0` dropped `ERROR` spans | **`0` `ERROR` spans lost** (`OK` baseline spans evicted first) |
| **Full 9-Shard Parquet OLAP Rollup (`DuckDB`)** | `< 500 ms` | **`171 ms`** across `10,056` runs / `6` benchmarks |
| **Tail-Based Anomaly Capture Recall** | `100.0%` | **`100.0%`** (`100%` of failed, looping, & SLO-breaching runs kept; `95%` of healthy runs shed) |
| **Streaming Collector Throughput** | `> 25,000 spans/sec` | **`236,000+ spans/sec`** |
| **Judge Calibration (`Rationale Reflector v3.0`)** | Cohen's $\kappa \ge 0.80$ | **$\kappa = 0.900$** (`+0.27` lift over binary-label tuning; `FPR = 6.7%`) |

---

## Core Platform Capabilities

1. **Observability-by-Default Python & TypeScript SDKs (`tracepulse/sdk.py`, `packages/sdk-ts/index.ts`)**
   - Automatic parent-child trace context propagation across `asyncio.gather()` (`contextvars`) and Node/Bun `AsyncLocalStorage`.
   - Fixed-cap (`4,096` spans / `32 MB`) non-blocking ring buffer with automatic circuit breaker and `OK`-first priority shedding.
2. **Streaming OTel Collector, Inline VPC Scrubber & Tail Sampler (`tracepulse/collector.py`)**
   - Normalizes OTel `gen_ai.*` and classical `ml.*` schemas, detects `>= 3x` identical `(tool_name, args_sha256)` infinite retry loops, scrubs SSNs/emails/phones/JWTs + high-entropy secrets ($H(s) > 4.5$ bits/char), and fans out to pluggable `Langfuse` / `Arize Phoenix` / `OTLP` adapters.
3. **Hybrid Hot Analytical Store + SHA-256 Cold Blobs + Drift Engine (`tracepulse/storage_drift.py`)**
   - Separates compact hot span metadata (`ClickHouse MergeTree` DDL + `DuckDB` / `SQLite WAL`) from content-addressed `gzip` cold prompt blobs (`blob://sha256/<digest>.json.gz`).
   - Computes 10-bin Population Stability Index (`PSI`), exact two-sample Kolmogorov-Smirnov (`KS`) $D$-statistic & $p$-value, and 10-bin Expected Calibration Error (`ECE`) reliability curves.
4. **Deterministic Mock-MCP Trajectory Replay & Failure Clustering (`tracepulse/replay_cluster.py`)**
   - Extracts replayable fixtures from production traces, mocks tool outputs deterministically by `(tool_name, canonical_args_hash)` with Jaccard fallback, catches step bloat and schema hallucinations at \$0 tool cost, and clusters failure rationales via TF-IDF `k-means++` into a GitHub Actions PR Markdown report.
5. **Generator -> Judge -> Reflector Lifecycle & HITL Drift Queue (`tracepulse/judge_reflector.py`)**
   - Scores trajectories via Amazon Bedrock `us.amazon.nova-micro-v1:0` (Judge) and synthesizes rubric patches via `us.amazon.nova-lite-v1:0` (Reflector), backed by a weekly `2%` stratified HITL review queue that alerts whenever rolling $\kappa < 0.80$.
6. **VPC Shadow-Traffic AI Gateway (`tracepulse/shadow_gateway.py`)**
   - Enforces inline VPC PII redaction prior to external LLM dispatch, per-team daily USD/token budgets, circuit-breaker fallback routing, and asynchronous `5%` candidate shadow evaluation.

---

## Quickstart

```bash
# 1. Run Python & TypeScript unit/integration test suites
python3 -m unittest discover -s tests -v
node packages/sdk-ts/test_sdk.mjs

# 2. Download full 232 MB Hugging Face Parquet corpus & run full benchmark suite
uv run --with pyarrow --with duckdb --with boto3 python3 benchmarks/run_benchmarks.py

# 3. Launch the interactive local Workbench UI + API server
python3 -m tracepulse.cli serve --port 8795
```

---

## Repository Layout

- `tracepulse/` — Core Python SDK, OTel collector, tail sampler, hybrid store, drift math, Mock-MCP replay, Judge/Reflector, Shadow Gateway, CLI, and Lambda/HTTP server
- `packages/sdk-ts/` — Companion TypeScript OTel `gen_ai.*` SDK (`AsyncLocalStorage` + priority ring buffer)
- `web/` — Interactive 6-plane Observability Workbench (`index.html`, Excalidraw `architecture.svg`, `architecture.excalidraw`)
- `benchmarks/` — Full 232 MB Parquet + DuckDB + live Bedrock benchmark harness and `latest_results.json`
- `docs/` — Hand-drawn Excalidraw architecture board (`architecture.excalidraw` & `architecture.svg`)
- `.github/workflows/trajectory-eval-ci.yml` — Automated OTel contract, Mock-MCP trajectory diff, and Judge calibration CI gate
- `infra/deploy_cloudfront.sh` — Serverless AWS CloudFront + Private S3 (OAC) + Lambda deployment script
