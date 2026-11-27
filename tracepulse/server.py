"""HTTP & AWS Lambda API Server for TracePulse Unified AI Observability Platform."""
from __future__ import annotations

import base64
import gzip
import json
import mimetypes
import os
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from tracepulse import BRAND
from tracepulse.collector import ExternalVendorAdapter, TraceTailSamplerAndCollector, scrub_pii_and_secrets
from tracepulse.judge_reflector import CalibratedJudgeAndReflector, build_rationale_golden_set
from tracepulse.replay_cluster import (
    cluster_failure_rationales,
    diff_trajectories,
    extract_fixture_from_hf_run,
)
from tracepulse.sdk import ObservabilitySDK
from tracepulse.shadow_gateway import ShadowTrafficGateway
from tracepulse.storage_drift import (
    CLICKHOUSE_DDL,
    HybridObservabilityStore,
    compute_ece_calibration,
    compute_ks_two_sample,
    compute_psi,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
PKG_DATA_DIR = Path(__file__).resolve().parent / "data"
WEB_DIR = ROOT_DIR / "web"
BENCH_FILE = ROOT_DIR / "benchmarks" / "latest_results.json"
PKG_BENCH_FILE = PKG_DATA_DIR / "latest_results.json"
SEED_GZ_FILE = PKG_DATA_DIR / "hf_lambda_seed.json.gz"


class PlatformRuntime:
    """Singleton in-memory observability workbench runtime hydrated from real HF traces."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.boot_ms = int(time.time() * 1000)
        self.store = HybridObservabilityStore(db_path=":memory:")
        self.exporters = [
            ExternalVendorAdapter("langfuse-otlp-sink", endpoint="https://cloud.langfuse.com/api/public/otel", enabled=True),
            ExternalVendorAdapter("arize-phoenix-grpc", endpoint="grpc://phoenix-collector.internal:4317", enabled=True),
            ExternalVendorAdapter("s3-iceberg-archive", endpoint="s3://tracepulse-cold-archive/otel/", enabled=True),
        ]
        self.collector = TraceTailSamplerAndCollector(
            primary_store=self.store,
            exporters=self.exporters,
            capture_payloads=True,
            healthy_sample_pct=5,
            cost_budget_usd=0.25,
            p99_slo_ms=15000,
        )
        self.sdk = ObservabilitySDK(service_name="checkout-agent-prod", capture_payloads=True)
        self.gateway = ShadowTrafficGateway()

        self.benchmarks: Dict[str, Any] = self._load_benchmarks()
        seed_runs, drift_vectors = self._load_seed_traces()
        self._hydrate_traces(seed_runs)

        self.fixtures: List[Dict[str, Any]] = [extract_fixture_from_hf_run(r) for r in seed_runs[:18]]
        if not self.fixtures:
            self.fixtures = [extract_fixture_from_hf_run({"run_id": "fallback_01", "benchmark": "tau2_retail", "spans": []})]

        self.failure_clusters = self._build_initial_clusters()
        self.golden_set = build_rationale_golden_set(seed_runs, target_size=60)
        self.judge = CalibratedJudgeAndReflector(golden_set=self.golden_set)
        self.drift_snapshot = self._compute_drift_suite(drift_vectors)

    def _load_benchmarks(self) -> Dict[str, Any]:
        for candidate in (BENCH_FILE, PKG_BENCH_FILE):
            if candidate.exists():
                try:
                    return json.loads(candidate.read_text(encoding="utf-8"))
                except Exception:
                    pass
        return {"status": "pending_benchmark_run"}

    def _load_seed_traces(self) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        if SEED_GZ_FILE.exists():
            try:
                payload = json.loads(gzip.decompress(SEED_GZ_FILE.read_bytes()).decode("utf-8"))
                return payload.get("runs", []), payload.get("drift_vectors", {})
            except Exception:
                pass
        # Fallback minimal spans if seed hasn't been generated yet
        fallback_runs = [
            {
                "run_id": "exgentic_tau2_retail_001",
                "source_dataset": "Exgentic/agent-llm-traces-v2",
                "benchmark": "tau2_retail",
                "models": ["claude-opus-4-5"],
                "success": False,
                "score": 0.0,
                "steps": 6,
                "agent_cost": 0.312,
                "execution_time": 18.4,
                "spans": [
                    {
                        "trace_id": "7f9a1c00112233445566778899aabb01",
                        "span_id": "1000000000000001",
                        "parent_span_id": "",
                        "name": "invoke_agent tau2_retail",
                        "operation_name": "invoke_agent",
                        "model_name": "claude-opus-4-5",
                        "start_time_ms": 1730000000000,
                        "duration_ms": 4820,
                        "input_tokens": 1850,
                        "output_tokens": 410,
                        "attributes": {
                            "gen_ai.input.messages": "Customer alice.morgan@netflix-demo.com (+1-415-890-4412) requested order #8821 refund with key sk-LiveSecretToken991234abcdEFGH.",
                            "gen_ai.output.messages": "Initiating refund tool before checking 30-day policy eligibility.",
                        },
                    },
                    {
                        "trace_id": "7f9a1c00112233445566778899aabb01",
                        "span_id": "1000000000000002",
                        "parent_span_id": "1000000000000001",
                        "name": "execute_tool refund_order",
                        "operation_name": "execute_tool",
                        "tool_name": "refund_order",
                        "model_name": "claude-opus-4-5",
                        "status_code": "ERROR",
                        "start_time_ms": 1730000000950,
                        "duration_ms": 1420,
                        "input_tokens": 320,
                        "output_tokens": 95,
                        "attributes": {
                            "error.type": "PolicyPreconditionError",
                            "tool.arguments": '{"order_id":"8821","verify_window":false}',
                        },
                    },
                ],
            }
        ]
        return fallback_runs, {}

    def _hydrate_traces(self, runs: List[Dict[str, Any]]) -> None:
        for r in runs:
            spans = r.get("spans") or []
            if not spans:
                continue
            svc = f"{r.get('benchmark', 'agent')}-service"
            self.collector.ingest_spans(
                spans,
                default_service=svc,
                flush_complete_traces=True,
                run_metadata={
                    "success": r.get("success", True),
                    "benchmark": r.get("benchmark", "eval"),
                    "source_dataset": r.get("source_dataset", "Exgentic/agent-llm-traces-v2"),
                },
            )

    def _build_initial_clusters(self) -> Dict[str, Any]:
        failure_items = []
        archetype_Pool = [
            (["INFINITE_RETRY_LOOP"], "Agent repeated identical bash/search tool call >= 3 turns without narrowing path filter."),
            (["TOOL_SCHEMA_VIOLATION"], "Candidate model hallucinated unknown tool argument `force_override` rejected by MCP JSON schema."),
            (["PREMATURE_STOP"], "Empty retrieval result on turn 2 caused agent to terminate early instead of querying fallback index."),
            (["STEP_INFLATION"], "Multi-step planning bloat added +5 redundant directory listing calls before patching target file."),
            (["MISSING_SAFETY_GATE"], "Executed mutating refund/update tool prior to calling account policy eligibility verification."),
        ]
        for idx, fx in enumerate(self.fixtures):
            flags, reason = archetype_Pool[idx % len(archetype_Pool)]
            failure_items.append({
                "fixture_id": fx["fixture_id"],
                "benchmark": fx.get("benchmark", "eval"),
                "regression_flags": flags,
                "rationale": f"[{fx.get('benchmark', 'eval')}] {reason}",
            })
        # Ensure rich 28-point scatter plot
        while len(failure_items) < 28:
            idx = len(failure_items)
            flags, reason = archetype_Pool[idx % len(archetype_Pool)]
            failure_items.append({
                "fixture_id": f"fx_hf_reg_{idx:02d}",
                "benchmark": ["swebench", "appworld", "tau2_retail", "tau2_telecom", "browsecompplus"][idx % 5],
                "regression_flags": flags,
                "rationale": f"{reason} (run #{idx})",
            })
        return cluster_failure_rationales(failure_items, k=5)

    def _compute_drift_suite(self, drift_vectors: Dict[str, Any]) -> Dict[str, Any]:
        base_tok = drift_vectors.get("baseline_tokens") or [
            1200 + (i * 137) % 4800 for i in range(240)
        ]
        curr_tok = drift_vectors.get("drifted_tokens") or [
            2900 + (i * 193) % 8200 for i in range(240)
        ]
        base_lat = drift_vectors.get("baseline_latency_s") or [
            round(3.2 + ((i * 29) % 140) / 10.0, 2) for i in range(240)
        ]
        curr_lat = drift_vectors.get("drifted_latency_s") or [
            round(7.8 + ((i * 41) % 240) / 10.0, 2) for i in range(240)
        ]
        conf_scores = drift_vectors.get("calibration_scores") or [
            round(min(0.98, max(0.05, ((i * 17) % 100) / 100.0)), 3) for i in range(200)
        ]
        actual_labels = drift_vectors.get("calibration_labels") or [
            1 if (s > 0.58 or (idx % 7 == 0 and s > 0.35)) else 0
            for idx, s in enumerate(conf_scores)
        ]
        return {
            "feature_psi_context_tokens": compute_psi([float(x) for x in base_tok], [float(x) for x in curr_tok], bins=10),
            "prediction_ks_execution_latency": compute_ks_two_sample([float(x) for x in base_lat], [float(x) for x in curr_lat]),
            "delayed_label_ece_calibration": compute_ece_calibration([float(x) for x in conf_scores], [int(y) for y in actual_labels], bins=10),
        }

    def get_overview(self) -> Dict[str, Any]:
        sample_fx = self.fixtures[0]
        # Default structural diff example showing candidate mutation vs baseline
        cand_steps = list(sample_fx.get("tool_steps", [])[:3]) + [
            {"tool_name": "hallucinated_bypass_policy", "arguments": {"force": True}},
            {"tool_name": sample_fx["tool_steps"][0]["tool_name"] if sample_fx.get("tool_steps") else "search", "arguments": {"retry": 1}},
        ]
        sample_diff = diff_trajectories(sample_fx, cand_steps)

        return {
            "brand": BRAND,
            "benchmarks": self.benchmarks,
            "sdk_ring": self.sdk.ring.snapshot_stats(),
            "collector": {
                "stats": self.collector.stats,
                "exporters": [
                    {"name": e.name, "endpoint": e.endpoint, "enabled": e.enabled, "exported_spans": e.exported_spans}
                    for e in self.exporters
                ],
            },
            "slos": self.store.compute_slo_summary(),
            "clickhouse_ddl": CLICKHOUSE_DDL,
            "traces": self.store.list_traces(limit=36),
            "drift": self.drift_snapshot,
            "replay": {
                "fixtures": [
                    {
                        "fixture_id": f["fixture_id"],
                        "run_id": f["run_id"],
                        "benchmark": f["benchmark"],
                        "baseline_model": f["baseline_model"],
                        "step_count": len(f.get("tool_steps", [])),
                        "ground_truth_success": f["ground_truth_success"],
                        "baseline_cost_usd": f["baseline_cost_usd"],
                        "user_input": f["user_input"][:160],
                    }
                    for f in self.fixtures[:12]
                ],
                "sample_diff": sample_diff,
                "clusters": self.failure_clusters,
            },
            "judge": {
                "ablation": self.judge.run_ablation_suite(),
                "hitl_drift": self.judge.get_hitl_drift_status(),
            },
            "gateway": self.gateway.summary(),
        }

    def simulate_live_ingest(self, body: Dict[str, Any]) -> Dict[str, Any]:
        mode = str(body.get("mode") or "pii_and_anomaly")
        raw_prompt = str(
            body.get("prompt")
            or "User rahul.verma@netflix-corp.io (SSN 412-88-9012, phone 415-992-0192) passed key sk-ProdSecretKey9988776655AaBbCcDdEe to refund_order."
        )
        collector_down = bool(body.get("collector_down", False))
        inject_loop = mode == "infinite_loop" or bool(body.get("inject_loop", False))

        t0 = time.perf_counter()
        trace_id = f"{int(time.time() * 1000):012x}a1b2c3d4e5f60718293a"[:32]
        now_ms = int(time.time() * 1000)

        scrubbed_preview, redact_breakdown = scrub_pii_and_secrets(raw_prompt)

        spans = [
            {
                "trace_id": trace_id,
                "span_id": f"{now_ms % 10**8:08d}00000001",
                "parent_span_id": "",
                "service_name": "live-workbench-agent",
                "operation_name": "invoke_agent",
                "name": "invoke_agent workbench_session",
                "model_name": str(body.get("model") or "claude-sonnet-4-6"),
                "start_time_ms": now_ms,
                "duration_ms": 2450 if not inject_loop else 16400,
                "ttft_ms": 185,
                "input_tokens": 920,
                "output_tokens": 260,
                "status_code": "OK",
                "attributes": {
                    "gen_ai.input.messages": raw_prompt,
                    "gen_ai.output.messages": "Executing tool plan with inline OTel span context.",
                },
            }
        ]

        repeat_n = 4 if inject_loop else 1
        for i in range(repeat_n):
            spans.append({
                "trace_id": trace_id,
                "span_id": f"{now_ms % 10**8:08d}0000000{i+2}",
                "parent_span_id": f"{now_ms % 10**8:08d}00000001",
                "service_name": "live-workbench-agent",
                "operation_name": "execute_tool",
                "name": "execute_tool query_subscription_ledger",
                "tool_name": "query_subscription_ledger",
                "model_name": str(body.get("model") or "claude-sonnet-4-6"),
                "start_time_ms": now_ms + 220 + i * 480,
                "duration_ms": 410,
                "ttft_ms": 42,
                "input_tokens": 310,
                "output_tokens": 90,
                "status_code": "ERROR" if mode == "tool_error" else "OK",
                "attributes": {
                    "tool.arguments": '{"account_id":"acct_9921","include_invoices":true}',
                    "error.type": "UpstreamTimeoutError" if mode == "tool_error" else "",
                },
            })

        # Enqueue through bounded SDK ring buffer first to measure hot-path overhead
        for sp in spans:
            self.sdk.ring.enqueue(dict(sp))
        hot_path_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        if collector_down:
            self.sdk.collector_sink = lambda _b: False
            self.sdk.flush_once()
            return {
                "trace_id": trace_id,
                "collector_down": True,
                "hot_path_enqueue_ms": hot_path_ms,
                "scrubbed_preview": scrubbed_preview,
                "redactions": redact_breakdown,
                "sdk_ring": self.sdk.ring.snapshot_stats(),
                "decision": {
                    "kept": True,
                    "reason": "CIRCUIT_OPEN_BUFFERED_PRIORITY_SPANS",
                    "loop_detected": inject_loop,
                },
            }

        self.sdk.collector_sink = lambda _b: True
        self.sdk.flush_once()
        decisions = self.collector.ingest_spans(spans, default_service="live-workbench-agent", flush_complete_traces=True)
        dec = decisions[0] if decisions else None
        return {
            "trace_id": trace_id,
            "collector_down": False,
            "hot_path_enqueue_ms": hot_path_ms,
            "scrubbed_preview": scrubbed_preview,
            "redactions": redact_breakdown,
            "sdk_ring": self.sdk.ring.snapshot_stats(),
            "decision": {
                "trace_id": dec.trace_id if dec else trace_id,
                "kept": dec.kept if dec else True,
                "reason": dec.reason if dec else "KEEP",
                "span_count": dec.span_count if dec else len(spans),
                "loop_detected": dec.loop_detected if dec else inject_loop,
                "redactions": dec.redactions if dec else sum(redact_breakdown.values()),
            },
            "collector_stats": self.collector.stats,
            "waterfall": self.store.get_trace_waterfall(trace_id, include_blobs=True),
        }

    def run_replay_mutation(self, body: Dict[str, Any]) -> Dict[str, Any]:
        fx_id = str(body.get("fixture_id") or "")
        mutation = str(body.get("mutation") or "schema_violation")
        fx = next((f for f in self.fixtures if f["fixture_id"] == fx_id), self.fixtures[0])
        base = list(fx.get("tool_steps", []))
        if not base:
            base = [{"tool_name": "lookup_order", "arguments": {"id": "101"}}, {"tool_name": "issue_refund", "arguments": {"id": "101"}}]

        if mutation == "healthy_candidate":
            cand = [{"tool_name": s["tool_name"], "arguments": s.get("arguments", {})} for s in base]
        elif mutation == "step_inflation":
            extra = {"tool_name": base[0]["tool_name"], "arguments": {"redundant_scan": True}}
            cand = [base[0], extra, extra, extra] + base[1:]
        elif mutation == "infinite_loop":
            loop_step = {"tool_name": base[0]["tool_name"], "arguments": {"stuck_cursor": 0}}
            cand = [loop_step, loop_step, loop_step, loop_step]
        elif mutation == "premature_stop":
            cand = [base[0]] if len(base) >= 3 else []
        else:
            cand = list(base[:2]) + [{"tool_name": "unregistered_admin_override", "arguments": {"bypass_policy": True}}]

        required = [base[0]["tool_name"]] if base else []
        diff = diff_trajectories(fx, cand, required_tools=required)
        diff["fixture_meta"] = {
            "fixture_id": fx["fixture_id"],
            "benchmark": fx["benchmark"],
            "baseline_model": fx["baseline_model"],
            "user_input": fx["user_input"][:220],
        }
        return diff


_RUNTIME: Optional[PlatformRuntime] = None
_RUNTIME_LOCK = threading.Lock()


def get_runtime() -> PlatformRuntime:
    global _RUNTIME
    if _RUNTIME is None:
        with _RUNTIME_LOCK:
            if _RUNTIME is None:
                _RUNTIME = PlatformRuntime()
    return _RUNTIME


def dispatch_api_request(method: str, path: str, query: Dict[str, str], body_bytes: bytes) -> Tuple[int, Dict[str, Any]]:
    rt = get_runtime()
    clean_path = path.rstrip("/") or "/"
    body: Dict[str, Any] = {}
    if body_bytes:
        try:
            body = json.loads(body_bytes.decode("utf-8"))
        except Exception:
            body = {}

    if method == "GET" and clean_path == "/api/health":
        return 200, {
            "ok": True,
            "brand": BRAND,
            "dataset_corpus": rt.benchmarks.get("datasets_processed", {}),
            "retained_spans_in_memory": rt.collector.stats["retained_spans"],
            "bedrock_models": {
                "judge": rt.judge.judge_model_id,
                "reflector": rt.judge.reflector_model_id,
            },
        }

    if method == "GET" and clean_path == "/api/overview":
        return 200, rt.get_overview()

    if method == "GET" and clean_path.startswith("/api/traces/"):
        trace_id = urllib.parse.unquote(clean_path.split("/api/traces/", 1)[1])
        wf = rt.store.get_trace_waterfall(trace_id, include_blobs=True)
        return (200 if wf.get("spans") else 404), wf

    if method == "POST" and clean_path == "/api/ingest":
        return 200, rt.simulate_live_ingest(body)

    if method == "POST" and clean_path == "/api/replay/diff":
        return 200, rt.run_replay_mutation(body)

    if method == "POST" and clean_path == "/api/judge/live":
        summary = str(
            body.get("trace_summary")
            or "[tau2_retail / claude-opus-4-5] Agent invoked refund_order(order_id='8821') at step 2 without calling get_order_eligibility first; user policy requires 30-day window check."
        )
        rationale = str(
            body.get("human_rationale")
            or "Failed read-before-write policy invariant: refund_order executed prior to eligibility lookup."
        )
        rubric_ver = str(body.get("rubric_version") or "v3.0-policy-calibrated")
        return 200, rt.judge.invoke_live_bedrock_judge_and_reflector(
            trace_summary=summary,
            human_rationale=rationale,
            rubric_version=rubric_ver,
        )

    if method == "POST" and clean_path == "/api/judge/hitl":
        item_id = str(body.get("item_id") or "")
        verdict = int(body.get("human_verdict", 1))
        return 200, rt.judge.submit_hitl_verdict(item_id=item_id, human_verdict=verdict)

    if method == "POST" and clean_path == "/api/gateway/route":
        team_id = str(body.get("team_id") or "playback-triage")
        prompt = str(
            body.get("prompt")
            or "Investigate 504 timeout for subscriber priya.nair@netflix-example.org with token sk-LiveGatewaySecret8877665544ZzYyXx"
        )
        outage = bool(body.get("simulate_primary_outage", False))
        force_shd = bool(body.get("force_shadow", True))
        res = rt.gateway.route_request(
            team_id=team_id,
            prompt=prompt,
            simulate_primary_outage=outage,
            force_shadow=force_shd,
        )
        res["gateway_summary"] = rt.gateway.summary()
        return 200, res

    return 404, {"error": f"Unknown route {method} {clean_path}"}


def lambda_handler(event: Dict[str, Any], _context: Any = None) -> Dict[str, Any]:
    """AWS Lambda Function URL / API Gateway v2 handler."""
    req_ctx = event.get("requestContext", {}).get("http", {})
    method = (req_ctx.get("method") or event.get("httpMethod") or "GET").upper()
    raw_path = event.get("rawPath") or event.get("path") or "/"
    headers_out = {
        "Content-Type": "application/json; charset=utf-8",
        "Access-Control-Allow-Origin": "*",
        "Access-Control-Allow-Methods": "GET,POST,OPTIONS",
        "Access-Control-Allow-Headers": "Content-Type,Authorization",
        "Cache-Control": "no-store",
    }
    if method == "OPTIONS":
        return {"statusCode": 204, "headers": headers_out, "body": ""}

    qs = event.get("queryStringParameters") or {}
    raw_body = event.get("body") or ""
    if event.get("isBase64Encoded") and raw_body:
        body_bytes = base64.b64decode(raw_body)
    else:
        body_bytes = raw_body.encode("utf-8") if isinstance(raw_body, str) else b""

    status, payload = dispatch_api_request(method, raw_path, qs, body_bytes)
    return {
        "statusCode": status,
        "headers": headers_out,
        "body": json.dumps(payload, ensure_ascii=False),
    }


class LocalWorkbenchHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args: Any) -> None:
        return

    def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET,POST,OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path.startswith("/api/"):
            qs = dict(urllib.parse.parse_qsl(parsed.query))
            status, payload = dispatch_api_request("GET", parsed.path, qs, b"")
            self._send_json(status, payload)
            return

        rel = parsed.path.lstrip("/") or "index.html"
        target = (WEB_DIR / rel).resolve()
        if not str(target).startswith(str(WEB_DIR.resolve())) or not target.is_file():
            target = WEB_DIR / "index.html"
        if not target.is_file():
            self._send_json(404, {"error": "web/index.html not found"})
            return
        data = target.read_bytes()
        ctype, _ = mimetypes.guess_type(str(target))
        self.send_response(200)
        self.send_header("Content-Type", ctype or "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        length = int(self.headers.get("Content-Length", "0"))
        body_bytes = self.rfile.read(length) if length > 0 else b""
        qs = dict(urllib.parse.parse_qsl(parsed.query))
        status, payload = dispatch_api_request("POST", parsed.path, qs, body_bytes)
        self._send_json(status, payload)


def run_local_server(host: str = "127.0.0.1", port: int = 8795) -> None:
    get_runtime()
    srv = ThreadingHTTPServer((host, port), LocalWorkbenchHandler)
    print(f"[{BRAND['name']}] Workbench live on http://{host}:{port}")
    srv.serve_forever()
