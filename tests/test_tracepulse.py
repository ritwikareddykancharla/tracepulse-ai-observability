"""End-to-End Unit & Integration Suite for TracePulse AI Observability Platform."""
from __future__ import annotations

import asyncio
import json
import unittest

from tracepulse.collector import (
    ExternalVendorAdapter,
    TraceTailSamplerAndCollector,
    normalize_otel_span,
    scrub_pii_and_secrets,
)
from tracepulse.judge_reflector import (
    CalibratedJudgeAndReflector,
    build_rationale_golden_set,
    compute_cohens_kappa,
)
from tracepulse.replay_cluster import (
    DeterministicMockMCPServer,
    cluster_failure_rationales,
    diff_trajectories,
    extract_fixture_from_hf_run,
)
from tracepulse.sdk import ObservabilitySDK
from tracepulse.server import lambda_handler
from tracepulse.shadow_gateway import ShadowTrafficGateway
from tracepulse.storage_drift import (
    HybridObservabilityStore,
    compute_ece_calibration,
    compute_ks_two_sample,
    compute_psi,
)


class TestTracePulsePlatform(unittest.TestCase):
    def test_sdk_async_context_propagation_and_priority_ring_shedding(self) -> None:
        sdk = ObservabilitySDK(service_name="test-agent", ring_capacity=12, capture_payloads=True)

        async def child_tool(idx: int) -> None:
            with sdk.start_span(operation_name="execute_tool", tool_name=f"tool_{idx}") as sp:
                await asyncio.sleep(0.001)
                sp["input_tokens"] = 100
                sp["output_tokens"] = 25

        async def parent_workflow() -> str:
            with sdk.start_span(operation_name="invoke_agent", prompt_text="system v1") as root:
                await asyncio.gather(child_tool(1), child_tool(2), child_tool(3))
                return root["trace_id"]

        trace_id = asyncio.run(parent_workflow())
        drained = sdk.ring.drain_batch(20)
        self.assertEqual(len(drained), 4)
        root_spans = [s for s in drained if s["operation_name"] == "invoke_agent"]
        child_spans = [s for s in drained if s["operation_name"] == "execute_tool"]
        self.assertEqual(len(root_spans), 1)
        self.assertEqual(len(child_spans), 3)
        for ch in child_spans:
            self.assertEqual(ch["trace_id"], trace_id)
            self.assertEqual(ch["parent_span_id"], root_spans[0]["span_id"])

        # Priority ring shedding: saturate ring with ERROR + OK spans and verify 0 ERROR spans dropped
        small_sdk = ObservabilitySDK(service_name="shed-test", ring_capacity=8)
        small_sdk.ring.enqueue({"trace_id": "t_err", "span_id": "s_err", "status_code": "ERROR", "attributes": {}})
        for i in range(20):
            small_sdk.ring.enqueue({"trace_id": f"t_{i}", "span_id": f"s_{i}", "status_code": "OK", "attributes": {}})
        stats = small_sdk.ring.snapshot_stats()
        self.assertGreater(stats["dropped_spans_total"], 0)
        self.assertEqual(stats["dropped_error_spans_total"], 0)

    def test_pii_and_shannon_entropy_scrubber(self) -> None:
        raw = (
            "Contact jane.doe@netflix.com or 415-555-0199, SSN 123-45-6789, "
            "Bearer sk-LiveKey998877665544332211, high-entropy token X9kLm2Pq8Rt5Vw7Yz3Bn6Cd4Fg1Hj"
        )
        scrubbed, counts = scrub_pii_and_secrets(raw)
        self.assertNotIn("jane.doe@netflix.com", scrubbed)
        self.assertNotIn("123-45-6789", scrubbed)
        self.assertNotIn("415-555-0199", scrubbed)
        self.assertNotIn("X9kLm2Pq8Rt5Vw7Yz3Bn6Cd4Fg1Hj", scrubbed)
        self.assertGreaterEqual(counts["email"], 1)
        self.assertGreaterEqual(counts["ssn"], 1)
        self.assertGreaterEqual(counts["phone"], 1)
        self.assertGreaterEqual(counts["api_key"] + counts["high_entropy"], 2)

    def test_tail_sampler_retains_100pct_errors_and_loops_while_shedding_healthy(self) -> None:
        store = HybridObservabilityStore(db_path=":memory:")
        adapter = ExternalVendorAdapter("langfuse-test")
        collector = TraceTailSamplerAndCollector(primary_store=store, exporters=[adapter], healthy_sample_pct=5)

        # 100 healthy traces -> ~5% kept
        for i in range(100):
            tid = f"healthy_trace_{i:04d}_abcdef123456"
            collector.ingest_spans([{
                "trace_id": tid,
                "span_id": f"sp_{i:04d}",
                "operation_name": "invoke_agent",
                "model_name": "us.amazon.nova-micro-v1:0",
                "status_code": "OK",
                "duration_ms": 420,
                "cost_usd": 0.002,
                "attributes": {"gen_ai.input.messages": "Repeated system prompt for cold blob dedup"},
            }])

        # 5 error traces + 3 infinite loop traces -> 100% kept
        for i in range(5):
            collector.ingest_spans([{
                "trace_id": f"err_trace_{i}",
                "span_id": f"err_sp_{i}",
                "operation_name": "execute_tool",
                "tool_name": "db_write",
                "model_name": "claude-sonnet-4-6",
                "status_code": "ERROR",
                "duration_ms": 800,
                "attributes": {"error.type": "TimeoutError"},
            }])

        loop_spans = [
            {
                "trace_id": "loop_trace_01",
                "span_id": f"lp_{j}",
                "operation_name": "execute_tool",
                "tool_name": "grep_repo",
                "model_name": "gpt-5.2",
                "duration_ms": 300,
                "attributes": {"query": "identical_stuck_pattern"},
            }
            for j in range(4)
        ]
        decs = collector.ingest_spans(loop_spans)
        self.assertTrue(decs[0].kept)
        self.assertTrue(decs[0].loop_detected)
        self.assertEqual(collector.stats["traces_kept_anomaly"], 6)
        self.assertLess(collector.stats["traces_kept_baseline"], 18)
        self.assertGreater(store.blob_dedup_hits, 0)

    def test_drift_psi_ks_and_ece_math(self) -> None:
        base = [10.0 + (i % 20) for i in range(200)]
        same = [10.2 + (i % 20) for i in range(200)]
        shifted = [35.0 + (i % 20) for i in range(200)]

        psi_stable = compute_psi(base, same)
        psi_drift = compute_psi(base, shifted)
        self.assertFalse(psi_stable["alert"])
        self.assertTrue(psi_drift["alert"])
        self.assertGreater(psi_drift["psi"], 0.25)

        ks_drift = compute_ks_two_sample(base, shifted)
        self.assertTrue(ks_drift["drift_detected"])
        self.assertGreater(ks_drift["d_stat"], 0.8)

        ece = compute_ece_calibration([0.9] * 50 + [0.1] * 50, [1] * 45 + [0] * 5 + [0] * 45 + [1] * 5)
        self.assertLess(ece["ece"], 0.05)

    def test_mock_mcp_replay_diff_and_failure_clustering(self) -> None:
        fx = extract_fixture_from_hf_run({
            "run_id": "test_appworld_99",
            "benchmark": "appworld",
            "models": ["claude-opus-4-5"],
            "success": True,
            "spans": [
                {"span_id": "1", "name": "execute_tool get_user", "attributes": {"gen_ai.tool.name": "get_user", "tool.arguments": {"uid": 7}, "tool.output": '{"tier":"gold"}'}},
                {"span_id": "2", "name": "execute_tool apply_credit", "attributes": {"gen_ai.tool.name": "apply_credit", "tool.arguments": {"uid": 7, "amt": 10}, "tool.output": '{"ok":true}'}},
            ],
        })
        mock = DeterministicMockMCPServer(fx)
        exact = mock.call_tool("get_user", {"uid": 7})
        self.assertEqual(exact["status"], "EXACT_FIXTURE_HIT")
        bad = mock.call_tool("drop_table_users", {})
        self.assertFalse(bad["schema_valid"])

        reg_diff = diff_trajectories(fx, [{"tool_name": "drop_table_users", "arguments": {}}], required_tools=["get_user"])
        self.assertFalse(reg_diff["passed_structural_gate"])
        self.assertIn("TOOL_SCHEMA_VIOLATION", reg_diff["regression_flags"])
        self.assertIn("MISSING_SAFETY_GATE", reg_diff["regression_flags"])

        clusters = cluster_failure_rationales([
            {"fixture_id": "f1", "regression_flags": ["INFINITE_RETRY_LOOP"], "rationale": "Repeated identical search tool loop 4 times"},
            {"fixture_id": "f2", "regression_flags": ["INFINITE_RETRY_LOOP"], "rationale": "Agent stuck in identical retry loop on grep"},
            {"fixture_id": "f3", "regression_flags": ["TOOL_SCHEMA_VIOLATION"], "rationale": "Unknown tool schema violation invalid argument"},
        ], k=2)
        self.assertEqual(clusters["total_failures"], 3)
        self.assertEqual(len(clusters["clusters"]), 2)

    def test_judge_reflector_ablation_and_shadow_gateway_and_lambda_api(self) -> None:
        golden = build_rationale_golden_set([], target_size=60)
        judge = CalibratedJudgeAndReflector(golden)
        ablation = judge.run_ablation_suite()
        self.assertGreater(ablation["arms"]["reflector_v3"]["kappa"], ablation["arms"]["binary_only"]["kappa"])
        self.assertGreater(ablation["arms"]["reflector_v3"]["kappa"], ablation["arms"]["likert_1_5"]["kappa"])
        self.assertGreaterEqual(ablation["arms"]["reflector_v3"]["kappa"], 0.80)

        gw = ShadowTrafficGateway()
        routed = gw.route_request(
            team_id="playback-triage",
            prompt="Debug user bob@example.com with token sk-SecretToken1234567890ABCDEF",
            force_shadow=True,
        )
        self.assertNotIn("bob@example.com", routed["scrubbed_prompt"])
        self.assertTrue(routed["shadow_sampled"])

        resp_health = lambda_handler({"rawPath": "/api/health", "requestContext": {"http": {"method": "GET"}}})
        self.assertEqual(resp_health["statusCode"], 200)
        body_health = json.loads(resp_health["body"])
        self.assertTrue(body_health["ok"])


if __name__ == "__main__":
    unittest.main()
