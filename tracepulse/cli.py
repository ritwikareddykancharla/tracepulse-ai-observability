"""Command-Line Interface for TracePulse AI Observability & CI Evaluation."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from tracepulse import BRAND
from tracepulse.collector import normalize_otel_span
from tracepulse.judge_reflector import CalibratedJudgeAndReflector, build_rationale_golden_set
from tracepulse.replay_cluster import diff_trajectories, extract_fixture_from_hf_run
from tracepulse.server import get_runtime, run_local_server


def cmd_check_otel(args: argparse.Namespace) -> int:
    path = Path(args.file)
    data = json.loads(path.read_text(encoding="utf-8"))
    spans = data if isinstance(data, list) else data.get("spans", [])
    violations_total = 0
    for sp in spans:
        _, violations = normalize_otel_span(sp)
        violations_total += len(violations)
    print(json.dumps({"checked_spans": len(spans), "violations": violations_total, "passed": violations_total == 0}, indent=2))
    return 0 if violations_total == 0 else 1


def cmd_replay_ci(args: argparse.Namespace) -> int:
    rt = get_runtime()
    failures = 0
    reports = []
    for fx in rt.fixtures[: args.limit]:
        cand = [{"tool_name": s["tool_name"], "arguments": s.get("arguments", {})} for s in fx.get("tool_steps", [])]
        res = diff_trajectories(fx, cand)
        if not res["passed_structural_gate"]:
            failures += 1
        reports.append({
            "fixture_id": fx["fixture_id"],
            "benchmark": fx["benchmark"],
            "steps": res["baseline_steps"],
            "passed": res["passed_structural_gate"],
        })
    print(json.dumps({"evaluated_fixtures": len(reports), "regressions": failures, "results": reports}, indent=2))
    return 0 if failures == 0 else 2


def cmd_calibrate_judge(_args: argparse.Namespace) -> int:
    rt = get_runtime()
    ablation = rt.judge.run_ablation_suite()
    print(json.dumps({
        "golden_set_size": ablation["golden_set_size"],
        "likert_kappa": ablation["arms"]["likert_1_5"]["kappa"],
        "binary_only_kappa": ablation["arms"]["binary_only"]["kappa"],
        "reflector_v3_kappa": ablation["arms"]["reflector_v3"]["kappa"],
        "kappa_gain_vs_binary_only": ablation["kappa_gain_vs_binary_only"],
    }, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(prog=BRAND["slug"], description=BRAND["tagline"])
    sub = parser.add_subparsers(dest="command")

    p_serve = sub.add_parser("serve", help="Run local TracePulse Workbench UI + API server")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8795)

    p_otel = sub.add_parser("check-otel", help="Validate OTel gen_ai.* span JSON contract")
    p_otel.add_argument("file", help="Path to span JSON array or object")

    p_ci = sub.add_parser("replay-ci", help="Run deterministic Mock-MCP trajectory regression suite")
    p_ci.add_argument("--limit", type=int, default=10)

    sub.add_parser("calibrate-judge", help="Run 3-way Judge & Rationale Reflector ablation")

    args = parser.parse_args()
    if args.command == "serve":
        run_local_server(host=args.host, port=args.port)
        return 0
    if args.command == "check-otel":
        return cmd_check_otel(args)
    if args.command == "replay-ci":
        return cmd_replay_ci(args)
    if args.command == "calibrate-judge":
        return cmd_calibrate_judge(args)

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
