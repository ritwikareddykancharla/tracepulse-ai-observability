"""Deterministic Agent Trajectory Replay, Mock-MCP Server, Structural Diff & Failure Clusterer.

Implements Section 6.1 & 6.2 of the Unified AI Observability RFC:
1. `TraceToFixtureExtractor`: Reconstructs ordered `[system_prompt, user_input, (tool_call -> tool_output)*, final_output]`
   execution graphs directly from real Hugging Face OTel `gen_ai.*` spans & cold blobs.
2. `DeterministicMockMCPServer`: In-memory mock tool server keyed by `(tool_name, canonical_args_sha256)`
   with token-Jaccard fuzzy fallback so prompt/model swaps replay with zero external API flakiness.
3. `TrajectoryDiffer`: Computes exact Levenshtein tool-sequence edit distance, step-count inflation
   (`candidate_steps > baseline_steps + 2`), schema/arg violations, missing verification gates, and premature stops.
4. `FailureClusterer`: TF-IDF vectorization + deterministic k-means++ clustering + 2D projection coordinates
   grouping failed agent runs by root cause and formatting a GitHub Actions Pull Request Markdown report.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


TOKEN_SPLIT_RE = re.compile(r"[a-z0-9_]{2,}")


def canonical_args_hash(args: Any) -> str:
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except Exception:
            args = {"raw": args.strip()}
    canon = json.dumps(args, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()[:16]


def _tokenize(text: str) -> List[str]:
    return TOKEN_SPLIT_RE.findall((text or "").lower())


def _parse_messages_blob(raw: Any) -> List[Dict[str, Any]]:
    if isinstance(raw, list):
        return [m for m in raw if isinstance(m, dict)]
    if isinstance(raw, str) and raw.strip():
        cleaned = raw.replace("...[cold_blob_truncated]", "")
        try:
            parsed = json.loads(cleaned)
            if isinstance(parsed, list):
                return [m for m in parsed if isinstance(m, dict)]
            if isinstance(parsed, dict):
                return [parsed]
        except Exception:
            return [{"role": "user", "content": cleaned[:600]}]
    return []


def extract_fixture_from_hf_run(run: Dict[str, Any]) -> Dict[str, Any]:
    """Extract a deterministic replay fixture from a real Exgentic or IBM OTel run."""
    spans = run.get("spans") or []
    run_id = str(run.get("run_id") or run.get("trace_id") or "trace_unknown")
    benchmark = str(run.get("benchmark") or ("gaia_otel" if "gaia" in run_id else "agent_eval"))
    models = run.get("models") or []
    model_name = models[0] if models else "claude-sonnet-4-6"

    system_prompt = ""
    user_input = ""
    tool_steps: List[Dict[str, Any]] = []
    final_output = ""

    for idx, sp in enumerate(spans):
        attrs = sp.get("attributes") or {}
        if not system_prompt and attrs.get("gen_ai.system_instructions"):
            system_prompt = str(attrs["gen_ai.system_instructions"])[:500]

        in_msgs = _parse_messages_blob(attrs.get("gen_ai.input.messages"))
        out_msgs = _parse_messages_blob(attrs.get("gen_ai.output.messages"))

        for m in in_msgs:
            role = str(m.get("role") or m.get("type") or "").lower()
            content = str(m.get("content") or m.get("parts") or "")
            if role == "system" and not system_prompt:
                system_prompt = content[:500]
            elif role == "user" and not user_input and content:
                user_input = content[:420]
            elif role in ("tool", "tool_result") and content:
                tname = str(m.get("name") or m.get("tool_name") or f"tool_step_{len(tool_steps)+1}")
                tool_steps.append({
                    "step_index": len(tool_steps),
                    "tool_name": tname,
                    "arguments": {"context_turn": idx, "call_id": str(m.get("tool_call_id") or idx)},
                    "args_hash": canonical_args_hash({"turn": idx, "tool": tname}),
                    "tool_output": content[:420],
                })

        # Also extract explicit tool calls or assistant actions from output messages / span names
        sp_name = str(sp.get("name") or "")
        explicit_tool = str(attrs.get("gen_ai.tool.name") or "")
        if explicit_tool or "tool" in sp_name.lower():
            tname = explicit_tool or sp_name.replace("execute_tool", "").strip() or f"mcp_tool_{idx+1}"
            t_args = attrs.get("tool.arguments") or {"span_step": idx, "op": sp_name}
            tool_steps.append({
                "step_index": len(tool_steps),
                "tool_name": tname,
                "arguments": t_args if isinstance(t_args, dict) else {"raw": str(t_args)[:200]},
                "args_hash": canonical_args_hash(t_args),
                "tool_output": str(attrs.get("tool.output") or out_msgs or "OK")[:420],
            })

        for m in out_msgs:
            tcalls = m.get("tool_calls") or []
            if isinstance(tcalls, list):
                for tc in tcalls[:4]:
                    fn = tc.get("function") if isinstance(tc, dict) else {}
                    if isinstance(fn, dict) and fn.get("name"):
                        tname = str(fn["name"])
                        fargs = fn.get("arguments") or {}
                        tool_steps.append({
                            "step_index": len(tool_steps),
                            "tool_name": tname,
                            "arguments": fargs if isinstance(fargs, dict) else {"raw": str(fargs)[:240]},
                            "args_hash": canonical_args_hash(fargs),
                            "tool_output": f'{{"status":"recorded","tool":"{tname}"}}',
                        })
            content = str(m.get("content") or m.get("parts") or "")
            if content:
                final_output = content[:500]

    # If the HF span stripped inner tool messages, synthesize deterministic step descriptors from span sequence
    if not tool_steps and spans:
        for idx, sp in enumerate(spans[:12]):
            op_label = str(sp.get("name") or f"step_{idx}").split("/")[0].strip().replace(" ", "_")
            tool_steps.append({
                "step_index": idx,
                "tool_name": f"{benchmark}.{op_label or 'step'}",
                "arguments": {"step": idx, "model": model_name},
                "args_hash": canonical_args_hash({"step": idx, "op": op_label}),
                "tool_output": f'{{"span_id":"{sp.get("span_id", "")}","ok":true}}',
            })

    return {
        "fixture_id": f"fx_{run_id}",
        "run_id": run_id,
        "source_dataset": run.get("source_dataset", "Exgentic/agent-llm-traces-v2"),
        "benchmark": benchmark,
        "baseline_model": model_name,
        "ground_truth_success": bool(run.get("success", True)),
        "ground_truth_score": float(run.get("score") if run.get("score") is not None else (1.0 if run.get("success", True) else 0.0)),
        "system_prompt": system_prompt or f"Execute {benchmark} task with grounded tool calls.",
        "user_input": user_input or f"Run {benchmark} session {run_id} ({len(spans)} OTel spans).",
        "tool_steps": tool_steps[:16],
        "final_output": final_output or f"Completed {len(tool_steps)} steps (status={run.get('status', 'done')}).",
        "baseline_cost_usd": float(run.get("agent_cost") or 0.0),
        "baseline_duration_ms": int(float(run.get("execution_time") or 1.0) * 1000),
    }


class DeterministicMockMCPServer:
    """In-memory mock tool server keyed by (tool_name, canonical_args_hash) with fuzzy fallback."""

    def __init__(self, fixture: Dict[str, Any]) -> None:
        self.fixture_id = fixture["fixture_id"]
        self._exact: Dict[Tuple[str, str], str] = {}
        self._by_tool: Dict[str, List[Tuple[set, str]]] = {}
        self.calls_log: List[Dict[str, Any]] = []

        for step in fixture.get("tool_steps", []):
            tname = step["tool_name"]
            ahash = step.get("args_hash") or canonical_args_hash(step.get("arguments", {}))
            out = str(step.get("tool_output", '{"ok":true}'))
            self._exact[(tname, ahash)] = out
            arg_tokens = set(_tokenize(json.dumps(step.get("arguments", {}), default=str)))
            self._by_tool.setdefault(tname, []).append((arg_tokens, out))

    def call_tool(self, tool_name: str, arguments: Any) -> Dict[str, Any]:
        ahash = canonical_args_hash(arguments)
        if (tool_name, ahash) in self._exact:
            resp = {"status": "EXACT_FIXTURE_HIT", "output": self._exact[(tool_name, ahash)], "schema_valid": True}
            self.calls_log.append({"tool_name": tool_name, "args_hash": ahash, "match": "EXACT"})
            return resp

        if tool_name in self._by_tool:
            q_tokens = set(_tokenize(json.dumps(arguments, default=str)))
            best_score = -1.0
            best_out = self._by_tool[tool_name][0][1]
            for cand_tokens, cand_out in self._by_tool[tool_name]:
                union = len(q_tokens | cand_tokens) or 1
                jacc = len(q_tokens & cand_tokens) / float(union)
                if jacc > best_score:
                    best_score = jacc
                    best_out = cand_out
            self.calls_log.append({"tool_name": tool_name, "args_hash": ahash, "match": "FUZZY_FALLBACK"})
            return {"status": "FUZZY_FIXTURE_HIT", "similarity": round(max(0.0, best_score), 3), "output": best_out, "schema_valid": True}

        self.calls_log.append({"tool_name": tool_name, "args_hash": ahash, "match": "SCHEMA_VIOLATION_UNKNOWN_TOOL"})
        return {
            "status": "ERROR_UNKNOWN_TOOL",
            "output": json.dumps({"error": f"Tool '{tool_name}' not registered in fixture {self.fixture_id}"}),
            "schema_valid": False,
        }


def levenshtein_sequence_distance(seq_a: List[str], seq_b: List[str]) -> int:
    m, n = len(seq_a), len(seq_b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            temp = dp[j]
            cost = 0 if seq_a[i - 1] == seq_b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = temp
    return dp[n]


def diff_trajectories(
    fixture: Dict[str, Any],
    candidate_steps: List[Dict[str, Any]],
    required_tools: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Tier-1 ($0) & Tier-2 ($0) structural trajectory diff before invoking any LLM judge."""
    base_tools = [s["tool_name"] for s in fixture.get("tool_steps", [])]
    cand_tools = [s["tool_name"] for s in candidate_steps]
    edit_dist = levenshtein_sequence_distance(base_tools, cand_tools)
    step_delta = len(cand_tools) - len(base_tools)

    mock = DeterministicMockMCPServer(fixture)
    schema_violations = []
    step_comparison = []
    seen_calls: Dict[str, int] = {}
    loop_detected = False

    max_len = max(len(base_tools), len(cand_tools))
    for idx in range(max_len):
        b_tool = base_tools[idx] if idx < len(base_tools) else None
        c_step = candidate_steps[idx] if idx < len(candidate_steps) else None
        c_tool = c_step["tool_name"] if c_step else None
        mock_res = None
        status = "MATCH"
        if c_step is not None:
            mock_res = mock.call_tool(c_tool, c_step.get("arguments", {}))
            sig = f"{c_tool}:{canonical_args_hash(c_step.get('arguments', {}))}"
            seen_calls[sig] = seen_calls.get(sig, 0) + 1
            if seen_calls[sig] >= 3:
                loop_detected = True
                status = "LOOP_REPEAT"
            elif not mock_res["schema_valid"]:
                schema_violations.append({"step": idx, "tool": c_tool})
                status = "SCHEMA_VIOLATION"
            elif b_tool != c_tool:
                status = "DIVERGED_STEP"
        else:
            status = "DROPPED_STEP"

        step_comparison.append({
            "step": idx,
            "baseline_tool": b_tool,
            "candidate_tool": c_tool,
            "status": status,
            "mock_match": mock_res["status"] if mock_res else "NONE",
        })

    missing_required = [t for t in (required_tools or []) if t not in cand_tools]
    step_inflation = step_delta > 2
    premature_stop = len(cand_tools) < max(1, len(base_tools) // 2) and len(base_tools) >= 2

    regression_flags = []
    if schema_violations:
        regression_flags.append("TOOL_SCHEMA_VIOLATION")
    if loop_detected:
        regression_flags.append("INFINITE_RETRY_LOOP")
    if step_inflation:
        regression_flags.append("STEP_INFLATION")
    if premature_stop:
        regression_flags.append("PREMATURE_STOP")
    if missing_required:
        regression_flags.append("MISSING_SAFETY_GATE")

    passed_zero_dollar_gates = len(regression_flags) == 0
    return {
        "fixture_id": fixture["fixture_id"],
        "benchmark": fixture.get("benchmark", ""),
        "baseline_steps": len(base_tools),
        "candidate_steps": len(cand_tools),
        "step_delta": step_delta,
        "edit_distance": edit_dist,
        "normalized_alignment": round(1.0 - (edit_dist / float(max(1, max_len))), 4),
        "schema_violations": schema_violations,
        "missing_required_tools": missing_required,
        "loop_detected": loop_detected,
        "step_inflation": step_inflation,
        "premature_stop": premature_stop,
        "regression_flags": regression_flags,
        "passed_structural_gate": passed_zero_dollar_gates,
        "step_comparison": step_comparison,
    }


def cluster_failure_rationales(failures: List[Dict[str, Any]], k: int = 4) -> Dict[str, Any]:
    """Embed failure rationales via TF-IDF and cluster into actionable root-cause buckets."""
    if not failures:
        return {"total_failures": 0, "clusters": [], "points": [], "pr_markdown": "All trajectory gates passed."}

    docs = [_tokenize(f"{f.get('rationale', '')} {' '.join(f.get('regression_flags', []))}") for f in failures]
    df: Dict[str, int] = {}
    for d in docs:
        for w in set(d):
            df[w] = df.get(w, 0) + 1
    vocab = sorted(df.keys())
    vocab_idx = {w: i for i, w in enumerate(vocab)}
    n_docs = len(docs)

    vecs: List[List[float]] = []
    for d in docs:
        v = [0.0] * len(vocab)
        counts: Dict[str, int] = {}
        for w in d:
            counts[w] = counts.get(w, 0) + 1
        for w, c in counts.items():
            idf = math.log((1.0 + n_docs) / (1.0 + df[w])) + 1.0
            v[vocab_idx[w]] = (c / float(max(1, len(d)))) * idf
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        vecs.append([x / norm for x in v])

    k_eff = min(max(1, k), len(failures))
    # Deterministic farthest-first k-means++ seeding
    centroids = [list(vecs[0])]
    while len(centroids) < k_eff:
        best_i = 0
        best_dist = -1.0
        for i, v in enumerate(vecs):
            min_d = min(sum((a - b) ** 2 for a, b in zip(v, c)) for c in centroids)
            if min_d > best_dist:
                best_dist = min_d
                best_i = i
        centroids.append(list(vecs[best_i]))

    assignments = [0] * n_docs
    for _ in range(18):
        changed = False
        for i, v in enumerate(vecs):
            best_c = min(range(k_eff), key=lambda c: sum((a - b) ** 2 for a, b in zip(v, centroids[c])))
            if assignments[i] != best_c:
                assignments[i] = best_c
                changed = True
        if not changed:
            break
        for c in range(k_eff):
            members = [vecs[i] for i in range(n_docs) if assignments[i] == c]
            if members:
                dim = len(vocab)
                mean_v = [sum(m[d] for m in members) / len(members) for d in range(dim)]
                norm = math.sqrt(sum(x * x for x in mean_v)) or 1.0
                centroids[c] = [x / norm for x in mean_v]

    # Deterministic 2D projection coordinates for interactive UI scatter visualization
    points = []
    clusters_summary = []
    STOPWORDS = {"the", "and", "for", "with", "that", "from", "into", "was", "agent", "step", "run", "trace"}

    for c in range(k_eff):
        member_indices = [i for i in range(n_docs) if assignments[i] == c]
        if not member_indices:
            continue
        # Top discriminative terms for cluster title
        c_vec = centroids[c]
        ranked_terms = sorted(
            ((c_vec[idx], w) for w, idx in vocab_idx.items() if w not in STOPWORDS and len(w) > 3),
            reverse=True,
        )
        top_terms = [w for _, w in ranked_terms[:3]] or [f"cluster_{c+1}"]
        label = _humanize_cluster_label(top_terms, [failures[i] for i in member_indices])
        pct = round((len(member_indices) / float(n_docs)) * 100.0, 1)
        clusters_summary.append({
            "cluster_id": c,
            "label": label,
            "top_terms": top_terms,
            "count": len(member_indices),
            "share_pct": pct,
            "sample_runs": [failures[i].get("fixture_id", f"run_{i}") for i in member_indices[:4]],
        })

    clusters_summary.sort(key=lambda x: x["count"], reverse=True)
    rank_remap = {cs["cluster_id"]: new_idx for new_idx, cs in enumerate(clusters_summary)}
    for new_idx, cs in enumerate(clusters_summary):
        cs["cluster_id"] = new_idx

    for i, v in enumerate(vecs):
        # Hash-seeded orthogonal projection axes so 2D scatter reflects real cosine geometry
        x = sum(v[j] * math.cos(j * 1.6180339) for j in range(len(v)))
        y = sum(v[j] * math.sin(j * 2.7182818) for j in range(len(v)))
        cid = rank_remap.get(assignments[i], 0)
        points.append({
            "fixture_id": failures[i].get("fixture_id", f"fx_{i}"),
            "benchmark": failures[i].get("benchmark", "eval"),
            "cluster_id": cid,
            "cluster_label": clusters_summary[cid]["label"],
            "x": round(x, 4),
            "y": round(y, 4),
            "rationale": failures[i].get("rationale", ""),
            "flags": failures[i].get("regression_flags", []),
        })

    pr_lines = [
        "### AI Trajectory Regression Report (`TracePulse CI`)",
        f"**Evaluated Failing / Regressed Runs:** `{n_docs}` grouped into `{len(clusters_summary)}` root-cause clusters",
        "",
        "| Root-Cause Cluster | Share | Regressed Fixtures | Key Signals |",
        "|---|---|---|---|",
    ]
    for cs in clusters_summary:
        pr_lines.append(
            f"| **{cs['label']}** | `{cs['share_pct']}%` (`{cs['count']}/{n_docs}`) | `{', '.join(cs['sample_runs'][:3])}` | `{', '.join(cs['top_terms'])}` |"
        )

    return {
        "total_failures": n_docs,
        "clusters": clusters_summary,
        "points": points,
        "pr_markdown": "\n".join(pr_lines),
    }


def _humanize_cluster_label(top_terms: List[str], items: List[Dict[str, Any]]) -> str:
    joined = " ".join(top_terms).lower() + " " + " ".join(
        " ".join(it.get("regression_flags", [])) + " " + str(it.get("rationale", "")) for it in items
    ).lower()
    if "loop" in joined or "repeat" in joined:
        return "Repeated Identical Tool Retry Loop"
    if "schema" in joined or "unknown_tool" in joined or "argument" in joined:
        return "Hallucinated Tool Name / Schema Violation"
    if "premature" in joined or "empty" in joined or "dropped" in joined:
        return "Empty Search / Premature Task Termination"
    if "inflation" in joined or "bloat" in joined:
        return "Multi-Step Planning Bloat (> +2 Extra Calls)"
    if "ground" in joined or "policy" in joined or "safety" in joined:
        return "Skipped Verification / Unverified Claim"
    return " / ".join(t.capitalize() for t in top_terms[:2])
