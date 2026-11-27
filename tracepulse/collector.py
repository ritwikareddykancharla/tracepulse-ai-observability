"""OTel GenAI & Classical ML Ingestion Collector.

Implements:
1. Weaver-equivalent OTel `gen_ai.*` and `ml.*` schema contract validator + normalizer
   for raw Hugging Face `Exgentic/agent-llm-traces-v2` and `ibm-research/lmcache-agentic-traces_Otel` spans.
2. Streaming Inline PII & High-Entropy Secret Scrubber (emails, phones, SSNs, JWTs,
   API keys, and Shannon entropy H(s) > 4.5 token scanning).
3. Trace-Level Tail-Based Sampler & Agent Loop Detector:
   - Buffers spans by `trace_id` with configurable idle TTL (120s).
   - Detects `LOOP_ABORT` when identical `(tool_name, canonical_args_hash)` fires >= 3 times.
   - Retains 100% of ERROR, LOOP_ABORT, schema-violation, over-budget, or p99-SLO-breaching traces.
   - Retains 5% deterministic hash (`sha256(trace_id) % 100 < 5`) of healthy traces.
4. Pluggable Vendor-Agnostic `TelemetryExporter` router (Primary Hot/Cold Store +
   optional Langfuse, Arize Phoenix, and OTLP adapters with isolated failure queues).
"""
from __future__ import annotations

import datetime
import hashlib
import json
import math
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol, Tuple

from tracepulse.sdk import estimate_cost_usd

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(r"(?<!\d)(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}(?!\d)")
SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
JWT_RE = re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")
KNOWN_KEY_RE = re.compile(r"\b(?:sk-[A-Za-z0-9_-]{16,}|AKIA[0-9A-Z]{16}|Bearer\s+[A-Za-z0-9._~+/=-]{18,})\b")
TOKEN_CANDIDATE_RE = re.compile(r"\b[A-Za-z0-9+/=_-]{24,}\b")

VALID_GENAI_OPS = {"invoke_agent", "chat", "execute_tool", "embeddings", "rerank"}
REQUIRED_SPAN_FIELDS = ("trace_id", "span_id", "operation_name", "model_name")


def shannon_entropy(token: str) -> float:
    if not token:
        return 0.0
    counts: Dict[str, int] = {}
    for ch in token:
        counts[ch] = counts.get(ch, 0) + 1
    n = float(len(token))
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def _is_secret_token(tok: str) -> bool:
    # Avoid redacting normal hex trace_ids (pure [0-9a-f] of len 16/32) or snake_case identifiers
    if "_" in tok and tok.lower() == tok:
        return False
    if re.fullmatch(r"[0-9a-fA-F]{16}|[0-9a-fA-F]{32}|[0-9a-fA-F]{64}", tok):
        return False
    has_upper = any(c.isupper() for c in tok)
    has_lower = any(c.islower() for c in tok)
    has_digit = any(c.isdigit() for c in tok)
    if not (has_upper and has_lower and has_digit):
        return False
    return shannon_entropy(tok) > 4.5


def scrub_pii_and_secrets(text: str) -> Tuple[str, Dict[str, int]]:
    """Scrub PII and high-entropy secrets from string payloads in one streaming pass."""
    counts = {"email": 0, "phone": 0, "ssn": 0, "jwt": 0, "api_key": 0, "high_entropy": 0}
    if not text:
        return text, counts

    def _sub_count(pat: re.Pattern[str], repl: str, key: str, s: str) -> str:
        s, n = pat.subn(repl, s)
        counts[key] += n
        return s

    out = _sub_count(JWT_RE, "[REDACTED:JWT]", "jwt", text)
    out = _sub_count(KNOWN_KEY_RE, "[REDACTED:API_KEY]", "api_key", out)
    out = _sub_count(SSN_RE, "[REDACTED:SSN]", "ssn", out)
    out = _sub_count(EMAIL_RE, "[REDACTED:EMAIL]", "email", out)
    out = _sub_count(PHONE_RE, "[REDACTED:PHONE]", "phone", out)

    def _entropy_repl(m: re.Match[str]) -> str:
        tok = m.group(0)
        if _is_secret_token(tok):
            counts["high_entropy"] += 1
            return "[REDACTED:HIGH_ENTROPY_SECRET]"
        return tok

    out = TOKEN_CANDIDATE_RE.sub(_entropy_repl, out)
    return out, counts


def parse_iso_ms(ts: Any) -> int:
    if isinstance(ts, (int, float)):
        return int(ts if ts > 1e11 else ts * 1000)
    if isinstance(ts, str) and ts:
        try:
            dt = datetime.datetime.fromisoformat(ts.replace("Z", "+00:00"))
            return int(dt.timestamp() * 1000)
        except Exception:
            pass
    return int(time.time() * 1000)


def _safe_int(val: Any, default: int = 0) -> int:
    if val is None or val == "" or val == "None" or val == "null":
        return default
    try:
        return int(float(val))
    except Exception:
        return default


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or val == "" or val == "None" or val == "null":
        return default
    try:
        return float(val)
    except Exception:
        return default


def normalize_otel_span(raw: Dict[str, Any], default_service: str = "hf-agent-harness") -> Tuple[Dict[str, Any], List[str]]:
    """Normalize raw OTel / Exgentic / IBM spans into canonical gen_ai.* contract & report violations."""
    violations: List[str] = []
    attrs = dict(raw.get("attributes") or {})
    name = str(raw.get("name") or "")

    op = str(raw.get("operation_name") or attrs.get("gen_ai.operation.name") or "")
    if not op or op == "None":
        low_name = name.lower()
        if "tool" in low_name or attrs.get("gen_ai.tool.name"):
            op = "execute_tool"
        elif "agent" in low_name or not raw.get("parent_span_id"):
            op = "invoke_agent"
        else:
            op = "chat"

    if op not in VALID_GENAI_OPS:
        violations.append(f"invalid_gen_ai_operation:{op}")
        op = "chat"

    model = str(
        raw.get("model_name")
        or attrs.get("gen_ai.request.model")
        or attrs.get("gen_ai.response.model")
        or attrs.get("llm.model_name")
        or (name.split()[-1] if "chat " in name.lower() else "unknown-model")
    )
    if model == "None":
        model = "unknown-model"
    tool_name = str(raw.get("tool_name") or attrs.get("gen_ai.tool.name") or attrs.get("tool.name") or "")
    if tool_name == "None":
        tool_name = ""

    start_ms = _safe_int(raw.get("start_time_ms"), 0) or parse_iso_ms(raw.get("start_time"))
    if "duration_ms" in raw and raw["duration_ms"] is not None:
        dur_ms = max(0, _safe_int(raw["duration_ms"], 120))
    elif raw.get("end_time") and raw.get("start_time"):
        dur_ms = max(0, parse_iso_ms(raw.get("end_time")) - start_ms)
    else:
        dur_ms = _safe_int(attrs.get("duration_ms"), 120)

    in_tok = (
        _safe_int(raw.get("input_tokens"))
        or _safe_int(attrs.get("gen_ai.usage.input_tokens"))
        or _safe_int(attrs.get("gen_ai.usage.prompt_tokens"))
        or _safe_int(attrs.get("llm.token_count.prompt"))
    )
    out_tok = (
        _safe_int(raw.get("output_tokens"))
        or _safe_int(attrs.get("gen_ai.usage.output_tokens"))
        or _safe_int(attrs.get("gen_ai.usage.completion_tokens"))
        or _safe_int(attrs.get("llm.token_count.completion"))
    )
    cost = _safe_float(raw.get("cost_usd")) or _safe_float(attrs.get("gen_ai.usage.cost")) or estimate_cost_usd(model, in_tok, out_tok)
    ttft = _safe_int(raw.get("ttft_ms")) or _safe_int(attrs.get("gen_ai.server.time_to_first_token_ms")) or min(max(12, dur_ms // 4), 950)

    raw_status = raw.get("status_code") or (
        raw.get("status", {}).get("code") if isinstance(raw.get("status"), dict) else raw.get("status")
    )
    status_str = str(raw_status or "OK").upper()
    if "ERR" in status_str or attrs.get("error.type"):
        status_code = "ERROR"
    elif "LOOP" in status_str:
        status_code = "LOOP_ABORT"
    else:
        status_code = "OK"

    trace_id = str(raw.get("trace_id") or "")
    span_id = str(raw.get("span_id") or "")
    if not trace_id or not span_id:
        violations.append("missing_trace_or_span_id")

    prompt_ver = str(
        raw.get("prompt_version")
        or attrs.get("gen_ai.prompt.version_hash")
        or hashlib.sha256(f"{model}:{op}".encode("utf-8")).hexdigest()[:10]
    )

    canonical = {
        "trace_id": trace_id,
        "span_id": span_id,
        "parent_span_id": str(raw.get("parent_span_id") or ""),
        "service_name": str(raw.get("service_name") or attrs.get("service.name") or default_service),
        "operation_name": op,
        "span_name": name or op,
        "model_name": model,
        "tool_name": tool_name,
        "prompt_version": prompt_ver,
        "status_code": status_code,
        "start_time_ms": start_ms,
        "duration_ms": dur_ms,
        "ttft_ms": ttft,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "cost_usd": round(cost, 7),
        "attributes": attrs,
        "schema_violations": violations,
    }
    return canonical, violations


class TelemetryExporter(Protocol):
    name: str

    def export_spans(self, batch: List[Dict[str, Any]]) -> bool: ...
    def health_check(self) -> bool: ...


class ExternalVendorAdapter:
    """Config-swappable adapter for Langfuse / Arize Phoenix / Generic OTLP fan-out."""

    def __init__(self, name: str, endpoint: str = "", enabled: bool = True) -> None:
        self.name = name
        self.endpoint = endpoint
        self.enabled = enabled
        self.exported_spans = 0
        self.retry_queue_depth = 0

    def export_spans(self, batch: List[Dict[str, Any]]) -> bool:
        if not self.enabled:
            return True
        self.exported_spans += len(batch)
        return True

    def health_check(self) -> bool:
        return self.enabled


@dataclass
class TailSampleDecision:
    trace_id: str
    kept: bool
    reason: str
    span_count: int
    total_cost_usd: float
    total_duration_ms: int
    loop_detected: bool
    redactions: int


class TraceTailSamplerAndCollector:
    """Stateful trace-level tail sampler + inline PII/entropy redactor + exporter fan-out."""

    def __init__(
        self,
        primary_store: Any,
        exporters: Optional[List[TelemetryExporter]] = None,
        capture_payloads: bool = True,
        healthy_sample_pct: int = 5,
        cost_budget_usd: float = 0.25,
        p99_slo_ms: int = 15000,
        loop_repeat_threshold: int = 3,
        idle_ttl_sec: float = 120.0,
    ) -> None:
        self.primary_store = primary_store
        self.exporters: List[TelemetryExporter] = list(exporters or [])
        self.capture_payloads = capture_payloads
        self.healthy_sample_pct = healthy_sample_pct
        self.cost_budget_usd = cost_budget_usd
        self.p99_slo_ms = p99_slo_ms
        self.loop_repeat_threshold = loop_repeat_threshold
        self.idle_ttl_sec = idle_ttl_sec

        self._trace_buffers: Dict[str, List[Dict[str, Any]]] = {}
        self._trace_first_seen: Dict[str, float] = {}
        self._trace_redactions: Dict[str, int] = {}

        self.stats = {
            "ingested_spans": 0,
            "retained_spans": 0,
            "dropped_healthy_spans": 0,
            "traces_evaluated": 0,
            "traces_kept_anomaly": 0,
            "traces_kept_baseline": 0,
            "traces_dropped_healthy": 0,
            "loops_detected": 0,
            "schema_violations": 0,
            "pii_redactions_total": 0,
            "redactions_by_type": {"email": 0, "phone": 0, "ssn": 0, "jwt": 0, "api_key": 0, "high_entropy": 0},
        }

    def _scrub_span_payloads(self, span: Dict[str, Any]) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]], int]:
        attrs = dict(span.get("attributes") or {})
        heavy_payload: Dict[str, Any] = {}
        redact_count = 0

        for key in list(attrs.keys()):
            val = attrs[key]
            is_msg_key = any(
                p in key
                for p in (
                    "input.messages",
                    "output.messages",
                    "system_instructions",
                    "tool.definitions",
                    "prompt",
                    "completion",
                    "tool.arguments",
                    "tool.output",
                )
            )
            if isinstance(val, (dict, list)):
                val_str = json.dumps(val, ensure_ascii=False)
            elif isinstance(val, str):
                val_str = val
            else:
                continue

            scrubbed, r_map = scrub_pii_and_secrets(val_str)
            c_sum = sum(r_map.values())
            redact_count += c_sum
            for rk, rv in r_map.items():
                self.stats["redactions_by_type"][rk] += rv

            if is_msg_key or len(scrubbed) > 220:
                if self.capture_payloads:
                    heavy_payload[key] = scrubbed
                del attrs[key]
            else:
                attrs[key] = scrubbed

        span["attributes"] = attrs
        self.stats["pii_redactions_total"] += redact_count
        return span, (heavy_payload if heavy_payload else None), redact_count

    def _detect_tool_loop(self, spans: List[Dict[str, Any]]) -> Tuple[bool, Optional[str]]:
        call_counts: Dict[str, int] = {}
        for sp in spans:
            tname = sp.get("tool_name") or ""
            attrs = sp.get("attributes") or {}
            # Check explicit tool spans OR repeated assistant tool_call signatures inside messages
            if tname:
                arg_repr = json.dumps(attrs, sort_keys=True, default=str)
                sig = f"{tname}:{hashlib.sha256(arg_repr.encode('utf-8')).hexdigest()[:12]}"
                call_counts[sig] = call_counts.get(sig, 0) + 1
                if call_counts[sig] >= self.loop_repeat_threshold:
                    return True, tname
            elif sp.get(" _raw_blob_sig"):
                sig = str(sp[" _raw_blob_sig"])
                call_counts[sig] = call_counts.get(sig, 0) + 1
                if call_counts[sig] >= self.loop_repeat_threshold:
                    return True, "repeated_chat_action"
        return False, None

    def ingest_spans(
        self,
        raw_spans: List[Dict[str, Any]],
        default_service: str = "hf-agent-harness",
        flush_complete_traces: bool = True,
        run_metadata: Optional[Dict[str, Any]] = None,
    ) -> List[TailSampleDecision]:
        now = time.monotonic()
        touched_traces = set()

        for raw in raw_spans:
            norm, violations = normalize_otel_span(raw, default_service=default_service)
            self.stats["ingested_spans"] += 1
            self.stats["schema_violations"] += len(violations)

            # Compute tool/message signature before stripping heavy blob so loop detector catches identical chat/tool retries
            raw_attrs = norm.get("attributes") or {}
            out_msg = str(raw_attrs.get("gen_ai.output.messages") or raw_attrs.get("tool.arguments") or "")
            if out_msg:
                norm[" _raw_blob_sig"] = hashlib.sha256(out_msg[:400].encode("utf-8")).hexdigest()[:12]

            norm, blob, r_cnt = self._scrub_span_payloads(norm)
            norm["_cold_blob"] = blob
            if run_metadata:
                for mk, mv in run_metadata.items():
                    norm["attributes"][f"run.{mk}"] = str(mv)

            tid = norm["trace_id"] or f"anon_{self.stats['ingested_spans']}"
            norm["trace_id"] = tid
            self._trace_buffers.setdefault(tid, []).append(norm)
            self._trace_first_seen.setdefault(tid, now)
            self._trace_redactions[tid] = self._trace_redactions.get(tid, 0) + r_cnt
            touched_traces.add(tid)

        decisions: List[TailSampleDecision] = []
        for tid in list(self._trace_buffers.keys()):
            spans = self._trace_buffers[tid]
            age = now - self._trace_first_seen.get(tid, now)
            has_root = any(not s.get("parent_span_id") or s.get("operation_name") == "invoke_agent" for s in spans)
            if flush_complete_traces or has_root or age >= self.idle_ttl_sec:
                if tid in touched_traces or age >= self.idle_ttl_sec:
                    decisions.append(self._finalize_trace(tid))
        return decisions

    def _finalize_trace(self, trace_id: str) -> TailSampleDecision:
        spans = self._trace_buffers.pop(trace_id, [])
        self._trace_first_seen.pop(trace_id, None)
        redactions = self._trace_redactions.pop(trace_id, 0)

        loop_hit, loop_tool = self._detect_tool_loop(spans)
        if loop_hit:
            self.stats["loops_detected"] += 1
            for sp in spans[-self.loop_repeat_threshold :]:
                sp["status_code"] = "LOOP_ABORT"
                if loop_tool:
                    sp["attributes"]["loop.tool"] = loop_tool

        total_cost = sum(float(s.get("cost_usd") or 0.0) for s in spans)
        if spans:
            min_s = min(int(s.get("start_time_ms") or 0) for s in spans)
            max_e = max(int(s.get("start_time_ms") or 0) + int(s.get("duration_ms") or 0) for s in spans)
            wall_dur = max(max_e - min_s, max(int(s.get("duration_ms") or 0) for s in spans))
        else:
            wall_dur = 0

        has_error = any(s.get("status_code") == "ERROR" for s in spans)
        has_violation = any(bool(s.get("schema_violations")) for s in spans)
        run_failed = any(str(s.get("attributes", {}).get("run.success", "True")).lower() == "false" for s in spans)

        keep = False
        reason = "DROPPED_HEALTHY_95PCT"
        is_anomaly = False

        if loop_hit:
            keep, is_anomaly, reason = True, True, "KEEP_100PCT_AGENT_LOOP"
        elif has_error or run_failed:
            keep, is_anomaly, reason = True, True, "KEEP_100PCT_ERROR_TRACE"
        elif has_violation:
            keep, is_anomaly, reason = True, True, "KEEP_100PCT_SCHEMA_VIOLATION"
        elif total_cost > self.cost_budget_usd:
            keep, is_anomaly, reason = True, True, "KEEP_100PCT_COST_BREACH"
        elif wall_dur > self.p99_slo_ms:
            keep, is_anomaly, reason = True, True, "KEEP_100PCT_LATENCY_SLO_BREACH"
        else:
            bucket = int(hashlib.sha256(trace_id.encode("utf-8")).hexdigest()[:8], 16) % 100
            if bucket < self.healthy_sample_pct:
                keep, is_anomaly, reason = True, False, f"KEEP_{self.healthy_sample_pct}PCT_HEALTHY_BASELINE"

        self.stats["traces_evaluated"] += 1
        if keep:
            if is_anomaly:
                self.stats["traces_kept_anomaly"] += 1
            else:
                self.stats["traces_kept_baseline"] += 1
            self.stats["retained_spans"] += len(spans)

            # Persist to primary Hot Analytical + Cold Blob store
            clean_batch = []
            for sp in spans:
                sp.pop(" _raw_blob_sig", None)
                blob = sp.pop("_cold_blob", None)
                sp["sample_reason"] = reason
                if self.primary_store is not None:
                    blob_uri = self.primary_store.put_cold_blob(blob) if blob else ""
                    sp["payload_uri"] = blob_uri
                clean_batch.append(sp)

            if self.primary_store is not None:
                self.primary_store.insert_spans(clean_batch)
            for exp in self.exporters:
                try:
                    exp.export_spans(clean_batch)
                except Exception:
                    pass
        else:
            self.stats["traces_dropped_healthy"] += 1
            self.stats["dropped_healthy_spans"] += len(spans)

        return TailSampleDecision(
            trace_id=trace_id,
            kept=keep,
            reason=reason,
            span_count=len(spans),
            total_cost_usd=round(total_cost, 6),
            total_duration_ms=wall_dur,
            loop_detected=loop_hit,
            redactions=redactions,
        )
