"""Hybrid Hot Analytical Store, Content-Addressed Cold Blob Store, and Drift/SLO Engine.

Implements:
1. Hot Analytical Span & ML Prediction Store (SQLite WAL with vectorized window queries +
   production ClickHouse `MergeTree` / `ReplacingMergeTree` DDL export).
2. Content-Addressed Compressed Cold Blob Store (`zlib`/`gzip`, keyed by `SHA-256`,
   automatically deduplicating repeated system prompts and tool definitions).
3. Statistical Drift & GenAI SLO Engine:
   - Population Stability Index (PSI) across binned feature/score distributions.
   - Exact Two-Sample Kolmogorov-Smirnov (KS) D-statistic and asymptotic p-value.
   - 10-Bin Expected Calibration Error (ECE) + reliability curve bins on delayed ground-truth joins.
   - Out-of-the-box GenAI SLO rollups (p95 TTFT, p95 run duration, tool error rate, loop rate,
     and >2.5 sigma cost-per-successful-task anomaly alerts).
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import sqlite3
import statistics
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


CLICKHOUSE_DDL = """-- Production Analytical Span Store (ClickHouse MergeTree)
CREATE TABLE IF NOT EXISTS ai_spans (
    trace_id          String,
    span_id           String,
    parent_span_id    String,
    service_name      LowCardinality(String),
    operation_name    LowCardinality(String),
    model_name        LowCardinality(String),
    tool_name         LowCardinality(String),
    prompt_version    LowCardinality(String),
    status_code       LowCardinality(String),
    sample_reason     LowCardinality(String),
    start_time_ms     UInt64,
    duration_ms       UInt32,
    ttft_ms           UInt32,
    input_tokens      UInt32,
    output_tokens     UInt32,
    cost_usd          Float64,
    payload_uri       String,
    attributes_json   String
) ENGINE = MergeTree()
PARTITION BY toYYYYMMDD(fromUnixTimestamp64Milli(start_time_ms))
ORDER BY (service_name, operation_name, start_time_ms, trace_id);
"""


def compute_psi(expected: List[float], actual: List[float], bins: int = 10) -> Dict[str, Any]:
    """Compute Population Stability Index: PSI = sum((A_i - E_i) * ln(A_i / E_i))."""
    if not expected or not actual:
        return {"psi": 0.0, "alert": False, "bins": []}
    s_exp = sorted(expected)
    n_e, n_a = float(len(expected)), float(len(actual))
    edges = [s_exp[min(len(s_exp) - 1, int(round(i * (len(s_exp) - 1) / bins)))] for i in range(bins + 1)]
    edges[0] = min(s_exp[0], min(actual)) - 1e-9
    edges[-1] = max(s_exp[-1], max(actual)) + 1e-9

    eps = 1e-4
    psi_total = 0.0
    bin_rows = []
    for b in range(bins):
        lo, hi = edges[b], edges[b + 1]
        if b == bins - 1:
            e_cnt = sum(1 for x in expected if lo <= x <= hi)
            a_cnt = sum(1 for x in actual if lo <= x <= hi)
        else:
            e_cnt = sum(1 for x in expected if lo <= x < hi)
            a_cnt = sum(1 for x in actual if lo <= x < hi)
        e_pct = max(eps, e_cnt / n_e)
        a_pct = max(eps, a_cnt / n_a)
        contrib = (a_pct - e_pct) * math.log(a_pct / e_pct)
        psi_total += contrib
        bin_rows.append({
            "bin": b,
            "range": [round(lo, 4), round(hi, 4)],
            "expected_pct": round(e_pct * 100.0, 2),
            "actual_pct": round(a_pct * 100.0, 2),
            "psi_contrib": round(contrib, 5),
        })

    return {
        "psi": round(psi_total, 4),
        "severity": "CRITICAL_DRIFT" if psi_total > 0.25 else ("MODERATE_DRIFT" if psi_total > 0.10 else "STABLE"),
        "alert": psi_total > 0.20,
        "bins": bin_rows,
    }


def compute_ks_two_sample(sample_a: List[float], sample_b: List[float]) -> Dict[str, Any]:
    """Exact two-sample Kolmogorov-Smirnov statistic D = sup_x |F_1(x) - F_2(x)| and p-value."""
    if not sample_a or not sample_b:
        return {"d_stat": 0.0, "p_value": 1.0, "drift_detected": False}
    a = sorted(sample_a)
    b = sorted(sample_b)
    n1, n2 = len(a), len(b)
    i = j = 0
    d_max = 0.0
    split_x = a[0]
    while i < n1 and j < n2:
        x = a[i] if a[i] <= b[j] else b[j]
        while i < n1 and a[i] <= x:
            i += 1
        while j < n2 and b[j] <= x:
            j += 1
        diff = abs((i / n1) - (j / n2))
        if diff > d_max:
            d_max = diff
            split_x = x

    en = math.sqrt((n1 * n2) / float(n1 + n2))
    lam = (en + 0.12 + 0.11 / en) * d_max
    # Kolmogorov asymptotic series
    p_val = 0.0
    for k in range(1, 35):
        p_val += 2.0 * ((-1) ** (k - 1)) * math.exp(-2.0 * (k * k) * (lam * lam))
    p_val = max(0.0, min(1.0, p_val))
    return {
        "d_stat": round(d_max, 4),
        "max_diff_at_x": round(split_x, 4),
        "p_value": round(p_val, 6),
        "drift_detected": p_val < 0.01 and d_max > 0.12,
    }


def compute_ece_calibration(scores: List[float], actual_binary: List[int], bins: int = 10) -> Dict[str, Any]:
    """Compute Expected Calibration Error (ECE) & reliability curve bins."""
    if not scores or len(scores) != len(actual_binary):
        return {"ece": 0.0, "accuracy": 0.0, "reliability_bins": []}
    n = float(len(scores))
    ece = 0.0
    correct_total = sum(1 for s, y in zip(scores, actual_binary) if (1 if s >= 0.5 else 0) == y)
    curve = []
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [
            i for i, s in enumerate(scores)
            if (lo <= s <= hi if b == bins - 1 else lo <= s < hi)
        ]
        if not idx:
            curve.append({"bin": b, "midpoint": round((lo + hi) / 2, 2), "count": 0, "mean_conf": 0.0, "empirical_acc": 0.0})
            continue
        mean_conf = sum(scores[i] for i in idx) / len(idx)
        emp_acc = sum(actual_binary[i] for i in idx) / len(idx)
        ece += (len(idx) / n) * abs(emp_acc - mean_conf)
        curve.append({
            "bin": b,
            "midpoint": round((lo + hi) / 2, 2),
            "count": len(idx),
            "mean_conf": round(mean_conf, 4),
            "empirical_acc": round(emp_acc, 4),
        })
    return {
        "ece": round(ece, 4),
        "accuracy": round(correct_total / n, 4),
        "alert": ece > 0.06,
        "reliability_bins": curve,
    }


def percentile(vals: List[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    pos = (len(s) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(s[lo])
    return float(s[lo] + (s[hi] - s[lo]) * (pos - lo))


class HybridObservabilityStore:
    """Hot SQLite WAL analytical store + content-addressed gzip cold blob store."""

    def __init__(self, db_path: str = ":memory:", blob_dir: Optional[Path] = None) -> None:
        self.db_path = db_path
        self.blob_dir = blob_dir
        if self.blob_dir:
            self.blob_dir.mkdir(parents=True, exist_ok=True)
        self._mem_blobs: Dict[str, bytes] = {}
        self._lock = threading.Lock()
        self.raw_blob_bytes_in = 0
        self.compressed_blob_bytes_stored = 0
        self.blob_dedup_hits = 0
        self.unique_blobs = 0

        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        with self.conn:
            self.conn.execute("PRAGMA journal_mode=WAL;")
            self.conn.execute("PRAGMA synchronous=NORMAL;")
            self.conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS ai_spans (
                    trace_id TEXT NOT NULL,
                    span_id TEXT NOT NULL,
                    parent_span_id TEXT NOT NULL,
                    service_name TEXT NOT NULL,
                    operation_name TEXT NOT NULL,
                    span_name TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    tool_name TEXT NOT NULL,
                    prompt_version TEXT NOT NULL,
                    status_code TEXT NOT NULL,
                    sample_reason TEXT NOT NULL,
                    start_time_ms INTEGER NOT NULL,
                    duration_ms INTEGER NOT NULL,
                    ttft_ms INTEGER NOT NULL,
                    input_tokens INTEGER NOT NULL,
                    output_tokens INTEGER NOT NULL,
                    cost_usd REAL NOT NULL,
                    payload_uri TEXT NOT NULL,
                    attributes_json TEXT NOT NULL,
                    PRIMARY KEY (trace_id, span_id)
                );
                CREATE INDEX IF NOT EXISTS idx_spans_trace ON ai_spans(trace_id);
                CREATE INDEX IF NOT EXISTS idx_spans_svc_op ON ai_spans(service_name, operation_name, start_time_ms);

                CREATE TABLE IF NOT EXISTS ml_predictions (
                    model_id TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    entity_key TEXT NOT NULL,
                    event_time_ms INTEGER NOT NULL,
                    prediction_score REAL NOT NULL,
                    predicted_label TEXT NOT NULL,
                    actual_label TEXT,
                    pipeline_mode TEXT NOT NULL,
                    feature_vector_json TEXT NOT NULL,
                    PRIMARY KEY (model_id, model_version, entity_key)
                );
                """
            )

    def put_cold_blob(self, payload: Dict[str, Any]) -> str:
        raw_bytes = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        digest = hashlib.sha256(raw_bytes).hexdigest()
        uri = f"blob://sha256/{digest}.json.gz"
        with self._lock:
            self.raw_blob_bytes_in += len(raw_bytes)
            if self.blob_dir:
                fpath = self.blob_dir / f"{digest}.json.gz"
                if fpath.exists():
                    self.blob_dedup_hits += 1
                    return uri
                comp = gzip.compress(raw_bytes, compresslevel=6)
                fpath.write_bytes(comp)
                self.compressed_blob_bytes_stored += len(comp)
                self.unique_blobs += 1
            else:
                if digest in self._mem_blobs:
                    self.blob_dedup_hits += 1
                    return uri
                comp = gzip.compress(raw_bytes, compresslevel=6)
                self._mem_blobs[digest] = comp
                self.compressed_blob_bytes_stored += len(comp)
                self.unique_blobs += 1
        return uri

    def get_cold_blob(self, uri: str) -> Dict[str, Any]:
        if not uri or not uri.startswith("blob://sha256/"):
            return {}
        digest = uri.split("blob://sha256/")[1].replace(".json.gz", "")
        with self._lock:
            if self.blob_dir:
                fpath = self.blob_dir / f"{digest}.json.gz"
                if not fpath.exists():
                    return {}
                comp = fpath.read_bytes()
            else:
                comp = self._mem_blobs.get(digest, b"")
                if not comp:
                    return {}
        return json.loads(gzip.decompress(comp).decode("utf-8"))

    def insert_spans(self, spans: List[Dict[str, Any]]) -> None:
        if not spans:
            return
        rows = [
            (
                s["trace_id"],
                s["span_id"],
                s.get("parent_span_id", ""),
                s.get("service_name", "agent-service"),
                s.get("operation_name", "chat"),
                s.get("span_name", s.get("operation_name", "chat")),
                s.get("model_name", "unknown"),
                s.get("tool_name", ""),
                s.get("prompt_version", "v1"),
                s.get("status_code", "OK"),
                s.get("sample_reason", "KEEP"),
                int(s.get("start_time_ms") or 0),
                int(s.get("duration_ms") or 0),
                int(s.get("ttft_ms") or 0),
                int(s.get("input_tokens") or 0),
                int(s.get("output_tokens") or 0),
                float(s.get("cost_usd") or 0.0),
                s.get("payload_uri", ""),
                json.dumps(s.get("attributes") or {}, ensure_ascii=False),
            )
            for s in spans
        ]
        with self._lock, self.conn:
            self.conn.executemany(
                """
                INSERT OR REPLACE INTO ai_spans (
                    trace_id, span_id, parent_span_id, service_name, operation_name, span_name,
                    model_name, tool_name, prompt_version, status_code, sample_reason,
                    start_time_ms, duration_ms, ttft_ms, input_tokens, output_tokens,
                    cost_usd, payload_uri, attributes_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )

    def upsert_ml_prediction(self, rec: Dict[str, Any]) -> None:
        with self._lock, self.conn:
            self.conn.execute(
                """
                INSERT INTO ml_predictions (
                    model_id, model_version, entity_key, event_time_ms,
                    prediction_score, predicted_label, actual_label, pipeline_mode, feature_vector_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(model_id, model_version, entity_key) DO UPDATE SET
                    actual_label = COALESCE(excluded.actual_label, ml_predictions.actual_label),
                    prediction_score = excluded.prediction_score
                """,
                (
                    rec["ml.model.id"],
                    rec["ml.model.version"],
                    rec["ml.entity_key"],
                    int(rec["event_time_ms"]),
                    float(rec["ml.prediction_score"]),
                    rec["ml.prediction_class"],
                    rec.get("actual_label"),
                    rec.get("ml.pipeline_mode", "online"),
                    json.dumps(rec.get("feature_vector") or {}),
                ),
            )

    def backfill_actual_label(self, model_id: str, model_version: str, entity_key: str, actual_label: str) -> None:
        with self._lock, self.conn:
            self.conn.execute(
                "UPDATE ml_predictions SET actual_label = ? WHERE model_id = ? AND model_version = ? AND entity_key = ?",
                (actual_label, model_id, model_version, entity_key),
            )

    def list_traces(self, limit: int = 40) -> List[Dict[str, Any]]:
        with self._lock:
            cur = self.conn.execute(
                """
                SELECT
                    trace_id,
                    MIN(service_name) AS service_name,
                    MIN(model_name) AS primary_model,
                    MIN(sample_reason) AS sample_reason,
                    COUNT(*) AS span_count,
                    SUM(CASE WHEN status_code != 'OK' THEN 1 ELSE 0 END) AS error_spans,
                    MAX(CASE WHEN status_code = 'LOOP_ABORT' THEN 1 ELSE 0 END) AS loop_abort,
                    MIN(start_time_ms) AS start_ms,
                    MAX(start_time_ms + duration_ms) - MIN(start_time_ms) AS wall_ms,
                    MAX(duration_ms) AS max_span_ms,
                    SUM(input_tokens) AS input_tokens,
                    SUM(output_tokens) AS output_tokens,
                    ROUND(SUM(cost_usd), 6) AS total_cost_usd
                FROM ai_spans
                GROUP BY trace_id
                ORDER BY loop_abort DESC, error_spans DESC, span_count DESC
                LIMIT ?
                """,
                (limit,),
            )
            out = []
            for r in cur.fetchall():
                d = dict(r)
                d["wall_ms"] = max(int(d["wall_ms"] or 0), int(d["max_span_ms"] or 0))
                out.append(d)
            return out

    def get_trace_waterfall(self, trace_id: str, include_blobs: bool = True) -> Dict[str, Any]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT * FROM ai_spans WHERE trace_id = ? ORDER BY start_time_ms ASC, rowid ASC",
                (trace_id,),
            ).fetchall()
        if not rows:
            return {"trace_id": trace_id, "spans": []}
        min_start = min(int(r["start_time_ms"]) for r in rows)
        max_end = max(int(r["start_time_ms"]) + int(r["duration_ms"]) for r in rows)
        total_ms = max(1, max_end - min_start)
        spans = []
        for r in rows:
            sp = dict(r)
            sp["attributes"] = json.loads(sp.pop("attributes_json") or "{}")
            sp["offset_ms"] = max(0, int(sp["start_time_ms"]) - min_start)
            sp["offset_pct"] = round((sp["offset_ms"] / total_ms) * 100.0, 2)
            sp["width_pct"] = round(max(1.2, (max(1, int(sp["duration_ms"])) / total_ms) * 100.0), 2)
            if include_blobs and sp.get("payload_uri"):
                sp["cold_blob"] = self.get_cold_blob(sp["payload_uri"])
            spans.append(sp)
        return {
            "trace_id": trace_id,
            "total_duration_ms": total_ms,
            "span_count": len(spans),
            "total_cost_usd": round(sum(float(s["cost_usd"]) for s in spans), 6),
            "spans": spans,
        }

    def compute_slo_summary(self, baseline_cost_mean: float = 0.08, baseline_cost_std: float = 0.03) -> Dict[str, Any]:
        with self._lock:
            spans = [dict(r) for r in self.conn.execute("SELECT * FROM ai_spans").fetchall()]
        if not spans:
            return {"span_count": 0, "alerts": []}

        ttfts = [float(s["ttft_ms"]) for s in spans if s["operation_name"] == "chat"]
        tool_spans = [s for s in spans if s["operation_name"] == "execute_tool"]
        tool_errors = sum(1 for s in tool_spans if s["status_code"] != "OK")

        by_trace: Dict[str, List[Dict[str, Any]]] = {}
        for s in spans:
            by_trace.setdefault(s["trace_id"], []).append(s)

        run_durations = []
        loop_traces = 0
        success_costs = []
        for tid, tspans in by_trace.items():
            lo = min(int(x["start_time_ms"]) for x in tspans)
            hi = max(int(x["start_time_ms"]) + int(x["duration_ms"]) for x in tspans)
            run_durations.append(float(max(hi - lo, max(int(x["duration_ms"]) for x in tspans))))
            if any(x["status_code"] == "LOOP_ABORT" for x in tspans):
                loop_traces += 1
            if all(x["status_code"] == "OK" for x in tspans):
                success_costs.append(sum(float(x["cost_usd"]) for x in tspans))

        p95_ttft = round(percentile(ttfts, 0.95), 2) if ttfts else 0.0
        p95_run = round(percentile(run_durations, 0.95), 2) if run_durations else 0.0
        tool_err_rate = round((tool_errors / max(1, len(tool_spans))) * 100.0, 2)
        loop_rate = round((loop_traces / max(1, len(by_trace))) * 100.0, 2)
        mean_succ_cost = statistics.mean(success_costs) if success_costs else 0.0
        cost_z = (mean_succ_cost - baseline_cost_mean) / max(1e-6, baseline_cost_std)

        alerts = []
        if p95_ttft > 800.0:
            alerts.append({"slo": "p95_ttft_ms < 800ms", "observed": p95_ttft, "status": "BREACH"})
        if p95_run > 15000.0:
            alerts.append({"slo": "p95_agent_run_ms < 15000ms", "observed": p95_run, "status": "BREACH"})
        if tool_err_rate > 1.5:
            alerts.append({"slo": "tool_error_rate < 1.5%", "observed": tool_err_rate, "status": "BREACH"})
        if loop_rate > 0.5:
            alerts.append({"slo": "agent_loop_rate < 0.5%", "observed": loop_rate, "status": "BREACH"})
        if cost_z > 2.5:
            alerts.append({"slo": "unit_cost_zscore <= 2.5sigma", "observed": round(cost_z, 2), "status": "BREACH"})

        compression_ratio = round(
            self.raw_blob_bytes_in / max(1, self.compressed_blob_bytes_stored), 2
        ) if self.raw_blob_bytes_in else 1.0

        return {
            "span_count": len(spans),
            "trace_count": len(by_trace),
            "p95_ttft_ms": p95_ttft,
            "p95_agent_run_ms": p95_run,
            "tool_error_rate_pct": tool_err_rate,
            "agent_loop_rate_pct": loop_rate,
            "mean_cost_per_success_usd": round(mean_succ_cost, 5),
            "cost_zscore": round(cost_z, 2),
            "cold_blob_stats": {
                "raw_bytes_in": self.raw_blob_bytes_in,
                "compressed_bytes_stored": self.compressed_blob_bytes_stored,
                "effective_compression_x": compression_ratio,
                "unique_blobs": self.unique_blobs,
                "dedup_hits": self.blob_dedup_hits,
            },
            "alerts": alerts,
        }
