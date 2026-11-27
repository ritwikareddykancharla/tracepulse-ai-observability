#!/usr/bin/env python3
"""Authenticated Hugging Face Trace Corpus Fetcher (`HF_TOKEN` / `hf` CLI).

1. Downloads all 9 Parquet shards (~232 MB, 10,056 runs) of `Exgentic/agent-llm-traces-v2`
   into `data/hf_parquet/exgentic/` via authenticated Hugging Face Hub CLI / token.
2. Fetches authenticated OTel span trees from `ibm-research/lmcache-agentic-traces_Otel` (767 traces)
   and long-horizon inter-turn `pre_gap` trajectories from `sammshen/lmcache-agentic-traces` (24,880 turns).
"""
from __future__ import annotations

import json
import os
import subprocess
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
PARQUET_DIR = ROOT / "data" / "hf_parquet"


def resolve_hf_token() -> str:
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or ""
    if tok:
        return tok.strip()
    hf_bin = Path.home() / ".local" / "bin" / "hf"
    if hf_bin.exists():
        res = subprocess.run([str(hf_bin), "auth", "token"], capture_output=True, text=True, check=False)
        for line in res.stdout.splitlines():
            line = line.strip()
            if line.startswith("hf_"):
                return line
    return ""


def fetch_rows_authenticated(dataset: str, offset: int = 0, length: int = 50, token: str = "") -> Dict[str, Any]:
    qs = urllib.parse.urlencode({"dataset": dataset, "config": "default", "split": "train", "offset": offset, "length": length})
    url = f"https://datasets-server.huggingface.co/rows?{qs}"
    headers = {"User-Agent": "TracePulse-Observability-Benchmark/1.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def ensure_corpus() -> Dict[str, Any]:
    token = resolve_hf_token()
    exgentic_dir = PARQUET_DIR / "exgentic"
    shards = sorted((exgentic_dir / "data" / "train").glob("*.parquet"))
    if len(shards) < 9:
        hf_bin = Path.home() / ".local" / "bin" / "hf"
        exgentic_dir.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        if token:
            env["HF_TOKEN"] = token
        subprocess.run(
            [str(hf_bin), "download", "--repo-type", "dataset", "Exgentic/agent-llm-traces-v2", "--local-dir", str(exgentic_dir)],
            env=env,
            check=True,
        )
        shards = sorted((exgentic_dir / "data" / "train").glob("*.parquet"))

    companion_file = PARQUET_DIR / "companion_otel_and_pregap.json"
    if not companion_file.exists():
        ibm_rows: List[Dict[str, Any]] = []
        for off in (0, 50, 100):
            try:
                batch = fetch_rows_authenticated("ibm-research/lmcache-agentic-traces_Otel", offset=off, length=25, token=token)
                ibm_rows.extend(r["row"] for r in batch.get("rows", []))
            except Exception:
                break

        samm_rows: List[Dict[str, Any]] = []
        for off in (0, 100, 200, 300):
            try:
                batch = fetch_rows_authenticated("sammshen/lmcache-agentic-traces", offset=off, length=80, token=token)
                for item in batch.get("rows", []):
                    row = item["row"]
                    samm_rows.append({
                        "session_id": row.get("session_id"),
                        "model": row.get("model"),
                        "input_chars": len(str(row.get("input") or "")),
                        "output_length": row.get("output_length", 0),
                        "pre_gap": row.get("pre_gap", 0.0),
                    })
            except Exception:
                break

        companion_file.parent.mkdir(parents=True, exist_ok=True)
        companion_file.write_text(
            json.dumps({"ibm_otel_rows": ibm_rows, "sammshen_rows": samm_rows}, ensure_ascii=False),
            encoding="utf-8",
        )

    total_bytes = sum(p.stat().st_size for p in shards)
    return {
        "authenticated_hf": bool(token),
        "exgentic_shards": len(shards),
        "exgentic_parquet_bytes": total_bytes,
        "exgentic_parquet_mb": round(total_bytes / (1000 * 1000), 2),
        "exgentic_parquet_mib": round(total_bytes / (1024 * 1024), 2),
    }


if __name__ == "__main__":
    print(json.dumps(ensure_corpus(), indent=2))
