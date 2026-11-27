#!/usr/bin/env python3
"""Generate a clean, airy, authentic Excalidraw (.excalidraw + SVG) architecture diagram.

Follows real staff-level Excalidraw whiteboard craft:
- Generous whitespace, soft solid Excalidraw pastel fills, organic Rough.js double-stroke ink (#1e1e1e)
- Compact 1-title + 2-short-line labels inside shapes (zero cramped wall-to-wall paragraphs)
- Clean horizontal & vertical arrow routing that never slices across boxes or text
"""
from __future__ import annotations

import json
import math
import random
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent


def esc(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&apos;")
    )


class CleanExcalidrawBoard:
    def __init__(self, width: int = 1600, height: int = 860, seed: int = 108) -> None:
        self.width = width
        self.height = height
        self.rng = random.Random(seed)
        self.svg: List[str] = []
        self.elements: List[Dict[str, Any]] = []
        self._seq = 1

    def _nid(self) -> str:
        self._seq += 1
        return f"ex_{self._seq}"

    def _j(self, a: float = 1.0) -> float:
        return (self.rng.random() - 0.5) * 2.0 * a

    def _sketch_seg(self, x1: float, y1: float, x2: float, y2: float, rough: float = 0.95) -> str:
        dx, dy = x2 - x1, y2 - y1
        dist = math.hypot(dx, dy)
        amp = min(1.6, max(0.4, dist * 0.0032 * rough))
        out = []
        for p in range(2):
            s = 1.0 if p == 0 else 0.55
            c1x = x1 + dx * 0.34 + self._j(amp * 1.4 * s)
            c1y = y1 + dy * 0.34 + self._j(amp * 1.4 * s)
            c2x = x1 + dx * 0.67 + self._j(amp * 1.4 * s)
            c2y = y1 + dy * 0.67 + self._j(amp * 1.4 * s)
            out.append(
                f"M {x1 + self._j(amp*s):.1f} {y1 + self._j(amp*s):.1f} "
                f"C {c1x:.1f} {c1y:.1f}, {c2x:.1f} {c2y:.1f}, {x2 + self._j(amp*s):.1f} {y2 + self._j(amp*s):.1f}"
            )
        return " ".join(out)

    def zone(self, x: float, y: float, w: float, h: float, label: str, stroke: str, bg: str) -> None:
        self.svg.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="16" fill="{bg}" fill-opacity="0.45" '
            f'stroke="{stroke}" stroke-width="1.6" stroke-dasharray="8 6"/>'
        )
        self.svg.append(
            f'<text x="{x + 18}" y="{y + 28}" fill="{stroke}" '
            f'font-family="Caveat, Segoe Print, Chalkboard SE, sans-serif" font-size="19" font-weight="700">{esc(label)}</text>'
        )
        self.elements.append({
            "id": self._nid(), "type": "rectangle", "x": x, "y": y, "width": w, "height": h,
            "strokeColor": stroke, "backgroundColor": bg, "fillStyle": "solid",
            "strokeWidth": 2, "strokeStyle": "dashed", "roughness": 1, "opacity": 60,
            "roundness": {"type": 3}, "seed": self.rng.randint(1, 99999), "version": 1, "versionNonce": 1, "isDeleted": False,
        })

    def box(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        fill: str,
        title: str,
        sub1: str = "",
        sub2: str = "",
        pill: str = "",
        stroke: str = "#1e1e1e",
    ) -> None:
        # Subtle shadow + crisp solid Excalidraw pastel fill
        self.svg.append(f'<rect x="{x+3}" y="{y+4}" width="{w}" height="{h}" rx="10" fill="#0f172a" fill-opacity="0.04"/>')
        self.svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{fill}"/>')

        r = 9.0
        d = " ".join([
            self._sketch_seg(x + r, y, x + w - r, y),
            self._sketch_seg(x + w, y + r, x + w, y + h - r),
            self._sketch_seg(x + w - r, y + h, x + r, y + h),
            self._sketch_seg(x, y + h - r, x, y + r),
            f"M {x:.1f} {y+r:.1f} Q {x:.1f} {y:.1f} {x+r:.1f} {y:.1f}",
            f"M {x+w-r:.1f} {y:.1f} Q {x+w:.1f} {y:.1f} {x+w:.1f} {y+r:.1f}",
            f"M {x+w:.1f} {y+h-r:.1f} Q {x+w:.1f} {y+h:.1f} {x+w-r:.1f} {y+h:.1f}",
            f"M {x+r:.1f} {y+h:.1f} Q {x:.1f} {y+h:.1f} {x:.1f} {y+h-r:.1f}",
        ])
        self.svg.append(f'<path d="{d}" fill="none" stroke="{stroke}" stroke-width="1.85" stroke-linecap="round"/>')

        cx = x + w / 2.0
        self.svg.append(
            f'<text x="{cx:.1f}" y="{y + 32:.1f}" text-anchor="middle" fill="#18181b" '
            f'font-family="Inter, -apple-system, sans-serif" font-size="15" font-weight="700">{esc(title)}</text>'
        )
        if sub1:
            self.svg.append(
                f'<text x="{cx:.1f}" y="{y + 54:.1f}" text-anchor="middle" fill="#3f3f46" '
                f'font-family="JetBrains Mono, Menlo, monospace" font-size="11.5">{esc(sub1)}</text>'
            )
        if sub2:
            self.svg.append(
                f'<text x="{cx:.1f}" y="{y + 73:.1f}" text-anchor="middle" fill="#52525b" '
                f'font-family="JetBrains Mono, Menlo, monospace" font-size="11.5">{esc(sub2)}</text>'
            )
        if pill:
            pw = max(88.0, len(pill) * 6.8 + 18.0)
            px = cx - pw / 2.0
            py = y + h - 30.0
            self.svg.append(
                f'<rect x="{px:.1f}" y="{py:.1f}" width="{pw:.1f}" height="21" rx="6" fill="#ffffff" fill-opacity="0.92" stroke="{stroke}" stroke-width="1.2"/>'
            )
            self.svg.append(
                f'<text x="{cx:.1f}" y="{py + 14.5:.1f}" text-anchor="middle" fill="#18181b" '
                f'font-family="JetBrains Mono, Menlo, monospace" font-size="10.5" font-weight="600">{esc(pill)}</text>'
            )

        self.elements.append({
            "id": self._nid(), "type": "rectangle", "x": x, "y": y, "width": w, "height": h,
            "strokeColor": stroke, "backgroundColor": fill, "fillStyle": "solid",
            "strokeWidth": 2, "strokeStyle": "solid", "roughness": 1, "opacity": 100,
            "roundness": {"type": 3}, "seed": self.rng.randint(1, 99999), "version": 1, "versionNonce": 1, "isDeleted": False,
        })

    def cylinder(self, x: float, y: float, w: float, h: float, fill: str, title: str, sub1: str, sub2: str, stroke: str = "#1e1e1e") -> None:
        ry = 13.0
        cx = x + w / 2.0
        self.svg.append(
            f'<path d="M {x} {y+ry} L {x} {y+h-ry} A {w/2} {ry} 0 0 0 {x+w} {y+h-ry} L {x+w} {y+ry} Z" fill="{fill}"/>'
        )
        self.svg.append(f'<ellipse cx="{cx}" cy="{y+ry}" rx="{w/2}" ry="{ry}" fill="{fill}" stroke="{stroke}" stroke-width="1.85"/>')
        sides = f"{self._sketch_seg(x, y+ry, x, y+h-ry)} {self._sketch_seg(x+w, y+ry, x+w, y+h-ry)}"
        bot = f"M {x:.1f} {y+h-ry:.1f} C {x + w*0.25:.1f} {y+h+ry*0.75:.1f}, {x + w*0.75:.1f} {y+h+ry*0.75:.1f}, {x+w:.1f} {y+h-ry:.1f}"
        self.svg.append(f'<path d="{sides} {bot}" fill="none" stroke="{stroke}" stroke-width="1.85" stroke-linecap="round"/>')
        self.svg.append(
            f'<text x="{cx:.1f}" y="{y + 52:.1f}" text-anchor="middle" fill="#18181b" font-family="Inter, sans-serif" font-size="14.5" font-weight="700">{esc(title)}</text>'
        )
        self.svg.append(
            f'<text x="{cx:.1f}" y="{y + 73:.1f}" text-anchor="middle" fill="#3f3f46" font-family="JetBrains Mono, monospace" font-size="11">{esc(sub1)}</text>'
        )
        self.svg.append(
            f'<text x="{cx:.1f}" y="{y + 91:.1f}" text-anchor="middle" fill="#52525b" font-family="JetBrains Mono, monospace" font-size="11">{esc(sub2)}</text>'
        )

    def diamond(self, cx: float, cy: float, w: float, h: float, fill: str, title: str, sub: str, stroke: str = "#1e1e1e") -> None:
        pts = [(cx, cy - h / 2), (cx + w / 2, cy), (cx, cy + h / 2), (cx - w / 2, cy)]
        p_str = " ".join(f"{px},{py}" for px, py in pts)
        self.svg.append(f'<polygon points="{p_str}" fill="{fill}"/>')
        edges = " ".join(self._sketch_seg(pts[i][0], pts[i][1], pts[(i + 1) % 4][0], pts[(i + 1) % 4][1]) for i in range(4))
        self.svg.append(f'<path d="{edges}" fill="none" stroke="{stroke}" stroke-width="1.85" stroke-linecap="round"/>')
        self.svg.append(
            f'<text x="{cx:.1f}" y="{cy - 3:.1f}" text-anchor="middle" fill="#18181b" font-family="Inter, sans-serif" font-size="14" font-weight="700">{esc(title)}</text>'
        )
        self.svg.append(
            f'<text x="{cx:.1f}" y="{cy + 15:.1f}" text-anchor="middle" fill="#3f3f46" font-family="JetBrains Mono, monospace" font-size="10.5">{esc(sub)}</text>'
        )

    def arrow(self, x1: float, y1: float, x2: float, y2: float, label: str = "", curve: float = 0.0, color: str = "#1e1e1e", dashed: bool = False) -> None:
        mx, my = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        dx, dy = x2 - x1, y2 - y1
        ln = max(1.0, math.hypot(dx, dy))
        cx = mx + (-dy / ln) * curve
        cy = my + (dx / ln) * curve
        dash = ' stroke-dasharray="6 5"' if dashed else ""
        self.svg.append(
            f'<path d="M {x1:.1f} {y1:.1f} Q {cx:.1f} {cy:.1f} {x2:.1f} {y2:.1f}" fill="none" stroke="{color}" stroke-width="1.85" stroke-linecap="round"{dash}/>'
        )
        ang = math.atan2(y2 - cy, x2 - cx)
        a1, a2 = ang + math.pi - 0.45, ang + math.pi + 0.45
        hx1, hy1 = x2 + 10.5 * math.cos(a1), y2 + 10.5 * math.sin(a1)
        hx2, hy2 = x2 + 10.5 * math.cos(a2), y2 + 10.5 * math.sin(a2)
        self.svg.append(
            f'<path d="M {hx1:.1f} {hy1:.1f} L {x2:.1f} {y2:.1f} L {hx2:.1f} {hy2:.1f}" fill="none" stroke="{color}" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round"/>'
        )
        if label:
            bx = 0.25 * x1 + 0.5 * cx + 0.25 * x2
            by = 0.25 * y1 + 0.5 * cy + 0.25 * y2
            lw = max(56.0, len(label) * 6.5 + 14.0)
            self.svg.append(f'<rect x="{bx - lw/2:.1f}" y="{by - 10:.1f}" width="{lw:.1f}" height="19" rx="5" fill="#ffffff" stroke="{color}" stroke-width="0.9" stroke-opacity="0.25"/>')
            self.svg.append(
                f'<text x="{bx:.1f}" y="{by + 3:.1f}" text-anchor="middle" fill="{color}" font-family="JetBrains Mono, monospace" font-size="10.5" font-weight="600">{esc(label)}</text>'
            )

    def render_svg(self) -> str:
        top = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.width} {self.height}" width="{self.width}" height="{self.height}" role="img" aria-label="TracePulse System Architecture">
  <defs>
    <pattern id="dotGrid" width="24" height="24" patternUnits="userSpaceOnUse">
      <circle cx="2" cy="2" r="1" fill="#d4d4d8" opacity="0.7"/>
    </pattern>
  </defs>
  <rect width="{self.width}" height="{self.height}" rx="14" fill="#fcfcfa" stroke="#e4e4e7" stroke-width="1.5"/>
  <rect width="{self.width}" height="{self.height}" rx="14" fill="url(#dotGrid)"/>

  <text x="48" y="48" fill="#18181b" font-family="Inter, -apple-system, sans-serif" font-size="22" font-weight="700" letter-spacing="-0.02em">TracePulse — OTel Agent Telemetry, Deterministic Replay &amp; Judge Calibration</text>
  <text x="48" y="70" fill="#71717a" font-family="JetBrains Mono, Menlo, monospace" font-size="12">Excalidraw System Board · Benchmarked on 231.7 MB Exgentic Parquet (10,056 Runs / 389.7K Spans) + Live Bedrock</text>
'''
        return top + "\n  " + "\n  ".join(self.svg) + "\n</svg>\n"

    def render_json(self) -> str:
        return json.dumps({
            "type": "excalidraw",
            "version": 2,
            "source": "https://excalidraw.com",
            "elements": self.elements,
            "appState": {"gridSize": 20, "viewBackgroundColor": "#fcfcfa"},
            "files": {},
        }, indent=2)


def main() -> None:
    b = CleanExcalidrawBoard(1600, 860, seed=2026)

    # Spacious Swimlanes
    b.zone(40, 96, 296, 724, "01 · Hot-Path SDK & Edge", "#2563eb", "#eff6ff")
    b.zone(376, 96, 336, 724, "02 · VPC Collector & Sampler", "#16a34a", "#f0fdf4")
    b.zone(752, 96, 404, 424, "03 · Hybrid Hot + Cold Storage", "#d97706", "#fffbeb")
    b.zone(752, 544, 404, 276, "04 · CI Mock-MCP Replay", "#7c3aed", "#f5f3ff")
    b.zone(1196, 96, 364, 724, "05 · Judge & Reflector Loop", "#db2777", "#fdf2f8")

    # Col 1
    b.box(64, 148, 248, 148, "#dbeafe", "OTel GenAI + ML SDK", "Python contextvars · TS ALS", "TTFT, tokens, prompt SHA", pill="p99: 0.15 ms")
    b.box(64, 368, 248, 152, "#ffedd5", "Bounded Ring Buffer", "4,096 slots · OK-first shed", "Async gzip OTLP + breaker", pill="0 Error Drops")
    b.box(64, 596, 248, 152, "#fef3c7", "Shadow AI Gateway", "VPC scrub · Team USD caps", "Async 5% candidate mirror", pill="Fallback Ready")

    # Col 2
    b.box(402, 148, 284, 132, "#dcfce7", "Weaver Contract Gate", "Normalizes gen_ai.* + ml.*", "Flags schema violations", pill="223K spans/s")
    b.box(402, 332, 284, 138, "#fee2e2", "Inline PII & Secret Scrub", "SSN, Email, Phone, JWT +", "Shannon entropy H > 4.5", pill="[REDACTED]")
    b.diamond(544, 580, 272, 128, "#fef08a", "Tail-Sampler Gate", "100% Err/Loop · 5% Healthy")
    b.box(402, 694, 284, 98, "#f4f4f5", "Pluggable OTLP Fan-Out", "Langfuse · Arize Phoenix", "95% healthy baseline shed")

    # Col 3 Top (Storage & Drift)
    b.cylinder(778, 148, 166, 154, "#dbeafe", "Hot OLAP Store", "ClickHouse / DuckDB", "260B metadata · 171ms")
    b.cylinder(966, 148, 166, 154, "#ffedd5", "Cold S3 Blobs", "SHA-256 .json.gz", "Prompt dedup archive")
    b.box(778, 348, 354, 138, "#fef3c7", "Statistical Drift & SLOs", "10-Bin PSI · Exact 2-Sample KS", "10-Bin ECE delayed-label curve", pill="z > 2.5 Cost Alert")

    # Col 3 Bottom (Replay)
    b.box(778, 590, 354, 96, "#ede9fe", "Deterministic Mock-MCP", "Fixture (tool, args_sha256) + Levenshtein")
    b.box(778, 704, 354, 92, "#f3e8ff", "TF-IDF Failure Clusterer", "k-means++ root causes -> GitHub PR table")

    # Col 5 (Judge Lifecycle)
    b.box(1222, 148, 312, 152, "#fce7f3", "Calibrated Judge", "Bedrock Nova Micro · Golden 60", "Tracks Cohen's kappa, FPR, FNR", pill="kappa = 0.900")
    b.box(1222, 368, 312, 156, "#f5d0fe", "Rationale Reflector", "Bedrock Nova Lite inspects", "Judge != Human rationales", pill="v1 -> v2 -> v3")
    b.diamond(1378, 636, 268, 122, "#fecdd3", "Weekly 2% HITL Audit", "Rolling kappa < 0.80 alert")
    b.box(1222, 724, 312, 72, "#fef9c3", "Tiered Cost @ 1M Runs/d", "$8.90/d vs. $6,900/d (99.87% saved)")

    # Clean Non-Crossing Arrows
    b.arrow(188, 296, 188, 366, "enqueue", color="#2563eb")
    b.arrow(312, 444, 400, 214, "OTLP gzip", curve=-22, color="#2563eb")
    b.arrow(312, 672, 400, 402, "VPC scrub", curve=22, color="#d97706")
    b.arrow(544, 280, 544, 330, "", color="#16a34a")
    b.arrow(544, 470, 544, 514, "scrubbed", color="#16a34a")
    b.arrow(544, 644, 544, 692, "fan-out", color="#52525b", dashed=True)

    b.arrow(680, 580, 776, 226, "retained", curve=-24, color="#16a34a")
    b.arrow(944, 225, 964, 225, "", color="#d97706")
    b.arrow(861, 302, 861, 346, "", color="#d97706")
    b.arrow(1049, 302, 1020, 588, "fixtures", curve=22, color="#7c3aed", dashed=True)
    b.arrow(955, 686, 955, 702, "", color="#7c3aed")

    b.arrow(1132, 224, 1220, 224, "5% shadow", color="#db2777")
    b.arrow(1132, 638, 1220, 260, "Tier-3", curve=22, color="#7c3aed", dashed=True)
    b.arrow(1378, 300, 1378, 366, "mismatches", color="#db2777")
    b.arrow(1222, 446, 1222, 255, "rubric patch", curve=-36, color="#9333ea", dashed=True)
    b.arrow(1378, 524, 1378, 574, "2% sample", color="#e11d48")

    svg_out = b.render_svg()
    ET.fromstring(svg_out.encode("utf-8"))
    for folder in (ROOT / "docs", ROOT / "web"):
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "architecture.svg").write_text(svg_out, encoding="utf-8")
        (folder / "architecture.excalidraw").write_text(b.render_json(), encoding="utf-8")
    print("Clean Excalidraw diagram generated & validated.")


if __name__ == "__main__":
    main()
