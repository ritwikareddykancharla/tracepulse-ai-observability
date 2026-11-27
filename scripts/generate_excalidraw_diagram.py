#!/usr/bin/env python3
"""Generate authentic Excalidraw (.excalidraw v2 JSON) + Rough.js-style hand-drawn hachure SVG.

Produces:
  - docs/architecture.excalidraw  (importable directly into excalidraw.com / VS Code Excalidraw)
  - docs/architecture.svg         (true Rough.js double-stroke + hachure pastel Excalidraw SVG)
  - web/architecture.svg          (copy served by static web workbench)
"""
from __future__ import annotations

import json
import math
import random
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent


def xml_esc(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&apos;")
    )


class RoughSketchSVG:
    """Deterministic Rough.js-equivalent hand-drawn SVG primitive builder (double-stroke + hachure)."""

    def __init__(self, width: int = 1520, height: int = 880, seed: int = 42) -> None:
        self.width = width
        self.height = height
        self.rng = random.Random(seed)
        self.parts: List[str] = []
        self.excalidraw_elements: List[Dict[str, Any]] = []
        self._id_counter = 100

    def _next_id(self) -> str:
        self._id_counter += 1
        return f"tp_el_{self._id_counter}"

    def _j(self, amp: float = 1.35) -> float:
        return (self.rng.random() - 0.5) * 2.0 * amp

    def rough_line_path(self, x1: float, y1: float, x2: float, y2: float, roughness: float = 1.25) -> str:
        """Two-pass organic Rough.js cubic-bezier line stroke."""
        dx, dy = x2 - x1, y2 - y1
        length = math.hypot(dx, dy)
        amp = min(2.2, max(0.55, length * 0.0045 * roughness))
        cmds = []
        for pass_idx in range(2):
            scale = 1.0 if pass_idx == 0 else 0.65
            sx = x1 + self._j(amp * scale)
            sy = y1 + self._j(amp * scale)
            ex = x2 + self._j(amp * scale)
            ey = y2 + self._j(amp * scale)
            c1x = x1 + dx * 0.33 + self._j(amp * 1.6 * scale)
            c1y = y1 + dy * 0.33 + self._j(amp * 1.6 * scale)
            c2x = x1 + dx * 0.68 + self._j(amp * 1.6 * scale)
            c2y = y1 + dy * 0.68 + self._j(amp * 1.6 * scale)
            cmds.append(f"M {sx:.1f} {sy:.1f} C {c1x:.1f} {c1y:.1f}, {c2x:.1f} {c2y:.1f}, {ex:.1f} {ey:.1f}")
        return " ".join(cmds)

    def hachure_rect_paths(self, x: float, y: float, w: float, h: float, gap: float = 7.5) -> str:
        """Diagonal -45deg Rough.js hachure fill strokes clipped inside a rectangle."""
        cmds = []
        total = w + h
        d = gap
        while d < total:
            # Line x_local + y_local = d inside [0, w] x [0, h]
            pts: List[Tuple[float, float]] = []
            if 0 <= d <= w:
                pts.append((x + d, y))
            if 0 <= d - h <= w:
                pts.append((x + (d - h), y + h))
            if 0 < d < h:
                pts.append((x, y + d))
            if 0 < d - w < h:
                pts.append((x + w, y + (d - w)))
            if len(pts) >= 2:
                (ax, ay), (bx, by) = pts[0], pts[1]
                # Inset slightly so hatch stays inside sketchy border
                mx, my = (ax + bx) * 0.5, (ay + by) * 0.5
                ax = ax + (mx - ax) * 0.05 + self._j(0.7)
                ay = ay + (my - ay) * 0.05 + self._j(0.7)
                bx = bx + (mx - bx) * 0.05 + self._j(0.7)
                by = by + (my - by) * 0.05 + self._j(0.7)
                cmds.append(
                    f"M {ax:.1f} {ay:.1f} Q {mx + self._j(1.1):.1f} {my + self._j(1.1):.1f} {bx:.1f} {by:.1f}"
                )
            d += gap
        return " ".join(cmds)

    def add_zone(self, x: float, y: float, w: float, h: float, label: str, tint: str, border: str) -> None:
        """Dashed Excalidraw Swimlane / Subsystem Zone."""
        self.parts.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="14" fill="{tint}" fill-opacity="0.42" '
            f'stroke="{border}" stroke-width="1.8" stroke-dasharray="9 6"/>'
        )
        self.parts.append(
            f'<text x="{x + 16}" y="{y + 24}" fill="{border}" '
            f'font-family="Virgil, Caveat, Segoe Print, Bradley Hand, Comic Sans MS, cursive" '
            f'font-size="15.5" font-weight="700">{xml_esc(label)}</text>'
        )
        self.excalidraw_elements.append({
            "id": self._next_id(),
            "type": "rectangle",
            "x": x,
            "y": y,
            "width": w,
            "height": h,
            "strokeColor": border,
            "backgroundColor": tint,
            "fillStyle": "solid",
            "strokeWidth": 2,
            "strokeStyle": "dashed",
            "roughness": 1,
            "opacity": 65,
            "roundness": {"type": 3},
            "seed": self.rng.randint(1, 999999),
            "version": 1,
            "versionNonce": self.rng.randint(1, 999999),
            "isDeleted": False,
        })

    def add_sketch_box(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        fill: str,
        hatch_stroke: str,
        title: str,
        lines: List[str],
        badge: str = "",
        stroke: str = "#1e1e1e",
        fill_style: str = "hachure",
    ) -> None:
        # Soft pastel base + authentic diagonal hachure strokes
        self.parts.append(f'<rect x="{x + 1}" y="{y + 1}" width="{w - 2}" height="{h - 2}" rx="8" fill="{fill}" fill-opacity="0.38"/>')
        if fill_style == "hachure":
            hpath = self.hachure_rect_paths(x + 3, y + 3, w - 6, h - 6, gap=9.0)
            self.parts.append(
                f'<path d="{hpath}" fill="none" stroke="{hatch_stroke}" stroke-width="1.1" stroke-linecap="round" opacity="0.28"/>'
            )

        # Sketchy 4-edge Rough.js outline
        r = 7.0
        edges = [
            self.rough_line_path(x + r, y, x + w - r, y),
            self.rough_line_path(x + w, y + r, x + w, y + h - r),
            self.rough_line_path(x + w - r, y + h, x + r, y + h),
            self.rough_line_path(x, y + h - r, x, y + r),
        ]
        # Sketchy rounded corners
        corners = (
            f"M {x:.1f} {y+r:.1f} Q {x:.1f} {y:.1f} {x+r:.1f} {y:.1f} "
            f"M {x+w-r:.1f} {y:.1f} Q {x+w:.1f} {y:.1f} {x+w:.1f} {y+r:.1f} "
            f"M {x+w:.1f} {y+h-r:.1f} Q {x+w:.1f} {y+h:.1f} {x+w-r:.1f} {y+h:.1f} "
            f"M {x+r:.1f} {y+h:.1f} Q {x:.1f} {y+h:.1f} {x:.1f} {y+h-r:.1f}"
        )
        self.parts.append(
            f'<path d="{" ".join(edges)} {corners}" fill="none" stroke="{stroke}" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round"/>'
        )

        # Title in Excalidraw hand-drawn font
        ty = y + 25
        self.parts.append(
            f'<text x="{x + 14}" y="{ty}" fill="#141414" '
            f'font-family="Virgil, Caveat, Segoe Print, Bradley Hand, cursive" '
            f'font-size="16" font-weight="700">{xml_esc(title)}</text>'
        )

        # Body lines in crisp mono/clean sketch notes
        cy = ty + 21
        for ln in lines:
            self.parts.append(
                f'<text x="{x + 14}" y="{cy}" fill="#2b2b2b" '
                f'font-family="Cascadia Code, JetBrains Mono, Menlo, monospace" '
                f'font-size="11.5">{xml_esc(ln)}</text>'
            )
            cy += 17.5

        if badge:
            bw = max(92, len(badge) * 7.2 + 18)
            bx = x + w - bw - 10
            by = y + h - 27
            self.parts.append(
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="20" rx="5" fill="#ffffff" fill-opacity="0.9" stroke="{stroke}" stroke-width="1.2"/>'
            )
            self.parts.append(
                f'<text x="{bx + bw / 2:.1f}" y="{by + 14:.1f}" text-anchor="middle" fill="#111827" '
                f'font-family="Cascadia Code, JetBrains Mono, monospace" font-size="10.5" font-weight="700">{xml_esc(badge)}</text>'
            )

        self.excalidraw_elements.append({
            "id": self._next_id(),
            "type": "rectangle",
            "x": x,
            "y": y,
            "width": w,
            "height": h,
            "strokeColor": stroke,
            "backgroundColor": fill,
            "fillStyle": fill_style,
            "strokeWidth": 2,
            "strokeStyle": "solid",
            "roughness": 1,
            "opacity": 100,
            "roundness": {"type": 3},
            "seed": self.rng.randint(1, 999999),
            "version": 1,
            "versionNonce": self.rng.randint(1, 999999),
            "isDeleted": False,
        })
        self.excalidraw_elements.append({
            "id": self._next_id(),
            "type": "text",
            "x": x + 12,
            "y": y + 10,
            "width": w - 24,
            "height": h - 20,
            "text": title + "\n" + "\n".join(lines),
            "fontSize": 16,
            "fontFamily": 1,
            "textAlign": "left",
            "verticalAlign": "top",
            "strokeColor": "#1e1e1e",
            "backgroundColor": "transparent",
            "fillStyle": "hachure",
            "strokeWidth": 1,
            "roughness": 1,
            "opacity": 100,
            "seed": self.rng.randint(1, 999999),
            "version": 1,
            "versionNonce": self.rng.randint(1, 999999),
            "isDeleted": False,
        })

    def add_sketch_cylinder(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        fill: str,
        hatch_stroke: str,
        title: str,
        lines: List[str],
        stroke: str = "#1e1e1e",
    ) -> None:
        """Hand-drawn Excalidraw Database / Blob Cylinder."""
        ry = 13.0
        cx = x + w / 2.0
        # Body fill + hachure
        self.parts.append(
            f'<path d="M {x} {y+ry} L {x} {y+h-ry} A {w/2} {ry} 0 0 0 {x+w} {y+h-ry} L {x+w} {y+ry} Z" '
            f'fill="{fill}" fill-opacity="0.52"/>'
        )
        hpath = self.hachure_rect_paths(x + 6, y + ry + 6, w - 12, h - 2 * ry - 10, gap=8.5)
        self.parts.append(f'<path d="{hpath}" fill="none" stroke="{hatch_stroke}" stroke-width="1.2" opacity="0.62"/>')

        # Top cap fill + double-stroke ellipse
        self.parts.append(f'<ellipse cx="{cx}" cy="{y+ry}" rx="{w/2}" ry="{ry}" fill="{fill}" stroke="{stroke}" stroke-width="1.8"/>')
        self.parts.append(
            f'<ellipse cx="{cx + self._j(0.9):.1f}" cy="{y+ry + self._j(0.8):.1f}" rx="{w/2 - 0.8:.1f}" ry="{ry - 0.6:.1f}" '
            f'fill="none" stroke="{stroke}" stroke-width="1.2"/>'
        )
        # Sketchy side walls + bottom arc
        sides = f"{self.rough_line_path(x, y+ry, x, y+h-ry)} {self.rough_line_path(x+w, y+ry, x+w, y+h-ry)}"
        bot1 = f"M {x:.1f} {y+h-ry:.1f} C {x + w*0.25:.1f} {y+h+ry*0.75:.1f}, {x + w*0.75:.1f} {y+h+ry*0.75:.1f}, {x+w:.1f} {y+h-ry:.1f}"
        bot2 = f"M {x+0.8:.1f} {y+h-ry+0.8:.1f} C {x + w*0.26:.1f} {y+h+ry*0.65:.1f}, {x + w*0.74:.1f} {y+h+ry*0.65:.1f}, {x+w-0.8:.1f} {y+h-ry+0.6:.1f}"
        self.parts.append(f'<path d="{sides} {bot1} {bot2}" fill="none" stroke="{stroke}" stroke-width="1.8" stroke-linecap="round"/>')

        ty = y + ry * 2 + 20
        self.parts.append(
            f'<text x="{cx:.1f}" y="{ty:.1f}" text-anchor="middle" fill="#141414" '
            f'font-family="Virgil, Caveat, Segoe Print, cursive" font-size="15.5" font-weight="700">{xml_esc(title)}</text>'
        )
        cy = ty + 19
        for ln in lines:
            self.parts.append(
                f'<text x="{cx:.1f}" y="{cy:.1f}" text-anchor="middle" fill="#2b2b2b" '
                f'font-family="Cascadia Code, JetBrains Mono, monospace" font-size="11">{xml_esc(ln)}</text>'
            )
            cy += 16.5

        self.excalidraw_elements.append({
            "id": self._next_id(),
            "type": "ellipse",
            "x": x,
            "y": y,
            "width": w,
            "height": h,
            "strokeColor": stroke,
            "backgroundColor": fill,
            "fillStyle": "hachure",
            "strokeWidth": 2,
            "roughness": 1,
            "opacity": 100,
            "seed": self.rng.randint(1, 999999),
            "version": 1,
            "versionNonce": self.rng.randint(1, 999999),
            "isDeleted": False,
        })

    def add_sketch_diamond(
        self,
        cx: float,
        cy: float,
        w: float,
        h: float,
        fill: str,
        hatch_stroke: str,
        title: str,
        subtitle: str,
        stroke: str = "#1e1e1e",
    ) -> None:
        """Hand-drawn Excalidraw Decision Diamond."""
        top = (cx, cy - h / 2)
        right = (cx + w / 2, cy)
        bot = (cx, cy + h / 2)
        left = (cx - w / 2, cy)
        poly = f"{top[0]},{top[1]} {right[0]},{right[1]} {bot[0]},{bot[1]} {left[0]},{left[1]}"
        self.parts.append(f'<polygon points="{poly}" fill="{fill}" fill-opacity="0.62"/>')
        edges = " ".join([
            self.rough_line_path(top[0], top[1], right[0], right[1]),
            self.rough_line_path(right[0], right[1], bot[0], bot[1]),
            self.rough_line_path(bot[0], bot[1], left[0], left[1]),
            self.rough_line_path(left[0], left[1], top[0], top[1]),
        ])
        self.parts.append(f'<path d="{edges}" fill="none" stroke="{stroke}" stroke-width="1.85" stroke-linecap="round"/>')
        self.parts.append(
            f'<text x="{cx:.1f}" y="{cy - 4:.1f}" text-anchor="middle" fill="#141414" '
            f'font-family="Virgil, Caveat, Segoe Print, cursive" font-size="14.5" font-weight="700">{xml_esc(title)}</text>'
        )
        self.parts.append(
            f'<text x="{cx:.1f}" y="{cy + 14:.1f}" text-anchor="middle" fill="#374151" '
            f'font-family="Cascadia Code, JetBrains Mono, monospace" font-size="10.5">{xml_esc(subtitle)}</text>'
        )
        self.excalidraw_elements.append({
            "id": self._next_id(),
            "type": "diamond",
            "x": cx - w / 2,
            "y": cy - h / 2,
            "width": w,
            "height": h,
            "strokeColor": stroke,
            "backgroundColor": fill,
            "fillStyle": "hachure",
            "strokeWidth": 2,
            "roughness": 1,
            "opacity": 100,
            "seed": self.rng.randint(1, 999999),
            "version": 1,
            "versionNonce": self.rng.randint(1, 999999),
            "isDeleted": False,
        })

    def add_sketch_arrow(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        label: str = "",
        curve: float = 0.0,
        color: str = "#1e1e1e",
        dashed: bool = False,
        label_offset: Tuple[float, float] = (0.0, -9.0),
    ) -> None:
        """Hand-drawn curved Excalidraw arrow with open sketchy V-head + pill callout."""
        mx = (x1 + x2) / 2.0
        my = (y1 + y2) / 2.0
        dx, dy = x2 - x1, y2 - y1
        length = max(1.0, math.hypot(dx, dy))
        nx, ny = -dy / length, dx / length
        cx = mx + nx * curve
        cy = my + ny * curve

        dash_attr = ' stroke-dasharray="7 5"' if dashed else ""
        for pass_i in range(2):
            j = 0.9 if pass_i == 0 else 0.5
            p = (
                f"M {x1 + self._j(j):.1f} {y1 + self._j(j):.1f} "
                f"Q {cx + self._j(j*1.4):.1f} {cy + self._j(j*1.4):.1f} {x2 + self._j(j):.1f} {y2 + self._j(j):.1f}"
            )
            self.parts.append(
                f'<path d="{p}" fill="none" stroke="{color}" stroke-width="{1.9 if pass_i==0 else 1.15}" '
                f'stroke-linecap="round"{dash_attr}/>'
            )

        # Tangent angle at endpoint (x2, y2) of quadratic Bezier from control point (cx, cy)
        ang = math.atan2(y2 - cy, x2 - cx)
        head_len = 11.5
        a1 = ang + math.pi - 0.46
        a2 = ang + math.pi + 0.46
        hx1, hy1 = x2 + head_len * math.cos(a1), y2 + head_len * math.sin(a1)
        hx2, hy2 = x2 + head_len * math.cos(a2), y2 + head_len * math.sin(a2)
        head_p = f"{self.rough_line_path(x2, y2, hx1, hy1, 0.9)} {self.rough_line_path(x2, y2, hx2, hy2, 0.9)}"
        self.parts.append(f'<path d="{head_p}" fill="none" stroke="{color}" stroke-width="1.9" stroke-linecap="round"/>')

        if label:
            # Midpoint on quadratic Bezier at t=0.5: 0.25*P0 + 0.5*C + 0.25*P2
            bx = 0.25 * x1 + 0.5 * cx + 0.25 * x2 + label_offset[0]
            by = 0.25 * y1 + 0.5 * cy + 0.25 * y2 + label_offset[1]
            lw = max(58.0, len(label) * 6.9 + 14.0)
            self.parts.append(
                f'<rect x="{bx - lw/2:.1f}" y="{by - 12:.1f}" width="{lw:.1f}" height="18" rx="4" '
                f'fill="#fdfdfb" fill-opacity="0.94" stroke="{color}" stroke-width="0.9" stroke-opacity="0.35"/>'
            )
            self.parts.append(
                f'<text x="{bx:.1f}" y="{by + 1:.1f}" text-anchor="middle" fill="{color}" '
                f'font-family="Virgil, Caveat, Segoe Print, cursive" font-size="12.5" font-weight="700">{xml_esc(label)}</text>'
            )

        self.excalidraw_elements.append({
            "id": self._next_id(),
            "type": "arrow",
            "x": x1,
            "y": y1,
            "width": abs(dx),
            "height": abs(dy),
            "points": [[0, 0], [dx, dy]],
            "strokeColor": color,
            "backgroundColor": "transparent",
            "fillStyle": "hachure",
            "strokeWidth": 2,
            "strokeStyle": "dashed" if dashed else "solid",
            "roughness": 1,
            "opacity": 100,
            "endArrowhead": "arrow",
            "seed": self.rng.randint(1, 999999),
            "version": 1,
            "versionNonce": self.rng.randint(1, 999999),
            "isDeleted": False,
        })

    def add_sticky_note(self, x: float, y: float, w: float, h: float, lines: List[str], fill: str = "#fff3bf") -> None:
        """Hand-drawn Excalidraw yellow annotation note."""
        self.parts.append(f'<rect x="{x+3}" y="{y+4}" width="{w}" height="{h}" rx="4" fill="#000000" fill-opacity="0.06"/>')
        self.parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="4" fill="{fill}"/>')
        edges = " ".join([
            self.rough_line_path(x, y, x + w, y, 0.9),
            self.rough_line_path(x + w, y, x + w, y + h, 0.9),
            self.rough_line_path(x + w, y + h, x, y + h, 0.9),
            self.rough_line_path(x, y + h, x, y, 0.9),
        ])
        self.parts.append(f'<path d="{edges}" fill="none" stroke="#d97706" stroke-width="1.4"/>')
        cy = y + 21
        for i, ln in enumerate(lines):
            weight = "700" if i == 0 else "400"
            self.parts.append(
                f'<text x="{x + 12}" y="{cy}" fill="#451a03" '
                f'font-family="Virgil, Caveat, Segoe Print, cursive" font-size="13.5" font-weight="{weight}">{xml_esc(ln)}</text>'
            )
            cy += 17.5

    def render_svg(self) -> str:
        header = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.width} {self.height}" width="{self.width}" height="{self.height}" role="img" aria-label="TracePulse Excalidraw Architecture Diagram">
  <defs>
    <pattern id="excaliGrid" width="24" height="24" patternUnits="userSpaceOnUse">
      <circle cx="2" cy="2" r="1" fill="#d6d3cd" opacity="0.65"/>
    </pattern>
  </defs>
  <rect width="{self.width}" height="{self.height}" rx="12" fill="#fdfdfb" stroke="#e5e2dc" stroke-width="1.5"/>
  <rect width="{self.width}" height="{self.height}" rx="12" fill="url(#excaliGrid)"/>

  <!-- Hand-lettered Excalidraw Header -->
  <text x="42" y="44" fill="#141414" font-family="Virgil, Caveat, Segoe Print, Bradley Hand, cursive" font-size="26" font-weight="700">TracePulse — Unified OTel Agent Telemetry, Deterministic Replay &amp; Self-Calibrating Judge</text>
  <text x="44" y="67" fill="#52525b" font-family="Cascadia Code, JetBrains Mono, Menlo, monospace" font-size="12.5">Verified on 232 MB Exgentic/agent-llm-traces-v2 (10,056 runs) + IBM OTel Trees + sammshen Long-Horizon Trajectories</text>
'''
        return header + "\n  " + "\n  ".join(self.parts) + "\n</svg>\n"

    def render_excalidraw_json(self) -> str:
        doc = {
            "type": "excalidraw",
            "version": 2,
            "source": "https://excalidraw.com",
            "elements": self.excalidraw_elements,
            "appState": {
                "gridSize": 20,
                "viewBackgroundColor": "#fdfdfb",
            },
            "files": {},
        }
        return json.dumps(doc, indent=2)


def build_diagram() -> None:
    d = RoughSketchSVG(width=1520, height=880, seed=2026)

    # 5 Swimlane Zones
    d.add_zone(34, 92, 290, 748, "1. Hot-Path SDK & Shadow Edge", "#e7f5ff", "#1971c2")
    d.add_zone(356, 92, 336, 748, "2. VPC Collector & Tail Sampler", "#ebfbee", "#2f9e44")
    d.add_zone(724, 92, 366, 422, "3. Hybrid Hot OLAP + Cold Blobs", "#fff9db", "#e67700")
    d.add_zone(724, 536, 366, 304, "4. CI Mock-MCP Trajectory Replay", "#f3f0ff", "#6741d9")
    d.add_zone(1122, 92, 364, 748, "5. Self-Calibrating Judge Loop", "#fff0f6", "#c2255c")

    # Zone 1 Boxes
    d.add_sketch_box(
        54, 136, 250, 178,
        fill="#a5d8ff", hatch_stroke="#339af0",
        title="Agent & ML Services",
        lines=[
            "Python contextvars + TS ALS",
            "OTel gen_ai.* + ml.* spans",
            "Prompt SHA-256 version tags",
            "TTFT, tokens, tool latency",
        ],
        badge="p99 < 0.05 ms",
    )
    d.add_sketch_box(
        54, 358, 250, 184,
        fill="#ffd8a8", hatch_stroke="#f76707",
        title="Bounded Ring Buffer",
        lines=[
            "4,096 slots / 32 MB cap",
            "Priority OK-first eviction:",
            "0% ERROR/LOOP drop on 503",
            "Async gzip OTLP + breaker",
        ],
        badge="Zero App Stalls",
    )
    d.add_sketch_box(
        54, 588, 250, 198,
        fill="#ffec99", hatch_stroke="#f59f00",
        title="Shadow Traffic Gateway",
        lines=[
            "VPC PII scrub pre-provider",
            "Per-team USD/token budgets",
            "Fallback circuit breaker",
            "Async 5% candidate mirror",
        ],
        badge="0 Raw PII Leaked",
    )

    # Zone 2 Boxes & Decision Diamond
    d.add_sketch_box(
        378, 136, 292, 136,
        fill="#b2f2bb", hatch_stroke="#37b24d",
        title="Weaver Contract Validator",
        lines=[
            "Normalizes Exgentic & IBM",
            "gen_ai.* + ml.* schemas;",
            "flags contract violations",
        ],
        badge="Schema Gate",
    )
    d.add_sketch_box(
        378, 308, 292, 152,
        fill="#ffc9c9", hatch_stroke="#f03e3e",
        title="Inline PII & Entropy Scrub",
        lines=[
            "Streaming SSN/Email/Phone/",
            "JWT/API-key redaction +",
            "Shannon H(s) > 4.5 bits",
        ],
        badge="[REDACTED:*]",
    )
    d.add_sketch_diamond(
        cx=524, cy=578, w=276, h=142,
        fill="#ffec99", hatch_stroke="#e67700",
        title="Tail-Sampler Gate",
        subtitle="120s trace_id buffer + >=3x loop",
    )
    d.add_sketch_box(
        378, 694, 292, 122,
        fill="#e9ecef", hatch_stroke="#868e96",
        title="Pluggable Vendor Fan-Out",
        lines=[
            "Langfuse OTLP / Arize Phoenix",
            "Isolated retry queues",
            "95% healthy noise shed",
        ],
        badge="64%+ Vol Saved",
    )

    # Zone 3 Cylinders & Drift Box
    d.add_sketch_cylinder(
        744, 136, 156, 178,
        fill="#a5d8ff", hatch_stroke="#1c7ed6",
        title="Hot OLAP Store",
        lines=[
            "ClickHouse /",
            "DuckDB / WAL",
            "260B span metadata",
            "p95 TTFT & SLOs",
        ],
    )
    d.add_sketch_cylinder(
        916, 136, 156, 178,
        fill="#ffd8a8", hatch_stroke="#e8590c",
        title="Cold S3 Blobs",
        lines=[
            "SHA-256 gzip",
            "Prompt & tool",
            "dedup archive",
            "Lazy hydration",
        ],
    )
    d.add_sketch_box(
        744, 344, 328, 148,
        fill="#fff3bf", hatch_stroke="#f59f00",
        title="ML & GenAI Drift + SLO Engine",
        lines=[
            "Feature PSI (10-bin shift > 0.25)",
            "Exact 2-Sample KS D-stat & p-val",
            "10-Bin ECE delayed-label curve",
            "Unit-cost z > 2.5 sigma alerts",
        ],
        badge="PSI / KS / ECE",
    )

    # Zone 4 Replay & Failure Clusters
    d.add_sketch_box(
        744, 576, 328, 122,
        fill="#d0bfff", hatch_stroke="#7950f2",
        title="Deterministic Mock-MCP Replay",
        lines=[
            "Trace -> Fixture (tool, args_sha256)",
            "Levenshtein + step-inflation gate",
        ],
        badge="$0 Tier-1/2 CI",
    )
    d.add_sketch_box(
        744, 714, 328, 108,
        fill="#e5dbff", hatch_stroke="#7048e8",
        title="TF-IDF Failure Clusterer",
        lines=[
            "k-means++ root-cause buckets ->",
            "GitHub Actions PR diff summary",
        ],
        badge="5 Root Clusters",
    )

    # Zone 5 Self-Calibrating Judge Lifecycle
    d.add_sketch_box(
        1144, 136, 320, 166,
        fill="#fcc2d7", hatch_stroke="#d6336c",
        title="Versioned Judge (Nova Micro)",
        lines=[
            "Scores 60-run rationale golden",
            "set + 5% shadow mirror pairs",
            "Tracks Cohen's kappa, FPR, FNR",
        ],
        badge="kappa = 0.88+",
    )
    d.add_sketch_box(
        1144, 346, 320, 178,
        fill="#eebefa", hatch_stroke="#ae3ec9",
        title="Rationale Reflector (Nova Lite)",
        lines=[
            "Inspects Judge != Human traces",
            "+ written human rationales ->",
            "proposes v1 -> v2 -> v3 clauses",
            "(+0.21 kappa vs binary labels)",
        ],
        badge="v1 -> v2 -> v3",
    )
    d.add_sketch_diamond(
        cx=1304, cy=616, w=274, h=118,
        fill="#ffc9c9", hatch_stroke="#e03131",
        title="HITL Drift Gate",
        subtitle="Weekly 2% sample: kappa < 0.80?",
    )
    d.add_sticky_note(
        1152, 704, 304, 114,
        lines=[
            "Why Rationale Tuning Wins:",
            "1-5 Likert: kappa = 0.43 (lenient)",
            "Binary labels: kappa = 0.67 (plateaus)",
            "Rationale Reflector: kappa = 0.88+",
            "Cost @ 1M runs/d: $8.90 vs $6,900",
        ],
        fill="#fff3bf",
    )

    # Hand-drawn Curved Arrows connecting the flow cleanly without crossing text
    d.add_sketch_arrow(179, 314, 179, 356, label="non-blocking", curve=0, color="#1971c2")
    d.add_sketch_arrow(304, 445, 376, 204, label="gzip OTLP", curve=-28, color="#1971c2")
    d.add_sketch_arrow(304, 668, 376, 384, label="VPC scrub", curve=24, color="#d9480f")
    d.add_sketch_arrow(524, 272, 524, 306, label="", curve=0, color="#2f9e44")
    d.add_sketch_arrow(524, 460, 524, 505, label="clean spans", curve=0, color="#2f9e44")
    d.add_sketch_arrow(524, 650, 524, 692, label="95% shed / fan-out", curve=0, color="#495057", dashed=True)

    # Collector -> Hot & Cold stores
    d.add_sketch_arrow(662, 560, 744, 232, label="100% err + 5% ok", curve=-32, color="#2b8a3e", label_offset=(-8, -14))
    d.add_sketch_arrow(900, 224, 916, 224, label="URI", curve=-14, color="#e67700")
    d.add_sketch_arrow(822, 314, 822, 342, label="", curve=0, color="#1971c2")

    # Cold Blobs -> Replay Fixture Extractor
    d.add_sketch_arrow(994, 314, 960, 574, label="extract fixtures", curve=28, color="#6741d9", dashed=True, label_offset=(36, 0))
    d.add_sketch_arrow(908, 698, 908, 714, label="", curve=0, color="#6741d9")

    # Shadow + Replay + Hot Store -> Judge & Reflector Loop
    d.add_sketch_arrow(1072, 224, 1142, 214, label="5% shadow + evals", curve=-12, color="#c2255c")
    d.add_sketch_arrow(1072, 632, 1142, 252, label="Tier-3 diff", curve=26, color="#7048e8", dashed=True, label_offset=(18, 12))
    d.add_sketch_arrow(1304, 302, 1304, 344, label="mismatches", curve=0, color="#c2255c")
    d.add_sketch_arrow(1144, 420, 1144, 240, label="v3 rubric", curve=-46, color="#9c36b5", dashed=True, label_offset=(-34, 0))
    d.add_sketch_arrow(1304, 524, 1304, 556, label="2% audit", curve=0, color="#e03131")

    svg_str = d.render_svg()
    # Validate strict XML well-formedness for GitHub SVG rendering
    ET.fromstring(svg_str.encode("utf-8"))

    docs_dir = ROOT / "docs"
    web_dir = ROOT / "web"
    docs_dir.mkdir(parents=True, exist_ok=True)
    web_dir.mkdir(parents=True, exist_ok=True)

    (docs_dir / "architecture.svg").write_text(svg_str, encoding="utf-8")
    (web_dir / "architecture.svg").write_text(svg_str, encoding="utf-8")
    (docs_dir / "architecture.excalidraw").write_text(d.render_excalidraw_json(), encoding="utf-8")
    (web_dir / "architecture.excalidraw").write_text(d.render_excalidraw_json(), encoding="utf-8")
    print(f"Generated Excalidraw diagram: {len(d.excalidraw_elements)} elements, XML validated OK.")


if __name__ == "__main__":
    build_diagram()
