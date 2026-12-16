#!/usr/bin/env python3
"""Reproducible stdlib-only SVG generator for Radeon 780M (gfx1103) Roofline & Hardware Usage.

Generates two publication-grade GitHub-native SVGs directly from benchmark JSONs:
  1. assets/roofline.svg (2-panel layout):
       - Panel A: Hardware Kernel & Regime Roofline (log-log AI vs GFLOP/s, strict
         per-step hardware FLOPs & active bytes — never mixed with speculative effective tok/s):
           * Verify windows M=1..8 (every integer, pos0=128 & pos0=4096) + Tree Verify M=4,6,8
           * Cached delta prefill N=16..2048 at pos0=4096 (solid pow2 + hollow non-pow2 across
             all 29 sizes + dispatch/chunk=1024 regime callouts + optional --chunk 2048 markers)
           * Parallel B=2 plain decode + optional kernel micro-ceilings
       - Panel B: Speculative Throughput & Multi-Branch Drafting Scaling (linear axes):
           * Panel B1: MTP drafting latency (seed_root, frontier b=1..4 w/ ms/cand,
             refresh linear/tree, Q8 vs Q4 trunk A/B, adaptive 24K vs --mtp-screen)
           * Panel B2: E2E decode throughput comparing Plain B=1, Linear MTP, and Tree MTP
             across T=0, T=1.0 (K=20), and Phase-Temp 1.0->0.3, cleanly separating
             Agent Weighted, Non-Edit Geomean, and code_edit (lookup).
  2. assets/hardware_usage.svg:
       - Left: 32.0 GiB DDR5-5600 UMA layout (29.02 GiB OS + 2.00 GiB BIOS VRAM, 20.00 GiB
         TTM GTT / systemd memoryMax ceiling) + per-mode footprints incl. MTP 1x32K default.
       - Right: 40 W PPT burst vs ~29 W STAPM sustained power & SCLK telemetry.

Zero third-party dependencies (Python 3 stdlib only).
"""

from __future__ import annotations

import argparse
import html
import json
import math
import pathlib
import sys
from typing import Any

# ---------------------------------------------------------------------------
# Exact Qwen4-35B-A3B Compact-v3 & Radeon 780M (gfx1103) Hardware Physics
# ---------------------------------------------------------------------------
BW_CEILING_GBS = 80.0          # Measured DEVICE_LOCAL DDR5-5600 read ceiling (GB/s)
WMMA_PPT_GFLOPS = 13860.0      # Sustained 40 W PPT WMMA ceiling @ 2.33 GHz (GFLOP/s)
WMMA_BOOST_GFLOPS = 16090.0    # Peak 2.70 GHz boost WMMA ceiling (GFLOP/s)
DOT4_GOPS = 6920.0             # Peak INT8 v_dot4 ceiling (GOPS)
FP32_GFLOPS = 3070.0           # Peak FP32 FMA ceiling (GFLOP/s)

# Active FLOPs / token (verified against Qwen4-35B-A3B layer dims):
#   Matmuls excl. lm_head: 2 * 2.792B = 5.584 GFLOPs
#   GDN recurrent/chunk state update: 0.094 GFLOPs
#   QSA sparse attention (2K top-k budget): 0.336 GFLOPs (short ctx ~0.005)
#   lm_head (248,320 x 2048): 1.017 GFLOPs
FLOPS_PREFILL_2K_SPARSE = 6.01   # GFLOPs/tok (excl. lm_head)
FLOPS_DECODE_SHORT = 6.70        # GFLOPs/tok (incl. lm_head, pos~128)
FLOPS_DECODE_4K = 7.03           # GFLOPs/tok (incl. lm_head, pos=4096)

# Active Compact-v3 bytes (SI GB = 1e9 B, matching 80.0 GB/s DDR5 convention):
TRUNK_WITH_HEAD_GB = 2.4008      # Dense trunk + lm_head (520.5 MB)
TRUNK_NO_HEAD_GB = 1.8803        # Dense trunk excl. lm_head
LM_HEAD_GB = 0.5205
GDN_STATE_RW_GB = 0.0660         # 30L BF16 GDN state R+W + conv

# Empirical unique routed expert raw MB (Compact-v3, 7,026 real agent tokens, BENCHMARK.md §3.1)
_EMP_EXPERT_MB_VERIFY = {
    1: 426.84,
    2: 680.68,
    3: 889.72,
    4: 1072.12,
    5: 1234.57,
    6: 1382.05,
    7: 1517.03,
    8: 1641.64,
    10: 1865.82,
    12: 2064.34,
    16: 2406.69,
}

# Empirical/Zipf unique experts per layer for prefill chunk sizes (BENCHMARK.md §3.6)
_PREFILL_U_PER_LAYER = [
    (1, 8.0),
    (2, 12.835),
    (4, 20.343),
    (8, 31.400),
    (16, 46.491),
    (32, 69.1),
    (64, 99.8),
    (128, 138.2),
    (256, 180.3),
    (512, 218.2),
    (1024, 243.3),
    (2048, 253.5),
]

FONT_SANS = "system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
FONT_MONO = "ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace"


def _esc(s: str) -> str:
    return html.escape(str(s), quote=True)


def _interp_log(xs_ys: list[tuple[float, float]], x: float) -> float:
    if x <= xs_ys[0][0]:
        return xs_ys[0][1]
    if x >= xs_ys[-1][0]:
        return xs_ys[-1][1]
    lx = math.log(x)
    for (x0, y0), (x1, y1) in zip(xs_ys, xs_ys[1:]):
        if x0 <= x <= x1:
            t = (lx - math.log(x0)) / max(1e-12, math.log(x1) - math.log(x0))
            return y0 + t * (y1 - y0)
    return xs_ys[-1][1]


def verify_active_bytes_gb(n: int, pos0: int = 128) -> float:
    """Active DRAM bytes (SI GB) for a verify window of N tokens at context pos0."""
    if n in _EMP_EXPERT_MB_VERIFY:
        exp_gb = _EMP_EXPERT_MB_VERIFY[n] / 1000.0
    else:
        u_l = _interp_log(_PREFILL_U_PER_LAYER, float(n))
        mean_slab_mb = 1.294 if n >= 16 else 1.315
        exp_gb = (u_l * 40.0 * mean_slab_mb) / 1000.0
    kv_gb = 0.020 if pos0 <= 512 else (0.020 + 0.045 * min(pos0 / 1024.0, 4.0) + 0.008 * n)
    return TRUNK_WITH_HEAD_GB + exp_gb + GDN_STATE_RW_GB + kv_gb


def verify_flops_per_tok(pos0: int = 128) -> float:
    if pos0 <= 512:
        return FLOPS_DECODE_SHORT
    return FLOPS_DECODE_4K


def prefill_active_bytes_gb(n: int, pos0: int = 4096, chunk: int = 1024) -> float:
    """Active DRAM bytes (SI GB) for cached delta prefill of N tokens at pos0 with chunk size."""
    total_gb = 0.0
    rem = n
    chunks = 0
    while rem > 0:
        c = min(rem, chunk)
        u_l = _interp_log(_PREFILL_U_PER_LAYER, float(c))
        # Mean slab bytes trends from 1.294 MB (U=46) down to 1.1815 MB (all 256 experts)
        frac = min(1.0, max(0.0, (u_l - 46.5) / (256.0 - 46.5)))
        mean_slab_mb = 1.294 * (1.0 - frac) + 1.1815 * frac
        exp_gb = (u_l * 40.0 * mean_slab_mb) / 1000.0
        kv_act_gb = 0.20 + 0.00045 * c
        total_gb += TRUNK_NO_HEAD_GB + exp_gb + GDN_STATE_RW_GB + kv_act_gb
        rem -= c
        chunks += 1
    # Final logit projection executes once on the last token
    total_gb += LM_HEAD_GB
    return total_gb


def is_pow2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


# ---------------------------------------------------------------------------
# SVG Builder Utilities
# ---------------------------------------------------------------------------
class SvgCanvas:
    def __init__(self, width: int, height: int):
        self.width = width
        self.height = height
        self.elems: list[str] = []

    def add(self, elem: str) -> None:
        self.elems.append(elem)

    def rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        fill: str = "none",
        stroke: str | None = None,
        stroke_width: float = 1.0,
        rx: float = 0.0,
        fill_opacity: float | None = None,
    ) -> None:
        attrs = [
            f'x="{x:.1f}"',
            f'y="{y:.1f}"',
            f'width="{max(0.0, w):.1f}"',
            f'height="{max(0.0, h):.1f}"',
            f'fill="{fill}"',
        ]
        if fill_opacity is not None:
            attrs.append(f'fill-opacity="{fill_opacity:.2f}"')
        if stroke:
            attrs.append(f'stroke="{stroke}"')
            attrs.append(f'stroke-width="{stroke_width:.2f}"')
        if rx > 0:
            attrs.append(f'rx="{rx:.1f}"')
        self.add(f"<rect {' '.join(attrs)}/>")

    def line(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        stroke: str,
        stroke_width: float = 1.0,
        dasharray: str | None = None,
        opacity: float | None = None,
    ) -> None:
        attrs = [
            f'x1="{x1:.1f}"',
            f'y1="{y1:.1f}"',
            f'x2="{x2:.1f}"',
            f'y2="{y2:.1f}"',
            f'stroke="{stroke}"',
            f'stroke-width="{stroke_width:.2f}"',
        ]
        if dasharray:
            attrs.append(f'stroke-dasharray="{dasharray}"')
        if opacity is not None:
            attrs.append(f'stroke-opacity="{opacity:.2f}"')
        self.add(f"<line {' '.join(attrs)}/>")

    def polyline(
        self,
        pts: list[tuple[float, float]],
        stroke: str,
        stroke_width: float = 1.8,
        dasharray: str | None = None,
        opacity: float | None = None,
    ) -> None:
        if len(pts) < 2:
            return
        pstr = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        attrs = [
            'fill="none"',
            f'stroke="{stroke}"',
            f'stroke-width="{stroke_width:.2f}"',
            f'points="{pstr}"',
        ]
        if dasharray:
            attrs.append(f'stroke-dasharray="{dasharray}"')
        if opacity is not None:
            attrs.append(f'stroke-opacity="{opacity:.2f}"')
        self.add(f"<polyline {' '.join(attrs)}/>")

    def circle(
        self,
        cx: float,
        cy: float,
        r: float,
        fill: str,
        stroke: str = "#ffffff",
        stroke_width: float = 1.4,
        dasharray: str | None = None,
    ) -> None:
        attrs = [
            f'cx="{cx:.1f}"',
            f'cy="{cy:.1f}"',
            f'r="{r:.1f}"',
            f'fill="{fill}"',
            f'stroke="{stroke}"',
            f'stroke-width="{stroke_width:.2f}"',
        ]
        if dasharray:
            attrs.append(f'stroke-dasharray="{dasharray}"')
        self.add(f"<circle {' '.join(attrs)}/>")

    def diamond(
        self,
        cx: float,
        cy: float,
        r: float,
        fill: str,
        stroke: str,
        stroke_width: float = 1.6,
    ) -> None:
        pts = f"{cx:.1f},{cy - r:.1f} {cx + r:.1f},{cy:.1f} {cx:.1f},{cy + r:.1f} {cx - r:.1f},{cy:.1f}"
        self.add(
            f'<polygon points="{pts}" fill="{fill}" stroke="{stroke}" stroke-width="{stroke_width:.2f}"/>'
        )

    def square(
        self,
        cx: float,
        cy: float,
        r: float,
        fill: str,
        stroke: str = "#ffffff",
        stroke_width: float = 1.4,
    ) -> None:
        self.rect(cx - r, cy - r, 2 * r, 2 * r, fill=fill, stroke=stroke, stroke_width=stroke_width)

    def text(
        self,
        x: float,
        y: float,
        content: str,
        size: float = 10.0,
        fill: str = "#1f2328",
        family: str = FONT_SANS,
        weight: str | None = None,
        anchor: str = "start",
        halo: str | None = None,
        halo_width: float = 3.0,
        transform: str | None = None,
    ) -> None:
        attrs = [
            f'x="{x:.1f}"',
            f'y="{y:.1f}"',
            f'text-anchor="{anchor}"',
            f'font-family="{family}"',
            f'font-size="{size:.1f}"',
            f'fill="{fill}"',
        ]
        if weight:
            attrs.append(f'font-weight="{weight}"')
        if halo:
            attrs.append(f'stroke="{halo}"')
            attrs.append(f'stroke-width="{halo_width:.1f}"')
            attrs.append('paint-order="stroke"')
        if transform:
            attrs.append(f'transform="{transform}"')
        self.add(f"<text {' '.join(attrs)}>{_esc(content)}</text>")

    def render(self) -> str:
        header = (
            f'<svg xmlns="http://www.w3.org/2000/svg" '
            f'width="{self.width}" height="{self.height}" '
            f'viewBox="0 0 {self.width} {self.height}">'
        )
        return "\n".join([header, *self.elems, "</svg>", ""])


# ---------------------------------------------------------------------------
# Panel A + Panel B: assets/roofline.svg
# ---------------------------------------------------------------------------
def build_roofline_svg(roof_data: dict[str, Any], harness_data: dict[str, Any] | None) -> str:
    W, H = 980, 775
    svg = SvgCanvas(W, H)
    svg.rect(0, 0, W, H, fill="#ffffff", rx=4)

    # ---- Title Header ----
    commit = roof_data.get("meta", {}).get("commit", "HEAD")
    subtitle = roof_data.get("meta", {}).get(
        "subtitle",
        "Qwen4-35B-A3B Compact-v3 · Direct /dev/kfd AQL · 40 W PPT bursts (Panel A) & STAPM/PPT Speculative Scaling (Panel B)",
    )
    svg.text(20, 24, f"Radeon 780M (gfx1103) Roofline & Speculative Scaling ({commit})", size=13.5, weight="700", fill="#1f2328")
    svg.text(20, 40, subtitle, size=9.8, family=FONT_MONO, fill="#57606a")

    # =========================================================================
    # PANEL A: Hardware Kernel & Regime Roofline (Log-Log)
    # =========================================================================
    px0, py0, pw, ph = 72.0, 62.0, 686.0, 344.0
    px1, py1 = px0 + pw, py0 + ph
    ai_min, ai_max = 1.0, 1400.0
    gf_min, gf_max = 45.0, 22000.0

    def mx(ai: float) -> float:
        ai_c = min(ai_max, max(ai_min, ai))
        return px0 + pw * (math.log10(ai_c) - math.log10(ai_min)) / (math.log10(ai_max) - math.log10(ai_min))

    def my(gf: float) -> float:
        gf_c = min(gf_max, max(gf_min, gf))
        return py1 - ph * (math.log10(gf_c) - math.log10(gf_min)) / (math.log10(gf_max) - math.log10(gf_min))

    svg.text(px0, 56, "A. Hardware Kernel & Regime Roofline (per-step hardware FLOPs/s — excludes speculative acceptance multiplier)", size=10.8, weight="600", fill="#24292f")
    svg.rect(px0, py0, pw, ph, fill="#fafafa", stroke="#d0d7de", stroke_width=1.0)

    # Grid X
    for tick in [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]:
        x = mx(float(tick))
        svg.line(x, py0, x, py1, stroke="#e8ecf0", stroke_width=1.0)
        svg.line(x, py1, x, py1 + 4, stroke="#8c959f", stroke_width=1.0)
        svg.text(x, py1 + 16, str(tick), size=9.5, family=FONT_MONO, fill="#57606a", anchor="middle")

    # Grid Y
    y_ticks = [(50, "50"), (100, "100"), (200, "200"), (500, "500"), (1000, "1k"), (2000, "2k"), (5000, "5k"), (10000, "10k"), (20000, "20k")]
    for val, lbl in y_ticks:
        y = my(float(val))
        svg.line(px0, y, px1, y, stroke="#e8ecf0", stroke_width=1.0)
        svg.line(px0 - 4, y, px0, y, stroke="#8c959f", stroke_width=1.0)
        svg.text(px0 - 8, y + 3.5, lbl, size=9.5, family=FONT_MONO, fill="#57606a", anchor="end")

    # Hardware Roofline Ceilings
    ridge_fp32 = FP32_GFLOPS / BW_CEILING_GBS
    ridge_dot4 = DOT4_GOPS / BW_CEILING_GBS
    ridge_ppt = WMMA_PPT_GFLOPS / BW_CEILING_GBS
    ridge_boost = WMMA_BOOST_GFLOPS / BW_CEILING_GBS

    svg.line(mx(ridge_fp32), my(FP32_GFLOPS), px1, my(FP32_GFLOPS), stroke="#afb8c1", stroke_width=1.1, dasharray="3,4")
    svg.text(px1 + 8, my(FP32_GFLOPS) + 3.5, "FP32 FMA  3.07 TFLOPS", size=9.0, family=FONT_MONO, fill="#6e7781")

    svg.line(mx(ridge_dot4), my(DOT4_GOPS), px1, my(DOT4_GOPS), stroke="#afb8c1", stroke_width=1.1, dasharray="3,4")
    svg.text(px1 + 8, my(DOT4_GOPS) + 3.5, "INT8 dot4 6.92 TOPS", size=9.0, family=FONT_MONO, fill="#6e7781")

    # Boost WMMA dashed roof
    svg.polyline(
        [(mx(ridge_ppt), my(WMMA_PPT_GFLOPS)), (mx(ridge_boost), my(WMMA_BOOST_GFLOPS)), (px1, my(WMMA_BOOST_GFLOPS))],
        stroke="#8c959f",
        stroke_width=1.5,
        dasharray="5,4",
    )
    svg.text(px1 + 8, my(WMMA_BOOST_GFLOPS) + 2.5, "WMMA 2.70 GHz  16.09 TFLOPS", size=9.0, family=FONT_MONO, fill="#57606a")

    # 40W PPT solid roof
    svg.polyline(
        [(mx(ai_min), my(BW_CEILING_GBS * ai_min)), (mx(ridge_ppt), my(WMMA_PPT_GFLOPS)), (px1, my(WMMA_PPT_GFLOPS))],
        stroke="#1f2328",
        stroke_width=2.1,
    )
    svg.text(px1 + 8, my(WMMA_PPT_GFLOPS) + 6.5, "WMMA 40W PPT   13.86 TFLOPS", size=9.0, family=FONT_MONO, weight="600", fill="#1f2328")
    svg.text(px1 + 8, my(WMMA_PPT_GFLOPS) + 18.0, "(2.33 GHz sustained)", size=8.5, family=FONT_MONO, fill="#57606a")

    # Ridge vertical guide
    svg.line(mx(ridge_ppt), my(WMMA_PPT_GFLOPS), mx(ridge_ppt), py1, stroke="#d0d7de", stroke_width=1.0, dasharray="2,3")
    svg.text(mx(ridge_ppt) - 5, py1 - 7, f"ridge {ridge_ppt:.0f} FLOPs/B", size=8.8, family=FONT_MONO, fill="#6e7781", anchor="end")

    # Diagonal DDR5-5600 slope label
    lx1, ly1 = mx(6.0), my(BW_CEILING_GBS * 6.0)
    lx2, ly2 = mx(24.0), my(BW_CEILING_GBS * 24.0)
    ang = math.degrees(math.atan2(ly2 - ly1, lx2 - lx1))
    svg.text(
        (lx1 + lx2) * 0.5 - 6,
        (ly1 + ly2) * 0.5 - 8,
        "DDR5-5600 iGPU read: 80.0 GB/s",
        size=9.5,
        family=FONT_MONO,
        weight="600",
        fill="#1f2328",
        anchor="middle",
        halo="#fafafa",
        transform=f"rotate({ang:.2f} {(lx1 + lx2) * 0.5 - 6:.1f} {(ly1 + ly2) * 0.5 - 8:.1f})",
    )

    # ---- Series 1: Verify Window M=1..8 (pos0=128 & pos0=4096) ----
    def _plot_verify_series(
        items: list[dict[str, Any]],
        pos0: int,
        color: str,
        dashed: bool = False,
        label_pts: bool = True,
    ) -> list[tuple[int, float, float, float, float]]:
        pts_out: list[tuple[int, float, float, float, float]] = []
        sorted_items = sorted(items, key=lambda d: int(d["n"]))
        poly: list[tuple[float, float]] = []
        for it in sorted_items:
            n = int(it["n"])
            ms = float(it.get("median_ms") or it.get("ms") or 0.0)
            if ms <= 0:
                continue
            b_gb = float(it.get("bytes_gb") or verify_active_bytes_gb(n, pos0))
            fpt = float(it.get("flops_per_tok") or verify_flops_per_tok(pos0))
            total_gf = n * fpt
            ai = total_gf / b_gb
            gflops = total_gf / (ms / 1000.0)
            bw_eff = b_gb / (ms / 1000.0)
            x, y = mx(ai), my(gflops)
            poly.append((x, y))
            pts_out.append((n, x, y, ms, bw_eff))
        svg.polyline(poly, stroke=color, stroke_width=2.0 if not dashed else 1.5, dasharray="4,3" if dashed else None, opacity=0.92)
        for n, x, y, ms, bw_eff in pts_out:
            r = 4.0 if not dashed else 3.0
            svg.circle(x, y, r, fill=color if not dashed else "#ffffff", stroke="#ffffff" if not dashed else color, stroke_width=1.4)
            if label_pts and n in (1, 4, 6, 8):
                dy = 14 if n in (1, 4) else -9
                dx = -4 if n == 1 else (4 if n == 8 else 0)
                anc = "start" if n == 1 else ("start" if n == 8 else "middle")
                svg.text(x + dx, y + dy, f"M={n}", size=8.6, family=FONT_MONO, weight="600", fill=color, anchor=anc, halo="#fafafa")
        return pts_out

    ver_short = roof_data.get("verify_short", [])
    ver_4k = roof_data.get("verify_4k", [])
    pts_vs = _plot_verify_series(ver_short, 128, "#0e7490", dashed=False, label_pts=True)
    _plot_verify_series(ver_4k, 4096, "#0969da", dashed=True, label_pts=False)

    # Callout for Verify M=1..8 summary (placed cleanly below verify curve)
    if pts_vs:
        by_n = {p[0]: p for p in pts_vs}
        p1 = by_n.get(1)
        p8 = by_n.get(8)
        if p1:
            tok_s1 = 1000.0 / p1[3]
            bw_pct1 = 100.0 * p1[4] / BW_CEILING_GBS
            svg.line(p1[1], p1[2] + 4, p1[1] + 10, py1 - 30, stroke="#8c959f", stroke_width=0.8)
            svg.text(p1[1] + 13, py1 - 24, f"Plain M=1: {tok_s1:.1f} tok/s ({bw_pct1:.0f}% BW)", size=8.8, family=FONT_MONO, weight="600", fill="#0e7490", halo="#fafafa")
        if p8:
            bw_pct8 = 100.0 * p8[4] / BW_CEILING_GBS
            svg.text(p8[1] + 8, p8[2] + 15, f"M=8: {p8[3]:.1f}ms ({bw_pct8:.0f}% BW)", size=8.6, family=FONT_MONO, fill="#0e7490", halo="#fafafa")

    # ---- Series 2: Tree Verify Diamonds (M=4,6,8) ----
    for it in roof_data.get("verify_tree_short", []):
        n = int(it["n"])
        ms = float(it.get("median_ms") or it.get("ms") or 0.0)
        if ms <= 0:
            continue
        b_gb = float(it.get("bytes_gb") or verify_active_bytes_gb(n, 128))
        fpt = float(it.get("flops_per_tok") or verify_flops_per_tok(128))
        ai = (n * fpt) / b_gb
        gflops = (n * fpt) / (ms / 1000.0)
        svg.diamond(mx(ai), my(gflops), 4.6, fill="#ffffff", stroke="#8250df", stroke_width=1.7)

    # ---- Series 3: Parallel B=2 Plain Decode ----
    b2 = roof_data.get("parallel_b2")
    if b2 and float(b2.get("tok_s_agg", 0)) > 0:
        tok_s_b2 = float(b2["tok_s_agg"])
        ms_b2 = 2000.0 / tok_s_b2
        b2_gb = float(b2.get("bytes_gb", 3.496))
        ai_b2 = (2.0 * FLOPS_DECODE_SHORT) / b2_gb
        gf_b2 = (2.0 * FLOPS_DECODE_SHORT) / (ms_b2 / 1000.0)
        bx, by = mx(ai_b2), my(gf_b2)
        svg.circle(bx, by, 4.5, fill="#1a7f37", stroke="#ffffff", stroke_width=1.5)
        svg.line(bx, by - 5, bx - 6, by - 32, stroke="#1a7f37", stroke_width=0.9)
        svg.text(bx - 10, by - 36, f"B=2 plain: {tok_s_b2:.1f} tok/s agg", size=8.8, family=FONT_MONO, weight="600", fill="#1a7f37", anchor="end", halo="#fafafa")

    # ---- Series 4: Cached Delta Prefill N=16..2048 (pos0=4096) ----
    pf_items = sorted(roof_data.get("prefill_cached", []), key=lambda d: int(d["n"]))
    pf_poly: list[tuple[float, float]] = []
    pf_pts: list[tuple[int, float, float, float, float]] = []
    chunk_sz = int(roof_data.get("meta", {}).get("chunk_size", 1024))
    for it in pf_items:
        n = int(it["n"])
        ms = float(it.get("median_ms") or it.get("ms") or 0.0)
        if ms <= 0:
            continue
        b_gb = float(it.get("bytes_gb") or prefill_active_bytes_gb(n, 4096, chunk_sz))
        total_gf = n * FLOPS_PREFILL_2K_SPARSE
        ai = total_gf / b_gb
        gflops = total_gf / (ms / 1000.0)
        tok_s = 1000.0 * n / ms
        x, y = mx(ai), my(gflops)
        pf_poly.append((x, y))
        pf_pts.append((n, x, y, ms, tok_s))

    svg.polyline(pf_poly, stroke="#d97706", stroke_width=1.9, opacity=0.9)

    # Plot non-pow2 hollow circles first, then pow2 solid circles on top
    for n, x, y, ms, tok_s in pf_pts:
        if not is_pow2(n):
            svg.circle(x, y, 3.1, fill="#ffffff", stroke="#d97706", stroke_width=1.4)
    pow2_labels = {16: "16", 32: "32", 64: "64", 128: "128", 256: "256", 512: "512", 1024: "1K", 2048: "2K"}
    pf_by_n: dict[int, tuple[float, float, float, float]] = {}
    for n, x, y, ms, tok_s in pf_pts:
        pf_by_n[n] = (x, y, ms, tok_s)
        if is_pow2(n):
            svg.circle(x, y, 4.2, fill="#d97706", stroke="#ffffff", stroke_width=1.4)
            if n in pow2_labels:
                # Stagger label positions to prevent any overlap around 1K/2K
                if n in (16, 32, 64, 128, 256, 512):
                    lx, ly, anc = x - 6, y - 8, "end"
                elif n == 1024:
                    lx, ly, anc = x, y - 10, "middle"
                else:  # 2048
                    lx, ly, anc = x + 6, y - 8, "start"
                svg.text(lx, ly, pow2_labels[n], size=8.6, family=FONT_MONO, weight="600", fill="#b45309", anchor=anc, halo="#fafafa")

    # Annotate chunk=1024 split dip at N=1025 if present
    if 1025 in pf_by_n:
        x25, y25, ms25, ts25 = pf_by_n[1025]
        svg.line(x25, y25 + 4, x25 - 12, y25 + 32, stroke="#b45309", stroke_width=0.9, dasharray="2,2")
        svg.text(x25 - 14, y25 + 43, f"N=1025 (chunk=1024 split: {ts25:.0f} tok/s)", size=8.4, family=FONT_MONO, fill="#b45309", anchor="end", halo="#fafafa")

    # Optional --chunk 2048 spot-check points
    for it in roof_data.get("prefill_chunk2k", []):
        n = int(it["n"])
        ms = float(it.get("median_ms") or it.get("ms") or 0.0)
        if ms <= 0:
            continue
        b_gb = float(it.get("bytes_gb") or prefill_active_bytes_gb(n, 4096, 2048))
        ai = (n * FLOPS_PREFILL_2K_SPARSE) / b_gb
        gf = (n * FLOPS_PREFILL_2K_SPARSE) / (ms / 1000.0)
        svg.square(mx(ai), my(gf), 3.6, fill="#cf222e", stroke="#ffffff", stroke_width=1.2)

    # Cached prefill summary callout (clean open area below prefill curve)
    if 16 in pf_by_n and (2048 in pf_by_n or 1024 in pf_by_n):
        hi_n = 2048 if 2048 in pf_by_n else 1024
        ts_lo = pf_by_n[16][3]
        ts_hi = pf_by_n[hi_n][3]
        svg.text(
            mx(120.0),
            my(420.0),
            f"Cached prefill (pos=4K, 29 sizes: 8 pow2 + 21 non-pow2)",
            size=9.2,
            weight="600",
            fill="#b45309",
            halo="#fafafa",
        )
        svg.text(
            mx(120.0),
            my(420.0) + 12.5,
            f"N=16..{hi_n}: {ts_lo:.0f} → {ts_hi:.0f} tok/s (6.01 GFLOPs/tok)",
            size=8.6,
            family=FONT_MONO,
            fill="#57606a",
            halo="#fafafa",
        )

    # ---- Panel A Legend (upper-left empty triangle above 80 GB/s slope) ----
    lx, ly = px0 + 10, py0 + 10
    svg.rect(lx, ly, 272, 102, fill="#ffffff", stroke="#d0d7de", stroke_width=0.9, rx=3, fill_opacity=0.94)
    # Row 1
    svg.line(lx + 10, ly + 16, lx + 26, ly + 16, stroke="#0e7490", stroke_width=2.0)
    svg.circle(lx + 18, ly + 16, 3.3, fill="#0e7490", stroke="#ffffff", stroke_width=1.0)
    svg.text(lx + 33, ly + 19.5, "Verify M=1..8 linear (pos=128)", size=8.7, family=FONT_MONO, fill="#24292f")
    # Row 2
    svg.line(lx + 10, ly + 33, lx + 26, ly + 33, stroke="#0969da", stroke_width=1.5, dasharray="3,2")
    svg.circle(lx + 18, ly + 33, 2.8, fill="#ffffff", stroke="#0969da", stroke_width=1.3)
    svg.text(lx + 33, ly + 36.5, "Verify M=1..8 linear (pos=4K)", size=8.7, family=FONT_MONO, fill="#24292f")
    # Row 3
    svg.diamond(lx + 18, ly + 50, 4.0, fill="#ffffff", stroke="#8250df", stroke_width=1.5)
    svg.text(lx + 33, ly + 53.5, "Tree Verify M=4,6,8 (branching)", size=8.7, family=FONT_MONO, fill="#24292f")
    # Row 4
    svg.circle(lx + 14, ly + 67, 3.6, fill="#d97706", stroke="#ffffff", stroke_width=1.0)
    svg.circle(lx + 24, ly + 67, 3.0, fill="#ffffff", stroke="#d97706", stroke_width=1.4)
    svg.text(lx + 33, ly + 70.5, "Cached prefill: solid=pow2, open=non-pow2", size=8.7, family=FONT_MONO, fill="#24292f")
    # Row 5
    svg.circle(lx + 14, ly + 85, 3.4, fill="#1a7f37", stroke="#ffffff", stroke_width=1.0)
    svg.square(lx + 24, ly + 85, 3.0, fill="#cf222e", stroke="#ffffff", stroke_width=1.0)
    svg.text(lx + 33, ly + 88.5, "B=2 plain (green) · --chunk 2048 (red)", size=8.7, family=FONT_MONO, fill="#24292f")

    # Panel A axis titles
    svg.text(px0 + pw * 0.5, py1 + 33, "Arithmetic Intensity (FLOPs / byte)", size=10.2, fill="#24292f", anchor="middle")
    svg.text(18, py0 + ph * 0.5, "Throughput (GFLOP/s or GOPS)", size=10.2, fill="#24292f", anchor="middle", transform=f"rotate(-90 18 {py0 + ph * 0.5:.1f})")

    # Divider between Panel A and Panel B
    svg.line(16, 456, W - 16, 456, stroke="#d0d7de", stroke_width=1.0)

    # =========================================================================
    # PANEL B1 (Left): MTP Drafting & Multi-Branch Latency Scaling (ms / op)
    # =========================================================================
    b1_x0, b1_y0, b1_w, b1_h = 148.0, 492.0, 316.0, 238.0
    svg.text(20, 478, "B1. MTP Drafting & Multi-Branch Latency (ms / op)", size=10.8, weight="600", fill="#24292f")
    svg.rect(b1_x0, b1_y0, b1_w, b1_h, fill="#fafafa", stroke="#d0d7de", stroke_width=1.0)

    draft_rows: list[tuple[str, float, str, str]] = []
    d_ops = roof_data.get("draft_ops", [])
    # Build ordered bar entries from draft_ops
    for op in d_ops:
        label = str(op.get("label") or op.get("op"))
        ms = float(op.get("median_ms") or op.get("ms") or 0.0)
        color = str(op.get("color") or "#8250df")
        note = str(op.get("note") or f"{ms:.2f} ms")
        draft_rows.append((label, ms, color, note))

    max_ms = max([r[1] for r in draft_rows] + [5.0])
    # Nice rounded axis ceiling
    axis_ms = math.ceil(max_ms * 1.25)
    step_ms = 1 if axis_ms <= 6 else (2 if axis_ms <= 14 else 5)
    axis_ms = int(math.ceil(axis_ms / step_ms) * step_ms)

    for v in range(0, axis_ms + 1, step_ms):
        x = b1_x0 + b1_w * (v / axis_ms)
        svg.line(x, b1_y0, x, b1_y0 + b1_h, stroke="#e8ecf0", stroke_width=1.0)
        svg.text(x, b1_y0 + b1_h + 14, f"{v}ms", size=8.8, family=FONT_MONO, fill="#57606a", anchor="middle")

    if draft_rows:
        n_r = len(draft_rows)
        slot_h = b1_h / max(1, n_r)
        bar_h = min(18.0, slot_h * 0.64)
        for idx, (lbl, ms, color, note) in enumerate(draft_rows):
            cy = b1_y0 + (idx + 0.5) * slot_h
            bw = b1_w * min(1.0, ms / axis_ms)
            svg.text(b1_x0 - 8, cy + 3.5, lbl, size=9.0, family=FONT_MONO, fill="#24292f", anchor="end")
            svg.rect(b1_x0, cy - bar_h * 0.5, bw, bar_h, fill=color, fill_opacity=0.86, rx=1.5)
            # Place annotation cleanly outside bar if space allows, otherwise inside
            if bw + 95 < b1_w:
                svg.text(b1_x0 + bw + 5, cy + 3.5, note, size=8.5, family=FONT_MONO, weight="600", fill="#1f2328")
            else:
                svg.text(b1_x0 + bw - 5, cy + 3.5, note, size=8.4, family=FONT_MONO, weight="600", fill="#ffffff", anchor="end")

    mtp_bits_note = roof_data.get("meta", {}).get(
        "draft_footer",
        "Default: adaptive 24K S8_K vocab (0 MiB head copy), STRATA_HALO_Q4_MTP_BITS=4 (Q4_G64)",
    )
    svg.text(20, b1_y0 + b1_h + 32, mtp_bits_note, size=8.5, family=FONT_MONO, fill="#57606a")

    # =========================================================================
    # PANEL B2 (Right): E2E Speculative Decode Speedup (tok/s)
    # =========================================================================
    b2_x0, b2_y0, b2_w, b2_h = 626.0, 492.0, 332.0, 238.0
    svg.text(496, 478, "B2. E2E Decode Throughput: Linear vs Tree MTP & Agent Mix (tok/s)", size=10.8, weight="600", fill="#24292f")
    svg.rect(b2_x0, b2_y0, b2_w, b2_h, fill="#fafafa", stroke="#d0d7de", stroke_width=1.0)

    e2e_rows: list[tuple[str, float, str, str]] = []
    # Merge e2e_spec from roof_data + headline harness metrics if present
    for row in roof_data.get("e2e_decode", []):
        e2e_rows.append(
            (
                str(row["label"]),
                float(row["tok_s"]),
                str(row.get("color", "#0969da")),
                str(row.get("note", f"{float(row['tok_s']):.1f} tok/s")),
            )
        )
    if harness_data and harness_data.get("summary"):
        hs = harness_data["summary"]
        if hs.get("agent_weighted_tps"):
            v = float(hs["agent_weighted_tps"])
            reg = hs.get("power_regime", "STAPM")
            e2e_rows.append(("Agent Weighted", v, "#1a7f37", f"{v:.1f} tok/s ({reg})"))
        if hs.get("non_edit_geomean_tps"):
            v = float(hs["non_edit_geomean_tps"])
            e2e_rows.append(("Non-Edit Geomean", v, "#0e7490", f"{v:.1f} tok/s"))

    max_tps = max([r[1] for r in e2e_rows] + [60.0])
    axis_tps = int(math.ceil(max_tps * 1.18 / 20.0) * 20)
    step_tps = 20 if axis_tps <= 120 else 30

    for v in range(0, axis_tps + 1, step_tps):
        x = b2_x0 + b2_w * (v / axis_tps)
        svg.line(x, b2_y0, x, b2_y0 + b2_h, stroke="#e8ecf0", stroke_width=1.0)
        svg.text(x, b2_y0 + b2_h + 14, str(v), size=8.8, family=FONT_MONO, fill="#57606a", anchor="middle")

    # Plain B=1 baseline vertical reference line
    plain_ref = 22.6
    for lbl, v, _, _ in e2e_rows:
        if "plain" in lbl.lower():
            plain_ref = v
            break
    rx_plain = b2_x0 + b2_w * (plain_ref / axis_tps)
    svg.line(rx_plain, b2_y0, rx_plain, b2_y0 + b2_h, stroke="#0969da", stroke_width=1.1, dasharray="3,3")

    if e2e_rows:
        n_r = len(e2e_rows)
        slot_h = b2_h / max(1, n_r)
        bar_h = min(18.0, slot_h * 0.64)
        for idx, (lbl, tps, color, note) in enumerate(e2e_rows):
            cy = b2_y0 + (idx + 0.5) * slot_h
            bw = b2_w * min(1.0, tps / axis_tps)
            svg.text(b2_x0 - 8, cy + 3.5, lbl, size=9.0, family=FONT_MONO, fill="#24292f", anchor="end")
            svg.rect(b2_x0, cy - bar_h * 0.5, bw, bar_h, fill=color, fill_opacity=0.88, rx=1.5)
            if bw + 105 < b2_w:
                svg.text(b2_x0 + bw + 5, cy + 3.5, note, size=8.5, family=FONT_MONO, weight="600", fill="#1f2328")
            else:
                svg.text(b2_x0 + bw - 5, cy + 3.5, note, size=8.4, family=FONT_MONO, weight="600", fill="#ffffff", anchor="end")

    svg.text(496, b2_y0 + b2_h + 32, "Separates real agent mix from synthetic code_edit lookup spikes (dashed = Plain B=1)", size=8.5, family=FONT_MONO, fill="#57606a")

    return svg.render()


# ---------------------------------------------------------------------------
# assets/hardware_usage.svg
# ---------------------------------------------------------------------------
def build_hardware_usage_svg(hw_data: dict[str, Any]) -> str:
    W, H = 920, 354
    svg = SvgCanvas(W, H)
    svg.rect(0, 0, W, H, fill="#ffffff", rx=4)

    # Host constants (live verified defaults)
    phys_gib = float(hw_data.get("physical_gib", 32.0))
    os_gib = float(hw_data.get("os_memtotal_gib", 29.02))
    vram_gib = float(hw_data.get("bios_vram_gib", 2.00))
    gtt_gib = float(hw_data.get("gtt_cap_gib", 20.00))
    fw_gib = max(0.0, phys_gib - os_gib - vram_gib)

    # ---- Left Panel: Memory Allocation ----
    mx0, my0, mw, mh = 114.0, 54.0, 360.0, 196.0
    svg.text(16, 24, f"Memory Allocation ({phys_gib:.1f} GiB DDR5-5600 UMA)", size=12.2, weight="600", fill="#1f2328")
    svg.rect(mx0, my0, mw, mh, fill="#fafafa", stroke="#d0d7de", stroke_width=1.0)

    def gx(gib: float) -> float:
        return mx0 + mw * (gib / phys_gib)

    for tick in [0, 8, 16, 24, 32]:
        x = gx(float(tick))
        svg.line(x, my0, x, my0 + mh, stroke="#e8ecf0", stroke_width=1.0)
        svg.text(x, my0 + mh + 15, f"{tick}G", size=9.5, family=FONT_MONO, fill="#57606a", anchor="middle")

    # 20 GiB GTT / memoryMax line + 29.02 GiB OS MemTotal line
    x_gtt = gx(gtt_gib)
    svg.line(x_gtt, my0, x_gtt, my0 + mh, stroke="#9a6700", stroke_width=1.3, dasharray="3,3")
    svg.text(x_gtt, my0 - 7, f"GTT / cgroup cap ({gtt_gib:.0f}G)", size=8.8, family=FONT_MONO, weight="600", fill="#9a6700", anchor="middle")

    x_os = gx(os_gib)
    svg.line(x_os, my0, x_os, my0 + mh, stroke="#57606a", stroke_width=1.2, dasharray="3,3")
    svg.text(x_os, my0 - 7, f"OS {os_gib:.2f}G", size=8.8, family=FONT_MONO, fill="#57606a", anchor="middle")

    mem_bars = hw_data.get("memory_modes") or [
        {"label": "Plain (1x8K)", "weights_gib": 13.57, "runtime_gib": 0.32, "os_kfd_gib": 0.15},
        {"label": "Parallel (2x8K)", "weights_gib": 13.57, "runtime_gib": 0.45, "os_kfd_gib": 0.14},
        {"label": "MTP (1x8K)", "weights_gib": 13.57, "runtime_gib": 0.70, "os_kfd_gib": 0.16},
        {"label": "MTP (1x32K def)", "weights_gib": 13.57, "runtime_gib": 1.03, "os_kfd_gib": 0.17},
    ]

    total_rows = 1 + len(mem_bars)
    row_h = mh / total_rows
    bar_h = min(22.0, row_h * 0.62)

    # Row 0: Physical DDR5 breakdown
    cy0 = my0 + 0.5 * row_h
    svg.text(mx0 - 8, cy0 + 3.5, "Physical DDR5", size=10.0, fill="#24292f", anchor="end")
    w_os = mw * (os_gib / phys_gib)
    w_vr = mw * (vram_gib / phys_gib)
    w_fw = mw * (fw_gib / phys_gib)
    svg.rect(mx0, cy0 - bar_h * 0.5, w_os, bar_h, fill="#d8dee4")
    svg.rect(mx0 + w_os, cy0 - bar_h * 0.5, w_vr, bar_h, fill="#6e7781")
    svg.rect(mx0 + w_os + w_vr, cy0 - bar_h * 0.5, w_fw, bar_h, fill="#24292f")
    svg.text(mx0 + w_os * 0.5, cy0 + 3.5, f"{os_gib:.2f}G OS + {vram_gib:.0f}G BIOS VRAM", size=9.0, family=FONT_MONO, fill="#24292f", anchor="middle")

    # Mode bars
    for i, mb in enumerate(mem_bars, start=1):
        cy = my0 + (i + 0.5) * row_h
        w_wt = mw * (float(mb["weights_gib"]) / phys_gib)
        w_rt = mw * (float(mb["runtime_gib"]) / phys_gib)
        w_os_kfd = mw * (float(mb["os_kfd_gib"]) / phys_gib)
        tot = float(mb["weights_gib"]) + float(mb["runtime_gib"]) + float(mb["os_kfd_gib"])
        svg.text(mx0 - 8, cy + 3.5, str(mb["label"]), size=10.0, fill="#24292f", anchor="end")
        svg.rect(mx0, cy - bar_h * 0.5, w_wt, bar_h, fill="#0969da")
        svg.rect(mx0 + w_wt, cy - bar_h * 0.5, w_rt, bar_h, fill="#54aeff")
        svg.rect(mx0 + w_wt + w_rt, cy - bar_h * 0.5, w_os_kfd, bar_h, fill="#afb8c1")
        svg.text(mx0 + w_wt + w_rt + w_os_kfd + 6, cy + 3.5, f"{tot:.2f} GiB", size=9.2, family=FONT_MONO, weight="600", fill="#1f2328", halo="#fafafa")

    # Left Legend (compact 2-row grid staying strictly inside x=16..476)
    ly1 = my0 + mh + 29
    ly2 = ly1 + 17
    legend_rows = [
        (16.0, ly1, "#0969da", "Weights (13.57G)"),
        (150.0, ly1, "#54aeff", "KV/GDN/Scratch/MTP (24K EMA + 4M snap)"),
        (16.0, ly2, "#afb8c1", "OS/KFD (~0.16G)"),
        (150.0, ly2, "#6e7781", f"BIOS VRAM ({vram_gib:.0f}G)"),
    ]
    for lx_i, ly_i, col, txt in legend_rows:
        svg.rect(lx_i, ly_i, 9, 9, fill=col)
        svg.text(lx_i + 13, ly_i + 8, txt, size=9.0, fill="#57606a")

    svg.text(
        16,
        H - 14,
        "Zero ROCm runtime · 4 MiB fixed streaming snap buf · NVMe-only (0 B idle): PLE-Q4 11.52 GB · embed_tokens 496.4 MiB · Vision 852 MiB",
        size=8.8,
        family=FONT_MONO,
        fill="#57606a",
    )

    # ---- Right Panel: Power & SCLK (40 W PPT vs ~29 W STAPM) ----
    px0, py0, pw, ph = 626.0, 54.0, 274.0, 196.0
    svg.text(508, 24, "Power & SCLK (40 W PPT Burst vs STAPM)", size=12.2, weight="600", fill="#1f2328")
    svg.rect(px0, py0, pw, ph, fill="#fafafa", stroke="#d0d7de", stroke_width=1.0)

    max_w = 45.0

    def wx(watts: float) -> float:
        return px0 + pw * (watts / max_w)

    for wt in [0, 10, 20, 30, 40]:
        x = wx(float(wt))
        svg.line(x, py0, x, py0 + ph, stroke="#e8ecf0", stroke_width=1.0)
        svg.text(x, py0 + ph + 15, f"{wt}W", size=9.5, family=FONT_MONO, fill="#57606a", anchor="middle")

    # STAPM & PPT reference lines
    x_stapm = wx(29.0)
    svg.line(x_stapm, py0, x_stapm, py0 + ph, stroke="#9a6700", stroke_width=1.1, dasharray="3,3")
    svg.text(x_stapm, py0 - 7, "~29W STAPM", size=8.6, family=FONT_MONO, fill="#9a6700", anchor="middle")

    x_ppt = wx(40.0)
    svg.line(x_ppt, py0, x_ppt, py0 + ph, stroke="#cf222e", stroke_width=1.3, dasharray="3,3")
    svg.text(x_ppt, py0 - 7, "40W PPT", size=9.0, family=FONT_MONO, weight="600", fill="#cf222e", anchor="middle")

    pwr_bars = hw_data.get("power_modes") or [
        {"label": "Decode B=1", "watts": 38.2, "sclk_mhz": 2663, "color": "#0969da"},
        {"label": "Decode B=2", "watts": 36.1, "sclk_mhz": 2470, "color": "#0969da"},
        {"label": "MTP (PPT)", "watts": 36.2, "sclk_mhz": 2520, "color": "#8250df"},
        {"label": "MTP (STAPM)", "watts": 28.8, "sclk_mhz": 2290, "color": "#a371f7"},
        {"label": "Prefill 4K", "watts": 40.2, "sclk_mhz": 2326, "color": "#cf222e"},
    ]

    p_row_h = ph / max(1, len(pwr_bars))
    p_bar_h = min(22.0, p_row_h * 0.62)
    for i, pb in enumerate(pwr_bars):
        cy = py0 + (i + 0.5) * p_row_h
        w_val = float(pb["watts"])
        mhz = int(round(float(pb["sclk_mhz"])))
        bw = pw * min(1.0, w_val / max_w)
        svg.text(px0 - 8, cy + 3.5, str(pb["label"]), size=9.8, fill="#24292f", anchor="end")
        svg.rect(px0, cy - p_bar_h * 0.5, bw, p_bar_h, fill=str(pb.get("color", "#0969da")), fill_opacity=0.88)
        lbl_txt = f"{w_val:.1f}W · {mhz} MHz"
        if bw > 125:
            svg.text(px0 + bw - 6, cy + 3.5, lbl_txt, size=8.8, family=FONT_MONO, weight="600", fill="#ffffff", anchor="end")
        else:
            svg.text(px0 + bw + 5, cy + 3.5, lbl_txt, size=8.8, family=FONT_MONO, weight="600", fill="#1f2328")

    svg.text(508, py0 + ph + 35, "hwmon1/power1_average & freq1_input (gpu_busy >= 75%)", size=8.6, family=FONT_MONO, fill="#57606a")
    return svg.render()


# ---------------------------------------------------------------------------
# Synthetic Mock Payload (for dry-run SVG & XML layout validation only)
# ---------------------------------------------------------------------------
def make_mock_payload() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    prefill_sizes = [
        16, 17, 24, 31, 32, 33, 48, 63, 64, 65, 96, 100,
        127, 128, 129, 192, 193, 243, 256, 384, 512, 768,
        1000, 1024, 1025, 1200, 1536, 2000, 2048,
    ]
    # Smooth mock latencies following empirical 54c4397/C9 curve + realistic chunk=1024 split
    pf_anchors = [
        (16, 114.0), (32, 153.0), (64, 209.0), (128, 286.0),
        (256, 448.0), (512, 738.0), (1024, 1300.0),
    ]

    def mock_pf_ms(n: int, chunk: int = 1024) -> float:
        rem, tot = n, 0.0
        while rem > 0:
            c = min(rem, chunk)
            if c < 16:
                tot += 45.0 + 4.3 * c
            else:
                tot += _interp_log(pf_anchors, float(c))
            rem -= c
        return round(tot, 2)

    roof = {
        "meta": {
            "commit": "mock-dry-run",
            "chunk_size": 1024,
            "subtitle": "Mock Dry-Run Payload — Verify M=1..8, Cached Prefill N=16..2048 (pow2 + non-pow2), Multi-Branch Drafting",
            "draft_footer": "Mock: adaptive 24K S8_K vocab (0 MiB head copy), STRATA_HALO_Q4_MTP_BITS=8 vs 4 A/B",
        },
        "verify_short": [
            {"n": 1, "median_ms": 43.8},
            {"n": 2, "median_ms": 50.6},
            {"n": 3, "median_ms": 55.8},
            {"n": 4, "median_ms": 60.5},
            {"n": 5, "median_ms": 63.6},
            {"n": 6, "median_ms": 67.2},
            {"n": 7, "median_ms": 70.1},
            {"n": 8, "median_ms": 72.8},
        ],
        "verify_4k": [
            {"n": 1, "median_ms": 45.1},
            {"n": 2, "median_ms": 52.8},
            {"n": 3, "median_ms": 59.5},
            {"n": 4, "median_ms": 66.4},
            {"n": 5, "median_ms": 69.8},
            {"n": 6, "median_ms": 72.9},
            {"n": 7, "median_ms": 76.6},
            {"n": 8, "median_ms": 80.2},
        ],
        "verify_tree_short": [
            {"n": 4, "median_ms": 62.1},
            {"n": 6, "median_ms": 69.4},
            {"n": 8, "median_ms": 75.3},
        ],
        "parallel_b2": {"tok_s_agg": 36.6, "bytes_gb": 3.496},
        "prefill_cached": [{"n": n, "median_ms": mock_pf_ms(n, 1024)} for n in prefill_sizes],
        "prefill_chunk2k": [{"n": n, "median_ms": round(mock_pf_ms(n, 1024) * 0.94, 2)} for n in (1025, 1536, 2048)],
        "draft_ops": [
            {"label": "seed_root (24K)", "ms": 0.74, "color": "#0e7490", "note": "0.74 ms"},
            {"label": "frontier b=1 (Q8)", "ms": 1.98, "color": "#8250df", "note": "1.98 ms (1.98/c)"},
            {"label": "frontier b=1 (Q4)", "ms": 1.62, "color": "#1a7f37", "note": "1.62 ms (-18%)"},
            {"label": "frontier b=2", "ms": 2.45, "color": "#8250df", "note": "2.45 ms (1.23/c)"},
            {"label": "frontier b=4", "ms": 3.15, "color": "#8250df", "note": "3.15 ms (0.79/c)"},
            {"label": "refresh_lin N=6", "ms": 2.15, "color": "#0969da", "note": "2.15 ms (dedup)"},
            {"label": "refresh_tree N=6", "ms": 2.48, "color": "#bf3989", "note": "2.48 ms"},
            {"label": "tree_ver delta N=6", "ms": 2.20, "color": "#d97706", "note": "+2.20 ms vs lin"},
        ],
        "e2e_decode": [
            {"label": "Plain B=1", "tok_s": 22.6, "color": "#0969da", "note": "22.6 tok/s (1.00x)"},
            {"label": "Linear MTP T=1.0", "tok_s": 46.2, "color": "#8250df", "note": "46.2 tok/s (2.04x)"},
            {"label": "Tree MTP T=1.0", "tok_s": 47.4, "color": "#a371f7", "note": "47.4 tok/s (2.10x)"},
            {"label": "Phase 1.0->0.3", "tok_s": 50.1, "color": "#0e7490", "note": "50.1 tok/s (2.22x)"},
            {"label": "Linear MTP T=0", "tok_s": 52.8, "color": "#6f42c1", "note": "52.8 tok/s (2.34x)"},
            {"label": "code_edit lookup", "tok_s": 118.4, "color": "#d97706", "note": "118.4 tok/s (SAM)"},
        ],
    }
    harness = {
        "summary": {
            "agent_weighted_tps": 40.8,
            "non_edit_geomean_tps": 38.2,
            "power_regime": "STAPM",
        }
    }
    hw = {
        "physical_gib": 32.0,
        "os_memtotal_gib": 29.02,
        "bios_vram_gib": 2.00,
        "gtt_cap_gib": 20.00,
        "memory_modes": [
            {"label": "Plain (1x8K)", "weights_gib": 13.57, "runtime_gib": 0.32, "os_kfd_gib": 0.15},
            {"label": "Parallel (2x8K)", "weights_gib": 13.57, "runtime_gib": 0.45, "os_kfd_gib": 0.14},
            {"label": "MTP (1x8K)", "weights_gib": 13.57, "runtime_gib": 0.72, "os_kfd_gib": 0.16},
            {"label": "MTP (1x32K def)", "weights_gib": 13.57, "runtime_gib": 1.05, "os_kfd_gib": 0.17},
        ],
        "power_modes": [
            {"label": "Decode B=1", "watts": 38.2, "sclk_mhz": 2663, "color": "#0969da"},
            {"label": "Decode B=2", "watts": 36.1, "sclk_mhz": 2470, "color": "#0969da"},
            {"label": "MTP (PPT)", "watts": 36.2, "sclk_mhz": 2520, "color": "#8250df"},
            {"label": "MTP (STAPM)", "watts": 28.8, "sclk_mhz": 2290, "color": "#a371f7"},
            {"label": "Prefill 4K", "watts": 40.2, "sclk_mhz": 2326, "color": "#cf222e"},
        ],
    }
    return roof, harness, hw


def normalize_inputs(
    roof_raw: dict[str, Any],
    harness_raw: dict[str, Any] | None,
) -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any]]:
    """Accept either direct plotter schema or raw bench_roofline.py + bench_harness.py JSON outputs."""
    roof = dict(roof_raw)
    # Derive draft_ops from raw bench_roofline.py 'draft_bench' if 'draft_ops' not prebuilt
    if "draft_ops" not in roof and "draft_bench" in roof:
        db = roof["draft_bench"]
        ops_list: list[dict[str, Any]] = []
        q8_rows = db.get("q8_adaptive", [])
        q4_rows = db.get("q4_adaptive", [])
        q4_b1 = next((r for r in q4_rows if r.get("op") == "frontier" and int(r.get("b", 0)) == 1), None)
        for r in q8_rows:
            op = r.get("op", "")
            b = int(r.get("b", 1))
            n = int(r.get("n", 1))
            ms = float(r.get("median_ms") or r.get("ms") or 0.0)
            if ms <= 0:
                continue
            if op == "seed_root":
                ops_list.append({"label": f"seed_root ({r.get('vocab', '24K')})", "ms": ms, "color": "#0e7490", "note": f"{ms:.2f} ms"})
            elif op == "frontier" and b in (1, 2, 4):
                lbl = "frontier b=1 (Q8)" if b == 1 else f"frontier b={b}"
                ops_list.append({"label": lbl, "ms": ms, "color": "#8250df", "note": f"{ms:.2f} ms ({ms / b:.2f}/c)"})
                if b == 1 and q4_b1:
                    q4ms = float(q4_b1.get("median_ms") or q4_b1.get("ms") or 0.0)
                    if q4ms > 0:
                        pct = 100.0 * (q4ms - ms) / ms
                        ops_list.append({"label": "frontier b=1 (Q4)", "ms": q4ms, "color": "#1a7f37", "note": f"{q4ms:.2f} ms ({pct:+.0f}%)"})
            elif op == "refresh_linear" and n in (4, 6, 8):
                ops_list.append({"label": f"refresh_lin N={n}", "ms": ms, "color": "#0969da", "note": f"{ms:.2f} ms"})
            elif op == "refresh_tree" and n in (4, 6, 8):
                ops_list.append({"label": f"refresh_tree N={n}", "ms": ms, "color": "#bf3989", "note": f"{ms:.2f} ms"})
        # Add tree verify delta at N=6 if both linear & tree exist
        lin6 = next((r for r in roof.get("verify_short", []) if int(r.get("n", 0)) == 6), None)
        tr6 = next((r for r in roof.get("verify_tree_short", []) if int(r.get("n", 0)) == 6), None)
        if lin6 and tr6:
            d_ms = float(tr6.get("median_ms") or tr6.get("ms")) - float(lin6.get("median_ms") or lin6.get("ms"))
            ops_list.append({"label": "tree_ver Δ N=6", "ms": max(0.05, abs(d_ms)), "color": "#d97706", "note": f"{d_ms:+.2f} ms vs lin"})
        roof["draft_ops"] = ops_list[:9]

    # Build hardware usage dict from roof_raw.hardware / harness_raw.hardware
    hw: dict[str, Any] = {}
    if isinstance(roof.get("hardware"), dict):
        hw.update(roof["hardware"])
    if harness_raw and isinstance(harness_raw.get("hardware"), dict):
        hw.update(harness_raw["hardware"])
    return roof, harness_raw, hw


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate Radeon 780M roofline.svg and hardware_usage.svg from benchmark JSONs")
    ap.add_argument("--roofline-json", type=pathlib.Path, help="Input JSON from bench_roofline.py")
    ap.add_argument("--harness-json", type=pathlib.Path, help="Optional input JSON from bench_harness.py")
    ap.add_argument("--roofline-svg", type=pathlib.Path, default=pathlib.Path("assets/roofline.svg"), help="Output roofline SVG path")
    ap.add_argument("--hw-svg", type=pathlib.Path, default=pathlib.Path("assets/hardware_usage.svg"), help="Output hardware usage SVG path")
    ap.add_argument("--mock", action="store_true", help="Generate SVGs using synthetic mock data (for layout & XML dry-run testing)")
    args = ap.parse_args(argv)

    if args.mock:
        roof, harness, hw = make_mock_payload()
    else:
        if not args.roofline_json:
            ap.error("Provide --roofline-json <path> (or --mock for dry-run)")
        roof_raw = json.loads(args.roofline_json.read_text(encoding="utf-8"))
        harness_raw = json.loads(args.harness_json.read_text(encoding="utf-8")) if args.harness_json else None
        roof, harness, hw = normalize_inputs(roof_raw, harness_raw)

    roof_svg = build_roofline_svg(roof, harness)
    hw_svg = build_hardware_usage_svg(hw)

    args.roofline_svg.parent.mkdir(parents=True, exist_ok=True)
    args.hw_svg.parent.mkdir(parents=True, exist_ok=True)
    args.roofline_svg.write_text(roof_svg, encoding="utf-8")
    args.hw_svg.write_text(hw_svg, encoding="utf-8")
    print(f"Wrote {args.roofline_svg} ({len(roof_svg)} B) and {args.hw_svg} ({len(hw_svg)} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
