#!/usr/bin/env python3
"""Generate Tufte-styled light and dark SVG benchmark charts for nvblink README.

Produces both wide (860 px) desktop layouts and single-column narrow (360 px)
mobile layouts from shared data constants so GitHub <picture> elements stay
legible at 320 px viewports in both light and dark modes.

Design adheres to Edward Tufte's principles:
- High data-ink ratio: no top/right spines, no gridlines, no legends, no 3D/shadows.
- Gray first, vermilion/coral accent strictly for nvblink highlight.
- Off-white (#fffff8) light mode and warm charcoal (#151515) dark mode.
- Serif typography for titles, labels, and annotations; sans-serif for ticks/meta.
- Range-frame axes spanning exact [min, max] data intervals.
- Small multiples sharing identical scales across comparison panels.
- Programmatic WCAG contrast (>=4.5:1 text, >=3.0:1 non-text) and font-size
  floor checks (>=11 px wide, >=12.5 px narrow) on every generated SVG.
"""

from __future__ import annotations

import math
import re
from html import escape
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent

SERIF = "'ET Book', 'Palatino Linotype', Palatino, 'Book Antiqua', Georgia, 'Liberation Serif', serif"
SANS = "system-ui, -apple-system, 'Segoe UI', 'Liberation Sans', sans-serif"

THEMES = {
    "light": {
        "bg": "#fffff8",
        "text1": "#111111",
        "text2": "#4a4a46",
        "text3": "#5c5c56",
        "axis": "#919189",
        "rule": "#d9d8cf",
        "ref": "#8a8a82",
        "bar_gray": "#7a7a74",
        "bar_dark": "#454541",
        "bar_muted_fill": "#ecebe2",
        "bar_muted_stroke": "#7a7a72",
        "accent": "#c92a2a",
        "dot_open": "#fffff8",
    },
    "dark": {
        "bg": "#151515",
        "text1": "#e2e1d8",
        "text2": "#adaca4",
        "text3": "#94938b",
        "axis": "#686862",
        "rule": "#2d2d29",
        "ref": "#6e6e68",
        "bar_gray": "#82827c",
        "bar_dark": "#bab9b0",
        "bar_muted_fill": "#262623",
        "bar_muted_stroke": "#878780",
        "accent": "#fc8d62",
        "dot_open": "#151515",
    },
}

# ---------------------------------------------------------------------------
# Shared Benchmark Data (single source of truth for wide & narrow variants)
# ---------------------------------------------------------------------------

# Chart 1: Single-device coding-agent replay (Campaign 6 nvblink B=32 vs peers)
SINGLE_GPU_ENGINES = [
    # (name, meta, sat_t/m, sat_pk, sat_note, inter_t/m, inter_pk, inter_note, kind)
    ("nvblink", "NVFP4 · FP8 KV · C6 B=32", 74.97, 76.28, "76.3 peak", 63.12, 64.65, "64.7 peak", "accent"),
    ("Infernix", "NVFP4 · FP16 KV · c=8", 49.27, None, "1.5×", 48.28, None, "1.3×", "peer"),
    ("Basalt v0.12", "NVFP4 · FP8 KV · r=16", 45.79, None, "1.6×", 41.44, None, "1.5×", "peer"),
    ("kaiLLM 0.1", "Q3_K_S W4A8 · FP8 KV", 23.69, None, "3.2×", 23.04, None, "2.7×", "peer"),
    ("muse-inference", "NVFP4 .pte · c=4", 13.23, None, "5.7×", None, None, None, "peer"),
    ("Splash 1.9 *", "Apple M5 Max · Q4_K", 11.18, None, "6.7×", 10.98, None, "5.7×", "apple"),
]

# Chart 2: Warm Turn-1+ TTFT (p50..p90 s) & 45-agent peak memory (GiB), pure C6
LATENCY_ROWS = [
    # (name, meta, sat_p50, sat_p90, inter_p50, inter_p90, peak_mem_gib, kind)
    ("nvblink", "B5000 · C6 B=32", 1.37, 4.63, 0.62, 3.24, 35.9, "accent"),
    ("Infernix", "B5000 · c=8", 18.6, 97.8, 1.03, 18.4, 47.0, "peer"),
    ("Basalt v0.12", "B5000 · r=16", 0.86, 2.27, 0.64, 1.29, 25.2, "peer"),
    ("kaiLLM 0.1", "B5000 · c=16", 26.0, 131.1, 2.61, 8.74, 46.1, "peer"),
    ("Splash 1.9 *", "M5 Max · 48 GB", 2.90, 14.6, 1.31, 3.70, 31.7, "apple"),
]

# Chart 3: Full 1,462-turn traces + Campaign 7 deltas vs pre-C7 master
FULL_TRACE_THROUGHPUT = [
    ("nvblink (Campaign 7)", "1× B5000 · B=48 · FP8 KV", 184.79, "7.9 min wall · 1,009 out tok/s", "accent"),
    ("Splash 1.9 *", "Apple M5 Max 48 GB · c=32", 41.01, "35.6 min wall · 222 out tok/s (nvblink 4.51×)", "apple"),
]

C7_PANELS = [
    (
        "10-Turn Proxy (450t/GPU)",
        "higher is better →",
        [
            ("raw t/m", 210.43, 249.17, "210.4", "249.2", "+18.4%"),
            ("norm t/m", 210.43, 247.92, "210.4", "247.9", "+17.8%"),
        ],
        205.0,
        255.0,
        [(210.43, "210.4"), (230.0, "230"), (249.17, "249.2")],
        [(210.43, "210.4"), (249.17, "249.2")],
    ),
    (
        "Full-Trace Warm TTFT Tail",
        "← lower is better",
        [
            ("max TTFT", 19.52, 6.99, "19.5s", "7.0s", "2.8× lower"),
            ("p99 TTFT", 9.38, 5.21, "9.4s", "5.2s", "1.8× lower"),
        ],
        4.0,
        21.0,
        [(5.21, "5.2s"), (10.0, "10s"), (15.0, "15s"), (19.52, "19.5s")],
        [(5.21, "5.2s"), (19.52, "19.5s")],
    ),
    (
        "Full-Trace Agent Span",
        "← lower is better",
        [
            ("p75 agent", 372.8, 322.6, "373s", "323s", "−13.5%"),
            ("p50 agent", 281.2, 250.8, "281s", "251s", "−10.8%"),
        ],
        240.0,
        385.0,
        [(250.8, "251s"), (300.0, "300s"), (372.8, "373s")],
        [(250.8, "251s"), (372.8, "373s")],
    ),
    (
        "Decode Latency (ITL p50)",
        "← lower is better",
        [
            ("full45 p50", 15.07, 12.47, "15.1 ms", "12.5 ms", "−17.3%"),
            ("inter12 warm", 9.7, 7.7, "9.7 ms", "7.7 ms", "−20.6%"),
        ],
        7.0,
        16.0,
        [(7.7, "7.7"), (11.0, "11"), (15.07, "15.1 ms")],
        [(7.7, "7.7 ms"), (15.07, "15.1 ms")],
    ),
]

# Chart 4: Multi-GPU scaling on 45-agent x 3-turn saturated replay
MULTI_GPU_CONFIGS = [
    # (name, meta, val, pk, wall, ratio, kind, note)
    ("nvblink 4-GPU Hetero Auto", "1|3|0,2 · 6896c92 (2× B5000 + Ada/A4000)", 135.00, 143.81, "60.0s", "5.18×", "accent", "Ada+A4000 pull dispatch adds +10.7% med"),
    ("nvblink 2× Blackwell DP", "1|3 · 6896c92 (2× B5000 independent)", 121.94, None, "66.4s", "4.68×", "nvb", None),
    ("nvblink 1× Blackwell TP1", "1× B5000 · C6 B=32", 74.97, 76.28, "108.0s", "2.88×", "nvb", "5.67× vs. 1× muse-inference"),
    ("nvblink 4-GPU Dual TP2", "1,3|0,2 · 71ce634 (B5000/Ada/A4000 TP2)", 73.26, None, "110.6s", "2.81×", "peer", "2× DP (6896c92) leads Dual TP2 by +66%"),
    ("muse-inference 2× B5000", "2× B5000 + sticky proxy (baseline)", 26.05, None, "310.9s", "1.00×", "base", None),
    ("nvblink v0 (initial port)", "4 GPUs · 1f43540 naive i2engine port", 19.34, None, "418.9s", "0.74×", "muted", "7.0× climb via autoresearch"),
    ("muse-inference 1× B5000", "1× B5000 · DFlash .pte", 13.23, None, "612.4s", "0.51×", "muted", None),
]

# Chart 5: Ada 20 GB + A4000 16 GB TP=2 (nvblink INT4 W4A8 vs QEngine v2.7.3)
ADA_AMPERE_ENGINES = [
    # (name, meta, sat_t/m, sat_note, inter_t/m, inter_note, kind)
    ("nvblink (INT4/INT8)", "0.63/0.37 · B=24 · DFlash-2 ZE", 18.43, "+5.4% vs FP16", 17.74, "+4.4% vs FP16", "accent"),
    ("nvblink (FP16 KV)", "disable INT8 KV · B=24", 17.49, "463s", 17.00, "127s", "nvb"),
    ("QEngine v2.7.3", "4b/8b KV · s=16 · screened", 16.04, "1.15×", 15.19, "1.17×", "peer"),
    ("QEngine (--kv-bits 16)", "4b global / FP16 local", None, None, 12.83, "1.38×", "muted"),
]

ADA_AMPERE_TRADEOFFS = [
    # (name, sub, sat_p50, sat_p90, inter_p50, inter_p90, kv_mtok, vram_gib, kind)
    ("nvblink (INT4/INT8)", "98,352 blk · 32.3 GiB", 5.48, 13.5, 3.79, 5.45, 3.15, 32.3, "accent"),
    ("nvblink (FP16 KV)", "33,136 blk · 34.3 GiB", 5.58, 18.4, 4.03, 5.73, 1.06, 34.3, "nvb"),
    ("QEngine v2.7.3", "4b/8b KV · 34.7 GiB", 4.62, 11.2, 5.61, 15.8, 1.78, 34.7, "peer"),
]


# ---------------------------------------------------------------------------
# SVG Primitives
# ---------------------------------------------------------------------------

def svg_open(w: int, h: int, bg: str, aria_label: str, title_text: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
        f'width="{w}" height="{h}" role="img" aria-label="{escape(aria_label)}">',
        f"  <title>{escape(title_text)}</title>",
        f'  <rect width="{w}" height="{h}" fill="{bg}" />',
    ]


def text(
    x: float,
    y: float,
    content: str,
    *,
    fill: str,
    size: float = 13,
    family: str = SERIF,
    weight: str = "400",
    style: str = "normal",
    anchor: str = "start",
    halo: str | None = None,
) -> str:
    attrs = [
        f'x="{x:.1f}"',
        f'y="{y:.1f}"',
        f'fill="{fill}"',
        f'font-family="{family}"',
        f'font-size="{size}"',
    ]
    if weight != "400":
        attrs.append(f'font-weight="{weight}"')
    if style != "normal":
        attrs.append(f'font-style="{style}"')
    if anchor != "start":
        attrs.append(f'text-anchor="{anchor}"')
    if halo:
        attrs.append(f'paint-order="stroke" stroke="{halo}" stroke-width="4" stroke-linejoin="round"')
    return f'  <text {" ".join(attrs)}>{escape(content)}</text>'


def rich_text(
    x: float,
    y: float,
    spans: list[tuple[str, dict[str, str]]],
    *,
    family: str = SERIF,
    size: float = 13,
    anchor: str = "start",
    halo: str | None = None,
) -> str:
    attrs = [f'x="{x:.1f}"', f'y="{y:.1f}"', f'font-family="{family}"', f'font-size="{size}"']
    if anchor != "start":
        attrs.append(f'text-anchor="{anchor}"')
    if halo:
        attrs.append(f'paint-order="stroke" stroke="{halo}" stroke-width="4" stroke-linejoin="round"')
    inner = []
    for txt, st in spans:
        sa = " ".join(f'{k}="{v}"' for k, v in st.items())
        inner.append(f"<tspan {sa}>{escape(txt)}</tspan>" if sa else escape(txt))
    return f'  <text {" ".join(attrs)}>{"".join(inner)}</text>'


def line(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    stroke: str,
    width: float = 0.85,
    dash: str | None = None,
) -> str:
    attrs = [
        f'x1="{x1:.1f}"',
        f'y1="{y1:.1f}"',
        f'x2="{x2:.1f}"',
        f'y2="{y2:.1f}"',
        f'stroke="{stroke}"',
        f'stroke-width="{width}"',
    ]
    if dash:
        attrs.append(f'stroke-dasharray="{dash}"')
    return f'  <line {" ".join(attrs)} />'


def rect(
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    fill: str,
    stroke: str | None = None,
    stroke_width: float = 0.85,
    dash: str | None = None,
) -> str:
    attrs = [
        f'x="{x:.1f}"',
        f'y="{y:.1f}"',
        f'width="{max(0.0, w):.1f}"',
        f'height="{max(0.0, h):.1f}"',
        f'fill="{fill}"',
    ]
    if stroke:
        attrs.append(f'stroke="{stroke}"')
        attrs.append(f'stroke-width="{stroke_width}"')
    if dash:
        attrs.append(f'stroke-dasharray="{dash}"')
    return f'  <rect {" ".join(attrs)} />'


def circle(
    cx: float,
    cy: float,
    r: float,
    *,
    fill: str,
    stroke: str | None = None,
    stroke_width: float = 1.5,
) -> str:
    attrs = [f'cx="{cx:.1f}"', f'cy="{cy:.1f}"', f'r="{r:.1f}"', f'fill="{fill}"']
    if stroke:
        attrs.append(f'stroke="{stroke}"')
        attrs.append(f'stroke-width="{stroke_width}"')
    return f'  <circle {" ".join(attrs)} />'


def draw_range_axis(
    out: list[str],
    x_fn,
    y: float,
    vmin: float,
    vmax: float,
    ticks: list[tuple[float, str]],
    t: dict[str, str],
    *,
    tick_size: float = 11.0,
    unit_label: str | None = None,
    unit_x: float | None = None,
    clamp_bounds: tuple[float, float] | None = None,
) -> None:
    out.append(line(x_fn(vmin), y, x_fn(vmax), y, stroke=t["axis"], width=0.9))
    for i, (tv, lbl) in enumerate(ticks):
        tx = x_fn(tv)
        out.append(line(tx, y, tx, y + 4.0, stroke=t["axis"], width=0.85))
        anchor = "middle"
        lx = tx
        if clamp_bounds is not None:
            lo_x, hi_x = clamp_bounds
            if i == 0 and tx < lo_x + 28:
                anchor = "start"
                lx = max(lo_x, tx - 2)
            elif i == len(ticks) - 1 and tx > hi_x - 36:
                anchor = "end"
                lx = min(hi_x, tx + 2)
        out.append(text(lx, y + tick_size + 5.0, lbl, fill=t["text3"], size=tick_size, family=SANS, anchor=anchor))
    if unit_label:
        ux = unit_x if unit_x is not None else x_fn(vmax)
        out.append(text(ux, y + tick_size + 19.0, unit_label, fill=t["text3"], size=tick_size, family=SANS, anchor="end"))


def fmt_s(v: float) -> str:
    return f"{v:.0f}s" if v >= 10 else f"{v:.2f}s" if v < 1.0 else f"{v:.1f}s"


# ---------------------------------------------------------------------------
# Chart 1: Single-GPU Engine Comparison (Wide & Narrow)
# ---------------------------------------------------------------------------

def chart_single_gpu_engines(theme: str) -> str:
    t = THEMES[theme]
    W, H = 860, 488
    aria = (
        "Single-device engine throughput comparison on Muse 1.5 Glimmer 30B with DFlash-2. "
        "On 45-agent saturated replay (turns/min): nvblink Campaign 6 75.0 median (76.3 peak), "
        "Infernix 49.3, Basalt 45.8, kaiLLM 23.7, muse-inference 13.2, Apple M5 Max Splash 11.2. "
        "On 12-agent interactive replay: nvblink 63.1 (64.7 peak), Infernix 48.3, Basalt 41.4, "
        "kaiLLM 23.0, Apple M5 Max Splash 11.0."
    )
    out = svg_open(W, H, t["bg"], aria, "Single-device engine throughput comparison")

    out.append(text(28, 36, "nvblink leads Blackwell peers 1.3×–5.7× (6.7× over M5 Max)", fill=t["text1"], size=19.5))
    out.append(
        text(
            28,
            58,
            "Concurrent coding-agent replay in turns/min (1× B5000 48 GB; Splash on M5 Max *; 0 failures, 100% non-truncated tools valid)",
            fill=t["text2"],
            size=13.0,
        )
    )

    max_val = 80.0
    p1_x0, p1_w = 200.0, 206.0
    p2_x0, p2_w = 540.0, 206.0
    scale = p1_w / max_val
    x1 = lambda v: p1_x0 + v * scale
    x2 = lambda v: p2_x0 + v * scale

    y_head = 94.0
    out.append(
        rich_text(
            p1_x0,
            y_head,
            [
                ("45-Agent Saturated", {"fill": t["text1"], "font-size": "14", "font-weight": "600"}),
                ("(135 turns, 100 ms nom.)", {"fill": t["text2"], "font-size": "12", "font-style": "italic", "dx": "7"}),
            ],
        )
    )
    out.append(
        rich_text(
            p2_x0,
            y_head,
            [
                ("12-Agent Interactive", {"fill": t["text1"], "font-size": "14", "font-weight": "600"}),
                ("(36 turns, 2 s nom.)", {"fill": t["text2"], "font-size": "12", "font-style": "italic", "dx": "7"}),
            ],
        )
    )

    y0 = 124.0
    row_step = 48.0
    bar_h = 18.0

    for idx, (name, meta, sat, sat_pk, sat_note, inter, inter_pk, inter_note, kind) in enumerate(SINGLE_GPU_ENGINES):
        yc = y0 + idx * row_step
        is_acc = kind == "accent"
        is_apple = kind == "apple"

        if is_apple:
            out.append(line(28, yc - 24, W - 28, yc - 24, stroke=t["rule"], width=0.85, dash="3 3"))

        out.append(
            text(
                186,
                yc - 1,
                name,
                fill=t["accent"] if is_acc else t["text1"],
                size=13.5,
                weight="700" if is_acc else "400",
                style="italic" if is_apple else "normal",
                anchor="end",
            )
        )
        out.append(text(186, yc + 13.5, meta, fill=t["text3"], size=11.0, family=SANS, anchor="end"))

        def draw_bar(x_fn, x0, val, pk, note):
            if val is None:
                out.append(text(x0 + 4, yc + 4.5, "—  not measured", fill=t["text3"], size=12.0, style="italic"))
                return
            bw = val * scale
            if is_acc:
                out.append(rect(x0, yc - bar_h / 2, bw, bar_h, fill=t["accent"]))
                end_x = x0 + bw
                if pk is not None:
                    px = x_fn(pk)
                    out.append(line(end_x, yc, px, yc, stroke=t["accent"], width=1.4))
                    out.append(circle(px, yc, 2.5, fill=t["dot_open"], stroke=t["accent"], stroke_width=1.4))
                    end_x = px
                spans = [(f"{val:.1f}", {"fill": t["accent"], "font-size": "13.5", "font-weight": "700"})]
                if note:
                    spans.append((f"({note})", {"fill": t["text2"], "font-size": "12", "font-style": "italic", "dx": "6"}))
                out.append(rich_text(end_x + 8, yc + 4.5, spans))
            elif is_apple:
                out.append(
                    rect(
                        x0,
                        yc - bar_h / 2,
                        bw,
                        bar_h,
                        fill=t["bar_muted_fill"],
                        stroke=t["bar_muted_stroke"],
                        stroke_width=1.0,
                        dash="3 2",
                    )
                )
                spans = [(f"{val:.1f}", {"fill": t["text1"], "font-size": "13"})]
                if note:
                    spans.append((f"({note})", {"fill": t["text3"], "font-size": "11.5", "dx": "5"}))
                out.append(rich_text(x0 + bw + 8, yc + 4.5, spans))
            else:
                out.append(rect(x0, yc - bar_h / 2, bw, bar_h, fill=t["bar_gray"]))
                spans = [(f"{val:.1f}", {"fill": t["text1"], "font-size": "13"})]
                if note:
                    spans.append((f"({note})", {"fill": t["text3"], "font-size": "11.5", "dx": "5"}))
                out.append(rich_text(x0 + bw + 8, yc + 4.5, spans))

        draw_bar(x1, p1_x0, sat, sat_pk, sat_note)
        draw_bar(x2, p2_x0, inter, inter_pk, inter_note)

    y_axis = y0 + (len(SINGLE_GPU_ENGINES) - 1) * row_step + 26
    draw_range_axis(
        out,
        x1,
        y_axis,
        11.18,
        76.28,
        [(11.18, "11.2"), (25, "25"), (50, "50"), (76.28, "76.3")],
        t,
        tick_size=11.0,
        unit_label="turns / min (shared scale)",
        unit_x=x1(76.28),
    )
    draw_range_axis(
        out,
        x2,
        y_axis,
        10.98,
        64.65,
        [(10.98, "11.0"), (25, "25"), (50, "50"), (64.65, "64.7")],
        t,
        tick_size=11.0,
        unit_label="turns / min (shared scale)",
        unit_x=x2(64.65),
    )

    out.append(
        text(
            28,
            H - 32,
            "* Reference on Apple Mac Studio M5 Max (40-core GPU, 48 GB unified memory, INT8 KV). Parentheticals show nvblink speedup over each peer.",
            fill=t["text3"],
            size=11.0,
            family=SANS,
        )
    )
    out.append(
        text(
            28,
            H - 15,
            "Benchmarks: bench/bench_agents_89.py (T=1.0, top_p=0.95, top_k=64, max 256 tok). nvblink row is Campaign 6; open circles mark cold-server peak.",
            fill=t["text3"],
            size=11.0,
            family=SANS,
        )
    )
    out.append("</svg>")
    return "\n".join(out) + "\n"


def chart_single_gpu_engines_narrow(theme: str) -> str:
    t = THEMES[theme]
    W, H = 360, 666
    aria = (
        "Single-device engine throughput comparison in turns/min. "
        "45-agent saturated: nvblink 75.0 (76.3 peak), Infernix 49.3, Basalt 45.8, kaiLLM 23.7, muse-inference 13.2, M5 Max Splash 11.2. "
        "12-agent interactive: nvblink 63.1 (64.7 peak), Infernix 48.3, Basalt 41.4, kaiLLM 23.0, M5 Max Splash 11.0."
    )
    out = svg_open(W, H, t["bg"], aria, "Single-device engine throughput comparison")

    out.append(text(16, 28, "nvblink leads Blackwell peers", fill=t["text1"], size=17.0))
    out.append(text(16, 48, "1.3×–5.7× (6.7× over M5 Max)", fill=t["text1"], size=17.0))
    out.append(text(16, 68, "turns/min · 1× B5000 (C6) & M5 Max *", fill=t["text2"], size=12.5))

    x0, bw_max = 16.0, 328.0
    xf = lambda v: x0 + (v / 80.0) * bw_max

    def draw_panel(y_start: float, title: str, col_idx: int, min_v: float, max_v: float, max_lbl: str) -> float:
        out.append(text(16, y_start, title, fill=t["text1"], size=14.0, weight="600"))
        y = y_start + 22.0
        for name, _meta, sat, sat_pk, sat_note, inter, inter_pk, inter_note, kind in SINGLE_GPU_ENGINES:
            val = sat if col_idx == 0 else inter
            pk = sat_pk if col_idx == 0 else inter_pk
            note = sat_note if col_idx == 0 else inter_note
            is_acc = kind == "accent"
            is_apple = kind == "apple"

            if is_apple:
                out.append(line(16, y - 14, W - 16, y - 14, stroke=t["rule"], width=0.8, dash="3 3"))

            out.append(
                text(
                    16,
                    y,
                    name,
                    fill=t["accent"] if is_acc else t["text1"],
                    size=13.0,
                    weight="700" if is_acc else "400",
                    style="italic" if is_apple else "normal",
                )
            )
            if val is None:
                out.append(text(W - 16, y, "not measured", fill=t["text3"], size=12.5, style="italic", anchor="end"))
                y += 28.0
                continue

            if is_acc:
                lbl = f"{val:.1f}  ({note})"
                out.append(text(W - 16, y, lbl, fill=t["accent"], size=13.0, weight="700", anchor="end"))
            else:
                lbl = f"{val:.1f}  ({note})"
                out.append(text(W - 16, y, lbl, fill=t["text1"], size=13.0, anchor="end"))

            by = y + 6.0
            bh = 10.0
            bw = (val / 80.0) * bw_max
            if is_acc:
                out.append(rect(x0, by, bw, bh, fill=t["accent"]))
                if pk is not None:
                    px = xf(pk)
                    out.append(line(x0 + bw, by + bh / 2, px, by + bh / 2, stroke=t["accent"], width=1.4))
                    out.append(circle(px, by + bh / 2, 2.8, fill=t["dot_open"], stroke=t["accent"], stroke_width=1.4))
            elif is_apple:
                out.append(rect(x0, by, bw, bh, fill=t["bar_muted_fill"], stroke=t["bar_muted_stroke"], stroke_width=1.0, dash="3 2"))
            else:
                out.append(rect(x0, by, bw, bh, fill=t["bar_gray"]))
            y += 36.0

        draw_range_axis(
            out,
            xf,
            y - 10.0,
            min_v,
            max_v,
            [(min_v, f"{min_v:.1f}"), (40.0, "40"), (max_v, max_lbl)],
            t,
            tick_size=12.5,
            clamp_bounds=(16.0, W - 16.0),
        )
        return y + 26.0

    y_next = draw_panel(96.0, "45-Agent Saturated (135t, 100 ms nom.)", 0, 11.18, 76.28, "76.3 t/m")
    out.append(line(16, y_next - 10, W - 16, y_next - 10, stroke=t["rule"], width=0.9))
    draw_panel(y_next + 12.0, "12-Agent Interactive (36t, 2 s nom.)", 1, 10.98, 64.65, "64.7 t/m")

    out.append(text(16, H - 14, "* M5 Max Q4_K. ○ = cold peak. Shared 0–80 scale.", fill=t["text3"], size=12.5, family=SANS))
    out.append("</svg>")
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------
# Chart 2: Latency & Memory Tradeoffs (Wide & Narrow)
# ---------------------------------------------------------------------------

def chart_latency_footprint(theme: str) -> str:
    t = THEMES[theme]
    W, H = 860, 488
    aria = (
        "Latency and memory tradeoffs across single-device engines (nvblink Campaign 6). "
        "45-agent warm Turn-1+ TTFT p50 to p90: nvblink 1.37s to 4.63s, "
        "Basalt 0.86s to 2.27s, Splash M5 Max 2.90s to 14.6s, Infernix 18.6s to 97.8s, kaiLLM 26.0s to 131.1s. "
        "12-agent interactive warm TTFT p50 to p90: nvblink 0.62s to 3.24s (3.68s median run max), Basalt 0.64s to 1.29s, "
        "Splash 1.31s to 3.70s, kaiLLM 2.61s to 8.74s, Infernix 1.03s to 18.4s. "
        "45-agent peak memory: Basalt 25.2 GiB, Splash 31.7 GiB, nvblink C6 35.9 GiB, kaiLLM 46.1 GiB, Infernix 47.0 GiB."
    )
    out = svg_open(W, H, t["bg"], aria, "Warm TTFT tail latency and memory footprint across engines")

    out.append(text(28, 36, "nvblink keeps returning-agent p90 TTFT under 5 seconds at 45-agent saturation", fill=t["text1"], size=19.0))
    out.append(
        text(
            28,
            58,
            "Warm Turn-1+ TTFT range (● p50 to ○ p90, shared log scale; lower is better) alongside 45-agent peak memory",
            fill=t["text2"],
            size=13.0,
        )
    )

    lo_log, hi_log = math.log10(0.45), math.log10(200.0)
    p1_x0, p1_w = 170.0, 214.0
    p2_x0, p2_w = 426.0, 214.0
    p3_x0, p3_w = 682.0, 148.0

    def x_log(x0: float, w: float, v: float) -> float:
        return x0 + (math.log10(v) - lo_log) / (hi_log - lo_log) * w

    x1 = lambda v: x_log(p1_x0, p1_w, v)
    x2 = lambda v: x_log(p2_x0, p2_w, v)
    x3 = lambda v: p3_x0 + (v / 50.0) * p3_w

    y_head = 93.0
    out.append(text(p1_x0, y_head, "45-Agent Warm TTFT", fill=t["text1"], size=14.0, weight="600"))
    out.append(text(p2_x0, y_head, "12-Agent Warm TTFT", fill=t["text1"], size=14.0, weight="600"))
    out.append(text(p3_x0, y_head, "Peak Memory", fill=t["text1"], size=14.0, weight="600"))
    out.append(text(p1_x0, y_head + 16, "● p50   ○ p90  (log s)", fill=t["text3"], size=11.0, family=SANS))
    out.append(text(p2_x0, y_head + 16, "● p50   ○ p90  (same log scale)", fill=t["text3"], size=11.0, family=SANS))
    out.append(text(p3_x0, y_head + 16, "GiB (45-agent saturated)", fill=t["text3"], size=11.0, family=SANS))

    y0 = 154.0
    row_step = 53.0
    y_bot = y0 + (len(LATENCY_ROWS) - 1) * row_step + 24

    for xfn in (x1, x2):
        rx = xfn(5.0)
        out.append(line(rx, y0 - 24, rx, y_bot - 4, stroke=t["ref"], width=0.85, dash="3 3"))
        out.append(text(rx + 4, y0 - 17, "5 s", fill=t["text3"], size=11.0, family=SANS))

    for idx, (name, sub, s50, s90, i50, i90, mem, kind) in enumerate(LATENCY_ROWS):
        yc = y0 + idx * row_step
        is_acc = kind == "accent"
        is_apple = kind == "apple"
        col = t["accent"] if is_acc else (t["bar_muted_stroke"] if is_apple else t["bar_gray"])
        txt_col = t["accent"] if is_acc else t["text1"]

        if is_apple:
            out.append(line(28, yc - 27, W - 28, yc - 27, stroke=t["rule"], width=0.85, dash="3 3"))

        out.append(
            text(
                154,
                yc - 1,
                name,
                fill=txt_col,
                size=13.5,
                weight="700" if is_acc else "400",
                style="italic" if is_apple else "normal",
                anchor="end",
            )
        )
        out.append(text(154, yc + 13.5, sub, fill=t["text3"], size=11.0, family=SANS, anchor="end"))

        def draw_dumbbell(xfn, v50, v90, note_below=None):
            xa, xb = xfn(v50), xfn(v90)
            out.append(line(xa, yc, xb, yc, stroke=col, width=2.4 if is_acc else 1.8))
            out.append(circle(xa, yc, 4.2 if is_acc else 3.6, fill=col))
            out.append(circle(xb, yc, 4.2 if is_acc else 3.6, fill=t["dot_open"], stroke=col, stroke_width=1.8))
            out.append(
                text(
                    (xa + xb) / 2,
                    yc - 9.5,
                    f"{fmt_s(v50)} – {fmt_s(v90)}",
                    fill=txt_col if is_acc else t["text2"],
                    size=12.0,
                    weight="600" if is_acc else "400",
                    anchor="middle",
                    halo=t["bg"],
                )
            )
            if note_below:
                out.append(
                    text(
                        (xa + xb) / 2,
                        yc + 17,
                        note_below,
                        fill=t["text2"] if not is_acc else t["accent"],
                        size=11.0,
                        style="italic",
                        anchor="middle",
                        halo=t["bg"],
                    )
                )

        draw_dumbbell(x1, s50, s90, note_below="lowest warm p90" if name.startswith("Basalt") else None)
        draw_dumbbell(x2, i50, i90, note_below="3.7s med max" if is_acc else None)

        xm = x3(mem)
        out.append(line(p3_x0, yc, xm, yc, stroke=col, width=2.2 if is_acc else 1.6, dash="3 2" if is_apple else None))
        out.append(circle(xm, yc, 4.2 if is_acc else 3.6, fill=col))
        if mem > 41.0:
            out.append(text(xm - 6, yc - 9, f"{mem:.1f}", fill=txt_col, size=12.0, anchor="end"))
        else:
            out.append(text(xm + 7, yc + 4.5, f"{mem:.1f}", fill=txt_col, size=12.5, weight="700" if is_acc else "400"))
            if name.startswith("Basalt"):
                out.append(text(xm, yc + 17, "lowest VRAM", fill=t["text2"], size=11.0, style="italic", anchor="middle"))

    draw_range_axis(out, x1, y_bot, 0.86, 131.1, [(0.86, "0.9s"), (5.0, "5s"), (20.0, "20s"), (131.1, "131s")], t, tick_size=11.0)
    draw_range_axis(out, x2, y_bot, 0.62, 18.4, [(0.62, "0.6s"), (2.0, "2s"), (5.0, "5s"), (18.4, "18s")], t, tick_size=11.0)
    draw_range_axis(out, x3, y_bot, 25.2, 47.0, [(25.2, "25"), (36.0, "36"), (47.0, "47 GiB")], t, tick_size=11.0)

    out.append(
        text(
            28,
            H - 32,
            "Decode ITL p50 (sat45 / inter12): Splash 16.8 / 11.4 ms · Basalt 18.1 / 14.6 ms · Infernix 19.4 / 11.9 ms · nvblink C6 41.4 / 14.2 ms · kaiLLM 60.2 / 25.0 ms.",
            fill=t["text3"],
            size=11.0,
            family=SANS,
        )
    )
    out.append(
        text(
            28,
            H - 15,
            "* Splash runs on Apple M5 Max unified memory. nvblink row shows Campaign 6 (B=32, 65K GPU KV blocks); see Campaign 7 chart below for full-trace gains.",
            fill=t["text3"],
            size=11.0,
            family=SANS,
        )
    )
    out.append("</svg>")
    return "\n".join(out) + "\n"


def chart_latency_footprint_narrow(theme: str) -> str:
    t = THEMES[theme]
    W, H = 360, 788
    aria = (
        "Latency and memory tradeoffs across single-device engines (nvblink Campaign 6). "
        "45-agent warm TTFT p50 to p90: nvblink 1.37s to 4.63s, Basalt 0.86s to 2.27s, Splash 2.90s to 14.6s, Infernix 18.6s to 97.8s, kaiLLM 26.0s to 131.1s. "
        "12-agent warm TTFT p50 to p90: nvblink 0.62s to 3.24s, Basalt 0.64s to 1.29s, Splash 1.31s to 3.70s, kaiLLM 2.61s to 8.74s, Infernix 1.03s to 18.4s. "
        "Peak memory: Basalt 25.2 GiB, Splash 31.7 GiB, nvblink 35.9 GiB, kaiLLM 46.1 GiB, Infernix 47.0 GiB."
    )
    out = svg_open(W, H, t["bg"], aria, "Warm TTFT tail latency and memory footprint across engines")

    out.append(text(16, 28, "nvblink keeps returning-agent p90", fill=t["text1"], size=16.5))
    out.append(text(16, 48, "TTFT under 5s at 45-agent saturation", fill=t["text1"], size=16.5))
    out.append(text(16, 68, "Campaign 6 vs peers · ● p50 to ○ p90", fill=t["text2"], size=12.5))

    x0, bw = 16.0, 328.0
    lo_log, hi_log = math.log10(0.45), math.log10(200.0)
    xlog = lambda v: x0 + (math.log10(v) - lo_log) / (hi_log - lo_log) * bw
    xmem = lambda v: x0 + (v / 50.0) * bw

    def draw_ttft_panel(y_start: float, title: str, sat: bool) -> float:
        out.append(text(16, y_start, title, fill=t["text1"], size=14.0, weight="600"))
        y_top = y_start + 14.0
        y = y_start + 26.0
        y_end = y + (len(LATENCY_ROWS) - 1) * 38.0 + 18.0
        rx = xlog(5.0)
        out.append(line(rx, y_top, rx, y_end, stroke=t["ref"], width=0.85, dash="3 3"))
        out.append(text(rx + 4, y_top + 9, "5s", fill=t["text3"], size=12.5, family=SANS))

        for name, _sub, s50, s90, i50, i90, _mem, kind in LATENCY_ROWS:
            v50, v90 = (s50, s90) if sat else (i50, i90)
            is_acc = kind == "accent"
            is_apple = kind == "apple"
            col = t["accent"] if is_acc else (t["bar_muted_stroke"] if is_apple else t["bar_gray"])
            txt_col = t["accent"] if is_acc else t["text1"]
            if is_apple:
                out.append(line(16, y - 14, W - 16, y - 14, stroke=t["rule"], width=0.8, dash="3 3"))
            out.append(
                text(
                    16,
                    y,
                    name,
                    fill=txt_col,
                    size=13.0,
                    weight="700" if is_acc else "400",
                    style="italic" if is_apple else "normal",
                )
            )
            out.append(
                text(
                    W - 16,
                    y,
                    f"{fmt_s(v50)} – {fmt_s(v90)}",
                    fill=txt_col if is_acc else t["text2"],
                    size=12.5,
                    weight="700" if is_acc else "400",
                    anchor="end",
                    halo=t["bg"],
                )
            )
            ly = y + 11.0
            xa, xb = xlog(v50), xlog(v90)
            out.append(line(xa, ly, xb, ly, stroke=col, width=2.4 if is_acc else 1.8))
            out.append(circle(xa, ly, 4.0 if is_acc else 3.5, fill=col))
            out.append(circle(xb, ly, 4.0 if is_acc else 3.5, fill=t["dot_open"], stroke=col, stroke_width=1.8))
            y += 38.0

        if sat:
            draw_range_axis(out, xlog, y_end, 0.86, 131.1, [(0.86, "0.9s"), (5.0, "5s"), (131.1, "131s")], t, tick_size=12.5, clamp_bounds=(16.0, W - 16.0))
        else:
            draw_range_axis(out, xlog, y_end, 0.62, 18.4, [(0.62, "0.6s"), (5.0, "5s"), (18.4, "18s")], t, tick_size=12.5, clamp_bounds=(16.0, W - 16.0))
        return y_end + 34.0

    y_next = draw_ttft_panel(96.0, "45-Agent Warm TTFT (log s)", True)
    out.append(line(16, y_next - 12, W - 16, y_next - 12, stroke=t["rule"], width=0.9))
    y_next = draw_ttft_panel(y_next + 8.0, "12-Agent Warm TTFT (same log scale)", False)
    out.append(line(16, y_next - 12, W - 16, y_next - 12, stroke=t["rule"], width=0.9))

    out.append(text(16, y_next + 8.0, "Peak Memory (GiB, 45-agent sat.)", fill=t["text1"], size=14.0, weight="600"))
    y = y_next + 32.0
    for name, _sub, _s50, _s90, _i50, _i90, mem, kind in LATENCY_ROWS:
        is_acc = kind == "accent"
        is_apple = kind == "apple"
        col = t["accent"] if is_acc else (t["bar_muted_stroke"] if is_apple else t["bar_gray"])
        txt_col = t["accent"] if is_acc else t["text1"]
        out.append(text(16, y, name, fill=txt_col, size=13.0, weight="700" if is_acc else "400", style="italic" if is_apple else "normal"))
        out.append(text(W - 16, y, f"{mem:.1f} GiB", fill=txt_col, size=12.5, weight="700" if is_acc else "400", anchor="end"))
        ly = y + 10.0
        xm = xmem(mem)
        out.append(line(x0, ly, xm, ly, stroke=col, width=2.2 if is_acc else 1.7, dash="3 2" if is_apple else None))
        out.append(circle(xm, ly, 4.0 if is_acc else 3.5, fill=col))
        y += 34.0

    draw_range_axis(out, xmem, y - 10.0, 25.2, 47.0, [(25.2, "25"), (47.0, "47 GiB")], t, tick_size=12.5, clamp_bounds=(16.0, W - 16.0))
    out.append("</svg>")
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------
# Chart 3: Full-Length 1,462-Turn Traces & Campaign 7 Gains (Wide & Narrow)
# ---------------------------------------------------------------------------

def chart_full_trace(theme: str) -> str:
    t = THEMES[theme]
    W, H = 860, 560
    aria = (
        "Full-length 1,462-turn coding traces (prompts up to 98K tokens, 95% cache hit, 2s nominal think pause). "
        "nvblink Campaign 7 on 1x B5000 reaches 184.8 turns/min (7.9 min wall, 1,009 output tok/s, 12.5 ms ITL) — "
        "4.51x faster than Splash 1.9 on Apple M5 Max (41.0 turns/min, 35.6 min wall, 222 output tok/s, 52.3 ms ITL). "
        "Campaign 7 vs pre-C7 master: proxy10 210.4 to 249.2 turns/min (+18.4% raw, +17.8% norm; mean of 2 simultaneous 450-turn B5000 runs vs 1x450t base), "
        "full45 warm TTFT max 2.8x lower (19.5s to 7.0s) and p99 1.8x lower (9.4s to 5.2s), "
        "agent completion span p75 -13.5% (373s to 323s) and p50 -10.8% (281s to 251s), "
        "and decode ITL p50 -17.3% on full45 (15.1 to 12.5 ms) and -20.6% on warm inter12 (9.7 to 7.7 ms)."
    )
    out = svg_open(W, H, t["bg"], aria, "Full-length 1,462-turn coding-agent traces and Campaign 7 gains")

    out.append(
        text(
            28,
            36,
            "Full 1,462-turn traces: 4.5× over M5 Max; C7 cuts max warm TTFT 2.8× vs. pre-C7",
            fill=t["text1"],
            size=19.0,
        )
    )
    out.append(
        text(
            28,
            58,
            "45 unclipped agents up to 98K context (39.5M prompt tok, 95% cache hit, 2 s nom. pause, 0 failures, 100% non-truncated tools valid)",
            fill=t["text2"],
            size=12.5,
        )
    )

    out.append(text(28, 90, "Full-Trace Throughput (1,462 turns)", fill=t["text1"], size=14.0, weight="600"))

    bx0, bw_max, vmax = 208.0, 318.0, 200.0
    xb = lambda v: bx0 + (v / vmax) * bw_max

    for idx, (label, meta, val, detail, kind) in enumerate(FULL_TRACE_THROUGHPUT):
        yy = 120.0 + idx * 44.0
        is_acc = kind == "accent"
        out.append(
            text(
                194,
                yy - 1,
                label,
                fill=t["accent"] if is_acc else t["text1"],
                size=13.5,
                weight="700" if is_acc else "400",
                style="normal" if is_acc else "italic",
                anchor="end",
            )
        )
        out.append(text(194, yy + 13.5, meta, fill=t["text3"], size=11.0, family=SANS, anchor="end"))
        if is_acc:
            out.append(rect(bx0, yy - 9, val / vmax * bw_max, 19, fill=t["accent"]))
        else:
            out.append(
                rect(
                    bx0,
                    yy - 9,
                    val / vmax * bw_max,
                    19,
                    fill=t["bar_muted_fill"],
                    stroke=t["bar_muted_stroke"],
                    stroke_width=1.0,
                    dash="3 2",
                )
            )
        out.append(
            rich_text(
                xb(val) + 10,
                yy + 4.5,
                [
                    (
                        f"{val:.1f} turns/min",
                        {
                            "fill": t["accent"] if is_acc else t["text1"],
                            "font-size": "13.5" if is_acc else "13",
                            "font-weight": "700" if is_acc else "400",
                        },
                    ),
                    (detail, {"fill": t["text2"], "font-size": "12", "dx": "9"}),
                ],
            )
        )

    draw_range_axis(
        out,
        xb,
        189.0,
        41.01,
        184.79,
        [(41.01, "41"), (100, "100"), (150, "150"), (184.79, "184.8")],
        t,
        tick_size=11.0,
    )
    out.append(
        text(
            832,
            189 + 16.0,
            "70-turn Agent 0: ~138 s nominal think pause",
            fill=t["text2"],
            size=11.5,
            style="italic",
            anchor="end",
        )
    )

    out.append(line(28, 226, W - 28, 226, stroke=t["rule"], width=1.0))

    out.append(
        rich_text(
            28,
            252,
            [
                ("Campaign 7 Impact vs. pre-C7 master", {"fill": t["text1"], "font-size": "14", "font-weight": "600"}),
                (
                    "○ pre-C7 (B=32, FP16 draft)  →  ● C7 (B=48, FP8 draft) · 1× B5000 per run",
                    {"fill": t["text2"], "font-size": "12", "font-style": "italic", "dx": "12"},
                ),
            ],
        )
    )

    def arrow_panel(
        px: float,
        py: float,
        pw: float,
        panel_title: str,
        direction_hint: str,
        items: list[tuple[str, float, float, str, str, str]],
        vmin: float,
        vmax_p: float,
        ticks: list[tuple[float, str]],
    ) -> None:
        out.append(text(px, py, panel_title, fill=t["text1"], size=13.5, weight="600"))
        out.append(text(px + pw, py, direction_hint, fill=t["text3"], size=11.0, family=SANS, anchor="end"))
        lbl_w = 84.0
        ax0 = px + lbl_w
        aw = pw - lbl_w - 68.0
        xf = lambda v: ax0 + (v - vmin) / (vmax_p - vmin) * aw
        for i, (lbl, v_old, v_new, old_s, new_s, delta_s) in enumerate(items):
            yy = py + 30 + i * 34
            out.append(text(ax0 - 8, yy + 4.5, lbl, fill=t["text2"], size=12.0, anchor="end"))
            xo, xn = xf(v_old), xf(v_new)
            out.append(line(xo, yy, xn, yy, stroke=t["accent"], width=2.2))
            sgn = 1.0 if xn > xo else -1.0
            tip_x = xn - sgn * 4.5
            out.append(
                f'  <polygon points="{tip_x:.1f},{yy:.1f} {tip_x - sgn*6:.1f},{yy - 3.2:.1f} '
                f'{tip_x - sgn*6:.1f},{yy + 3.2:.1f}" fill="{t["accent"]}" />'
            )
            out.append(circle(xo, yy, 3.8, fill=t["dot_open"], stroke=t["bar_gray"], stroke_width=1.6))
            out.append(circle(xn, yy, 4.2, fill=t["accent"]))
            out.append(text(xo, yy - 9.0, old_s, fill=t["text2"], size=11.5, anchor="middle"))
            out.append(text(xn, yy - 9.0, new_s, fill=t["accent"], size=12.0, weight="700", anchor="middle"))
            out.append(text(px + pw, yy + 4.5, delta_s, fill=t["accent"], size=12.0, weight="700", anchor="end"))
        dmin = min(min(a, b) for _, a, b, *_ in items)
        dmax = max(max(a, b) for _, a, b, *_ in items)
        y_ax = py + 30 + (len(items) - 1) * 34 + 18
        draw_range_axis(out, xf, y_ax, dmin, dmax, ticks, t, tick_size=11.0)

    coords = [(28, 282), (444, 282), (28, 410), (444, 410)]
    for (px, py), (title, hint, items, vmin, vmax_p, ticks_w, _ticks_n) in zip(coords, C7_PANELS):
        arrow_panel(px, py, 388, title, hint, items, vmin, vmax_p, ticks_w)

    out.append(
        text(
            28,
            H - 31,
            "Campaign 7 cuts full45 summed decode −12.1% (8,454 → 7,431 s), GPU-active 469.9 → 454.2 s; 0 GPU KV evictions (75.6K / 110.7K blocks).",
            fill=t["text3"],
            size=11.0,
            family=SANS,
        )
    )
    out.append(
        text(
            28,
            H - 14,
            "proxy10 C7 averages 2 simultaneous 450t B5000 runs (4b2d6b7; base 210.4 was 1×450t). full45 (183.6 → 184.8 t/m) and inter12 warm were measured at 14b0118.",
            fill=t["text3"],
            size=11.0,
            family=SANS,
        )
    )
    out.append("</svg>")
    return "\n".join(out) + "\n"


def chart_full_trace_narrow(theme: str) -> str:
    t = THEMES[theme]
    W, H = 360, 816
    aria = (
        "Full-length 1,462-turn coding traces and Campaign 7 gains. "
        "nvblink Campaign 7 184.8 turns/min vs M5 Max Splash 41.0 turns/min (4.51x). "
        "Campaign 7 vs pre-C7 master: proxy10 +18.4% raw / +17.8% norm (mean of 2 simultaneous 450t B5000 runs), "
        "full45 max warm TTFT 2.8x lower (19.5s to 7.0s), p99 1.8x lower (9.4s to 5.2s), "
        "agent span p75 -13.5%, p50 -10.8%, full45 ITL -17.3%, warm inter12 ITL -20.6%."
    )
    out = svg_open(W, H, t["bg"], aria, "Full-length 1,462-turn coding-agent traces and Campaign 7 gains")

    out.append(text(16, 28, "Full 1,462-turn traces: 4.5× M5 Max;", fill=t["text1"], size=16.5))
    out.append(text(16, 48, "C7 cuts max warm TTFT 2.8× vs pre-C7", fill=t["text1"], size=16.5))
    out.append(text(16, 68, "45 agents ≤98K ctx · 95% cache · 2s nom.", fill=t["text2"], size=12.5))

    x0, bw = 16.0, 328.0
    xb = lambda v: x0 + (v / 200.0) * bw

    out.append(text(16, 94, "Full-Trace Throughput (1,462 turns)", fill=t["text1"], size=14.0, weight="600"))
    y = 116.0
    for idx, (label, _meta, val, _detail, kind) in enumerate(FULL_TRACE_THROUGHPUT):
        is_acc = kind == "accent"
        short_lbl = "nvblink (C7 · 1× B5000)" if is_acc else "Splash 1.9 * (M5 Max)"
        val_lbl = "184.8 t/m · 7.9 min" if is_acc else "41.0 t/m · 35.6 min (4.51×)"
        out.append(text(16, y, short_lbl, fill=t["accent"] if is_acc else t["text1"], size=13.0, weight="700" if is_acc else "400", style="normal" if is_acc else "italic"))
        out.append(text(W - 16, y, val_lbl, fill=t["accent"] if is_acc else t["text1"], size=12.5, weight="700" if is_acc else "400", anchor="end"))
        by = y + 6.0
        if is_acc:
            out.append(rect(x0, by, val / 200.0 * bw, 11.0, fill=t["accent"]))
        else:
            out.append(rect(x0, by, val / 200.0 * bw, 11.0, fill=t["bar_muted_fill"], stroke=t["bar_muted_stroke"], stroke_width=1.0, dash="3 2"))
        y += 38.0

    draw_range_axis(out, xb, y - 8.0, 41.01, 184.79, [(41.01, "41"), (184.79, "184.8 t/m")], t, tick_size=12.5, clamp_bounds=(16.0, W - 16.0))
    y += 28.0
    out.append(line(16, y - 8, W - 16, y - 8, stroke=t["rule"], width=0.9))

    out.append(text(16, y + 10, "Campaign 7 vs. pre-C7 (○ → ●)", fill=t["text1"], size=14.0, weight="600"))
    py = y + 36.0
    for title, hint, items, vmin, vmax_p, _tw, ticks_n in C7_PANELS:
        out.append(text(16, py, title, fill=t["text1"], size=13.5, weight="600"))
        out.append(text(W - 16, py, hint, fill=t["text3"], size=12.5, family=SANS, anchor="end"))
        ax0, aw = 16.0, 240.0
        xf = lambda v: ax0 + (v - vmin) / (vmax_p - vmin) * aw
        for i, (lbl, v_old, v_new, old_s, new_s, delta_s) in enumerate(items):
            row_y = py + 24.0 + i * 42.0
            out.append(text(16, row_y, f"{lbl}: {old_s} → {new_s}", fill=t["text2"], size=12.5))
            out.append(text(W - 16, row_y, delta_s, fill=t["accent"], size=13.0, weight="700", anchor="end"))
            ly = row_y + 13.0
            xo, xn = xf(v_old), xf(v_new)
            out.append(line(xo, ly, xn, ly, stroke=t["accent"], width=2.2))
            sgn = 1.0 if xn > xo else -1.0
            tip_x = xn - sgn * 4.5
            out.append(
                f'  <polygon points="{tip_x:.1f},{ly:.1f} {tip_x - sgn*6:.1f},{ly - 3.2:.1f} '
                f'{tip_x - sgn*6:.1f},{ly + 3.2:.1f}" fill="{t["accent"]}" />'
            )
            out.append(circle(xo, ly, 3.8, fill=t["dot_open"], stroke=t["bar_gray"], stroke_width=1.6))
            out.append(circle(xn, ly, 4.2, fill=t["accent"]))
        dmin = min(min(a, b) for _, a, b, *_ in items)
        dmax = max(max(a, b) for _, a, b, *_ in items)
        y_ax = py + 24.0 + (len(items) - 1) * 42.0 + 23.0
        draw_range_axis(out, xf, y_ax, dmin, dmax, ticks_n, t, tick_size=12.5, clamp_bounds=(16.0, ax0 + aw))
        py = y_ax + 40.0

    out.append(text(16, H - 14, "proxy10: 2-GPU mean (4b2d6b7); full45: 14b0118.", fill=t["text3"], size=12.5, family=SANS))
    out.append("</svg>")
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------
# Chart 4: Multi-GPU Scaling & Heterogeneous Workstation Topology (Wide & Narrow)
# ---------------------------------------------------------------------------

def chart_multi_gpu_scaling(theme: str) -> str:
    t = THEMES[theme]
    W, H = 860, 506
    aria = (
        "Multi-GPU and heterogeneous workstation scaling on 45-agent x 3-turn saturated coding traces (135 turns). "
        "nvblink 4-GPU Hetero Auto (6896c92, 2x B5000 + Ada 4000 + A4000): 135.0 turns/min median (60.0s, 5.18x; peak 143.8, 56.3s). "
        "nvblink 2x B5000 DP (6896c92): 121.9 turns/min (66.4s, 4.68x). "
        "nvblink 1x B5000 TP1 (Campaign 6): 75.0 median (108.0s, 2.88x; peak 76.3; 5.67x vs 1x muse-inference). "
        "nvblink 4-GPU Dual TP2 (71ce634): 73.3 turns/min (110.6s, 2.81x). "
        "muse-inference 2x B5000 baseline: 26.1 turns/min (310.9s, 1.00x). "
        "nvblink v0 initial port (1f43540): 19.3 turns/min (418.9s, 0.74x). "
        "muse-inference 1x B5000: 13.2 turns/min (612.4s, 0.51x)."
    )
    out = svg_open(W, H, t["bg"], aria, "Multi-GPU heterogeneous workstation scaling")

    out.append(
        text(
            28,
            36,
            "4-GPU Hetero Auto reaches 135 turns/min (5.2× vs. 2× B5000 muse-inference)",
            fill=t["text1"],
            size=19.0,
        )
    )
    out.append(
        text(
            28,
            58,
            "45-agent × 3-turn saturated replay (135 turns, 2K–70K prompts) across 1–4 workstation GPUs (2× B5000 + RTX 4000 Ada + RTX A4000)",
            fill=t["text2"],
            size=12.5,
        )
    )

    bx0, bw = 248.0, 344.0
    vmax = 152.0
    xf = lambda v: bx0 + (v / vmax) * bw

    y0 = 106.0
    row_step = 49.0
    bar_h = 19.0
    y_bot = y0 + (len(MULTI_GPU_CONFIGS) - 1) * row_step + 24

    rx = xf(26.05)
    out.append(line(rx, y0 - 20, rx, y_bot - 4, stroke=t["ref"], width=0.9, dash="3 3"))
    out.append(text(rx + 4, y0 - 13, "2× B5000 baseline (26.1)", fill=t["text3"], size=11.0, family=SANS))

    for idx, (name, gpus, val, pk, wall, ratio, kind, note) in enumerate(MULTI_GPU_CONFIGS):
        yc = y0 + idx * row_step
        is_acc = kind == "accent"
        is_nvb = kind == "nvb"
        is_muted = kind == "muted"

        if kind == "base":
            out.append(line(28, yc - 24, W - 28, yc - 24, stroke=t["rule"], width=0.85))

        out.append(
            text(
                234,
                yc - 1,
                name,
                fill=t["accent"] if is_acc else t["text1"],
                size=13.5,
                weight="700" if (is_acc or is_nvb) else "400",
                style="italic" if is_muted else "normal",
                anchor="end",
            )
        )
        out.append(text(234, yc + 13.5, gpus, fill=t["text3"], size=11.0, family=SANS, anchor="end"))

        bar_w = (val / vmax) * bw
        if is_acc:
            out.append(rect(bx0, yc - bar_h / 2, bar_w, bar_h, fill=t["accent"]))
        elif is_nvb:
            out.append(rect(bx0, yc - bar_h / 2, bar_w, bar_h, fill=t["bar_dark"]))
        elif is_muted:
            out.append(
                rect(
                    bx0,
                    yc - bar_h / 2,
                    bar_w,
                    bar_h,
                    fill=t["bar_muted_fill"],
                    stroke=t["bar_muted_stroke"],
                    stroke_width=1.0,
                    dash="3 2",
                )
            )
        else:
            out.append(rect(bx0, yc - bar_h / 2, bar_w, bar_h, fill=t["bar_gray"]))

        end_x = bx0 + bar_w
        if pk is not None:
            px = xf(pk)
            c = t["accent"] if is_acc else t["bar_dark"]
            out.append(line(end_x, yc, px, yc, stroke=c, width=1.4))
            out.append(circle(px, yc, 2.7, fill=t["dot_open"], stroke=c, stroke_width=1.4))
            end_x = px

        extra = f"({wall} · {ratio}; pk {pk:.1f})" if pk else f"({wall} · {ratio})"
        out.append(
            rich_text(
                end_x + 8,
                yc + 4.5,
                [
                    (
                        f"{val:.1f}",
                        {
                            "fill": t["accent"] if is_acc else t["text1"],
                            "font-size": "13.5",
                            "font-weight": "700" if (is_acc or is_nvb) else "400",
                        },
                    ),
                    (extra, {"fill": t["text2"], "font-size": "11.5", "dx": "6"}),
                ],
                halo=t["bg"],
            )
        )

        if note:
            out.append(
                text(
                    end_x + 8,
                    yc + 18.5,
                    note,
                    fill=t["accent"] if is_acc else t["text2"],
                    size=11.5,
                    style="italic",
                    halo=t["bg"],
                )
            )

    draw_range_axis(
        out,
        xf,
        y_bot,
        13.23,
        143.81,
        [(13.23, "13.2"), (26.05, "26.1"), (50, "50"), (75, "75"), (100, "100"), (125, "125"), (143.81, "143.8")],
        t,
        tick_size=11.0,
        unit_label="turns / min",
        unit_x=xf(143.81),
    )

    out.append(
        text(
            28,
            H - 15,
            "4-GPU Hetero Auto median across 6 cold runs (133.0–143.8 t/m; 18.3K uncached/s, 371.6 out/s, TTFT p50 1.55 s). 0 failures, 100% valid tool calls.",
            fill=t["text3"],
            size=11.0,
            family=SANS,
        )
    )
    out.append("</svg>")
    return "\n".join(out) + "\n"


def chart_multi_gpu_scaling_narrow(theme: str) -> str:
    t = THEMES[theme]
    W, H = 360, 494
    aria = (
        "Multi-GPU scaling on 45-agent x 3-turn saturated replay: "
        "4-GPU Hetero Auto 135.0 turns/min (5.18x, peak 143.8), 2x Blackwell DP 121.9 (4.68x), "
        "1x Blackwell TP1 75.0 (2.88x, peak 76.3), 4-GPU Dual TP2 73.3 (2.81x), "
        "muse-inference 2x B5000 baseline 26.1 (1.00x), nvblink v0 19.3 (0.74x), muse-inference 1x B5000 13.2 (0.51x)."
    )
    out = svg_open(W, H, t["bg"], aria, "Multi-GPU heterogeneous workstation scaling")

    out.append(text(16, 28, "4-GPU Hetero Auto hits 135 t/m", fill=t["text1"], size=16.5))
    out.append(text(16, 48, "(5.2× vs. 2× B5000 muse-inference)", fill=t["text1"], size=16.5))
    out.append(text(16, 68, "45-agent × 3-turn saturated (135 turns)", fill=t["text2"], size=12.5))

    x0, bw = 16.0, 328.0
    vmax = 152.0
    xf = lambda v: x0 + (v / vmax) * bw

    y0 = 98.0
    step = 49.0
    y_bot = y0 + (len(MULTI_GPU_CONFIGS) - 1) * step + 26.0

    rx = xf(26.05)
    out.append(line(rx, y0 - 10, rx, y_bot, stroke=t["ref"], width=0.85, dash="3 3"))

    for idx, (name, _gpus, val, pk, _wall, ratio, kind, _note) in enumerate(MULTI_GPU_CONFIGS):
        y = y0 + idx * step
        is_acc = kind == "accent"
        is_nvb = kind == "nvb"
        is_muted = kind == "muted"

        if kind == "base":
            out.append(line(16, y - 16, W - 16, y - 16, stroke=t["rule"], width=0.85))

        out.append(
            text(
                16,
                y,
                name,
                fill=t["accent"] if is_acc else t["text1"],
                size=13.0,
                weight="700" if (is_acc or is_nvb) else "400",
                style="italic" if is_muted else "normal",
                halo=t["bg"],
            )
        )
        val_txt = f"{val:.1f} ({ratio}; pk {pk:.1f})" if pk else f"{val:.1f} ({ratio})"
        out.append(
            text(
                W - 16,
                y,
                val_txt,
                fill=t["accent"] if is_acc else t["text1"],
                size=12.5,
                weight="700" if (is_acc or is_nvb) else "400",
                anchor="end",
                halo=t["bg"],
            )
        )

        by = y + 7.0
        bh = 11.0
        bar_w = (val / vmax) * bw
        if is_acc:
            out.append(rect(x0, by, bar_w, bh, fill=t["accent"]))
        elif is_nvb:
            out.append(rect(x0, by, bar_w, bh, fill=t["bar_dark"]))
        elif is_muted:
            out.append(rect(x0, by, bar_w, bh, fill=t["bar_muted_fill"], stroke=t["bar_muted_stroke"], stroke_width=1.0, dash="3 2"))
        else:
            out.append(rect(x0, by, bar_w, bh, fill=t["bar_gray"]))

        if pk is not None:
            px = xf(pk)
            c = t["accent"] if is_acc else t["bar_dark"]
            out.append(line(x0 + bar_w, by + bh / 2, px, by + bh / 2, stroke=c, width=1.4))
            out.append(circle(px, by + bh / 2, 2.8, fill=t["dot_open"], stroke=c, stroke_width=1.4))

    draw_range_axis(
        out,
        xf,
        y_bot,
        13.23,
        143.81,
        [(13.23, "13.2"), (26.05, "26.1"), (75.0, "75"), (143.81, "143.8 t/m")],
        t,
        tick_size=12.5,
        clamp_bounds=(16.0, W - 16.0),
    )
    out.append(text(16, H - 14, "Dashed line = 2× B5000 muse-inference (26.1).", fill=t["text3"], size=12.5, family=SANS))
    out.append("</svg>")
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------
# Chart 5: Ada + Ampere TP=2 Comparison (nvblink vs QEngine, Wide & Narrow)
# ---------------------------------------------------------------------------

def chart_ada_ampere_qengine(theme: str) -> str:
    t = THEMES[theme]
    W, H = 860, 592
    aria = (
        "Ada 20 GB plus A4000 16 GB TP=2 engine comparison on Muse 1.5 Glimmer 30B INT4 with DFlash-2. "
        "45-agent saturated turns/min: nvblink INT4/INT8 18.43 (+5.4% vs FP16, 1.15x QEngine), "
        "nvblink FP16 17.49, QEngine v2.7.3 16.04. "
        "12-agent interactive turns/min: nvblink INT4/INT8 17.74 (+4.4% vs FP16, 1.17x QEngine, 1.38x QEngine 16-bit), "
        "nvblink FP16 17.00, QEngine v2.7.3 15.19, QEngine --kv-bits 16 12.83. "
        "45-agent warm TTFT p50 to p90: nvblink INT4/INT8 5.48s to 13.5s, nvblink FP16 5.58s to 18.4s, QEngine 4.62s to 11.2s. "
        "12-agent warm TTFT p50 to p90: nvblink INT4/INT8 3.79s to 5.45s (2.9x lower p90), nvblink FP16 4.03s to 5.73s, QEngine 5.61s to 15.8s. "
        "GPU KV capacity and peak VRAM: nvblink INT4/INT8 3.15M tokens in 32.3 GiB (1.77x QEngine), "
        "nvblink FP16 1.06M tokens in 34.3 GiB, QEngine 1.78M tokens in 34.7 GiB."
    )
    out = svg_open(W, H, t["bg"], aria, "Ada + Ampere TP=2 engine comparison: nvblink vs QEngine")

    out.append(
        text(
            28,
            36,
            "Ada + A4000 TP=2: nvblink leads QEngine 1.15×–1.17× with 1.8× GPU KV capacity",
            fill=t["text1"],
            size=19.0,
        )
    )
    out.append(
        text(
            28,
            58,
            "Muse-Glimmer-30B-INT4 + DFlash-2 · Ada 20 GB + A4000 16 GB (p2p=no; 0 failures, 100% non-truncated tools valid)",
            fill=t["text2"],
            size=12.5,
        )
    )

    # Top band: throughput small multiples (shared 0..20 turns/min scale)
    max_tpm = 20.0
    p1_x0, p1_w = 200.0, 204.0
    p2_x0, p2_w = 532.0, 204.0
    tpm_scale = p1_w / max_tpm
    x1 = lambda v: p1_x0 + v * tpm_scale
    x2 = lambda v: p2_x0 + v * tpm_scale

    y_head = 90.0
    out.append(
        rich_text(
            p1_x0,
            y_head,
            [
                ("45-Agent Saturated", {"fill": t["text1"], "font-size": "14", "font-weight": "600"}),
                ("(135 turns, 100 ms nom.)", {"fill": t["text2"], "font-size": "12", "font-style": "italic", "dx": "7"}),
            ],
        )
    )
    out.append(
        rich_text(
            p2_x0,
            y_head,
            [
                ("12-Agent Interactive", {"fill": t["text1"], "font-size": "14", "font-weight": "600"}),
                ("(36 turns, 2 s nom.)", {"fill": t["text2"], "font-size": "12", "font-style": "italic", "dx": "7"}),
            ],
        )
    )

    y0 = 118.0
    row_step = 40.0
    bar_h = 17.0

    for idx, (name, meta, sat, sat_note, inter, inter_note, kind) in enumerate(ADA_AMPERE_ENGINES):
        yc = y0 + idx * row_step
        is_acc = kind == "accent"
        is_nvb = kind == "nvb"
        is_muted = kind == "muted"

        out.append(
            text(
                186,
                yc - 1,
                name,
                fill=t["accent"] if is_acc else t["text1"],
                size=13.5,
                weight="700" if (is_acc or is_nvb) else "400",
                style="italic" if is_muted else "normal",
                anchor="end",
            )
        )
        out.append(text(186, yc + 13.0, meta, fill=t["text3"], size=11.0, family=SANS, anchor="end"))

        def draw_bar(x0: float, val: float | None, note: str | None) -> None:
            if val is None:
                out.append(text(x0 + 4, yc + 4.5, "—  not measured", fill=t["text3"], size=12.0, style="italic"))
                return
            bw = val * tpm_scale
            if is_acc:
                out.append(rect(x0, yc - bar_h / 2, bw, bar_h, fill=t["accent"]))
                spans = [(f"{val:.1f}", {"fill": t["accent"], "font-size": "13.5", "font-weight": "700"})]
                if note:
                    spans.append((f"({note})", {"fill": t["text2"], "font-size": "11.5", "font-style": "italic", "dx": "6"}))
                out.append(rich_text(x0 + bw + 7, yc + 4.5, spans))
            elif is_nvb:
                out.append(rect(x0, yc - bar_h / 2, bw, bar_h, fill=t["bar_dark"]))
                spans = [(f"{val:.1f}", {"fill": t["text1"], "font-size": "13", "font-weight": "600"})]
                if note:
                    spans.append((f"({note})", {"fill": t["text3"], "font-size": "11.5", "dx": "5"}))
                out.append(rich_text(x0 + bw + 7, yc + 4.5, spans))
            elif is_muted:
                out.append(
                    rect(
                        x0,
                        yc - bar_h / 2,
                        bw,
                        bar_h,
                        fill=t["bar_muted_fill"],
                        stroke=t["bar_muted_stroke"],
                        stroke_width=1.0,
                        dash="3 2",
                    )
                )
                spans = [(f"{val:.1f}", {"fill": t["text1"], "font-size": "13"})]
                if note:
                    spans.append((f"({note})", {"fill": t["text3"], "font-size": "11.5", "dx": "5"}))
                out.append(rich_text(x0 + bw + 7, yc + 4.5, spans))
            else:
                out.append(rect(x0, yc - bar_h / 2, bw, bar_h, fill=t["bar_gray"]))
                spans = [(f"{val:.1f}", {"fill": t["text1"], "font-size": "13"})]
                if note:
                    spans.append((f"({note})", {"fill": t["text3"], "font-size": "11.5", "dx": "5"}))
                out.append(rich_text(x0 + bw + 7, yc + 4.5, spans))

        draw_bar(p1_x0, sat, sat_note)
        draw_bar(p2_x0, inter, inter_note)

    y_ax1 = y0 + (len(ADA_AMPERE_ENGINES) - 1) * row_step + 22.0
    draw_range_axis(
        out,
        x1,
        y_ax1,
        0.0,
        18.43,
        [(0.0, "0"), (10.0, "10"), (18.43, "18.4")],
        t,
        tick_size=11.0,
        unit_label="turns / min (shared scale)",
        unit_x=x1(18.43),
    )
    draw_range_axis(
        out,
        x2,
        y_ax1,
        0.0,
        17.74,
        [(0.0, "0"), (10.0, "10"), (17.74, "17.7")],
        t,
        tick_size=11.0,
        unit_label="turns / min (shared scale)",
        unit_x=x2(17.74),
    )

    out.append(line(28, 306, W - 28, 306, stroke=t["rule"], width=1.0))

    # Bottom band: Warm TTFT (shared 0..20s linear scale) + GPU KV Capacity
    t1_x0, t1_w = 200.0, 178.0
    t2_x0, t2_w = 420.0, 178.0
    k3_x0, k3_w = 640.0, 134.0
    xt1 = lambda v: t1_x0 + (v / 20.0) * t1_w
    xt2 = lambda v: t2_x0 + (v / 20.0) * t2_w
    xk3 = lambda v: k3_x0 + (v / 3.5) * k3_w

    yb_head = 330.0
    out.append(text(t1_x0, yb_head, "45-Agent Warm TTFT", fill=t["text1"], size=13.5, weight="600"))
    out.append(text(t2_x0, yb_head, "12-Agent Warm TTFT", fill=t["text1"], size=13.5, weight="600"))
    out.append(text(k3_x0, yb_head, "GPU KV Capacity", fill=t["text1"], size=13.5, weight="600"))
    out.append(text(t1_x0, yb_head + 15.0, "● p50   ○ p90  (linear s)", fill=t["text3"], size=11.0, family=SANS))
    out.append(text(t2_x0, yb_head + 15.0, "● p50   ○ p90  (same scale)", fill=t["text3"], size=11.0, family=SANS))
    out.append(text(k3_x0, yb_head + 15.0, "M tokens (45-agent VRAM)", fill=t["text3"], size=11.0, family=SANS))

    yb0 = 398.0
    b_step = 48.0
    yb_bot = yb0 + (len(ADA_AMPERE_TRADEOFFS) - 1) * b_step + 28.0

    for xfn in (xt1, xt2):
        rx = xfn(10.0)
        out.append(line(rx, yb0 - 34, rx, yb_bot - 4, stroke=t["ref"], width=0.85, dash="3 3"))
        out.append(text(rx + 4, yb0 - 26, "10 s", fill=t["text3"], size=11.0, family=SANS))

    for idx, (name, sub, s50, s90, i50, i90, kv_m, vram, kind) in enumerate(ADA_AMPERE_TRADEOFFS):
        yc = yb0 + idx * b_step
        is_acc = kind == "accent"
        is_nvb = kind == "nvb"
        col = t["accent"] if is_acc else (t["bar_dark"] if is_nvb else t["bar_gray"])
        txt_col = t["accent"] if is_acc else t["text1"]

        out.append(
            text(
                186,
                yc - 1,
                name,
                fill=txt_col,
                size=13.5,
                weight="700" if (is_acc or is_nvb) else "400",
                anchor="end",
            )
        )
        out.append(text(186, yc + 13.0, sub, fill=t["text3"], size=11.0, family=SANS, anchor="end"))

        def draw_db(xfn, x_min_panel: float, v50: float, v90: float, note_below: str | None = None) -> None:
            xa, xb = xfn(v50), xfn(v90)
            out.append(line(xa, yc, xb, yc, stroke=col, width=2.4 if is_acc else 1.8))
            out.append(circle(xa, yc, 4.2 if is_acc else 3.6, fill=col))
            out.append(circle(xb, yc, 4.2 if is_acc else 3.6, fill=t["dot_open"], stroke=col, stroke_width=1.8))
            cx = max(x_min_panel + 36.0, (xa + xb) / 2)
            out.append(
                text(
                    cx,
                    yc - 9.5,
                    f"{v50:.1f}–{v90:.1f}s",
                    fill=txt_col if is_acc else t["text2"],
                    size=12.0,
                    weight="600" if is_acc else "400",
                    anchor="middle",
                    halo=t["bg"],
                )
            )
            if note_below:
                out.append(
                    text(
                        cx,
                        yc + 16.5,
                        note_below,
                        fill=t["accent"] if is_acc else t["text2"],
                        size=11.0,
                        style="italic",
                        anchor="middle",
                        halo=t["bg"],
                    )
                )

        draw_db(xt1, t1_x0, s50, s90, note_below="lowest sat. p90" if kind == "peer" else None)
        draw_db(xt2, t2_x0, i50, i90, note_below="2.9× lower p90" if is_acc else None)

        xk = xk3(kv_m)
        out.append(line(k3_x0, yc, xk, yc, stroke=col, width=2.4 if is_acc else 1.8))
        out.append(circle(xk, yc, 4.2 if is_acc else 3.6, fill=col))
        out.append(
            text(
                xk + 7,
                yc + 4.5,
                f"{kv_m:.2f}M",
                fill=txt_col,
                size=12.5,
                weight="700" if is_acc else "400",
            )
        )
        if is_acc:
            out.append(
                text(
                    k3_x0 + 4,
                    yc + 16.5,
                    "1.77× QEngine · −2.4 GiB",
                    fill=t["accent"],
                    size=11.0,
                    style="italic",
                )
            )

    draw_range_axis(out, xt1, yb_bot, 4.62, 18.4, [(4.62, "4.6s"), (10.0, "10s"), (18.4, "18.4s")], t, tick_size=11.0)
    draw_range_axis(out, xt2, yb_bot, 3.79, 15.8, [(3.79, "3.8s"), (10.0, "10s"), (15.8, "15.8s")], t, tick_size=11.0)
    draw_range_axis(out, xk3, yb_bot, 1.06, 3.15, [(1.06, "1.1M"), (2.0, "2.0M"), (3.15, "3.15M")], t, tick_size=11.0)

    out.append(
        text(
            28,
            H - 32,
            "ITL p50 (sat45 / inter12): QEngine 46.7 / 23.4 ms · nvblink INT4/INT8 190.7 / 70.0 ms. 29K SSE: nvblink 10.95s vs QEngine 12.58s.",
            fill=t["text3"],
            size=11.0,
            family=SANS,
        )
    )
    out.append(
        text(
            28,
            H - 15,
            "Parentheticals on QEngine show nvblink (INT4/INT8) speedup; QEngine tuned to fastest config (v2.7.3, --kv-bits 8 --max-seqs 16).",
            fill=t["text3"],
            size=11.0,
            family=SANS,
        )
    )
    out.append("</svg>")
    return "\n".join(out) + "\n"


def chart_ada_ampere_qengine_narrow(theme: str) -> str:
    t = THEMES[theme]
    W, H = 360, 994
    aria = (
        "Ada 20 GB plus A4000 16 GB TP=2 engine comparison: nvblink vs QEngine v2.7.3. "
        "45-agent saturated turns/min: nvblink INT4/INT8 18.4, nvblink FP16 17.5, QEngine 16.0 (nvblink 1.15x). "
        "12-agent interactive turns/min: nvblink INT4/INT8 17.7, nvblink FP16 17.0, QEngine 15.2 (1.17x), QEngine 16-bit 12.8 (1.38x). "
        "Warm TTFT p50 to p90: saturated nvblink 5.5 to 13.5s vs QEngine 4.6 to 11.2s; interactive nvblink 3.8 to 5.5s vs QEngine 5.6 to 15.8s. "
        "GPU KV capacity and peak VRAM: nvblink INT4/INT8 3.15M tokens (32.3 GiB), nvblink FP16 1.06M (34.3 GiB), QEngine 1.78M (34.7 GiB)."
    )
    out = svg_open(W, H, t["bg"], aria, "Ada + Ampere TP=2 engine comparison: nvblink vs QEngine")

    out.append(text(16, 28, "Ada + A4000 TP=2: nvblink leads", fill=t["text1"], size=16.5))
    out.append(text(16, 48, "QEngine 1.15×–1.17×, 1.8× KV cap.", fill=t["text1"], size=16.5))
    out.append(text(16, 68, "Muse-Glimmer-30B-INT4 · Ada 20G + A4000 16G", fill=t["text2"], size=12.5))

    x0, bw = 16.0, 328.0
    xtpm = lambda v: x0 + (v / 20.0) * bw
    xttft = lambda v: x0 + (v / 20.0) * bw
    xkv = lambda v: x0 + (v / 3.5) * bw

    def draw_tpm_panel(y_start: float, title: str, col_idx: int, max_v: float, max_lbl: str) -> float:
        out.append(text(16, y_start, title, fill=t["text1"], size=14.0, weight="600"))
        y = y_start + 22.0
        for name, _meta, sat, sat_note, inter, inter_note, kind in ADA_AMPERE_ENGINES:
            val = sat if col_idx == 0 else inter
            note = sat_note if col_idx == 0 else inter_note
            is_acc = kind == "accent"
            is_nvb = kind == "nvb"
            is_muted = kind == "muted"
            out.append(
                text(
                    16,
                    y,
                    name,
                    fill=t["accent"] if is_acc else t["text1"],
                    size=13.0,
                    weight="700" if (is_acc or is_nvb) else "400",
                    style="italic" if is_muted else "normal",
                )
            )
            if val is None:
                out.append(text(W - 16, y, "not measured", fill=t["text3"], size=12.5, style="italic", anchor="end"))
                y += 28.0
                continue
            out.append(
                text(
                    W - 16,
                    y,
                    f"{val:.1f}  ({note})" if note else f"{val:.1f}",
                    fill=t["accent"] if is_acc else t["text1"],
                    size=12.5,
                    weight="700" if (is_acc or is_nvb) else "400",
                    anchor="end",
                )
            )
            by = y + 6.0
            bar_w = (val / 20.0) * bw
            if is_acc:
                out.append(rect(x0, by, bar_w, 10.0, fill=t["accent"]))
            elif is_nvb:
                out.append(rect(x0, by, bar_w, 10.0, fill=t["bar_dark"]))
            elif is_muted:
                out.append(rect(x0, by, bar_w, 10.0, fill=t["bar_muted_fill"], stroke=t["bar_muted_stroke"], stroke_width=1.0, dash="3 2"))
            else:
                out.append(rect(x0, by, bar_w, 10.0, fill=t["bar_gray"]))
            y += 36.0
        draw_range_axis(
            out,
            xtpm,
            y - 10.0,
            0.0,
            max_v,
            [(0.0, "0"), (10.0, "10"), (max_v, max_lbl)],
            t,
            tick_size=12.5,
            clamp_bounds=(16.0, W - 16.0),
        )
        return y + 26.0

    y_next = draw_tpm_panel(94.0, "45-Agent Saturated (135t, 100 ms nom.)", 0, 18.43, "18.4 t/m")
    out.append(line(16, y_next - 10, W - 16, y_next - 10, stroke=t["rule"], width=0.9))
    y_next = draw_tpm_panel(y_next + 10.0, "12-Agent Interactive (36t, 2 s nom.)", 1, 17.74, "17.7 t/m")
    out.append(line(16, y_next - 10, W - 16, y_next - 10, stroke=t["rule"], width=0.9))

    def draw_ttft_panel(y_start: float, title: str, sat: bool) -> float:
        out.append(text(16, y_start, title, fill=t["text1"], size=14.0, weight="600"))
        y_top = y_start + 14.0
        y = y_start + 26.0
        y_end = y + (len(ADA_AMPERE_TRADEOFFS) - 1) * 36.0 + 23.0
        rx = xttft(10.0)
        out.append(line(rx, y_top, rx, y_end, stroke=t["ref"], width=0.85, dash="3 3"))
        out.append(text(rx + 4, y_top + 9, "10s", fill=t["text3"], size=12.5, family=SANS))
        for name, _sub, s50, s90, i50, i90, _kv, _vr, kind in ADA_AMPERE_TRADEOFFS:
            v50, v90 = (s50, s90) if sat else (i50, i90)
            is_acc = kind == "accent"
            is_nvb = kind == "nvb"
            col = t["accent"] if is_acc else (t["bar_dark"] if is_nvb else t["bar_gray"])
            txt_col = t["accent"] if is_acc else t["text1"]
            out.append(text(16, y, name, fill=txt_col, size=13.0, weight="700" if (is_acc or is_nvb) else "400"))
            out.append(
                text(
                    W - 16,
                    y,
                    f"{v50:.1f}–{v90:.1f}s",
                    fill=txt_col if is_acc else t["text2"],
                    size=12.5,
                    weight="700" if is_acc else "400",
                    anchor="end",
                    halo=t["bg"],
                )
            )
            ly = y + 11.0
            xa, xb = xttft(v50), xttft(v90)
            out.append(line(xa, ly, xb, ly, stroke=col, width=2.4 if is_acc else 1.8))
            out.append(circle(xa, ly, 4.0 if is_acc else 3.5, fill=col))
            out.append(circle(xb, ly, 4.0 if is_acc else 3.5, fill=t["dot_open"], stroke=col, stroke_width=1.8))
            y += 36.0
        if sat:
            draw_range_axis(out, xttft, y_end, 4.62, 18.4, [(4.62, "4.6s"), (10.0, "10s"), (18.4, "18.4s")], t, tick_size=12.5, clamp_bounds=(16.0, W - 16.0))
        else:
            draw_range_axis(out, xttft, y_end, 3.79, 15.8, [(3.79, "3.8s"), (10.0, "10s"), (15.8, "15.8s")], t, tick_size=12.5, clamp_bounds=(16.0, W - 16.0))
        return y_end + 32.0

    y_next = draw_ttft_panel(y_next + 10.0, "45-Agent Warm TTFT (● p50 – ○ p90)", True)
    out.append(line(16, y_next - 10, W - 16, y_next - 10, stroke=t["rule"], width=0.9))
    y_next = draw_ttft_panel(y_next + 10.0, "12-Agent Warm TTFT (same 0–20s scale)", False)
    out.append(line(16, y_next - 10, W - 16, y_next - 10, stroke=t["rule"], width=0.9))

    out.append(text(16, y_next + 10.0, "GPU KV Capacity & Peak VRAM", fill=t["text1"], size=14.0, weight="600"))
    y = y_next + 34.0
    for name, _sub, _s50, _s90, _i50, _i90, kv_m, vram, kind in ADA_AMPERE_TRADEOFFS:
        is_acc = kind == "accent"
        is_nvb = kind == "nvb"
        col = t["accent"] if is_acc else (t["bar_dark"] if is_nvb else t["bar_gray"])
        txt_col = t["accent"] if is_acc else t["text1"]
        out.append(text(16, y, name, fill=txt_col, size=13.0, weight="700" if (is_acc or is_nvb) else "400"))
        out.append(text(W - 16, y, f"{kv_m:.2f}M · {vram:.1f} GiB", fill=txt_col, size=12.5, weight="700" if is_acc else "400", anchor="end"))
        ly = y + 10.0
        xk = xkv(kv_m)
        out.append(line(x0, ly, xk, ly, stroke=col, width=2.4 if is_acc else 1.8))
        out.append(circle(xk, ly, 4.0 if is_acc else 3.5, fill=col))
        y += 34.0

    draw_range_axis(out, xkv, y - 8.0, 1.06, 3.15, [(1.06, "1.1M"), (2.0, "2.0M"), (3.15, "3.15M tok")], t, tick_size=12.5, clamp_bounds=(16.0, W - 16.0))
    out.append(text(16, H - 14, "ITL p50 (inter): QEngine 23 ms vs nvblink 70 ms.", fill=t["text3"], size=12.5, family=SANS))
    out.append("</svg>")
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------
# Quality Guards: WCAG Contrast + Font-Size Floors
# ---------------------------------------------------------------------------

def _rel_luminance(hex_color: str) -> float:
    h = hex_color.lstrip("#")
    vals = []
    for i in (0, 2, 4):
        c = int(h[i : i + 2], 16) / 255.0
        vals.append(c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4)
    return 0.2126 * vals[0] + 0.7152 * vals[1] + 0.0722 * vals[2]


def _contrast(c1: str, c2: str) -> float:
    l1, l2 = _rel_luminance(c1), _rel_luminance(c2)
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


def validate_themes() -> None:
    for name, th in THEMES.items():
        bg = th["bg"]
        for k in ("text1", "text2", "text3", "accent"):
            r = _contrast(th[k], bg)
            assert r >= 4.5, f"{name}.{k} ({th[k]}) contrast {r:.2f} < 4.5 against {bg}"
        for k in ("axis", "ref", "bar_gray", "bar_dark", "bar_muted_stroke"):
            r = _contrast(th[k], bg)
            assert r >= 3.0, f"{name}.{k} ({th[k]}) contrast {r:.2f} < 3.0 against {bg}"


def validate_svg_fonts(svg_text: str, min_px: float, label: str) -> None:
    sizes = [float(m) for m in re.findall(r'font-size="([0-9.]+)"', svg_text)]
    assert sizes, f"{label}: no font-size attributes found"
    lo = min(sizes)
    assert lo >= min_px, f"{label}: min font-size {lo} < floor {min_px}"


def main() -> None:
    validate_themes()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    builders = {
        "single-gpu-engines": (chart_single_gpu_engines, chart_single_gpu_engines_narrow),
        "latency-footprint": (chart_latency_footprint, chart_latency_footprint_narrow),
        "full-trace-1462": (chart_full_trace, chart_full_trace_narrow),
        "multi-gpu-scaling": (chart_multi_gpu_scaling, chart_multi_gpu_scaling_narrow),
        "ada-ampere-qengine": (chart_ada_ampere_qengine, chart_ada_ampere_qengine_narrow),
    }
    for name, (wide_fn, narrow_fn) in builders.items():
        for theme in ("light", "dark"):
            wide_svg = wide_fn(theme)
            validate_svg_fonts(wide_svg, 11.0, f"{name}-{theme}")
            pw = OUT_DIR / f"{name}-{theme}.svg"
            pw.write_text(wide_svg, encoding="utf-8")

            narrow_svg = narrow_fn(theme)
            validate_svg_fonts(narrow_svg, 12.5, f"{name}-narrow-{theme}")
            pn = OUT_DIR / f"{name}-narrow-{theme}.svg"
            pn.write_text(narrow_svg, encoding="utf-8")

            print(f"wrote {pw.name} ({pw.stat().st_size} B) + {pn.name} ({pn.stat().st_size} B)")


if __name__ == "__main__":
    main()
