#!/usr/bin/env python3
"""Generate Tufte-styled light and dark SVG benchmark charts for nvblink README.

Design adheres to Edward Tufte's principles:
- High data-ink ratio: no top/right spines, no gridlines, no legends, no 3D/shadows.
- Gray first, vermilion/coral accent strictly for nvblink highlight.
- Off-white (#fffff8) light mode and warm charcoal (#151515) dark mode.
- Serif typography for titles, labels, and annotations; sans-serif only for small axis ticks.
- Range-frame axes spanning exact [min, max] data intervals.
- Small multiples sharing identical scales across comparison panels.
"""

from __future__ import annotations

import math
from html import escape
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent

SERIF = "'ET Book', 'Palatino Linotype', Palatino, 'Book Antiqua', Georgia, 'Liberation Serif', serif"
SANS = "system-ui, -apple-system, 'Segoe UI', 'Liberation Sans', sans-serif"

THEMES = {
    "light": {
        "bg": "#fffff8",
        "text1": "#111111",
        "text2": "#555555",
        "text3": "#6e6e6e",
        "axis": "#bdbdb5",
        "rule": "#e2e1d8",
        "ref": "#a8a79e",
        "bar_gray": "#8c8c86",
        "bar_dark": "#4d4d49",
        "bar_muted_fill": "#ecebe2",
        "bar_muted_stroke": "#8a8a82",
        "accent": "#c92a2a",
        "dot_open": "#fffff8",
    },
    "dark": {
        "bg": "#151515",
        "text1": "#e2e1d8",
        "text2": "#a3a29a",
        "text3": "#888780",
        "axis": "#4c4c47",
        "rule": "#2a2a27",
        "ref": "#5c5c56",
        "bar_gray": "#787872",
        "bar_dark": "#b4b3aa",
        "bar_muted_fill": "#262623",
        "bar_muted_stroke": "#85857e",
        "accent": "#fc8d62",
        "dot_open": "#151515",
    },
}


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
    width: float = 0.75,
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
    stroke_width: float = 0.8,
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
    unit_label: str | None = None,
    unit_x: float | None = None,
) -> None:
    out.append(line(x_fn(vmin), y, x_fn(vmax), y, stroke=t["axis"], width=0.85))
    for tv, lbl in ticks:
        tx = x_fn(tv)
        out.append(line(tx, y, tx, y + 4.0, stroke=t["axis"], width=0.8))
        out.append(text(tx, y + 15.5, lbl, fill=t["text3"], size=10.5, family=SANS, anchor="middle"))
    if unit_label:
        ux = unit_x if unit_x is not None else x_fn(vmax)
        out.append(text(ux, y + 29.0, unit_label, fill=t["text3"], size=10.5, family=SANS, anchor="end"))


# ---------------------------------------------------------------------------
# Chart 1: Single-GPU Engine Comparison (Paired Small Multiples, Shared Scale)
# ---------------------------------------------------------------------------
def chart_single_gpu_engines(theme: str) -> str:
    t = THEMES[theme]
    W, H = 860, 478
    aria = (
        "Single-GPU engine comparison on Muse 1.5 Glimmer 30B with DFlash-2. "
        "On 45-agent saturated replay (turns/min): nvblink 75.0 median (76.3 peak), "
        "Infernix 49.3, Basalt 45.8, kaiLLM 23.7, muse-inference 13.2, Apple M5 Max Splash 11.2. "
        "On 12-agent interactive replay: nvblink 63.1 (64.7 peak), Infernix 48.3, Basalt 41.4, "
        "kaiLLM 23.0, Apple M5 Max Splash 11.0."
    )
    out = svg_open(W, H, t["bg"], aria, "Single-GPU engine throughput comparison")

    out.append(text(28, 36, "nvblink leads every engine by 1.3× to 6.7× on a single Blackwell GPU", fill=t["text1"], size=19))
    out.append(
        text(
            28,
            57,
            "Concurrent coding-agent replay in turns/min (1× RTX PRO 5000 48 GB; Splash on Apple M5 Max reference; 0 failures, 100% valid tools)",
            fill=t["text2"],
            size=12.5,
        )
    )

    engines = [
        ("nvblink", "NVFP4 · FP8 KV · B=32", 74.97, 76.28, "76.3 peak", 63.12, 64.65, "64.7 peak", "accent"),
        ("Infernix", "NVFP4 · FP16 KV · c=8", 49.27, None, "1.5×", 48.28, None, "1.3×", "peer"),
        ("Basalt v0.12", "NVFP4 · FP8 KV · r=16", 45.79, None, "1.6×", 41.44, None, "1.5×", "peer"),
        ("kaiLLM 0.1", "Q3_K_S W4A8 · FP8 KV", 23.69, None, "3.2×", 23.04, None, "2.7×", "peer"),
        ("muse-inference", "NVFP4 .pte · c=4", 13.23, None, "5.7×", None, None, None, "peer"),
        ("Splash 1.9 *", "Apple M5 Max · Q4_K", 11.18, None, "6.7×", 10.98, None, "5.8×", "apple"),
    ]

    max_val = 80.0
    p1_x0, p1_w = 196.0, 210.0
    p2_x0, p2_w = 538.0, 210.0
    scale = p1_w / max_val
    x1 = lambda v: p1_x0 + v * scale
    x2 = lambda v: p2_x0 + v * scale

    y_head = 93.0
    out.append(
        rich_text(
            p1_x0,
            y_head,
            [
                ("45-Agent Saturated", {"fill": t["text1"], "font-size": "14", "font-weight": "600"}),
                ("(135 turns, 100 ms think)", {"fill": t["text2"], "font-size": "12", "font-style": "italic", "dx": "7"}),
            ],
        )
    )
    out.append(
        rich_text(
            p2_x0,
            y_head,
            [
                ("12-Agent Interactive", {"fill": t["text1"], "font-size": "14", "font-weight": "600"}),
                ("(36 turns, 2 s think)", {"fill": t["text2"], "font-size": "12", "font-style": "italic", "dx": "7"}),
            ],
        )
    )

    y0 = 123.0
    row_step = 47.0
    bar_h = 18.0

    for idx, (name, meta, sat, sat_pk, sat_note, inter, inter_pk, inter_note, kind) in enumerate(engines):
        yc = y0 + idx * row_step
        is_acc = kind == "accent"
        is_apple = kind == "apple"

        if is_apple:
            out.append(line(28, yc - 24, W - 28, yc - 24, stroke=t["rule"], width=0.8, dash="3 3"))

        out.append(
            text(
                182,
                yc - 1,
                name,
                fill=t["accent"] if is_acc else t["text1"],
                size=13.5,
                weight="700" if is_acc else "400",
                style="italic" if is_apple else "normal",
                anchor="end",
            )
        )
        out.append(text(182, yc + 13, meta, fill=t["text3"], size=10.5, family=SANS, anchor="end"))

        def draw_bar(x_fn, x0, val, pk, note):
            if val is None:
                out.append(text(x0 + 4, yc + 4, "—  not measured", fill=t["text3"], size=11.5, style="italic"))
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
                    spans.append((f"({note})", {"fill": t["text2"], "font-size": "11.5", "font-style": "italic", "dx": "6"}))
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

    y_axis = y0 + (len(engines) - 1) * row_step + 26
    draw_range_axis(
        out,
        x1,
        y_axis,
        11.18,
        76.28,
        [(11.18, "11.2"), (25, "25"), (50, "50"), (76.28, "76.3")],
        t,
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
        unit_label="turns / min (shared scale)",
        unit_x=x2(64.65),
    )

    out.append(
        text(
            28,
            H - 31,
            "* Reference on Apple Mac Studio M5 Max (40-core GPU, 48 GB unified memory, INT8 KV). Parentheticals show nvblink speedup over each peer.",
            fill=t["text3"],
            size=10.5,
            family=SANS,
        )
    )
    out.append(
        text(
            28,
            H - 15,
            "Benchmarks: bench/bench_agents_89.py (T=1.0, top_p=0.95, top_k=64, max 256 tok). Open circles mark cold-server peak; warm C7 interactive reaches 71.2 turns/min.",
            fill=t["text3"],
            size=10.5,
            family=SANS,
        )
    )
    out.append("</svg>")
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------
# Chart 2: Latency & Memory Tradeoffs (Small Multiples: Shared-Log TTFT + Mem)
# ---------------------------------------------------------------------------
def chart_latency_footprint(theme: str) -> str:
    t = THEMES[theme]
    W, H = 860, 480
    aria = (
        "Latency and memory tradeoffs across single-device engines. "
        "45-agent warm Turn-1+ TTFT p50 to p90: nvblink 1.37s to 4.63s (Campaign 7: 3.32s p90), "
        "Basalt 0.86s to 2.27s, Splash M5 Max 2.90s to 14.6s, Infernix 18.6s to 97.8s, kaiLLM 26.0s to 131.1s. "
        "12-agent interactive warm TTFT p50 to p90: nvblink 0.62s to 3.24s (3.68s max), Basalt 0.64s to 1.29s, "
        "Splash 1.31s to 3.70s, kaiLLM 2.61s to 8.74s, Infernix 1.03s to 18.4s. "
        "Peak memory: Basalt 25.2 GiB, Splash 31.7 GiB, nvblink 35.9 GiB, kaiLLM 46.1 GiB, Infernix 47.0 GiB."
    )
    out = svg_open(W, H, t["bg"], aria, "Warm TTFT tail latency and memory footprint across engines")

    out.append(text(28, 36, "nvblink keeps returning-agent p90 TTFT under 5 seconds at 45-agent saturation", fill=t["text1"], size=19))
    out.append(
        text(
            28,
            57,
            "Warm Turn-1+ TTFT range (● p50 to ○ p90, shared log scale; lower is better) alongside peak memory footprint",
            fill=t["text2"],
            size=12.5,
        )
    )

    rows = [
        ("nvblink", "B5000 · C6 / C7", 1.37, 4.63, 0.62, 3.24, 35.9, "accent"),
        ("Infernix", "B5000 · c=8", 18.6, 97.8, 1.03, 18.4, 47.0, "peer"),
        ("Basalt v0.12", "B5000 · r=16", 0.86, 2.27, 0.64, 1.29, 25.2, "peer"),
        ("kaiLLM 0.1", "B5000 · c=16", 26.0, 131.1, 2.61, 8.74, 46.1, "peer"),
        ("Splash 1.9 *", "M5 Max · 48 GB", 2.90, 14.6, 1.31, 3.70, 31.7, "apple"),
    ]

    lo_log, hi_log = math.log10(0.45), math.log10(200.0)
    p1_x0, p1_w = 166.0, 216.0
    p2_x0, p2_w = 424.0, 216.0
    p3_x0, p3_w = 682.0, 148.0

    def x_log(x0: float, w: float, v: float) -> float:
        return x0 + (math.log10(v) - lo_log) / (hi_log - lo_log) * w

    x1 = lambda v: x_log(p1_x0, p1_w, v)
    x2 = lambda v: x_log(p2_x0, p2_w, v)
    x3 = lambda v: p3_x0 + (v / 50.0) * p3_w

    y_head = 91.0
    out.append(text(p1_x0, y_head, "45-Agent Warm TTFT", fill=t["text1"], size=13.5, weight="600"))
    out.append(text(p2_x0, y_head, "12-Agent Warm TTFT", fill=t["text1"], size=13.5, weight="600"))
    out.append(text(p3_x0, y_head, "Peak Memory", fill=t["text1"], size=13.5, weight="600"))
    out.append(text(p1_x0, y_head + 15, "● p50   ○ p90  (log s)", fill=t["text3"], size=10.5, family=SANS))
    out.append(text(p2_x0, y_head + 15, "● p50   ○ p90  (same log scale)", fill=t["text3"], size=10.5, family=SANS))
    out.append(text(p3_x0, y_head + 15, "GiB (45-agent saturated)", fill=t["text3"], size=10.5, family=SANS))

    y0 = 152.0
    row_step = 52.0
    y_bot = y0 + (len(rows) - 1) * row_step + 24

    # Reference lines: 5s threshold on TTFT panels, 48 GiB card limit on memory panel
    for xfn in (x1, x2):
        rx = xfn(5.0)
        out.append(line(rx, y0 - 24, rx, y_bot - 4, stroke=t["ref"], width=0.75, dash="3 3"))
        out.append(text(rx + 4, y0 - 18, "5 s", fill=t["text3"], size=10, family=SANS))

    rx48 = x3(48.0)
    out.append(line(rx48, y0 - 24, rx48, y_bot - 4, stroke=t["ref"], width=0.75, dash="3 3"))
    out.append(text(rx48 - 4, y0 - 18, "48 GiB card", fill=t["text3"], size=10, family=SANS, anchor="end"))

    def fmt_s(v: float) -> str:
        return f"{v:.0f}s" if v >= 10 else f"{v:.2f}s" if v < 1.0 else f"{v:.1f}s"

    for idx, (name, sub, s50, s90, i50, i90, mem, kind) in enumerate(rows):
        yc = y0 + idx * row_step
        is_acc = kind == "accent"
        is_apple = kind == "apple"
        col = t["accent"] if is_acc else (t["bar_muted_stroke"] if is_apple else t["bar_gray"])
        txt_col = t["accent"] if is_acc else t["text1"]

        if is_apple:
            out.append(line(28, yc - 27, W - 28, yc - 27, stroke=t["rule"], width=0.8, dash="3 3"))

        out.append(
            text(
                150,
                yc - 1,
                name,
                fill=txt_col,
                size=13.5,
                weight="700" if is_acc else "400",
                style="italic" if is_apple else "normal",
                anchor="end",
            )
        )
        out.append(text(150, yc + 13, sub, fill=t["text3"], size=10.5, family=SANS, anchor="end"))

        def draw_dumbbell(xfn, v50, v90, note_below=None):
            xa, xb = xfn(v50), xfn(v90)
            out.append(line(xa, yc, xb, yc, stroke=col, width=2.4 if is_acc else 1.8))
            out.append(circle(xa, yc, 4.2 if is_acc else 3.6, fill=col))
            out.append(circle(xb, yc, 4.2 if is_acc else 3.6, fill=t["dot_open"], stroke=col, stroke_width=1.8))
            lbl_pair = f"{fmt_s(v50)} – {fmt_s(v90)}"
            out.append(
                text(
                    (xa + xb) / 2,
                    yc - 9,
                    lbl_pair,
                    fill=txt_col if is_acc else t["text2"],
                    size=11.5,
                    weight="600" if is_acc else "400",
                    anchor="middle",
                    halo=t["bg"],
                )
            )
            if note_below:
                out.append(
                    text(
                        (xa + xb) / 2,
                        yc + 16,
                        note_below,
                        fill=t["text2"] if not is_acc else t["accent"],
                        size=10.5,
                        style="italic",
                        anchor="middle",
                        halo=t["bg"],
                    )
                )

        draw_dumbbell(
            x1,
            s50,
            s90,
            note_below="C7: 3.3s p90" if is_acc else ("lowest warm p90" if name.startswith("Basalt") else None),
        )
        draw_dumbbell(
            x2,
            i50,
            i90,
            note_below="3.7s max" if is_acc else None,
        )

        # Panel 3: Lollipop memory
        xm = x3(mem)
        out.append(line(p3_x0, yc, xm, yc, stroke=col, width=2.2 if is_acc else 1.6, dash="3 2" if is_apple else None))
        out.append(circle(xm, yc, 4.2 if is_acc else 3.6, fill=col))
        if mem > 41.0:
            out.append(text(xm - 7, yc - 8, f"{mem:.1f}", fill=txt_col, size=12, anchor="end"))
        else:
            out.append(text(xm + 7, yc + 4, f"{mem:.1f}", fill=txt_col, size=12, weight="700" if is_acc else "400"))
            if name.startswith("Basalt"):
                out.append(text(xm, yc + 16, "lowest VRAM", fill=t["text2"], size=10.5, style="italic", anchor="middle", halo=t["bg"]))

    draw_range_axis(out, x1, y_bot, 0.86, 131.1, [(0.86, "0.9s"), (5.0, "5s"), (20.0, "20s"), (131.1, "131s")], t)
    draw_range_axis(out, x2, y_bot, 0.62, 18.4, [(0.62, "0.6s"), (2.0, "2s"), (5.0, "5s"), (18.4, "18s")], t)
    draw_range_axis(out, x3, y_bot, 25.2, 47.0, [(25.2, "25"), (36.0, "36"), (47.0, "47 GiB")], t)

    out.append(
        text(
            28,
            H - 31,
            "Decode ITL p50 (saturated / interactive): Splash 16.8 / 11.4 ms · Basalt 18.1 / 14.6 ms · Infernix 19.4 / 11.9 ms · nvblink 41.4 / 14.2 ms (C7 warm: 7.7 ms) · kaiLLM 60.2 / 25.0 ms.",
            fill=t["text3"],
            size=10.5,
            family=SANS,
        )
    )
    out.append(
        text(
            28,
            H - 15,
            "* Splash runs on Apple M5 Max unified memory. nvblink C6 uses 35.9 GiB (65K KV blocks); C7 optionally expands global KV up to 110K blocks (46.4 GiB) on 48 GB cards.",
            fill=t["text3"],
            size=10.5,
            family=SANS,
        )
    )
    out.append("</svg>")
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------
# Chart 3: Full-Length 1,462-Turn Traces (full45 vs Splash + Campaign 7 Gains)
# ---------------------------------------------------------------------------
def chart_full_trace(theme: str) -> str:
    t = THEMES[theme]
    W, H = 860, 548
    aria = (
        "Full-length 1,462-turn coding traces (prompts up to 98K tokens, 95% cache hit, 2s think pause). "
        "nvblink on 1x B5000 reaches 184.8 turns/min (7.9 min wall, 1,009 output tok/s, 12.5 ms ITL) — "
        "4.51x faster than Splash 1.9 on Apple M5 Max (41.0 turns/min, 35.6 min wall, 222 output tok/s, 52.3 ms ITL). "
        "Campaign 7 improves over pre-C7 master: proxy10 +18.4% (210.4 to 249.2 turns/min), "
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
            size=19,
        )
    )
    out.append(
        text(
            28,
            57,
            "45 unclipped agents up to 98K context (39.5M prompt tokens, 95% cache hit, 2 s think pause, max 1,024 tok, 0 failures, 100% valid tools)",
            fill=t["text2"],
            size=12.2,
        )
    )

    # --- Top Band: Full-trace throughput comparison (nvblink vs Splash M5 Max) ---
    out.append(text(28, 89, "Full-Trace Throughput (1,462 turns)", fill=t["text1"], size=14, weight="600"))

    bx0, bw_max, vmax = 205.0, 325.0, 200.0
    xb = lambda v: bx0 + (v / vmax) * bw_max

    y1 = 119.0
    out.append(text(192, y1 - 1, "nvblink (Campaign 7)", fill=t["accent"], size=13.5, weight="700", anchor="end"))
    out.append(text(192, y1 + 13, "1× B5000 · B=48 · FP8 KV", fill=t["text3"], size=10.5, family=SANS, anchor="end"))
    out.append(rect(bx0, y1 - 9, 184.79 / vmax * bw_max, 19, fill=t["accent"]))
    out.append(
        rich_text(
            xb(184.79) + 10,
            y1 + 4.5,
            [
                ("184.8 turns/min", {"fill": t["accent"], "font-size": "13.5", "font-weight": "700"}),
                ("7.9 min wall · 1,009 out tok/s", {"fill": t["text2"], "font-size": "12", "dx": "9"}),
            ],
        )
    )

    y2 = 162.0
    out.append(text(192, y2 - 1, "Splash 1.9 *", fill=t["text1"], size=13.5, style="italic", anchor="end"))
    out.append(text(192, y2 + 13, "Apple M5 Max 48 GB · c=32", fill=t["text3"], size=10.5, family=SANS, anchor="end"))
    out.append(
        rect(
            bx0,
            y2 - 9,
            41.01 / vmax * bw_max,
            19,
            fill=t["bar_muted_fill"],
            stroke=t["bar_muted_stroke"],
            stroke_width=1.0,
            dash="3 2",
        )
    )
    out.append(
        rich_text(
            xb(41.01) + 10,
            y2 + 4.5,
            [
                ("41.0 turns/min", {"fill": t["text1"], "font-size": "13"}),
                ("35.6 min wall · 222 out tok/s  (nvblink 4.51×)", {"fill": t["text2"], "font-size": "12", "dx": "9"}),
            ],
        )
    )

    draw_range_axis(
        out,
        xb,
        187.0,
        41.01,
        184.79,
        [(41.01, "41"), (100, "100"), (150, "150"), (184.79, "184.8 t/m")],
        t,
    )
    out.append(
        text(
            832,
            187 + 15.5,
            "Wall time floored by 70-turn Agent 0's 138 s think pause",
            fill=t["text2"],
            size=11.5,
            style="italic",
            anchor="end",
        )
    )

    out.append(line(28, 224, W - 28, 224, stroke=t["rule"], width=1.0))

    # --- Bottom Band: Campaign 7 Before -> After (2x2 Small Multiples) ---
    out.append(
        rich_text(
            28,
            250,
            [
                ("Campaign 7 Impact vs. pre-C7 master (1× B5000)", {"fill": t["text1"], "font-size": "14", "font-weight": "600"}),
                ("○ pre-C7 master (B=32, FP16 draft)  →  ● Campaign 7 (B=48, FP8 draft)", {"fill": t["text2"], "font-size": "11.5", "font-style": "italic", "dx": "14"}),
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
        out.append(text(px, py, panel_title, fill=t["text1"], size=13, weight="600"))
        out.append(text(px + pw, py, direction_hint, fill=t["text3"], size=10.5, family=SANS, anchor="end"))
        lbl_w = 82.0
        ax0 = px + lbl_w
        aw = pw - lbl_w - 66.0
        xf = lambda v: ax0 + (v - vmin) / (vmax_p - vmin) * aw
        for i, (lbl, v_old, v_new, old_s, new_s, delta_s) in enumerate(items):
            yy = py + 29 + i * 33
            out.append(text(ax0 - 8, yy + 4, lbl, fill=t["text2"], size=12, anchor="end"))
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
            out.append(text(xo, yy - 8.5, old_s, fill=t["text2"], size=11, anchor="middle"))
            out.append(text(xn, yy - 8.5, new_s, fill=t["accent"], size=11.5, weight="700", anchor="middle"))
            out.append(text(px + pw, yy + 4, delta_s, fill=t["accent"], size=12, weight="700", anchor="end"))
        dmin = min(min(a, b) for _, a, b, *_ in items)
        dmax = max(max(a, b) for _, a, b, *_ in items)
        y_ax = py + 29 + (len(items) - 1) * 33 + 18
        draw_range_axis(out, xf, y_ax, dmin, dmax, ticks, t)

    arrow_panel(
        28,
        280,
        388,
        "10-Turn Proxy Throughput (900t mean)",
        "higher is better →",
        [
            ("raw t/m", 210.43, 249.17, "210.4", "249.2", "+18.4%"),
            ("norm t/m", 210.43, 247.92, "210.4", "247.9", "+17.8%"),
        ],
        205.0,
        255.0,
        [(210.43, "210.4"), (230.0, "230"), (249.17, "249.2")],
    )

    arrow_panel(
        444,
        280,
        388,
        "Full-Trace Warm TTFT Tail",
        "← lower is better",
        [
            ("max TTFT", 19.52, 6.99, "19.5s", "7.0s", "2.8× lower"),
            ("p99 TTFT", 9.38, 5.21, "9.4s", "5.2s", "1.8× lower"),
        ],
        4.0,
        21.0,
        [(5.21, "5.2s"), (10.0, "10s"), (15.0, "15s"), (19.52, "19.5s")],
    )

    arrow_panel(
        28,
        406,
        388,
        "Full-Trace Agent Completion Span",
        "← lower is better",
        [
            ("p75 agent", 372.8, 322.6, "373s", "323s", "−13.5%"),
            ("p50 agent", 281.2, 250.8, "281s", "251s", "−10.8%"),
        ],
        240.0,
        385.0,
        [(250.8, "251s"), (300.0, "300s"), (372.8, "373s")],
    )

    arrow_panel(
        444,
        406,
        388,
        "Decode Latency (ITL p50)",
        "← lower is better",
        [
            ("full45 p50", 15.07, 12.47, "15.1 ms", "12.5 ms", "−17.3%"),
            ("inter12 warm", 9.7, 7.7, "9.7 ms", "7.7 ms", "−20.6%"),
        ],
        7.0,
        16.0,
        [(7.7, "7.7"), (11.0, "11"), (15.07, "15.1 ms")],
    )

    out.append(
        text(
            28,
            H - 14,
            "Campaign 7 also cuts full45 total per-request decode time −12.1% (8,454 → 7,431 s), GPU-active time 469.9 → 454.2 s, and global KV evictions to 0 (75.6K / 110.7K blocks).",
            fill=t["text3"],
            size=10.5,
            family=SANS,
        )
    )
    out.append("</svg>")
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------
# Chart 4: Multi-GPU Scaling & Heterogeneous Workstation Topology
# ---------------------------------------------------------------------------
def chart_multi_gpu_scaling(theme: str) -> str:
    t = THEMES[theme]
    W, H = 860, 498
    aria = (
        "Multi-GPU and heterogeneous workstation scaling on 45-agent x 3-turn saturated coding traces (135 turns). "
        "nvblink 4-GPU Hetero Auto (2x B5000 + Ada 4000 + A4000): 135.0 turns/min median (143.8 peak, 5.18x baseline). "
        "nvblink 2x B5000 DP: 121.9 turns/min (4.68x). nvblink 1x B5000 TP1: 75.0 median (76.3 peak, 2.88x; 5.67x vs 1x muse-inference). "
        "nvblink 4-GPU dual TP2: 73.3 turns/min (2.81x). muse-inference 2x B5000 baseline: 26.1 turns/min (1.00x). "
        "nvblink v0 initial port: 19.3 turns/min (0.74x). muse-inference 1x B5000: 13.2 turns/min (0.51x)."
    )
    out = svg_open(W, H, t["bg"], aria, "Multi-GPU heterogeneous workstation scaling")

    out.append(
        text(
            28,
            36,
            "Independent DP + heterogeneous Ada/A4000 TP2 reaches 135 turns/min (5.2× baseline)",
            fill=t["text1"],
            size=19,
        )
    )
    out.append(
        text(
            28,
            57,
            "45-agent × 3-turn saturated replay (135 turns, 2K–70K prompts) across 1–4 workstation GPUs (2× B5000 + RTX 4000 Ada + RTX A4000)",
            fill=t["text2"],
            size=12.5,
        )
    )

    configs = [
        ("nvblink 4-GPU Hetero Auto", "1|3|0,2  (2× B5000 + Ada/A4000 INT4)", 135.00, 143.81, "60.0s", "5.18×", "accent", "Ada+A4000 pull dispatch adds +10.7% med"),
        ("nvblink 2× Blackwell DP", "1|3  (2× B5000 independent)", 121.94, None, "66.4s", "4.68×", "nvb", None),
        ("nvblink 1× Blackwell TP1", "1× B5000 (C6/C7)", 74.97, 76.28, "108.0s", "2.88×", "nvb", "5.67× vs. 1× muse-inference"),
        ("nvblink 4-GPU Dual TP2", "1,3|0,2  (B5000 TP2 + Ada/A4000 TP2)", 73.26, None, "110.6s", "2.81×", "peer", "DP beats TP2 +66% (104 PCIe AllReduces/step)"),
        ("muse-inference 2× B5000", "2× B5000 + sticky proxy (baseline)", 26.05, None, "310.9s", "1.00×", "base", None),
        ("nvblink v0 (initial port)", "4 GPUs · naive i2engine port", 19.34, None, "418.9s", "0.74×", "muted", "7.0× climb via autoresearch"),
        ("muse-inference 1× B5000", "1× B5000 · DFlash .pte", 13.23, None, "612.4s", "0.51×", "muted", None),
    ]

    bx0, bw = 224.0, 376.0
    vmax = 152.0
    xf = lambda v: bx0 + (v / vmax) * bw

    y0 = 104.0
    row_step = 48.0
    bar_h = 19.0
    y_bot = y0 + (len(configs) - 1) * row_step + 24

    rx = xf(26.05)
    out.append(line(rx, y0 - 20, rx, y_bot - 4, stroke=t["ref"], width=0.85, dash="3 3"))
    out.append(text(rx + 4, y0 - 14, "2× B5000 baseline (26.1)", fill=t["text3"], size=10.5, family=SANS))

    for idx, (name, gpus, val, pk, wall, ratio, kind, note) in enumerate(configs):
        yc = y0 + idx * row_step
        is_acc = kind == "accent"
        is_nvb = kind == "nvb"
        is_muted = kind == "muted"

        if kind == "base":
            out.append(line(28, yc - 24, W - 28, yc - 24, stroke=t["rule"], width=0.8))

        out.append(
            text(
                210,
                yc - 1,
                name,
                fill=t["accent"] if is_acc else t["text1"],
                size=13.5,
                weight="700" if (is_acc or is_nvb) else "400",
                style="italic" if is_muted else "normal",
                anchor="end",
            )
        )
        out.append(text(210, yc + 13, gpus, fill=t["text3"], size=10.0, family=SANS, anchor="end"))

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

        extra = f"({pk:.1f} pk · {wall} · {ratio})" if pk else f"({wall} · {ratio})"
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
                    yc + 18,
                    note,
                    fill=t["accent"] if is_acc else t["text2"],
                    size=11,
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
        unit_label="turns / min",
        unit_x=xf(143.81),
    )

    out.append(
        text(
            28,
            H - 16,
            "4-GPU Hetero Auto median across 6 cold runs (133.0–143.8 t/m; 18,300 uncached prefill tok/s, 371.6 out tok/s, TTFT p50 1.55 s). All runs: 0 failures, 100% valid tool calls.",
            fill=t["text3"],
            size=10.5,
            family=SANS,
        )
    )
    out.append("</svg>")
    return "\n".join(out) + "\n"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    builders = {
        "single-gpu-engines": chart_single_gpu_engines,
        "latency-footprint": chart_latency_footprint,
        "full-trace-1462": chart_full_trace,
        "multi-gpu-scaling": chart_multi_gpu_scaling,
    }
    for name, fn in builders.items():
        for theme in ("light", "dark"):
            p = OUT_DIR / f"{name}-{theme}.svg"
            p.write_text(fn(theme), encoding="utf-8")
            print(f"wrote {p.relative_to(OUT_DIR.parent.parent)} ({p.stat().st_size} B)")


if __name__ == "__main__":
    main()
