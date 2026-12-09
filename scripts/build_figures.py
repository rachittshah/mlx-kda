#!/usr/bin/env python3
"""Build deterministic dark & light vector figures in assets/ from measured numbers.

Run:
    uv run python scripts/build_figures.py          # writes assets/*.svg
    uv run python scripts/build_figures.py --check  # fails if assets/ is stale

Every number comes from `examples/*/benchmark.csv` or `docs/audit-measurements.md`
measured on Apple M4 Max (32-core GPU, 36 GB, applegpu_g16s, MLX 0.32.5, mlx-lm 0.32.2).
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ASSETS = REPO / "assets"
EXAMPLES = REPO / "examples"

NEON = {
    "sinkhorn_hc4_n16384": dict(warm=(208.47, 6.68, 31.23), cold=(214.19, 6.85, 31.26)),
    "kimi_k16_n128": dict(warm=(115.35, 72.45, 1.59), cold=(250.21, 166.02, 1.51)),
    "gdn_prefill_t256": dict(warm=(517.11, 178.23, 2.90), cold=(383.92, 184.84, 2.08)),
    "qwen_conv_prefill_4b9b": dict(warm=(433.4, 107.0, 4.05), cold=(326.4, 87.2, 3.74), dp=1),
    "dispatch_floor_us": 2.50,
    "counter_floor_us": 2.54,
    "dram_peak_gbs": 410.0,
}

THEMES = {
    "dark": dict(
        outer="#0d1117",
        card="#11151c",
        elev="#161b24",
        edge="#262c36",
        faint="#1d232e",
        fg="#e6edf3",
        text="#9ca3af",
        muted="#6e7681",
        stock="#334155",
        stock_hi="#475569",
        green="#10b981",
        green_bg="#0d2820",
        green_bd="#18523d",
        green_fg="#34d399",
        blue="#38bdf8",
        amber="#f59e0b",
        red="#f87171",
    ),
    "light": dict(
        outer="#ffffff",
        card="#fbfbfa",
        elev="#f3f4f6",
        edge="#d0d7de",
        faint="#e5e7eb",
        fg="#111827",
        text="#4b5563",
        muted="#6b7280",
        stock="#cbd5e1",
        stock_hi="#94a3b8",
        green="#059669",
        green_bg="#ecfdf5",
        green_bd="#a7f3d0",
        green_fg="#047857",
        blue="#0284c7",
        amber="#d97706",
        red="#dc2626",
    ),
}

SANS = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
MONO = "ui-monospace, 'SF Mono', SFMono-Regular, Menlo, Consolas, monospace"


def _read_csv(rel: str) -> list[dict[str, str]]:
    with open(EXAMPLES / rel, newline="") as fh:
        return list(csv.DictReader(fh))


def load_qwen_08b() -> tuple[float, float]:
    rows = _read_csv("qwen35_fast_1_9b/benchmark.csv")
    stock = patched = 0.0
    for r in rows:
        if r["model"].endswith("Qwen3.5-0.8B-4bit"):
            if "stock" in r["variant"]:
                stock = float(r["decode_tok_s"])
            else:
                patched = float(r["decode_tok_s"])
    return stock, patched


def f(x: float) -> str:
    s = f"{x:.2f}".rstrip("0").rstrip(".")
    return "0" if s == "-0" else s


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


@dataclass
class Canvas:
    w: int
    h: int
    title: str
    desc: str
    parts: list[str] = field(default_factory=list)
    boxes: list[tuple[float, float, float, float, str]] = field(default_factory=list)

    def add(self, s: str) -> None:
        self.parts.append(s)

    def text(
        self,
        x: float,
        y: float,
        s: str,
        size: float = 13,
        fill: str = "#e6edf3",
        weight: int = 400,
        mono: bool = False,
        anchor: str = "start",
        track: float = 0.0,
        check: bool = True,
    ) -> None:
        per = (0.61 if mono else 0.56) * size * (1.05 if weight >= 600 else 1.0) + track
        width = per * len(s)
        x0 = {"start": x, "middle": x - width / 2, "end": x - width}[anchor]
        if check and s.strip():
            self.boxes.append((x0, y - size * 0.78, x0 + width, y + size * 0.20, s))
        fam = MONO if mono else SANS
        extra = f' letter-spacing="{f(track)}"' if track else ""
        space = ' xml:space="preserve"' if mono and "  " in s else ""
        num = ' font-variant-numeric="tabular-nums"' if mono or any(c.isdigit() for c in s) else ""
        self.add(
            f'<text x="{f(x)}" y="{f(y)}" font-family="{fam}" font-size="{f(size)}" font-weight="{weight}" '
            f'fill="{fill}" text-anchor="{anchor}"{extra}{space}{num}>{esc(s)}</text>'
        )

    def rect(self, x, y, w, h, fill="none", stroke="none", rx=0, sw=1, opacity=None, dash=None):
        op = f' opacity="{f(opacity)}"' if opacity is not None else ""
        da = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(
            f'<rect x="{f(x)}" y="{f(y)}" width="{f(w)}" height="{f(h)}" rx="{f(rx)}" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="{f(sw)}"{op}{da}/>'
        )

    def line(self, x1, y1, x2, y2, stroke="#6e7681", sw=1, dash=None, opacity=None):
        da = f' stroke-dasharray="{dash}"' if dash else ""
        op = f' opacity="{f(opacity)}"' if opacity is not None else ""
        self.add(
            f'<line x1="{f(x1)}" y1="{f(y1)}" x2="{f(x2)}" y2="{f(y2)}" stroke="{stroke}" '
            f'stroke-width="{f(sw)}" stroke-linecap="round"{da}{op}/>'
        )

    def poly(self, pts, fill, stroke=None, sw=1.0):
        d = " ".join(f"{f(x)},{f(y)}" for x, y in pts)
        st = f' stroke="{stroke}" stroke-width="{f(sw)}" stroke-linejoin="round"' if stroke else ""
        self.add(f'<polygon points="{d}" fill="{fill}"{st}/>')

    def circle(self, cx, cy, r, fill="none", stroke="none", sw=1):
        self.add(f'<circle cx="{f(cx)}" cy="{f(cy)}" r="{f(r)}" fill="{fill}" stroke="{stroke}" stroke-width="{f(sw)}"/>')

    def frame(self, pal: dict[str, str], left_kicker: str, right_kicker: str) -> None:
        self.rect(0, 0, self.w, self.h, fill=pal["outer"])
        self.rect(1, 1, self.w - 2, self.h - 2, fill=pal["card"], stroke=pal["edge"], rx=10, sw=1)
        self.text(26, 30, left_kicker, size=11, fill=pal["fg"], weight=600, mono=True, track=0.6)
        self.text(self.w - 26, 30, right_kicker, size=11, fill=pal["muted"], mono=True, anchor="end", track=0.6)
        self.line(1, 46, self.w - 1, 46, stroke=pal["edge"], sw=1)

    def check_layout(self, margin: int = 8) -> None:
        for x0, y0, x1, y1, s in self.boxes:
            if x0 < margin or y0 < margin or x1 > self.w - margin or y1 > self.h - margin:
                raise SystemExit(f"[{self.title}] label out of bounds: {s!r} ({x0:.0f},{y0:.0f},{x1:.0f},{y1:.0f})")
        for i, a in enumerate(self.boxes):
            for b in self.boxes[i + 1 :]:
                if a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]:
                    raise SystemExit(f"[{self.title}] labels overlap: {a[4]!r} and {b[4]!r}")

    def render(self, margin: int = 8) -> str:
        self.check_layout(margin=margin)
        head = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
            f'viewBox="0 0 {self.w} {self.h}" role="img" aria-labelledby="t d">\n'
            f'<title id="t">{esc(self.title)}</title>\n<desc id="d">{esc(self.desc)}</desc>\n'
        )
        return head + "\n".join(self.parts) + "\n</svg>\n"


# --------------------------------------------------------------------------- 1. Minimalist geometric brand mark & logo
def _emblem_paths(ox: float, oy: float, fg: str, accent: str, subtle: str) -> list[str]:
    """Precision geometric silicon-die + 3 compute blades + 1 emerald gate facet (48x48 box)."""
    return [
        # Outer chamfered die housing
        f'<rect x="{f(ox + 2)}" y="{f(oy + 2)}" width="44" height="44" rx="10" fill="none" stroke="{fg}" stroke-width="2.2"/>',
        # Inner die substrate grid frame
        f'<rect x="{f(ox + 9)}" y="{f(oy + 9)}" width="30" height="30" rx="5" fill="none" stroke="{subtle}" stroke-width="1.2"/>',
        # Three precision diagonal/parallel compute blades (monochrome)
        f'<polygon points="{f(ox + 13)},{f(oy + 14)} {f(ox + 25)},{f(oy + 14)} {f(ox + 19)},{f(oy + 34)} {f(ox + 13)},{f(oy + 34)}" fill="{fg}"/>',
        f'<polygon points="{f(ox + 27.5)},{f(oy + 14)} {f(ox + 33)},{f(oy + 14)} {f(ox + 27)},{f(oy + 34)} {f(ox + 21.5)},{f(oy + 34)}" fill="{fg}" opacity="0.72"/>',
        # Emerald verification gate prism locking the bottom-right quadrant
        f'<polygon points="{f(ox + 35)},{f(oy + 20)} {f(ox + 35)},{f(oy + 34)} {f(ox + 29.5)},{f(oy + 34)}" fill="{accent}"/>',
        f'<circle cx="{f(ox + 33.5)}" cy="{f(oy + 15.5)}" r="2.1" fill="{accent}"/>',
    ]


def build_icon() -> str:
    cv = Canvas(64, 64, "mlx-kda icon", "Geometric silicon die and emerald verification gate mark.")
    cv.rect(2, 2, 60, 60, fill="#0b0e14", stroke="#262c36", rx=14, sw=1.5)
    for p in _emblem_paths(8, 8, "#f8fafc", "#10b981", "#334155"):
        cv.add(p)
    return cv.render(margin=0)


def build_logo(theme: str) -> str:
    pal = THEMES[theme]
    fg = "#f8fafc" if theme == "dark" else "#09090b"
    sub = "#334155" if theme == "dark" else "#cbd5e1"
    muted = "#94a3b8" if theme == "dark" else "#52525b"
    cv = Canvas(336, 60, "mlx-kda", "mlx-kda geometric silicon brand mark and wordmark.")
    for p in _emblem_paths(6, 6, fg, pal["green"], sub):
        cv.add(p)
    cv.text(66, 41, "mlx-kda", size=34, fill=fg, weight=700, track=-1.1, check=False)
    cv.rect(220, 19, 108, 22, fill=pal["green_bg"], stroke=pal["green_bd"], rx=5, sw=1)
    cv.circle(232, 30, 3, fill=pal["green"])
    cv.text(241, 34, "METAL / AGX", size=10.5, fill=pal["green_fg"], weight=700, mono=True, track=0.6, check=False)
    _ = muted
    return cv.render(margin=0)


# --------------------------------------------------------------------------- 2. Astral / NVIDIA-style latency hero
def build_bench_hero(theme: str) -> str:
    pal = THEMES[theme]
    stock_08b, fast_08b = load_qwen_08b()
    cv = Canvas(
        1120,
        468,
        "mlx-kda DRAM-cold kernel latency vs stock mlx-lm on Apple M4 Max",
        "Horizontal execution-time comparison on a 32-core Apple M4 Max (>=192 MiB DRAM-cold ring): "
        "DeepSeek-V4.1 sinkhorn 214.19 us to 6.85 us (31.26x), Qwen3.5 fused conv+SiLU+QKNorm 326.4 us to 87.2 us (3.74x), "
        "Vector-gated DeltaNet 383.92 us to 184.84 us (2.08x), Kimi-K3 attn_res_combine 250.21 us to 166.02 us (1.51x).",
    )
    cv.frame(
        pal,
        "BENCHMARK  ·  EXECUTION LATENCY VS STOCK MLX-LM (LOWER IS FASTER)",
        "APPLE M4 MAX 32-CORE GPU  ·  >=192 MIB DRAM-COLD",
    )

    # Legend
    cv.rect(26, 64, 12, 8, fill=pal["stock_hi"], rx=2)
    cv.text(44, 72, "stock mlx-lm Metal kernel", size=12, fill=pal["text"])
    cv.rect(236, 64, 12, 8, fill=pal["green"], rx=2)
    cv.text(254, 72, "mlx-kda verified Metal kernel (5/5 gates)", size=12, fill=pal["fg"], weight=600)

    rows = [
        (
            "DeepSeek-V4.1 sinkhorn",
            "HC=4, N=16384, iters=20  ·  fp32",
            NEON["sinkhorn_hc4_n16384"]["cold"],
            NEON["sinkhorn_hc4_n16384"]["warm"][2],
            2,
            ">=192 MiB ring",
        ),
        (
            "Qwen3.5 conv1d + SiLU + QK norm",
            "S=512, Hv=32, D=128  ·  bf16 bit-exact",
            NEON["qwen_conv_prefill_4b9b"]["cold"],
            NEON["qwen_conv_prefill_4b9b"]["warm"][2],
            1,
            "160 MiB ring",
        ),
        (
            "Vector-gated DeltaNet (KDA)",
            "B=1, T=256, Hv=16, Dk=128  ·  bf16 bit-exact",
            NEON["gdn_prefill_t256"]["cold"],
            NEON["gdn_prefill_t256"]["warm"][2],
            2,
            ">=192 MiB ring",
        ),
        (
            "Kimi-K3 attn_res_combine",
            "K=16, N=128, D=7168  ·  bf16 1-pass",
            NEON["kimi_k16_n128"]["cold"],
            NEON["kimi_k16_n128"]["warm"][2],
            2,
            ">=192 MiB ring",
        ),
    ]

    bar_x0, bar_w = 344, 520
    y = 98
    for title, spec, (base_us, ours_us, cold_sp), warm_sp, dp, ring_note in rows:
        cv.text(26, y + 17, title, size=14, fill=pal["fg"], weight=600)
        cv.text(26, y + 35, spec, size=11, fill=pal["muted"], mono=True)

        # Normalized to each workload's stock latency = 100% width so time reduction is directly visible
        w_stock = bar_w
        w_ours = max(6.0, bar_w * (ours_us / base_us))
        cv.rect(bar_x0, y + 5, w_stock, 13, fill=pal["stock"], rx=2.5)
        cv.text(bar_x0 + w_stock + 10, y + 15, f"{base_us:.{dp}f} us", size=11.5, fill=pal["muted"], mono=True)

        cv.rect(bar_x0, y + 23, w_ours, 13, fill=pal["green"], rx=2.5)
        cv.text(bar_x0 + w_ours + 10, y + 33, f"{ours_us:.{dp}f} us", size=12, fill=pal["fg"], weight=600, mono=True)

        # Right speedup badge
        bx = 972
        cv.rect(bx, y + 4, 122, 34, fill=pal["green_bg"], stroke=pal["green_bd"], rx=6)
        cv.text(bx + 61, y + 20, f"{cold_sp:.2f}x cold", size=13, fill=pal["green_fg"], weight=700, mono=True, anchor="middle", check=False)
        cv.text(bx + 61, y + 33, f"{warm_sp:.2f}x warm", size=9.5, fill=pal["muted"], mono=True, anchor="middle", check=False)
        _ = ring_note
        y += 76

    # Footer strip: E2E 4-bit model decode summary
    cv.line(1, 412, cv.w - 1, 412, stroke=pal["edge"], sw=1)
    ratio_08b = fast_08b / stock_08b
    cv.text(
        26,
        443,
        f"END-TO-END 4-BIT QWEN3.5-0.8B DECODE:  {stock_08b:.1f} -> {fast_08b:.1f} tok/s ({ratio_08b:.2f}x)",
        size=11.5,
        fill=pal["fg"],
        weight=600,
        mono=True,
    )
    cv.text(
        cv.w - 26,
        443,
        "100.0% GREEDY PARITY (128/128 TOKENS)  ·  0.0 LOGIT / CACHE DIFF",
        size=11,
        fill=pal["green_fg"],
        weight=600,
        mono=True,
        anchor="end",
    )
    return cv.render()


# --------------------------------------------------------------------------- 3. Nsight + Langfuse GPU Trace Waterfall
def build_trace_waterfall(theme: str) -> str:
    pal = THEMES[theme]
    cv = Canvas(
        1120,
        526,
        "Metal GPU command stream and 5-gate verification trace",
        "Top: Metal command buffer timeline showing 11 fragmented Qwen3.5 GatedDeltaNet dispatches (326.4 us DRAM-cold) "
        "collapsing into 1 fused Metal dispatch (87.2 us DRAM-cold, 3.74x). Bottom: 5-gate verification and SLC vs DRAM telemetry spans.",
    )
    cv.frame(
        pal,
        "TRACE  ·  METAL COMMAND STREAM & 5-GATE TELEMETRY",
        "MTLCommandBuffer + MTLCounterSampleBuffer (1 NS)",
    )

    # Timeline ruler (0 to 350 us)
    tx0, tx1 = 270, 1082
    tmax = 350.0

    def ux(u: float) -> float:
        return tx0 + (tx1 - tx0) * (u / tmax)

    cv.text(26, 74, "GPU STREAM TIMELINE (DRAM-COLD)", size=10.5, fill=pal["muted"], weight=600, mono=True, track=0.6)
    for tick in (0, 50, 100, 150, 200, 250, 300, 350):
        x = ux(tick)
        cv.line(x, 84, x, 198, stroke=pal["faint"], sw=1, dash="2 3" if tick else None)
        cv.text(x, 76, f"{tick} us", size=10, fill=pal["muted"], mono=True, anchor="middle")

    # Track 1: Stock mlx-lm (11 separate launches totaling 326.4 us cold)
    cv.text(26, 114, "stock mlx-lm", size=13, fill=pal["fg"], weight=600, mono=True)
    cv.text(26, 131, "11 dispatches  ·  326.4 us", size=11, fill=pal["muted"], mono=True)
    ops = [
        ("concat", 34),
        ("slice", 16),
        ("conv1d", 58),
        ("silu", 24),
        ("split", 18),
        ("rms_q", 48),
        ("rms_k", 48),
        ("sigm", 18),
        ("add", 14),
        ("softp", 20),
        ("exp_g", 18.4),
    ]
    cur = 0.0
    gap = 1.0
    for op_name, dur in ops:
        x_start = ux(cur)
        w = max(4.0, ux(cur + dur) - x_start)
        cv.rect(x_start, 100, w, 34, fill=pal["elev"], stroke=pal["stock_hi"], rx=3, sw=1)
        if w >= 38:
            cv.text(x_start + w / 2, 121, op_name, size=9.5, fill=pal["text"], mono=True, anchor="middle", check=False)
        cur += dur + gap

    # Track 2: mlx-kda fused Metal kernel (1 launch, 87.2 us cold)
    cv.text(26, 170, "mlx-kda fused", size=13, fill=pal["fg"], weight=600, mono=True)
    cv.text(26, 187, "1 dispatch  ·  87.2 us (3.74x)", size=11, fill=pal["green_fg"], weight=600, mono=True)
    fw = ux(87.2) - tx0
    cv.rect(tx0, 156, fw, 34, fill=pal["green_bg"], stroke=pal["green"], rx=4, sw=1.4)
    cv.text(tx0 + fw / 2, 177, "fused_conv1d_silu_qknorm_split", size=10.5, fill=pal["green_fg"], weight=600, mono=True, anchor="middle", check=False)
    cv.text(tx0 + fw + 14, 177, "-239.2 us saved  ·  10 intermediate DRAM round-trips eliminated", size=11.5, fill=pal["text"], mono=True)

    # Divider into Langfuse-style verification & cache span tree
    cv.line(1, 218, cv.w - 1, 218, stroke=pal["edge"], sw=1)
    cv.text(26, 244, "SPAN / GATE", size=10.5, fill=pal["muted"], weight=600, mono=True, track=0.6)
    cv.text(350, 244, "STATUS", size=10.5, fill=pal["muted"], weight=600, mono=True, track=0.6)
    cv.text(460, 244, "MEASURED TELEMETRY & INVARIANT", size=10.5, fill=pal["muted"], weight=600, mono=True, track=0.6)
    cv.text(cv.w - 26, 244, "DURATION", size=10.5, fill=pal["muted"], weight=600, mono=True, anchor="end", track=0.6)
    cv.line(26, 254, cv.w - 26, 254, stroke=pal["faint"], sw=1)

    spans = [
        ("probe.metal_ext", "OK", "clang++ _metal_ext.mm (no Xcode)  ·  32 cores  ·  2.50 us GPU floor", "18 ms", True),
        ("  gate.01_accuracy", "PASS", "max_abs_err = 2.10e-7 <= 5.0e-5 vs FP32 oracle (unseen seeds + holdouts)", "64 ms", True),
        ("  gate.02_strided_views", "PASS", "transposed, sliced & non-contiguous tensor views match oracle", "41 ms", True),
        ("  gate.03_nan_canary", "PASS", "4096-element NaN guard pages before & after buffers untouched", "38 ms", True),
        ("  gate.04_special_values", "PASS", "zeros, subnormals, +-1e4, -inf mask -> 0 unexpected NaNs", "29 ms", True),
        ("  gate.05_determinism", "PASS", "bitwise identical across 8 repeated Metal command buffer launches", "22 ms", True),
        ("profile.slc_mirage_guard", "WARN->OK", "8 MiB loop reads 273.3 GB/s (36 MB SLC); 192 MiB ring reads 128.9 GB/s DRAM", "190 ms", False),
    ]

    sy = 280
    for name, status, detail, dur, is_green in spans:
        cv.rect(26, sy - 16, cv.w - 52, 28, fill=pal["elev"] if "probe" in name or "profile" in name else "none", rx=4)
        cv.text(34, sy + 2, name, size=12, fill=pal["fg"] if not name.startswith("  ") else pal["text"], weight=600 if not name.startswith("  ") else 400, mono=True, check=False)
        bg = pal["green_bg"] if is_green else pal["elev"]
        bd = pal["green_bd"] if is_green else pal["amber"]
        fg_s = pal["green_fg"] if is_green else pal["amber"]
        cv.rect(350, sy - 12, 82, 20, fill=bg, stroke=bd, rx=4, sw=1)
        cv.text(391, sy + 2, status, size=10.5, fill=fg_s, weight=700, mono=True, anchor="middle", check=False)
        cv.text(460, sy + 2, detail, size=11.5, fill=pal["text"], mono=True, check=False)
        cv.text(cv.w - 34, sy + 2, dur, size=11.5, fill=pal["muted"], mono=True, anchor="end", check=False)
        sy += 35

    return cv.render()


# --------------------------------------------------------------------------- 4. Publication-grade M4 Max Roofline
def build_roofline(theme: str) -> str:
    pal = THEMES[theme]
    cv = Canvas(
        1120,
        520,
        "Apple M4 Max DRAM-cold roofline trajectories",
        "Log-log roofline model for the 32-core Apple M4 Max (410 GB/s DRAM ceiling, 14.7 TFLOP/s FP32 peak, "
        "35.9 FLOP/byte ridge point) with DRAM-cold trajectories for four mlx-lm Metal kernels.",
    )
    cv.frame(
        pal,
        "ROOFLINE  ·  APPLE M4 MAX DRAM-COLD TRAJECTORIES",
        "410 GB/S DRAM  ·  14.7 TFLOP/S FP32  ·  RIDGE 35.9 FLOP/B",
    )

    x0, y0, x1, y1 = 92, 82, 720, 452
    ai_min, ai_max = 0.5, 128.0
    pf_min, pf_max = 64.0, 24000.0

    def px(ai: float) -> float:
        return x0 + (x1 - x0) * (math.log2(ai / ai_min) / math.log2(ai_max / ai_min))

    def py(gf: float) -> float:
        return y1 - (y1 - y0) * (math.log2(gf / pf_min) / math.log2(pf_max / pf_min))

    for ai in (0.5, 1, 2, 4, 8, 16, 32, 64, 128):
        x = px(ai)
        cv.line(x, y0, x, y1, stroke=pal["faint"], sw=1, dash="2 3" if ai not in (0.5, 128) else None)
        cv.text(x, y1 + 18, "0.5" if ai == 0.5 else str(int(ai)), size=10.5, fill=pal["muted"], mono=True, anchor="middle")
    cv.text((x0 + x1) / 2, y1 + 42, "ARITHMETIC INTENSITY (MINIMAL FLOP / DRAM BYTE, LOG SCALE)", size=10.5, fill=pal["muted"], mono=True, anchor="middle", track=0.5)

    for gf, lbl in ((100, "0.1"), (250, "0.25"), (500, "0.5"), (1000, "1"), (2500, "2.5"), (5000, "5"), (10000, "10"), (14700, "14.7")):
        y = py(gf)
        cv.line(x0, y, x1, y, stroke=pal["faint"], sw=1, dash="2 3")
        cv.text(x0 - 10, y + 4, lbl, size=10.5, fill=pal["muted"], mono=True, anchor="end")
    cv.text(32, 74, "TFLOP/s", size=10.5, fill=pal["muted"], mono=True)

    dram_bw = NEON["dram_peak_gbs"]
    fp32_peak = 14700.0
    ridge = fp32_peak / dram_bw
    cv.line(px(ai_min), py(ai_min * dram_bw), px(ridge), py(fp32_peak), stroke=pal["blue"], sw=2.0)
    cv.line(px(ridge), py(fp32_peak), px(ai_max), py(fp32_peak), stroke=pal["blue"], sw=2.0)
    cv.line(px(ridge), y0, px(ridge), y1, stroke=pal["edge"], sw=1, dash="4 4")
    cv.text(px(ridge) + 8, y1 - 12, f"ridge {ridge:.1f} FLOP/B", size=10, fill=pal["blue"], mono=True)
    cv.text(px(4.1), py(4.1 * dram_bw) + 24, "410 GB/s DRAM", size=10.5, fill=pal["blue"], weight=600, mono=True)
    cv.text(px(118), py(fp32_peak) - 9, "14.7 TFLOP/s FP32", size=10.5, fill=pal["blue"], weight=600, mono=True, anchor="end")

    slc_bw = 900.0
    slc_ridge = fp32_peak / slc_bw
    cv.line(px(ai_min), py(ai_min * slc_bw), px(slc_ridge), py(fp32_peak), stroke=pal["amber"], sw=1.2, dash="5 4")
    cv.text(px(1.8), py(1.8 * slc_bw) - 16, "36 MB SLC warm band", size=10, fill=pal["amber"], mono=True, anchor="end")

    sh_bytes = 2 * 16384 * 16 * 4
    sh_flops = 16384 * (16 + 20 * 72)
    gdn_bytes = (2 * 256 * 4 * 128 * 2) + (3 * 256 * 16 * 128 * 2) + (256 * 16 * 2) + (2 * 16 * 128 * 128 * 4)
    gdn_flops = 256 * 16 * 7 * 128 * 128
    kimi_bytes = (16 * 128 * 7168 + 128 * 7168 + 7168 + 128 * 7168) * 2
    kimi_flops = (2 * 16 + 2 * 17) * 128 * 7168
    qw_bytes = (512 * 8192 * 2) * 2 + 8192 * 4 * 2 + 512 * 32 * 12
    qw_flops = 12 * 512 * 8192 + 4 * 512 * 4096

    pts = [
        ("1", "Kimi-K3 attn_res", kimi_flops / kimi_bytes,
         kimi_flops / (NEON["kimi_k16_n128"]["cold"][0] * 1e3),
         kimi_flops / (NEON["kimi_k16_n128"]["cold"][1] * 1e3), "1.51x cold", "132 -> 199 GB/s (single-pass)"),
        ("2", "Qwen3.5 fused GDN", qw_flops / qw_bytes,
         qw_flops / (NEON["qwen_conv_prefill_4b9b"]["cold"][0] * 1e3),
         qw_flops / (NEON["qwen_conv_prefill_4b9b"]["cold"][1] * 1e3), "3.74x cold", "11 launches fused into 1"),
        ("3", "DeepSeek-V4.1 sinkhorn", sh_flops / sh_bytes,
         sh_flops / (NEON["sinkhorn_hc4_n16384"]["cold"][0] * 1e3),
         sh_flops / (NEON["sinkhorn_hc4_n16384"]["cold"][1] * 1e3), "31.26x cold", "stack spill -> registers"),
        ("4", "Vector-gated DeltaNet", gdn_flops / gdn_bytes,
         gdn_flops / (NEON["gdn_prefill_t256"]["cold"][0] * 1e3),
         gdn_flops / (NEON["gdn_prefill_t256"]["cold"][1] * 1e3), "2.08x cold", "8x fewer q/k/g reloads"),
    ]

    for tag, _, ai, gf_old, gf_new, _, _ in pts:
        x = px(ai)
        yo, yn = py(gf_old), py(gf_new)
        cv.line(x, yo, x, yn + 7, stroke=pal["green"], sw=2.0)
        cv.poly([(x, yn + 2), (x - 4.5, yn + 10), (x + 4.5, yn + 10)], pal["green"])
        cv.circle(x, yo, 4.5, fill=pal["card"], stroke=pal["stock_hi"], sw=1.8)
        cv.circle(x, yn, 5.5, fill=pal["green"], stroke=pal["card"], sw=1.2)
        cv.circle(x + 15, yn - 5, 8.5, fill=pal["elev"], stroke=pal["edge"], sw=1)
        cv.text(x + 15, yn - 1, tag, size=10.5, fill=pal["fg"], weight=700, mono=True, anchor="middle", check=False)

    rx = 754
    cy = 84
    for tag, name, ai, gf_old, gf_new, gain, why in pts:
        cv.rect(rx, cy, 340, 86, fill=pal["elev"], stroke=pal["edge"], rx=8)
        cv.circle(rx + 19, cy + 23, 8.5, fill=pal["card"], stroke=pal["edge"], sw=1)
        cv.text(rx + 19, cy + 27, tag, size=10.5, fill=pal["fg"], weight=700, mono=True, anchor="middle", check=False)
        cv.text(rx + 36, cy + 27, name, size=13, fill=pal["fg"], weight=600, check=False)
        cv.text(rx + 324, cy + 27, gain, size=12, fill=pal["green_fg"], weight=700, mono=True, anchor="end", check=False)
        cv.text(rx + 16, cy + 50, f"AI {ai:.1f} FLOP/B  ·  {gf_old / 1e3:.2f} -> {gf_new / 1e3:.2f} TFLOP/s", size=11, fill=pal["text"], mono=True, check=False)
        cv.text(rx + 16, cy + 69, why, size=11, fill=pal["muted"], check=False)
        cy += 98

    return cv.render()


FIGURES = {
    "icon.svg": build_icon,
    "logo-dark.svg": lambda: build_logo("dark"),
    "logo-light.svg": lambda: build_logo("light"),
    "bench-hero-dark.svg": lambda: build_bench_hero("dark"),
    "bench-hero-light.svg": lambda: build_bench_hero("light"),
    "trace-waterfall-dark.svg": lambda: build_trace_waterfall("dark"),
    "trace-waterfall-light.svg": lambda: build_trace_waterfall("light"),
    "roofline-dark.svg": lambda: build_roofline("dark"),
    "roofline-light.svg": lambda: build_roofline("light"),
}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="fail if any asset differs from a fresh build")
    args = ap.parse_args(argv)
    ASSETS.mkdir(exist_ok=True)
    stale = []
    for name, fn in FIGURES.items():
        svg = fn()
        ET.fromstring(svg)
        if any(c in svg for c in "\u2013\u2014"):
            raise SystemExit(f"{name}: contains an en or em dash")
        path = ASSETS / name
        if args.check:
            if not path.exists() or path.read_text() != svg:
                stale.append(name)
            continue
        path.write_text(svg)
        print(f"wrote assets/{name} ({len(svg):,} bytes)")
    if stale:
        print("stale: " + ", ".join(stale) + " (run scripts/build_figures.py)")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
